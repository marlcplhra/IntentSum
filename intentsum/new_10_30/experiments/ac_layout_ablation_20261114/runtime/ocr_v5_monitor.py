"""Clean, loss-only official test diagnostics; never participate in model selection."""
import csv
import hashlib
import json
import random
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import distributed_training as distributed
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from t5_training import TokenizedDataset, TokenBatchCollator, capture_rng_state, restore_rng_state

DATA = Path(__file__).parent / 'data'


def official_groups(rows, split_path=DATA / 'android_control_splits.json',
                    subsplit_path=DATA / 'android_control_test_subsplits.json'):
    official = json.loads(Path(split_path).read_text())
    subsplits = json.loads(Path(subsplit_path).read_text())
    test = {f'episode_{i}' for i in official['test']}
    idd = {f'episode_{i}' for i in subsplits['IDD']}
    names = [Path(row['traj_path']).name for row in rows]
    if len(set(names)) != len(names) or set(names) != test:
        raise ValueError(f'Test loss monitor requires exactly the official test episodes; '
                         f'loaded={len(names)}, missing={len(test-set(names))}, extra={len(set(names)-test)}')
    if not idd <= test:
        raise ValueError('Official IDD is not contained in test')
    return {name: [i for i, episode in enumerate(names) if episode in ids]
            for name, ids in [('test_IDD', idd), ('test_non_IDD', test-idd)]}


class LossMonitor:
    def __init__(self, loaders, directory, interval, evaluate, metadata):
        if interval <= 0:
            raise ValueError('test_loss_every must be positive')
        self.loaders, self.directory, self.interval = loaders, Path(directory), interval
        self.evaluate, self.metadata = evaluate, metadata
        self.history = []
        self.mirror_directory = None

    def due(self, step):
        return step % self.interval == 0 and not any(r['Global_Step'] == step for r in self.history)

    def run(self, model, device, precision, epoch, step):
        if any(row['Global_Step'] == step for row in self.history):
            return
        # Diagnostic forward passes and loader iteration must not perturb training randomness.
        state = capture_rng_state()
        was_training = model.training
        row = dict(Global_Step=step, Epoch=epoch+1)
        try:
            for name, loader in self.loaders.items():
                loss, seconds = self.evaluate(model, loader, device, precision, epoch, step,
                                              show_samples=False)
                row[name + '_loss'] = loss
                row[name + '_seconds'] = seconds
                row[name + '_samples'] = len(loader.dataset)
        finally:
            model.train(was_training)
            restore_rng_state(state)
        self.history.append(row)
        self.write()
        if distributed.primary():
            tqdm.write(f'Loss-only diagnostics | Step {step} | ' + ' | '.join(
                f'{name}: {row[name + "_loss"]:.4f} (n={row[name + "_samples"]})'
                for name in self.loaders))

    def write(self):
        if not distributed.primary():
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / 'domain_loss.csv'
        temporary = path.with_suffix('.csv.tmp')
        if self.history:
            with temporary.open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.history[0]))
                writer.writeheader()
                writer.writerows(self.history)
            temporary.replace(path)
        (self.directory / 'domain_loss_config.json').write_text(
            json.dumps(self.metadata, indent=2, ensure_ascii=False) + '\n')
        if self.mirror_directory and self.mirror_directory.resolve() != self.directory.resolve():
            self.mirror_directory.mkdir(parents=True, exist_ok=True)
            for name in ('domain_loss.csv', 'domain_loss_config.json'):
                if (self.directory / name).is_file():
                    shutil.copyfile(self.directory / name, self.mirror_directory / name)

    def plot(self, validation_history):
        if not distributed.primary():
            return
        fig, ax = plt.subplots(figsize=(10, 6))
        for name in self.loaders:
            ax.plot([r['Global_Step'] for r in self.history],
                    [r[name + '_loss'] for r in self.history], '.-', label=name)
        ax.plot([r['Global_Step'] for r in validation_history],
                [r['Val_Loss'] for r in validation_history], '-', label='validation (selection)')
        ax.set(xlabel='Optimizer step', ylabel='Mean NLL per target token',
               title='Clean inputs; test groups are diagnostic only')
        ax.grid(alpha=.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.directory / 'domain_loss_curve.png', dpi=180)
        if self.mirror_directory and self.mirror_directory.resolve() != self.directory.resolve():
            fig.savefig(self.mirror_directory / 'domain_loss_curve.png', dpi=180)
        plt.close(fig)


def build_monitor(*, train_clean, test_data_path, test_ocr_path, tokenizer,
                  max_source_length, max_target_length, batch_size, seed, ocr_thresh,
                  remove_debug_overlay, directory, interval, evaluate, device):
    if not test_data_path or not test_ocr_path:
        raise ValueError('v5 requires test paths for official IDD/non_IDD loss diagnostics')
    raw = OCRTextGUITrajectoryDataset(
        original_root=test_data_path, ocr_root=test_ocr_path, dataset_mode='android_control',
        ocr_thresh=ocr_thresh, context_mode='action_delta_v5', context_tokenizer=tokenizer,
        context_token_budget=max_source_length, remove_debug_overlay=remove_debug_overlay)
    clean = TokenizedDataset(raw, tokenizer, max_source_length, max_target_length)
    groups = official_groups(clean.rows)
    test_ids = {Path(row['traj_path']).name for row in clean.rows}
    if test_ids & {Path(row['traj_path']).name for row in train_clean.rows}:
        raise ValueError('Training data overlaps the official monitored test set')
    indices = sorted(random.Random(seed + 1701).sample(range(len(train_clean)), min(256, len(train_clean))))
    datasets = {'train_clean_probe': Subset(train_clean, indices)}
    datasets.update({name: Subset(clean, selected) for name, selected in groups.items()})
    loaders = {name: DataLoader(dataset, batch_size=batch_size, shuffle=False,
                sampler=distributed.EvaluationSampler(dataset),
                collate_fn=TokenBatchCollator(tokenizer), pin_memory=device.type == 'cuda',
                generator=torch.Generator().manual_seed(seed + 1702))
               for name, dataset in datasets.items()}
    metadata = dict(interval_optimizer_steps=interval, augmentation=False, dropout=False,
                    reduction='mean_over_nonignored_target_tokens_including_eos',
                    used_for_selection=False, bifact=False, generation=False,
                    groups={name: len(dataset) for name, dataset in datasets.items()},
                    test_data_path=str(test_data_path), test_ocr_path=str(test_ocr_path),
                    official_splits_sha256=hashlib.sha256((DATA / 'android_control_splits.json').read_bytes()).hexdigest(),
                    official_subsplits_sha256=hashlib.sha256((DATA / 'android_control_test_subsplits.json').read_bytes()).hexdigest(),
                    train_probe_episodes=[Path(train_clean[i]['traj_path']).name for i in indices])
    print('Clean loss-only monitor: ' + ', '.join(f'{name}={len(data)}' for name, data in datasets.items()) +
          f'; every {interval} updates; test losses never control LR/early stopping/checkpoints', flush=True)
    return LossMonitor(loaders, directory, interval, evaluate, metadata)
