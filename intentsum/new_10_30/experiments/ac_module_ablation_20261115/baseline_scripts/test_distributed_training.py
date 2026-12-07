"""Two-process integration checks (CPU by default; torchrun --worker also supports CUDA)."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

import distributed_training as distributed
from t5_training import TokenizedDataset, TokenBatchCollator, atomic_torch_save
from ocr_v5_monitor import LossMonitor
from source_tokenization import configure_tokenizer
from test_action_delta_v5 import fixture
import train_text_t5_only_ocr as trainer


def worker(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    device = distributed.initialize()
    torch.set_num_threads(1)
    rank = distributed.rank()
    # Unequal token counts must give the concatenated-batch gradient, not rank means.
    layer = nn.Linear(1, 1, bias=False).to(device)
    with torch.no_grad():
        layer.weight.fill_(.25)
    ddp = DistributedDataParallel(layer, device_ids=[device.index] if device.type == 'cuda' else None)
    values = torch.tensor([[1.]] if rank == 0 else [[2.], [3.], [4.]], device=device)
    loss = ddp(values).square().mean()
    weighted, reported = distributed.token_weighted_loss(loss, torch.ones(len(values), 1, dtype=torch.long))
    weighted.backward()
    torch.testing.assert_close(layer.weight.grad, torch.tensor([[3.75]], device=device))
    torch.testing.assert_close(reported, torch.tensor(.46875, dtype=torch.float64, device=device))
    for count in [1, 3, 10]:
        shards = distributed.gather_objects(list(distributed.EvaluationSampler(range(count))))
        assert sorted(i for shard in shards for i in shard) == list(range(count))
    del ddp, layer

    model_path = Path(__file__).resolve().parents[3] / 'LLM/flan-t5-base'
    tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(str(model_path), local_files_only=True),
                                    'action_delta_v5')
    raw = [fixture(tokenizer, i) for i in range(10)]
    for i, row in enumerate(raw):
        row['target_intent'] = 'Choose the target product' + ' carefully' * (i % 3)
    model_class = trainer.Text2IntentModel
    precision = 'bf16' if device.type == 'cuda' else 'fp32'

    def model(**kwargs):
        wrapper = model_class.__new__(model_class)
        nn.Module.__init__(wrapper)
        wrapper.device, wrapper.tokenizer = device, tokenizer
        wrapper.seq2seq = T5ForConditionalGeneration(T5Config(
            vocab_size=len(tokenizer), d_model=8, d_ff=16, num_layers=1,
            num_decoder_layers=1, num_heads=1, d_kv=8, dropout_rate=.1,
            decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))
        wrapper.seq2seq.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        wrapper.seq2seq.config.use_cache = False
        wrapper.max_source_length, wrapper.max_target_length = 512, 12
        wrapper.no_repeat_ngram_size = 0
        return wrapper

    def monitor(**kwargs):
        datasets = {name: TokenizedDataset(rows, tokenizer, 512, 12) for name, rows in
                    [('train_clean_probe', raw[:3]), ('test_IDD', raw[:3]), ('test_non_IDD', raw[3:5])]}
        loaders = {name: DataLoader(data, batch_size=1, sampler=distributed.EvaluationSampler(data),
                    collate_fn=TokenBatchCollator(tokenizer), generator=torch.Generator().manual_seed(123))
                   for name, data in datasets.items()}
        return LossMonitor(loaders, kwargs['directory'], 2, trainer.evaluate_validation,
                           dict(groups={name:len(data) for name,data in datasets.items()},used_for_selection=False))

    # A rank with no validation rows still contributes to the final reduction.
    torch.manual_seed(123)
    tiny = model().to(device).eval()
    for n in [1, 3]:
        data = TokenizedDataset(raw[:n], tokenizer, 512, 12)
        collator = TokenBatchCollator(tokenizer)
        loader = DataLoader(data, batch_size=1, sampler=distributed.EvaluationSampler(data), collate_fn=collator)
        actual, _ = trainer.evaluate_validation(tiny, loader, device, 'fp32', 0, 0, False)
        nll, tokens = 0., 0
        with torch.no_grad():
            for batch in DataLoader(data, batch_size=1, collate_fn=collator):
                count = batch['labels'].ne(-100).sum().item()
                nll += tiny(encoded_batch=batch).item() * count
                tokens += count
        assert abs(actual - nll/tokens) < 1e-5, (actual, nll/tokens)
    del tiny

    args = dict(ocr_root='fixture', epochs=2, note='ddp-test', subset_size=-1, patience=15,
        batch_size=1, model_name='tiny-ddp', ocr_thresh=.8, max_history_steps=3, top_k=15,
        compress_history=False, seed=42, dataset_mode='android_control', context_mode='action_delta_v5',
        max_source_length=512, max_target_length=12, eval_steps=1, test_loss_every=2,
        gradient_accumulation_steps=2, gradient_checkpointing=True, precision=precision,
        test_data_path='fixture-test', test_ocr_path='fixture-test-ocr')

    def save_snapshot(value, path):
        assert rank == 0, 'Non-primary process tried to write a checkpoint'
        atomic_torch_save(value, path)
        if Path(path).name == 'last_checkpoint.pt' and value['global_step'] == 1:
            atomic_torch_save(value, root/'step1.pt')

    with patch.object(trainer, 'build_training_datasets', return_value=(raw, raw[:3])), \
         patch.object(trainer.T5Tokenizer, 'from_pretrained', return_value=tokenizer), \
         patch.object(trainer, 'Text2IntentModel', side_effect=model), \
         patch('ocr_v5_monitor.build_monitor', side_effect=monitor), \
         patch.dict(os.environ, {'OCR_AUG_MAX_PAGE_FRACTION':'.5', 'OCR_AUG_PROBABILITY':'.2',
                                 'OCR_AUG_ADD_PROBABILITY':'1', 'OCR_AUG_DELETE_PROBABILITY':'0',
                                 'OCR_AUG_MODIFY_PROBABILITY':'0'}):
        with patch.object(trainer, 'atomic_torch_save', side_effect=save_snapshot):
            baseline = Path(trainer.train(**args, ckpt_base=str(root/'continuous')))
        resumed_path = root/'resumed'/baseline.name
        if rank == 0:
            resumed_path.mkdir(parents=True, exist_ok=True)
            state = torch.load(root/'step1.pt', map_location='cpu', weights_only=False)
            atomic_torch_save(state, resumed_path/'last_checkpoint.pt')
        distributed.barrier()
        resumed = Path(trainer.train(**args, ckpt_base=str(root/'resumed'), resume_from_checkpoint='auto'))
    if rank == 0:
        original = torch.load(baseline/'last_checkpoint.pt', map_location='cpu', weights_only=False)
        recovered = torch.load(resumed/'last_checkpoint.pt', map_location='cpu', weights_only=False)
        assert original['global_step'] == recovered['global_step'] == 6
        assert original['run_config']['effective_batch_size'] == 4
        assert original['run_config']['world_size'] == 2
        assert original['augmentation_counts'] == recovered['augmentation_counts']
        assert original['augmentation_counts']['seen'] == 20
        assert original['augmentation_counts']['applied'] == 4
        assert original['augmentation_counts'].get('applied_delete', 0) == 0
        assert len(recovered['rank_states']) == 2
        assert original['scheduler_state_dict'] == recovered['scheduler_state_dict']
        assert original['best_global_step'] == recovered['best_global_step']
        max_delta = 0.
        for key, value in original['model_state_dict'].items():
            assert not key.startswith('module.')
            delta = (value - recovered['model_state_dict'][key]).abs().max().item()
            max_delta = max(max_delta, delta)
            torch.testing.assert_close(value, recovered['model_state_dict'][key], rtol=0, atol=0)
        for name in ['test_IDD', 'test_non_IDD']:
            expected = [(r['Global_Step'], r[name+'_loss']) for r in original['diagnostic_history']]
            actual = [(r['Global_Step'], r[name+'_loss']) for r in recovered['diagnostic_history']]
            assert expected == actual
        assert (resumed/'domain_loss_curve.png').exists()
        result = dict(backend=torch.distributed.get_backend(), precision=precision,
            gradient_matches_concatenated_batch=True, uneven_validation_matches_single_process=True,
            empty_validation_shard_supported=True, global_step=6, resume_max_weight_delta=max_delta,
            global_augmentation_counts=original['augmentation_counts'], world_size=2)
        (root/'report.json').write_text(json.dumps(result, indent=2)+'\n')
        print('DDP_CHECKS_PASSED', json.dumps(result), flush=True)
    distributed.barrier()
    torch.distributed.destroy_process_group()


class DistributedTests(unittest.TestCase):
    def test_two_process_training_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
            result = subprocess.run([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                '--nproc_per_node=2', str(Path(__file__).resolve()), '--worker', directory],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
            self.assertEqual(result.returncode, 0, result.stdout[-12000:])
            self.assertTrue(json.loads((Path(directory)/'report.json').read_text())['gradient_matches_concatenated_batch'])


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        worker(sys.argv[2])
    else:
        unittest.main()
