"""Behavioral coverage for label preservation, budgets, clean diagnostics and resume."""
import contextlib
import copy
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from action_delta_v4_context import compress_trajectory
from ocr_augmentation_v5 import AugmentedDataset, Settings, make_plan, editable_text
from ocr_v5_monitor import LossMonitor, official_groups, DATA
from source_tokenization import configure_tokenizer
from t5_training import TokenizedDataset, atomic_torch_save
from test_action_delta import cell, obs, action
import train_text_t5_only_ocr as trainer


MODEL = Path(__file__).resolve().parents[3] / 'LLM/flan-t5-base'


def fixture(tokenizer, index=0):
    cells = [cell(0, 'Shopping title', y=.15), cell(1, 'Target product', y=.4),
             cell(2, 'Featured seasonal collection', y=.6),
             cell(3, f'Recommended seasonal styles {chr(65+index)}', y=.7),
             cell(4, 'Shipping address 123', y=.8)]
    screens = [obs('p0', 0, cells), obs('p1', 1, cells + [cell(6, 'Payment successful', y=.9)])]
    rendered = compress_trajectory(screens, [action('click', 0, 'p0', 'p1', (.15, .41))],
                                    lambda s: len(tokenizer.encode(s, verbose=False)))
    prompt = rendered.pop('input_prompt')
    return dict(input_prompt=prompt, target_intent='Buy target product',
                traj_path=f'/train/episode_{index}', context_compression=rendered)


class V5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(str(MODEL), local_files_only=True),
                                            'action_delta_v5')
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def dataset(self, raw=None, limit=1024, **settings):
        raw = raw or [fixture(self.tokenizer, i) for i in range(6)]
        clean = TokenizedDataset(raw, self.tokenizer, limit, 64)
        settings.setdefault('probability', 1.)
        # Historical mixed-operation fixtures need enough budget for whole OCR lines.
        settings.setdefault('max_page_fraction', .5)
        return AugmentedDataset(clean, raw, self.tokenizer, limit,
                                settings=Settings(**settings))

    def test_add_only_defaults_preserve_all_original_lines_and_preview(self):
        self.assertEqual(Settings().max_page_fraction, .1)
        self.assertEqual((Settings().add_probability, Settings().delete_probability,
                          Settings().modify_probability), (1., 0., 0.))
        data = self.dataset()
        for i in range(len(data)):
            row = data[i]
            self.assertTrue(row['augmentation']['applied'])
            self.assertEqual(row['augmentation']['operation'], 'add')
            after = iter(row['input_prompt'].split('\n'))
            self.assertTrue(all(any(value == line for value in after)
                                for line in data.clean[i]['input_prompt'].split('\n')))
            self.assertEqual(row['labels'], data.clean[i]['labels'])
        with tempfile.TemporaryDirectory() as directory:
            counts = data.export_preview(directory, per_operation=2)
            self.assertEqual(counts, {'add': 2})
            rows = [json.loads(line) for line in
                    (Path(directory) / 'ocr_augmentation_preview.jsonl').read_text().splitlines()]
            self.assertTrue(all(row['augmentation']['operation'] == 'add' for row in rows))

    def test_add_only_does_not_fall_back_to_deletion_when_input_is_full(self):
        data = self.dataset()
        data.max_source_length = len(data.clean[0]['input_ids'])
        data.set_epoch(0)
        self.assertEqual(data.epoch_summary['prepared'], 0)
        self.assertEqual(data.epoch_summary['shortfall'], len(data))
        for i in range(len(data)):
            self.assertEqual(data[i]['input_prompt'], data.clean[i]['input_prompt'])
            self.assertEqual(data[i]['input_ids'], data.clean[i]['input_ids'])

    def test_operations_preserve_actions_sparse_results_and_labels(self):
        data = self.dataset()
        original = copy.deepcopy(data.clean.rows)
        for op in ('add', 'delete', 'modify'):
            applied = 0
            for i in range(len(data)):
                row = data.augment(i, operation=op)
                info = row['augmentation']
                if not info['applied']:
                    continue
                applied += 1
                self.assertLessEqual(info['charged_tokens'], .5 * info['page_tokens'])
                self.assertEqual(row['labels'], original[i]['labels'])
                self.assertEqual(row['target_intent'], original[i]['target_intent'])
                self.assertEqual(row['input_prompt'].split('\n1. ')[1], original[i]['input_prompt'].split('\n1. ')[1])
                for protected in ('Target product', 'Shipping address 123'):
                    self.assertIn(protected, row['input_prompt'])
            self.assertGreater(applied, 0, op)
        self.assertEqual(data.clean.rows, original)

    def test_future_targets_are_protected_through_ocr_correspondence(self):
        row = fixture(self.tokenizer)
        event = copy.deepcopy(row['context_compression']['selected_events'][0])
        # Later action on the p1 copy of a background row protects its p0 predecessor.
        event.update(index=2, before='p1', after=None, page_kind='unobserved', matches=[], regions={})
        event['target'] = dict(kind='ocr', cell_ids=[2], text='Featured seasonal collection')
        row['context_compression']['selected_events'].append(event)
        row['input_prompt'] += '\n\n2. After TAP on "Featured seasonal collection", the result is not observed.'
        plan = make_plan(row, self.tokenizer)
        self.assertNotIn('Featured seasonal collection', [r['text'] for p in plan['pages'] for r in p['editable']])

    def test_plan_is_independent_of_gold_and_rejects_critical_text(self):
        row = fixture(self.tokenizer)
        plan = make_plan(row, self.tokenizer)
        row['target_intent'] = 'Delete all mail and transfer money'
        self.assertEqual(plan, make_plan(row, self.tokenizer))
        allowed = [r['text'] for p in plan['pages'] for r in p['editable']]
        self.assertEqual(len(allowed), 3)
        self.assertIn('Shopping title', allowed)

    def test_general_ocr_is_editable_but_results_and_values_are_protected(self):
        for value in ('Dina: A Passion for Italian Food', 'Alarm Clock Timer Stopwatch Bedtime',
                      'Mon, Tue, Wed, Thu, Fri', 'Camera Photos', 'Task List', 'Library'):
            self.assertTrue(editable_text(value), value)
        for value in ('Payment successful', 'Saved', 'Shipping address 123', '$25', 'user@example.com'):
            self.assertFalse(editable_text(value), value)

    def test_epoch_quota_counts_actual_edits_and_resamples_selection(self):
        raw = [fixture(self.tokenizer, i) for i in range(20)]
        # Half the trajectories have only protected evidence. They must not consume the quota.
        for row in raw[:10]:
            event = row['context_compression']['selected_events'][0]
            event['target']['cell_ids'] = [0, 1, 2, 3, 4]
        data = self.dataset(raw, probability=.2)
        selections = []
        for epoch in range(4):
            data.set_epoch(epoch)
            applied = {i for i in range(len(data)) if data[i]['augmentation']['applied']}
            self.assertEqual(len(applied), 4)
            self.assertTrue(all(i >= 10 for i in applied))
            self.assertEqual(data.epoch_summary['shortfall'], 0)
            selections.append(applied)
        self.assertGreater(len({tuple(sorted(ids)) for ids in selections}), 1)
        data.set_epoch(0)
        self.assertEqual(selections[0], {i for i in range(len(data)) if data[i]['augmentation']['applied']})

    def test_unavailable_quota_is_reported_without_touching_protected_text(self):
        raw = [fixture(self.tokenizer)]
        raw[0]['context_compression']['selected_events'][0]['target']['cell_ids'] = [0, 1, 2, 3, 4]
        data = self.dataset(raw)
        self.assertFalse(data[0]['augmentation']['applied'])
        self.assertEqual(data[0]['input_ids'], data.clean[0]['input_ids'])
        self.assertEqual(data.epoch_summary['target'], 1)
        self.assertEqual(data.epoch_summary['shortfall'], 1)

    def test_failed_add_falls_back_to_enabled_operation_without_truncation(self):
        data = self.dataset(add_probability=.999, delete_probability=.001, modify_probability=0.)
        # No room for insertions. Deletion can still fill the effective quota.
        data.max_source_length = len(data.clean[0]['input_ids'])
        data.set_epoch(0)
        self.assertEqual(data.epoch_summary['prepared'], len(data))
        self.assertTrue(all(data[i]['augmentation']['operation'] == 'delete' for i in range(len(data))))

    def test_v5_clean_cache_preserves_v4_prompt_and_does_not_augment_validation(self):
        from action_delta_v5_cache import build_evidence_records
        rows = [fixture(self.tokenizer)]
        original = copy.deepcopy(rows)
        with patch('action_delta_v5_cache.build_v4', return_value=(rows, {})):
            v5, stats = build_evidence_records(split_name='validation')
        self.assertEqual(v5[0]['input_prompt'], rows[0]['input_prompt'])
        self.assertEqual(v5[0]['target_intent'], rows[0]['target_intent'])
        self.assertEqual(v5[0]['context_compression']['version'], 'action_delta_v5')
        self.assertNotIn('augmentation', v5[0])
        self.assertFalse(stats['augmentation_cached'])
        self.assertEqual(original, rows)

    def test_epoch_randomness_is_reproducible_without_global_rng_use(self):
        data = self.dataset()
        py, pt = random.getstate(), torch.get_rng_state().clone()
        first = [data[i] for i in range(len(data))]
        self.assertEqual(first, [data[i] for i in range(len(data))])
        data.set_epoch(1)
        self.assertNotEqual(first, [data[i] for i in range(len(data))])
        data.set_epoch(0)
        self.assertEqual(first, [data[i] for i in range(len(data))])
        self.assertEqual(py, random.getstate())
        self.assertTrue(torch.equal(pt, torch.get_rng_state()))

    def test_zero_probability_and_length_limit_leave_original_ids(self):
        data = self.dataset()
        data.settings = Settings(probability=0.)
        self.assertEqual(data[0]['input_ids'], data.clean[0]['input_ids'])
        data = self.dataset(limit=150)
        row = data.augment(0, operation='delete')
        self.assertFalse(row['augmentation']['applied'])
        self.assertEqual(row['input_ids'], data.clean[0]['input_ids'])
        data = self.dataset()
        data.max_source_length = len(data.clean[0]['input_ids'])
        row = data.augment(0, operation='add')
        self.assertEqual(row['augmentation']['reason'], 'would_truncate_original_evidence')
        self.assertEqual(row['input_ids'], data.clean[0]['input_ids'])

    def test_official_groups_use_complement_and_reject_missing_episodes(self):
        ids = json.loads((DATA/'android_control_splits.json').read_text())['test']
        rows = [dict(traj_path=f'/test/episode_{i}') for i in ids]
        groups = official_groups(rows)
        self.assertEqual({k:len(v) for k,v in groups.items()}, {'test_IDD':721, 'test_non_IDD':822})
        self.assertFalse(set(groups['test_IDD']) & set(groups['test_non_IDD']))
        with self.assertRaises(ValueError):
            official_groups(rows[:-1])

    def run_training(self, root, **overrides):
        raw = [fixture(self.tokenizer, i) for i in range(6)]
        model_class = trainer.Text2IntentModel

        def model(**kwargs):
            wrapper = model_class.__new__(model_class)
            nn.Module.__init__(wrapper)
            wrapper.device, wrapper.tokenizer = torch.device('cpu'), self.tokenizer
            wrapper.seq2seq = T5ForConditionalGeneration(T5Config(
                vocab_size=len(self.tokenizer), d_model=8, d_ff=16, num_layers=1,
                num_decoder_layers=1, num_heads=1, d_kv=8, dropout_rate=.1,
                decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))
            wrapper.max_source_length, wrapper.max_target_length = 512, 32
            wrapper.no_repeat_ngram_size = 0
            return wrapper

        def build_monitor(**kwargs):
            class Loader:
                dataset = [None]
            def evaluate(*args, **options):
                # Deliberately consume RNG and improve test loss while validation worsens.
                torch.rand(3)
                random.random()
                return 1000. - args[5], .0
            return LossMonitor({'test_IDD':Loader(), 'test_non_IDD':Loader()},
                               kwargs['directory'], kwargs['interval'], evaluate,
                               dict(interval=kwargs['interval'], used_for_selection=False))

        args = dict(ocr_root='unused', epochs=2, note='v5-test', subset_size=-1, patience=15,
            batch_size=1, model_name='tiny', ocr_thresh=.8, max_history_steps=3, top_k=15,
            compress_history=False, seed=42, dataset_mode='android_control', context_mode='action_delta_v5',
            max_source_length=512, max_target_length=32, eval_steps=3, test_loss_every=2,
            ckpt_base=str(root), test_data_path='unused', test_ocr_path='unused')
        args.update(overrides)
        with patch.object(trainer, 'build_training_datasets', return_value=(raw, raw)), \
                patch.object(trainer.T5Tokenizer, 'from_pretrained', return_value=self.tokenizer), \
                patch.object(trainer, 'Text2IntentModel', side_effect=model), \
                patch.object(trainer, 'evaluate_validation', side_effect=lambda *a, **kw: (1.+a[5], .0)), \
                patch('ocr_v5_monitor.build_monitor', side_effect=build_monitor), \
                patch('torch.cuda.is_available', return_value=False), \
                patch.dict('os.environ', {'OCR_AUG_PROBABILITY':'1'}):
            return Path(trainer.train(**args))

    def test_training_monitor_schedule_selection_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(directory)
            baseline = self.run_training(root/'continuous')
            state = torch.load(baseline/'last_checkpoint.pt', weights_only=False)
            self.assertEqual([r['Global_Step'] for r in state['diagnostic_history']], [0,2,4,6,8,10,12])
            self.assertEqual(state['best_global_step'], 3)
            self.assertEqual(state['augmentation_counts']['seen'], 12)
            self.assertTrue((baseline/'domain_loss_curve.png').is_file())

            def interrupted(value, path):
                atomic_torch_save(value, path)
                if Path(path).name == 'last_checkpoint.pt' and value['global_step'] == 3:
                    raise RuntimeError('interrupt v5 after save')

            with patch.object(trainer, 'atomic_torch_save', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'interrupt v5'):
                    self.run_training(root/'resumed')
            resumed = self.run_training(root/'resumed', resume_from_checkpoint='auto')
            recovered = torch.load(resumed/'last_checkpoint.pt', weights_only=False)
            self.assertEqual(state['diagnostic_history'], recovered['diagnostic_history'])
            self.assertEqual(state['augmentation_counts'], recovered['augmentation_counts'])
            self.assertEqual(state['scheduler_state_dict'], recovered['scheduler_state_dict'])
            for key, value in state['model_state_dict'].items():
                self.assertTrue(torch.equal(value, recovered['model_state_dict'][key]), key)

    def test_final_step_is_monitored_even_off_interval(self):
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            path = self.run_training(directory, epochs=1, test_loss_every=5)
            state = torch.load(path/'last_checkpoint.pt', weights_only=False)
            self.assertEqual([r['Global_Step'] for r in state['diagnostic_history']], [0,5,6])


if __name__ == '__main__':
    unittest.main()
