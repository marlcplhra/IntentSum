"""Validation-token weighting and LR decay by validation events, including resume."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import train_text_t5_only_ocr as trainer
import test_t5_training as existing
from t5_training import atomic_torch_save


class FixedLogitsModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = [torch.tensor([[0., 1.3 * i - 2., .3]]).repeat(length, 1)
                       for i, length in enumerate((1, 4, 2, 5, 3))]
        self.targets = [torch.arange(len(logits)) % 3 for logits in self.logits]
        self.calls = 0

    def forward(self, encoded_batch):
        self.calls += 1
        logits = pad_sequence([self.logits[i] for i in encoded_batch['indices']], batch_first=True)
        return F.cross_entropy(logits.flatten(0, 1), encoded_batch['labels'].flatten(), ignore_index=-100)

    def batches(self, batch_size):
        for start in range(0, len(self.logits), batch_size):
            indices = list(range(start, min(start + batch_size, len(self.logits))))
            yield dict(inputs=['sample'] * len(indices), indices=indices,
                       labels=pad_sequence([self.targets[i] for i in indices],
                                           batch_first=True, padding_value=-100))


class ValidationLossTests(unittest.TestCase):
    def evaluate(self, model, batches):
        with contextlib.redirect_stderr(io.StringIO()):
            return trainer.evaluate_validation(model, batches, torch.device('cpu'),
                                               'fp32', 0, 100, False)[0]

    def test_token_mean_is_independent_of_batch_partition_and_singleton_tail(self):
        model = FixedLogitsModel()
        expected = F.cross_entropy(torch.cat(model.logits), torch.cat(model.targets)).item()
        for batch_size in (1, 2, 4, 5):
            for training in (True, False):
                with self.subTest(batch_size=batch_size, training=training):
                    model.train(training)
                    actual = self.evaluate(model, list(model.batches(batch_size)))
                    self.assertAlmostEqual(actual, expected, places=6)
                    self.assertEqual(model.training, training)
        batches = list(model.batches(4))
        old_batch_mean = sum(model(batch).item() for batch in batches) / len(batches)
        self.assertGreater(abs(old_batch_mean - expected), .01)

    def test_all_ignored_batch_is_skipped_and_all_empty_validation_is_rejected(self):
        model = FixedLogitsModel().train()
        ignored = dict(inputs=['ignored'], labels=torch.full((1, 3), -100))
        valid = list(model.batches(5))
        expected = self.evaluate(model, valid)
        model.calls = 0
        self.assertEqual(self.evaluate(model, [ignored] + valid), expected)
        self.assertEqual(model.calls, 1)
        model.calls = 0
        with self.assertRaisesRegex(ValueError, 'no valid target tokens'):
            self.evaluate(model, [ignored])
        self.assertEqual(model.calls, 0)
        self.assertTrue(model.training)


class ValidationSchedulerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        existing.StepCheckpointTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        existing.StepCheckpointTests.tearDownClass.__func__(cls)

    train = existing.StepCheckpointTests.train
    # Best at step 2. Ties do not reset patience; steps 3..7 are five misses.
    losses = [1.1, 1., 1.2, 1., 1.05, 1., 1., .99, 1.]

    def validation(self, model, loader, device, precision, epoch, global_step, show_samples):
        return self.losses[global_step - 1], .01

    def test_fifth_miss_reduces_lr_mid_epoch_and_improvement_resets_counter(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', side_effect=self.validation), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = self.train(directory, epochs=3, eval_steps=1)
            state = torch.load(root/'last_checkpoint.pt', weights_only=False)
            history = state['validation_history']
            self.assertEqual([r['Global_Step'] for r in history], list(range(1, 10)))
            self.assertEqual([r['LR_Bad_Validations'] for r in history], [0, 0, 1, 2, 3, 4, 0, 0, 1])
            self.assertEqual([r['Global_Step'] for r in history if r['LR_Reduced']], [7])
            self.assertFalse(history[6]['Is_Epoch_End'])
            self.assertEqual([r['Learning_Rate'] for r in history[:6]], [5e-5] * 6)
            self.assertEqual([r['Learning_Rate'] for r in history[6:]], [2.5e-5] * 3)
            self.assertEqual(state['scheduler_state_dict']['last_epoch'], 9)
            self.assertEqual(state['scheduler_state_dict']['num_bad_epochs'], 1)
            self.assertEqual(state['best_global_step'], 8)
            config = json.loads((root/'training_config.json').read_text())
            self.assertEqual(config['scheduler_unit'], 'validation_check')
            self.assertEqual(config['lr_patience'], 5)
            self.assertEqual(config['validation_loss_reduction'], 'mean_over_nonignored_target_tokens')
            self.assertIn('_lrpat5_earlystop15_tokenmean', root.name)

    def test_resume_after_four_misses_preserves_exact_decay_and_training_state(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', side_effect=self.validation), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(directory)
            baseline_path = self.train(root/'baseline', epochs=3, eval_steps=1)
            baseline = torch.load(baseline_path/'last_checkpoint.pt', weights_only=False)

            def crash_after_save(value, path):
                atomic_torch_save(value, path)
                if Path(path).name == 'last_checkpoint.pt' and value['global_step'] == 6:
                    raise RuntimeError('simulated interruption after four misses')

            with patch.object(trainer, 'atomic_torch_save', side_effect=crash_after_save):
                with self.assertRaisesRegex(RuntimeError, 'four misses'):
                    self.train(root/'resumed', epochs=3, eval_steps=1)
            path = next((root/'resumed').rglob('last_checkpoint.pt'))
            interrupted = torch.load(path, weights_only=False)
            self.assertEqual(interrupted['scheduler_state_dict']['num_bad_epochs'], 4)
            resumed_path = self.train(root/'resumed', epochs=3, eval_steps=1, resume_from_checkpoint='auto')
            resumed = torch.load(resumed_path/'last_checkpoint.pt', weights_only=False)
            self.assertEqual(resumed['scheduler_state_dict'], baseline['scheduler_state_dict'])
            self.assertEqual([r['Global_Step'] for r in resumed['validation_history'] if r['LR_Reduced']], [7])
            for name, value in baseline['model_state_dict'].items():
                self.assertTrue(torch.equal(value, resumed['model_state_dict'][name]), name)
            for parameter, values in baseline['optimizer_state_dict']['state'].items():
                for name, value in values.items():
                    self.assertTrue(torch.equal(value, resumed['optimizer_state_dict']['state'][parameter][name]))

    def test_patience_one_reduces_on_first_tie_and_nonpositive_patience_fails(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', return_value=(1., .01)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = self.train(directory, epochs=1, eval_steps=1, lr_patience=1)
            state = torch.load(root/'last_checkpoint.pt', weights_only=False)
            self.assertEqual([r['Global_Step'] for r in state['validation_history'] if r['LR_Reduced']], [2, 3])
            self.assertAlmostEqual(state['optimizer_state_dict']['param_groups'][0]['lr'], 1.25e-5)
            with self.assertRaisesRegex(ValueError, 'lr_patience'):
                self.train(directory, lr_patience=0)


if __name__ == '__main__':
    unittest.main()
