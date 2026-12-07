"""Early stopping at validation boundaries, including mid-epoch and resume."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import train_text_t5_only_ocr as trainer
import test_t5_training as existing
from t5_training import atomic_torch_save


class EarlyStoppingValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        existing.StepCheckpointTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        existing.StepCheckpointTests.tearDownClass.__func__(cls)

    train = existing.StepCheckpointTests.train

    def test_exact_fifteen_misses_stop_mid_epoch_and_lr_reductions_do_not_reset_count(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', return_value=(1., .01)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = self.train(directory, epochs=10, eval_steps=1)
            state = torch.load(root/'last_checkpoint.pt', weights_only=False)
            history = state['validation_history']
            self.assertEqual(state['global_step'], 16)  # First check is best, then 15 misses.
            self.assertEqual(state['validations_no_improve'], 15)
            self.assertEqual([r['Early_Stop_Bad_Validations'] for r in history], list(range(16)))
            self.assertEqual([r['Global_Step'] for r in history if r['LR_Reduced']], [6, 11, 16])
            self.assertTrue(history[-1]['Early_Stopped'])
            self.assertFalse(history[-1]['Is_Epoch_End'])
            self.assertFalse(any(r['Early_Stopped'] for r in history[:-1]))
            self.assertEqual(state['best_global_step'], 1)
            self.assertEqual(state['best_val_loss'], 1.)
            self.assertEqual(state['stop_reason'], 'early_stopping')
            self.assertTrue(state['completed'])
            self.assertEqual((state['epoch'], state['next_batch']), (5, 2))
            config = json.loads((root/'training_config.json').read_text())
            self.assertEqual(config['patience_unit'], 'validation_check')
            self.assertEqual(config['patience'], 15)
            self.assertIn('_earlystop15_', root.name)
            summary = json.loads((root/'training_complete.json').read_text())
            self.assertEqual(summary['stop_reason'], 'early_stopping')
            self.assertEqual(summary['global_step'], 16)
            best = torch.load(root/'best_model.pth', weights_only=True)
            self.assertTrue(any(not torch.equal(v, best[k]) for k, v in state['model_state_dict'].items()))

    def test_new_best_resets_early_stopping_count_and_ties_are_nonimprovements(self):
        losses = [1., 1., 1.1, .9, .9, 1., 1.]
        def validation(model, loader, device, precision, epoch, global_step, show_samples):
            return losses[global_step-1], .01
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', side_effect=validation), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = self.train(directory, epochs=5, eval_steps=1, patience=3)
            state = torch.load(root/'last_checkpoint.pt', weights_only=False)
            self.assertEqual(state['global_step'], 7)
            self.assertEqual(state['best_global_step'], 4)
            self.assertEqual([r['Early_Stop_Bad_Validations'] for r in state['validation_history']],
                             [0, 1, 2, 0, 1, 2, 3])

    def test_periodic_and_epoch_end_checks_count_once_and_epoch_end_only_remains_supported(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', return_value=(1., .01)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = self.train(directory, epochs=5, eval_steps=2, patience=2)
            state = torch.load(root/'last_checkpoint.pt', weights_only=False)
            self.assertEqual([r['Global_Step'] for r in state['validation_history']], [2, 3, 4])
            self.assertEqual(state['global_step'], 4)
            root = self.train(directory, epochs=5, eval_steps=0, patience=2)
            state = torch.load(root/'last_checkpoint.pt', weights_only=False)
            self.assertEqual([r['Global_Step'] for r in state['validation_history']], [3, 6, 9])
            self.assertEqual(state['validations_no_improve'], 2)
            self.assertTrue(all(r['Is_Epoch_End'] for r in state['validation_history']))

    def test_resume_with_fourteen_misses_stops_at_same_step_with_identical_weights(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', return_value=(1., .01)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = Path(directory)
            baseline_root = self.train(root/'baseline', epochs=10, eval_steps=1)
            baseline = torch.load(baseline_root/'last_checkpoint.pt', weights_only=False)

            def crash_after_save(value, path):
                atomic_torch_save(value, path)
                if Path(path).name == 'last_checkpoint.pt' and value['global_step'] == 15:
                    raise RuntimeError('simulated interruption with fourteen misses')

            with patch.object(trainer, 'atomic_torch_save', side_effect=crash_after_save):
                with self.assertRaisesRegex(RuntimeError, 'fourteen misses'):
                    self.train(root/'resumed', epochs=10, eval_steps=1)
            checkpoint = next((root/'resumed').rglob('last_checkpoint.pt'))
            interrupted = torch.load(checkpoint, weights_only=False)
            self.assertEqual(interrupted['validations_no_improve'], 14)
            self.assertFalse(interrupted['completed'])
            resumed_root = self.train(root/'resumed', epochs=10, eval_steps=1, resume_from_checkpoint='auto')
            resumed = torch.load(resumed_root/'last_checkpoint.pt', weights_only=False)
            self.assertEqual(resumed['global_step'], 16)
            self.assertEqual(resumed['validations_no_improve'], 15)
            self.assertEqual(resumed['scheduler_state_dict'], baseline['scheduler_state_dict'])
            for name, weight in baseline['model_state_dict'].items():
                self.assertTrue(torch.equal(weight, resumed['model_state_dict'][name]), name)
            for parameter, values in baseline['optimizer_state_dict']['state'].items():
                for name, value in values.items():
                    self.assertTrue(torch.equal(value, resumed['optimizer_state_dict']['state'][parameter][name]))

    def test_resume_after_committing_early_stop_does_not_train_or_validate_again(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', return_value=(1., .01)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            def crash_after_stop(value, path):
                atomic_torch_save(value, path)
                if Path(path).name == 'last_checkpoint.pt' and value['stop_reason'] == 'early_stopping':
                    raise RuntimeError('simulated interruption after early-stop commit')
            with patch.object(trainer, 'atomic_torch_save', side_effect=crash_after_stop):
                with self.assertRaisesRegex(RuntimeError, 'early-stop commit'):
                    self.train(directory, epochs=5, eval_steps=1, patience=2)
            with patch.object(trainer, 'evaluate_validation') as validation:
                root = self.train(directory, epochs=5, eval_steps=1, patience=2, resume_from_checkpoint='auto')
                validation.assert_not_called()
            state = torch.load(root/'last_checkpoint.pt', weights_only=False)
            self.assertTrue(state['completed'])
            self.assertEqual(state['global_step'], 3)
            self.assertEqual(json.loads((root/'training_complete.json').read_text())['stop_reason'], 'early_stopping')

    def test_reaching_epoch_limit_is_reported_separately_from_early_stopping(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', side_effect=lambda *a, **kw: (1./a[5], .01)), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            root = self.train(directory, epochs=1, eval_steps=1)
            state = torch.load(root/'last_checkpoint.pt', weights_only=False)
            self.assertEqual(state['stop_reason'], 'max_epochs')
            self.assertEqual(state['validations_no_improve'], 0)
            self.assertFalse(state['validation_history'][-1]['Early_Stopped'])


if __name__ == '__main__':
    unittest.main()
