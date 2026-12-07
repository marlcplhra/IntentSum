"""Regression checks for cached tokenization and generation-cache behavior."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from t5_training import TokenizedDataset, TokenBatchCollator
from train_text_t5_only_ocr import Text2IntentModel, generate_predictions
import train_text_t5_only_ocr as trainer
from t5_training import atomic_torch_save


class TokenizedTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[3] / 'LLM/flan-t5-base'
        if not path.is_dir():
            raise unittest.SkipTest('Local T5 tokenizer is unavailable')
        cls.tokenizer = T5Tokenizer.from_pretrained(str(path), local_files_only=True)
        cls.tokenizer.truncation_side = 'left'

    def setUp(self):
        self.rows = [dict(input_prompt=' '.join(['history'] * 60) + ' Last action: email x@y.com',
                          target_intent='Send the report to x@y.com', traj_path='a'),
                     dict(input_prompt='价格 9.5 USD / screen', target_intent='Buy it', traj_path='b')]
        self.cached = TokenizedDataset(self.rows, self.tokenizer, 24, 12)
        self.batch = TokenBatchCollator(self.tokenizer)(self.cached.rows)

    def test_cached_batch_is_identical_to_the_previous_batched_tokenizer(self):
        sources = self.tokenizer([r['input_prompt'] for r in self.rows], padding=True,
                                 truncation=True, max_length=24, return_tensors='pt')
        targets = self.tokenizer([r['target_intent'] for r in self.rows], padding=True,
                                 truncation=True, max_length=12, return_tensors='pt').input_ids
        targets[targets == self.tokenizer.pad_token_id] = -100
        self.assertTrue(torch.equal(sources.input_ids, self.batch['input_ids']))
        self.assertTrue(torch.equal(sources.attention_mask, self.batch['attention_mask']))
        self.assertTrue(torch.equal(targets, self.batch['labels']))

    def model(self):
        wrapper = Text2IntentModel.__new__(Text2IntentModel)
        nn.Module.__init__(wrapper)
        wrapper.device = torch.device('cpu')
        wrapper.tokenizer = self.tokenizer
        wrapper.seq2seq = T5ForConditionalGeneration(T5Config(
            vocab_size=len(self.tokenizer), d_model=16, d_ff=32, num_layers=1,
            num_decoder_layers=1, num_heads=2, d_kv=8, dropout_rate=0,
            decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
        ))
        wrapper.max_source_length = 24
        wrapper.max_target_length = 12
        wrapper.no_repeat_ngram_size = 2
        return wrapper

    def test_cached_and_text_paths_have_equal_loss_and_gradients(self):
        model = self.model()
        raw = model(input_texts=[r['input_prompt'] for r in self.rows],
                    target_texts=[r['target_intent'] for r in self.rows])
        raw.backward()
        expected = model.seq2seq.shared.weight.grad.clone()
        model.zero_grad(set_to_none=True)
        cached = model(encoded_batch=self.batch)
        cached.backward()
        self.assertTrue(torch.equal(raw.detach(), cached.detach()))
        self.assertTrue(torch.equal(expected, model.seq2seq.shared.weight.grad))

    def test_generation_enables_kv_cache_even_after_gradient_checkpointing(self):
        model = self.model().eval()
        model.seq2seq.config.use_cache = False
        with patch.object(model.seq2seq, 'generate', return_value=torch.tensor([[0, 1]])) as generate:
            model(input_texts=['example'])
            self.assertIs(generate.call_args.kwargs['use_cache'], True)
            for mode in ['beam', 'greedy', 'sample']:
                generate_predictions(model, ['example'], mode, True, 2, .7, .9)
                self.assertIs(generate.call_args.kwargs['use_cache'], True)


class StepCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[3] / 'LLM/flan-t5-base'
        if not path.is_dir():
            raise unittest.SkipTest('Local T5 tokenizer is unavailable')
        cls.tokenizer = T5Tokenizer.from_pretrained(str(path), local_files_only=True)
        cls.tokenizer.truncation_side = 'left'
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def train(self, root, **overrides):
        rows = [dict(input_prompt=f'Open item {i}', target_intent=f'Choose {i}', traj_path=str(i))
                for i in range(5)]
        arguments = dict(
            ocr_root='fixture-ocr', epochs=2, note='step-test', subset_size=-1, patience=15,
            batch_size=1, model_name='tiny-t5', ocr_thresh=.8, max_history_steps=3, top_k=15,
            compress_history=False, seed=42, dataset_mode='android_control',
            context_mode='action_delta', ckpt_base=str(root), max_source_length=24,
            max_target_length=8, gradient_accumulation_steps=2, log_every=2, eval_steps=2,
        )
        arguments.update(overrides)

        def model(**kwargs):
            wrapper = TokenizedTrainingTests.model(self)
            # Dropout makes RNG and shuffled data restoration observable.
            for module in wrapper.modules():
                if isinstance(module, nn.Dropout):
                    module.p = .15
            return wrapper

        with patch.object(trainer, 'build_training_datasets', return_value=(rows, rows[:2])), \
                patch.object(trainer, 'Text2IntentModel', side_effect=model), \
                patch.object(trainer.T5Tokenizer, 'from_pretrained', return_value=self.tokenizer), \
                patch('torch.cuda.is_available', return_value=False), \
                patch.object(trainer.plt, 'savefig'):
            return Path(trainer.train(**arguments))

    def test_optimizer_step_frequency_best_weights_and_epoch_boundaries(self):
        evaluate = trainer.evaluate_validation
        losses = {2: 1., 3: .9, 4: 1.1, 6: 1.2}
        best_weights = {}
        sample_steps = []

        def validation(model, loader, device, precision, epoch, global_step, show_samples):
            self.assertTrue(model.training)
            _, seconds = evaluate(model, loader, device, precision, epoch, global_step, show_samples)
            self.assertTrue(model.training)
            if show_samples:
                sample_steps.append(global_step)
            if global_step == 3:
                best_weights.update({key: value.clone() for key, value in model.state_dict().items()})
            return losses[global_step], seconds

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'evaluate_validation', side_effect=validation):
            root = self.train(directory)
            state = torch.load(root / 'last_checkpoint.pt', weights_only=False)
            self.assertEqual([row['Global_Step'] for row in state['validation_history']], [2, 3, 4, 6])
            self.assertEqual([row['Microbatch'] for row in state['validation_history']], [4, 5, 2, 5])
            self.assertEqual(sample_steps, [3, 6])
            self.assertEqual(state['global_step'], 6)
            self.assertEqual(state['best_global_step'], 3)
            self.assertEqual(state['validations_no_improve'], 2)
            self.assertEqual(state['scheduler_state_dict']['last_epoch'], 4)
            self.assertTrue(state['completed'])
            saved_best = torch.load(root / 'best_model.pth', weights_only=True)
            for key, weight in best_weights.items():
                self.assertTrue(torch.equal(weight, saved_best[key]), key)
            self.assertTrue(any(not torch.equal(value, saved_best[key])
                                for key, value in state['model_state_dict'].items()))
            with (root / 'validation_loss.csv').open() as handle:
                self.assertEqual([int(row['Global_Step']) for row in csv.DictReader(handle)], [2, 3, 4, 6])
            with (root / 'training_loss.csv').open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)
            with patch.object(trainer, 'evaluate_validation') as unused:
                self.assertEqual(self.train(directory), root)
                unused.assert_not_called()

    def test_mid_epoch_resume_matches_uninterrupted_weights_and_optimizer(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline_root = self.train(Path(directory) / 'baseline')
            baseline = torch.load(baseline_root / 'last_checkpoint.pt', weights_only=False)

            def crash_after_save(value, path):
                atomic_torch_save(value, path)
                if Path(path).name == 'last_checkpoint.pt' and value['global_step'] == 2:
                    raise RuntimeError('simulated interruption after atomic checkpoint commit')

            interrupted = Path(directory) / 'interrupted'
            with patch.object(trainer, 'atomic_torch_save', side_effect=crash_after_save):
                with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                    self.train(interrupted)
            checkpoint = next(interrupted.rglob('last_checkpoint.pt'))
            state = torch.load(checkpoint, weights_only=False)
            self.assertEqual((state['epoch'], state['next_batch'], state['global_step']), (0, 4, 2))
            with self.assertRaisesRegex(ValueError, 'Unfinished training'):
                self.train(interrupted)
            with self.assertRaisesRegex(ValueError, 'Resume configuration differs'):
                self.train(interrupted, gradient_checkpointing=True, resume_from_checkpoint='auto')
            resumed_root = self.train(interrupted, resume_from_checkpoint='auto')
            resumed = torch.load(resumed_root / 'last_checkpoint.pt', weights_only=False)
            for key, weight in baseline['model_state_dict'].items():
                self.assertTrue(torch.equal(weight, resumed['model_state_dict'][key]), key)
            self.assertEqual(resumed['global_step'], baseline['global_step'])
            self.assertEqual(resumed['scheduler_state_dict'], baseline['scheduler_state_dict'])
            for parameter, values in baseline['optimizer_state_dict']['state'].items():
                for key, value in values.items():
                    self.assertTrue(torch.equal(value, resumed['optimizer_state_dict']['state'][parameter][key]))
            for expected, actual in zip(baseline['validation_history'], resumed['validation_history']):
                self.assertEqual(expected['Global_Step'], actual['Global_Step'])
                self.assertEqual(expected['Train_Loss'], actual['Train_Loss'])
                self.assertEqual(expected['Val_Loss'], actual['Val_Loss'])
            with (resumed_root / 'validation_loss.csv').open() as handle:
                self.assertEqual([int(row['Global_Step']) for row in csv.DictReader(handle)], [2, 3, 4, 6])
            self.assertTrue((resumed_root / 'best_model.pth').is_file())
            self.assertTrue(json.loads((resumed_root / 'training_complete.json').read_text())['completed'])

    def test_early_stopping_counts_validations_and_zero_disables_periodic_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(trainer, 'evaluate_validation', return_value=(1., .01)):
                root = self.train(directory, epochs=4, patience=1, eval_steps=1)
            state = torch.load(root / 'last_checkpoint.pt', weights_only=False)
            self.assertEqual(len(state['validation_history']), 2)
            self.assertEqual(len(state['epoch_history']), 0)
            self.assertEqual(state['global_step'], 2)
            self.assertEqual(state['validations_no_improve'], 1)
            self.assertEqual(state['stop_reason'], 'early_stopping')
            self.assertEqual(state['scheduler_state_dict']['last_epoch'], 2)
            root = self.train(directory, eval_steps=0)
            state = torch.load(root / 'last_checkpoint.pt', weights_only=False)
            self.assertEqual([row['Global_Step'] for row in state['validation_history']], [3, 6])

    def test_failed_atomic_save_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            atomic_torch_save({'step': 1}, path)

            def failure(value, temporary):
                Path(temporary).write_bytes(b'incomplete checkpoint')
                raise OSError('simulated disk write failure')

            with patch('t5_training.torch.save', side_effect=failure):
                with self.assertRaises(OSError):
                    atomic_torch_save({'step': 2}, path)
            self.assertEqual(torch.load(path, weights_only=True)['step'], 1)
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
