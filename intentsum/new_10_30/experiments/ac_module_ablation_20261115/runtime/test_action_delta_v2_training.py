"""Model input limits apply to v2 training and every inference path."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import train_text_t5_only_ocr as trainer
from t5_training import TokenizedDataset, TokenBatchCollator
import test_t5_training as existing_tests


class SourceLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        existing_tests.TokenizedTrainingTests.setUpClass.__func__(cls)
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.text = 'BEGIN_TRAJECTORY ' + ' '.join(['history'] * 2100) + ' END_TRAJECTORY'
        self.ids = self.tokenizer.encode(self.text, verbose=False)
        self.assertGreater(len(self.ids), 2048)
        self.limit = 24
        self.limited_ids = self.tokenizer.encode(self.text, truncation=True, max_length=self.limit)
        self.rows = [dict(input_prompt=self.text, target_intent='Choose it', traj_path='long-episode')]

    def model(self):
        model = existing_tests.TokenizedTrainingTests.model(self)
        model.allow_source_truncation = True
        model.max_source_length = self.limit
        return model

    def test_cached_tokenization_caps_long_inputs_and_retains_the_end(self):
        for limit in (24, 1024, 2048):
            with self.subTest(limit=limit):
                cached = TokenizedDataset(self.rows, self.tokenizer, limit, 8)
                self.assertEqual(len(cached[0]['input_ids']), limit)
                expected = self.tokenizer.encode(self.text, truncation=True, max_length=limit)
                self.assertEqual(cached[0]['input_ids'], expected)
                decoded = self.tokenizer.decode(cached[0]['input_ids'], skip_special_tokens=True)
                self.assertIn('END_TRAJECTORY', decoded)
                self.assertNotIn('BEGIN_TRAJECTORY', decoded)

    def test_dynamic_padding_never_exceeds_source_limit(self):
        rows = self.rows + [dict(input_prompt='Short input', target_intent='Open it', traj_path='short')]
        cached = TokenizedDataset(rows, self.tokenizer, self.limit, 8)
        batch = TokenBatchCollator(self.tokenizer)(cached.rows)
        self.assertEqual(batch['input_ids'].shape[1], self.limit)
        self.assertEqual(batch['input_ids'][0].tolist(), self.limited_ids)
        for index, row in enumerate(cached.rows):
            actual = batch['input_ids'][index][batch['attention_mask'][index].bool()].tolist()
            self.assertEqual(actual, row['input_ids'])

    def test_model_constructor_enables_source_truncation_by_default(self):
        tiny = existing_tests.TokenizedTrainingTests.model(self).seq2seq
        with patch.object(trainer.T5Tokenizer, 'from_pretrained', return_value=self.tokenizer), \
                patch.object(trainer.T5ForConditionalGeneration, 'from_pretrained', return_value=tiny):
            model = trainer.Text2IntentModel(model_name='tiny', max_source_length=self.limit)
        self.assertEqual(model.max_source_length, self.limit)
        self.assertTrue(model.allow_source_truncation)

    def test_raw_forward_and_direct_generation_obey_source_limit(self):
        model = self.model()
        with patch.object(model.seq2seq, 'forward', return_value=SimpleNamespace(loss=torch.tensor(1.))) as forward:
            model(input_texts=[self.text], target_texts=['Choose it'])
        self.assertEqual(forward.call_args.kwargs['input_ids'][0].tolist(), self.limited_ids)
        with patch.object(model.seq2seq, 'generate', return_value=torch.tensor([[0, 1]])) as generate:
            model(input_texts=[self.text])
        self.assertEqual(generate.call_args.args[0][0].tolist(), self.limited_ids)

    def test_all_inference_decoding_modes_obey_source_limit(self):
        model = self.model()
        for decode in ('beam', 'greedy', 'sample'):
            with self.subTest(decode=decode), \
                    patch.object(model.seq2seq, 'generate', return_value=torch.tensor([[0, 1]])) as generate:
                trainer.generate_predictions(model, [self.text], decode, True, 2, .7, .9)
            self.assertEqual(generate.call_args.args[0][0].tolist(), self.limited_ids)

    def test_training_truncates_long_source_and_records_limit(self):
        lengths = []
        arguments = dict(ocr_root='fixture-ocr', epochs=1, note='source-limit-test', subset_size=-1,
                         patience=1, batch_size=1, model_name='tiny', ocr_thresh=.8,
                         max_history_steps=3, top_k=15, compress_history=False, seed=42,
                         dataset_mode='android_control', context_mode='action_delta_v2',
                         max_source_length=24, max_target_length=8)

        def factory(**kwargs):
            self.assertEqual(kwargs['max_source_length'], self.limit)
            self.assertTrue(kwargs['allow_source_truncation'])
            model = self.model()
            model.max_target_length = kwargs['max_target_length']
            def record(module, args, values):
                if 'input_ids' in values:
                    lengths.append(values['input_ids'].shape[1])
            model.seq2seq.register_forward_pre_hook(record, with_kwargs=True)
            return model

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'build_training_datasets', return_value=(self.rows, self.rows)) as datasets, \
                patch.object(trainer.T5Tokenizer, 'from_pretrained', return_value=self.tokenizer), \
                patch.object(trainer, 'Text2IntentModel', side_effect=factory), \
                patch('torch.cuda.is_available', return_value=False), \
                patch.object(trainer.plt, 'savefig'):
            output = Path(trainer.train(**arguments, ckpt_base=directory,
                                        output_dir=str(Path(directory)/'run')))
            self.assertEqual(datasets.call_args.kwargs['context_token_budget'], self.limit)
            self.assertIn('_src24_', output.name)
            config = json.loads((output/'training_config.json').read_text())
            self.assertEqual(config['max_source_length'], self.limit)
            self.assertEqual(config['context_options']['source_length_limit'], self.limit)
            self.assertEqual(config['context_options']['truncation_policy'], 'left')
            state = torch.load(output/'last_checkpoint.pt', weights_only=False)
            self.assertTrue(state['completed'])
            self.assertEqual(state['global_step'], 1)
            report = json.loads((output/'prompt_length_stats.json').read_text())
            for split in ('train', 'validation'):
                stats = report['splits'][split]
                self.assertEqual(stats['sample_count'], 1)
                self.assertEqual(stats['over_limit_count'], 1)
                self.assertEqual(stats['over_limit_percent'], 100)
                self.assertEqual(stats['max_prompt_tokens'], len(self.ids))
            self.assertEqual(json.loads((Path(directory)/'run/prompt_length_stats.json').read_text()), report)
        self.assertGreaterEqual(len(lengths), 2)
        self.assertTrue(all(length == self.limit for length in lengths))

    def test_inference_truncates_long_source_and_records_limit(self):
        model = self.model()
        rows = self.rows + [dict(input_prompt='Short prompt', target_intent='Open it', traj_path='short')]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'OCRTextGUITrajectoryDataset', return_value=rows) as dataset, \
                patch.object(trainer.T5Tokenizer, 'from_pretrained', return_value=self.tokenizer), \
                patch.object(trainer, 'Text2IntentModel', return_value=model) as factory, \
                patch.object(trainer.torch, 'load', return_value=model.state_dict()), \
                patch.object(model.seq2seq, 'generate', return_value=torch.tensor([[0, 1]])) as generate, \
                patch('torch.cuda.is_available', return_value=False):
            checkpoint = Path(directory)/'best_model.pth'
            checkpoint.touch()
            output = Path(directory)/'run'
            training_stats = trainer.collect_prompt_length_stats(self.rows, self.tokenizer, self.limit)
            trainer.save_prompt_length_stats(directory, dict(train=training_stats))
            trainer.inference(directory, 'tiny', 'data', 'ocr', .8, 3, 15, False, 1,
                              'beam', 2, .7, .9, False, dataset_mode='android_control',
                              checkpoint_path=str(checkpoint), output_dir=str(output),
                              context_mode='action_delta_v2', max_source_length=24, test_sample=1)
            self.assertEqual(factory.call_args.kwargs['max_source_length'], self.limit)
            self.assertTrue(factory.call_args.kwargs['allow_source_truncation'])
            self.assertEqual(dataset.call_args.kwargs['context_token_budget'], self.limit)
            self.assertEqual(generate.call_args.args[0][0].tolist(), self.limited_ids)
            config = json.loads((output/'inference_config.json').read_text())
            self.assertEqual(config['max_source_length'], self.limit)
            self.assertEqual(config['context_options']['source_length_limit'], self.limit)
            self.assertEqual(len(json.loads((output/'predictions.json').read_text())), 1)
            report = json.loads((output/'prompt_length_stats.json').read_text())
            self.assertEqual(report['splits']['train'], training_stats)
            self.assertEqual(report['splits']['test']['sample_count'], 1)
            self.assertEqual(report['splits']['test']['over_limit_count'], 1)
            self.assertEqual(report['splits']['test']['max_prompt_tokens'], len(self.ids))

    def test_inference_rejects_checkpoint_with_different_source_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)/'best_model.pth'
            checkpoint.touch()
            (Path(directory)/'training_config.json').write_text(json.dumps(dict(max_source_length=None)))
            with self.assertRaisesRegex(ValueError, 'max_source_length'):
                trainer.inference(directory, 'tiny', 'data', 'ocr', .8, 3, 15, False, 1,
                                  'beam', 2, .7, .9, False, dataset_mode='android_control',
                                  checkpoint_path=str(checkpoint), output_dir=str(Path(directory)/'run'),
                                  context_mode='action_delta_v2', max_source_length=self.limit)


if __name__ == '__main__':
    unittest.main()
