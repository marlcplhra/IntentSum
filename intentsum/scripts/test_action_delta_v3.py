"""Protect the task and encode line breaks across every v3 model entry point."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from action_delta_v2_context import PREFIX
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from source_tokenization import configure_tokenizer, decode_source, tokenize_sources
from t5_training import TokenizedDataset, TokenBatchCollator
from test_action_delta_v2 import fixture
import train_text_t5_only_ocr as trainer


MODEL = Path(os.environ.get('INTENTSUM_TEST_MODEL',
    Path(__file__).resolve().parents[2] / 'models/flan-t5-base'))


class V3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL.is_dir():
            raise unittest.SkipTest('Local T5 tokenizer is unavailable')
        cls.tokenizer = configure_tokenizer(
            T5Tokenizer.from_pretrained(str(MODEL), local_files_only=True), 'action_delta_v3')
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        self.limit = 128
        self.short = PREFIX + '\n\n0. Initial screen:\nTOP:\n"Open"\nMIDDLE:\nNONE\nBOTTOM:\nNONE'
        self.long = PREFIX + '\n\n0. Initial screen:\n"FIRST_BODY"\n' + '"history"\n' * 1600 + '1. After TAP, no new text.\n"LAST_BODY"'
        self.rows = [dict(input_prompt=text, target_intent='Open it', traj_path=str(i))
                     for i, text in enumerate((self.long, self.short))]

    def tiny(self, vocab_size=None):
        return T5ForConditionalGeneration(T5Config(
            vocab_size=vocab_size or len(self.tokenizer), d_model=16, d_ff=32,
            num_layers=1, num_decoder_layers=1, num_heads=2, d_kv=8, dropout_rate=0.,
            decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))

    def wrapper(self, **options):
        with patch.object(trainer.T5ForConditionalGeneration, 'from_pretrained', return_value=self.tiny()), \
                patch('torch.cuda.is_available', return_value=False):
            return trainer.Text2IntentModel(str(MODEL), max_source_length=self.limit,
                                           max_target_length=8, context_mode='action_delta_v3', **options)

    def test_newlines_and_blank_lines_are_real_tokens_and_survive_decoding(self):
        text = 'TOP:\n"first"\n"second"\n\nMIDDLE:\nNONE'
        ids = self.tokenizer.encode(text, verbose=False)
        newline_id = self.tokenizer.convert_tokens_to_ids('\n')
        self.assertNotEqual(newline_id, self.tokenizer.unk_token_id)
        self.assertNotIn(newline_id, self.tokenizer.all_special_ids)
        self.assertEqual(ids.count(newline_id), text.count('\n'))
        self.assertEqual(decode_source(self.tokenizer, ids), text + '</s>')
        old = T5Tokenizer.from_pretrained(str(MODEL), local_files_only=True)
        self.assertNotIn('\n', decode_source(old, old.encode(text, verbose=False)))

    def test_tokenizer_persistence_keeps_newline_id_and_line_structure(self):
        with tempfile.TemporaryDirectory() as directory:
            self.tokenizer.save_pretrained(directory)
            restored = configure_tokenizer(T5Tokenizer.from_pretrained(directory, local_files_only=True), 'action_delta_v3')
            self.assertEqual(restored.convert_tokens_to_ids('\n'), self.tokenizer.convert_tokens_to_ids('\n'))
            self.assertEqual(restored.encode(self.short), self.tokenizer.encode(self.short))
            self.assertEqual(decode_source(restored, restored.encode(self.short)), self.short + '</s>')

    def test_long_input_retains_complete_instruction_and_final_body_at_4096(self):
        original = self.tokenizer.encode(self.long, verbose=False)
        self.assertGreater(len(original), 4096)
        result = tokenize_sources(self.tokenizer, [self.long], 4096)['input_ids'][0]
        prefix = self.tokenizer.protected_prefix_ids
        self.assertEqual(len(result), 4096)
        self.assertEqual(result[:len(prefix)], prefix)
        self.assertEqual(result[len(prefix):], original[-(4096-len(prefix)):])
        text = decode_source(self.tokenizer, result)
        self.assertTrue(text.startswith(PREFIX + '\n\n'))
        self.assertNotIn('FIRST_BODY', text)
        self.assertIn('LAST_BODY', text)
        self.assertTrue(text.endswith('</s>'))

    def test_short_prompt_is_unchanged_and_invalid_sources_fail_clearly(self):
        result = tokenize_sources(self.tokenizer, [self.short], 4096)['input_ids'][0]
        self.assertEqual(result, self.tokenizer.encode(self.short, verbose=False))
        with self.assertRaisesRegex(ValueError, 'at least'):
            tokenize_sources(self.tokenizer, [self.short], len(self.tokenizer.protected_prefix_ids) + 1)
        with self.assertRaisesRegex(ValueError, 'complete instruction prefix'):
            tokenize_sources(self.tokenizer, ['missing task'], 4096)

    def test_training_cache_padding_and_every_generation_mode_share_inputs(self):
        cached = TokenizedDataset(self.rows, self.tokenizer, self.limit, 8)
        batch = TokenBatchCollator(self.tokenizer)(cached.rows)
        direct = tokenize_sources(self.tokenizer, [r['input_prompt'] for r in self.rows],
                                  self.limit, padding=True, return_tensors='pt')
        self.assertTrue(torch.equal(batch['input_ids'], direct.input_ids))
        self.assertTrue(torch.equal(batch['attention_mask'], direct.attention_mask))
        model = self.wrapper().eval()
        raw_loss = model(input_texts=[r['input_prompt'] for r in self.rows], target_texts=['Open it'] * 2)
        cached_loss = model(encoded_batch=batch)
        self.assertTrue(torch.equal(raw_loss, cached_loss))
        for decode in ('beam', 'greedy', 'sample'):
            with self.subTest(decode=decode), patch.object(model.seq2seq, 'generate', return_value=torch.tensor([[0, 1], [0, 1]])) as generate:
                trainer.generate_predictions(model, [r['input_prompt'] for r in self.rows], decode, True, 2, .7, .9)
                self.assertTrue(torch.equal(generate.call_args.args[0], batch['input_ids']))
                self.assertTrue(torch.equal(generate.call_args.kwargs['attention_mask'], batch['attention_mask']))
        with patch.object(model.seq2seq, 'generate', return_value=torch.tensor([[0, 1], [0, 1]])) as generate:
            model(input_texts=[r['input_prompt'] for r in self.rows])
            self.assertTrue(torch.equal(generate.call_args.args[0], batch['input_ids']))

    def test_model_vocabulary_grows_if_needed_and_never_shrinks_padded_rows(self):
        for original_size in (len(self.tokenizer) - 1, len(self.tokenizer) + 27):
            with self.subTest(original_size=original_size):
                tiny = self.tiny(original_size)
                with patch.object(trainer.T5ForConditionalGeneration, 'from_pretrained', return_value=tiny):
                    model = trainer.Text2IntentModel(str(MODEL), max_source_length=self.limit, context_mode='action_delta_v3')
                self.assertEqual(model.seq2seq.get_input_embeddings().num_embeddings, max(original_size, len(self.tokenizer)))
                weights = model.seq2seq.get_input_embeddings().weight
                self.assertTrue(torch.equal(weights[self.tokenizer.convert_tokens_to_ids('\n')],
                                            weights[self.tokenizer.convert_tokens_to_ids('▁')]))

    def test_three_dataset_adapters_use_separate_v3_cache_and_newline_counts(self):
        for dataset in ('android_control', 'memgui3k', 'aitz'):
            with self.subTest(dataset=dataset), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                fixture(root, dataset)
                with patch.dict(os.environ, dict(EVIDENCE_WORKERS='1', EVIDENCE_CACHE='1')), contextlib.redirect_stdout(io.StringIO()):
                    first = OCRTextGUITrajectoryDataset(root/'data/train', root/'ocr', dataset_mode=dataset,
                        context_mode='action_delta_v3', context_tokenizer=self.tokenizer, context_token_budget=4096)
                    second = OCRTextGUITrajectoryDataset(root/'data/train', root/'ocr', dataset_mode=dataset,
                        context_mode='action_delta_v3', context_tokenizer=self.tokenizer, context_token_budget=4096)
                    other_budget = OCRTextGUITrajectoryDataset(root/'data/train', root/'ocr', dataset_mode=dataset,
                        context_mode='action_delta_v3', context_tokenizer=self.tokenizer, context_token_budget=1024)
                self.assertEqual(first[0]['context_compression']['version'], 'action_delta_v3')
                self.assertEqual(first[0]['context_compression']['stats']['input_tokens'], len(self.tokenizer.encode(first[0]['input_prompt'])))
                self.assertEqual(second.evidence_preprocessing_stats['cache_hits'], 1)
                self.assertEqual(other_budget.evidence_preprocessing_stats['cache_hits'], 0)
                self.assertNotEqual(first.evidence_preprocessing_stats['cache_root'],
                                    other_budget.evidence_preprocessing_stats['cache_root'])
                self.assertTrue((root/'action_delta_v3_cache').is_dir())
                self.assertFalse((root/'action_delta_v2_cache').exists())
                for secret in ('GOLD_SECRET', 'TYPED_SECRET', 'STEP_SECRET', 'COT_SECRET'):
                    self.assertNotIn(secret, first[0]['input_prompt'])

    def test_real_cpu_train_checkpoint_reload_and_inference(self):
        arguments = dict(ocr_root='fixture', epochs=1, note='v3-smoke', subset_size=-1,
                         patience=1, batch_size=2, model_name=str(MODEL), ocr_thresh=.8,
                         max_history_steps=3, top_k=15, compress_history=False, seed=42,
                         dataset_mode='android_control', context_mode='action_delta_v3',
                         max_source_length=self.limit, max_target_length=8, eval_steps=0)
        seen = []
        def tiny_factory(*args, **kwargs):
            model = self.tiny()
            def record(module, args, values):
                if 'input_ids' in values:
                    seen.extend(values['input_ids'].detach().tolist())
            model.register_forward_pre_hook(record, with_kwargs=True)
            return model
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'build_training_datasets', return_value=(self.rows, self.rows)), \
                patch.object(trainer.T5ForConditionalGeneration, 'from_pretrained', side_effect=tiny_factory), \
                patch('torch.cuda.is_available', return_value=False), \
                patch.object(trainer.plt, 'savefig'), contextlib.redirect_stdout(io.StringIO()):
            checkpoint_root = Path(trainer.train(**arguments, ckpt_base=directory))
            config = json.loads((checkpoint_root/'training_config.json').read_text())
            self.assertEqual(config['context_options']['truncation_policy'], 'preserve_prefix_keep_tail')
            self.assertTrue((checkpoint_root/'tokenizer/added_tokens.json').is_file())
            output = Path(directory)/'inference'
            with patch.object(trainer, 'OCRTextGUITrajectoryDataset', return_value=self.rows):
                trainer.inference(str(checkpoint_root), str(MODEL), 'fixture', 'fixture', .8, 3, 15,
                    False, 2, 'beam', 2, .7, .9, False, dataset_mode='android_control',
                    output_dir=str(output), context_mode='action_delta_v3',
                    max_source_length=self.limit, max_target_length=8)
            predictions = json.loads((output/'predictions.json').read_text())
            self.assertEqual(len(predictions), 2)
            self.assertEqual(json.loads((output/'inference_config.json').read_text())['context_version'], 'action_delta_v3')
            stats = json.loads((output/'prompt_length_stats.json').read_text())['splits']['test']
            self.assertEqual(stats['protected_prefix_tokens'], len(self.tokenizer.protected_prefix_ids))
            self.assertEqual(stats['newline_token_id'], self.tokenizer.convert_tokens_to_ids('\n'))
        self.assertTrue(seen)
        for ids in seen:
            self.assertLessEqual(len(ids), self.limit)
            self.assertEqual(ids[:len(self.tokenizer.protected_prefix_ids)], self.tokenizer.protected_prefix_ids)


if __name__ == '__main__':
    unittest.main()
