"""Regression checks for decoder-only reruns of historical OCR experiments."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import NoRepeatNGramLogitsProcessor, T5Config, T5ForConditionalGeneration, T5Tokenizer

from evidence_cache import _write_cached
from source_tokenization import PREFIX, configure_tokenizer
import rerun_action_delta_v3_decode as replay
import train_text_t5_only_ocr as trainer
from training_data import guard_inference_destination


MODEL = Path(__file__).resolve().parents[3] / 'LLM/flan-t5-base'


class DecodePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(
            str(MODEL), local_files_only=True), 'action_delta_v3')
        cls.prompt = PREFIX + '\n\n0. Initial screen:\nTOP:\n"time zone"\nMIDDLE:\nNONE\nBOTTOM:\nNONE'

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def tiny(self, *args, **kwargs):
        return T5ForConditionalGeneration(T5Config(
            vocab_size=len(self.tokenizer), d_model=16, d_ff=32, num_layers=1,
            num_decoder_layers=1, num_heads=2, d_kv=8, dropout_rate=0.,
            decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))

    def test_defaults_and_invalid_repeat_sizes(self):
        self.assertEqual(trainer.resolve_no_repeat_ngram_size(None, 'action_delta_v3'), 0)
        self.assertEqual(trainer.resolve_no_repeat_ngram_size(None, 'action_delta_v2'), 2)
        for value in (-1, 1.5, '2'):
            with self.assertRaises(ValueError):
                trainer.resolve_no_repeat_ngram_size(value, 'action_delta_v3')

    def test_explicit_zero_overrides_generation_config_in_every_entry_point(self):
        with patch.object(trainer.T5ForConditionalGeneration, 'from_pretrained', side_effect=self.tiny), \
                patch('torch.cuda.is_available', return_value=False):
            model = trainer.Text2IntentModel(str(MODEL), max_source_length=128, context_mode='action_delta_v3')
        model.seq2seq.generation_config.no_repeat_ngram_size = 2
        for size in (0, 2, 3):
            model.no_repeat_ngram_size = size
            for mode in ('beam', 'greedy', 'sample', 'forward'):
                with self.subTest(size=size, mode=mode), patch.object(
                    model.seq2seq, 'generate', return_value=torch.tensor([[0, 1]])
                ) as generate:
                    if mode == 'forward':
                        model(input_texts=[self.prompt])
                    else:
                        trainer.generate_predictions(model, [self.prompt], mode, True, 4, .7, .9)
                    self.assertEqual(generate.call_args.kwargs['no_repeat_ngram_size'], size)

    def test_bigrams_can_block_a_required_second_time_zone(self):
        pair = self.tokenizer.encode('time zone', add_special_tokens=False)
        self.assertEqual(len(pair), 2)
        prefix = torch.tensor([[0] + pair + self.tokenizer.encode('to another', add_special_tokens=False) + pair[:1]])
        scores = torch.zeros(1, len(self.tokenizer))
        banned = NoRepeatNGramLogitsProcessor(2)(prefix, scores.clone())
        self.assertTrue(torch.isneginf(banned[0, pair[1]]))
        self.assertTrue(torch.isfinite(scores[0, pair[1]]))

    def test_different_repeat_setting_cannot_overwrite_existing_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            replay.write_json(Path(directory)/'inference_config.json', {'no_repeat_ngram_size': 2})
            with self.assertRaises(FileExistsError):
                guard_inference_destination(directory, no_repeat_ngram_size=0)

    def test_cache_rejects_changed_metadata_or_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'episode_1-abc.json'
            cached = dict(input_prompt=self.prompt, stats={'input_tokens': 10}, selected_pages=[], version='action_delta_v3')
            _write_cached(path, 'abc', cached)
            row = dict(traj_path='/test/episode_1', context_compression={k:v for k,v in cached.items() if k != 'input_prompt'})
            self.assertEqual(replay.load_cached_prompts([row], directory), [self.prompt])
            with self.assertRaises(ValueError):
                replay.load_cached_prompts([dict(row, context_compression={})], directory)
            payload = json.loads(path.read_text())
            payload['result']['input_prompt'] += 'corrupted'
            replay.write_json(path, payload)
            with self.assertRaises(ValueError):
                replay.load_cached_prompts([row], directory)

    def test_cpu_checkpoint_replay_preserves_inputs_and_writes_evaluable_predictions(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer.T5ForConditionalGeneration, 'from_pretrained', side_effect=self.tiny), \
                patch('torch.cuda.is_available', return_value=False), contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            source, checkpoint, cache = root/'source', root/'checkpoint', root/'cache'
            for path in (source, checkpoint, cache):
                path.mkdir()
            self.tokenizer.save_pretrained(checkpoint/'tokenizer')
            model = trainer.Text2IntentModel(str(MODEL), max_source_length=128,
                                            max_target_length=8, context_mode='action_delta_v3')
            torch.save(model.state_dict(), checkpoint/'best_model.pth')
            options = dict(truncation_policy='preserve_prefix_keep_tail', protected_prefix=PREFIX, newline_token='\n')
            config = dict(model=str(MODEL), checkpoint_path=str(checkpoint/'best_model.pth'),
                          context_mode='action_delta_v3', context_options=options, dataset='android_control',
                          max_source_length=128, max_target_length=8, ocr_thresh=.8, remove_debug_overlay=True,
                          batch_size=2, seed=42, eval_decode='beam', eval_num_beams=2,
                          eval_temperature=.7, eval_top_p=.9, eval_do_sample=False,
                          no_repeat_ngram_size=2, num_predictions=2)
            replay.write_json(source/'inference_config.json', config)
            replay.write_json(checkpoint/'training_config.json', config)
            rows = []
            for i, text in enumerate((self.prompt, self.prompt + '\n"history"' * 300), 1):
                result = dict(input_prompt=text, stats=dict(input_tokens=len(self.tokenizer.encode(text, verbose=False))),
                              selected_pages=[], version='action_delta_v3')
                _write_cached(cache/f'episode_{i}-abc.json', 'abc', result)
                rows.append(dict(sample_idx=i, traj_path=f'/test/episode_{i}', gold='change time zone',
                                 pred='old prediction', context_compression={k:v for k,v in result.items() if k != 'input_prompt'}))
            replay.write_json(source/'predictions.json', rows)
            (source/'pipeline.log').write_text(f'Action delta v3 test: 2 trajectories; cache={cache}\n')
            audit = replay.rerun(source, check_only=True)
            self.assertEqual(audit['truncated_samples'], 1)
            self.assertFalse((root/'source_decode_nr0').exists())
            completed = replay.rerun(source)
            self.assertEqual(audit['batched_model_inputs_sha256'], completed['batched_model_inputs_sha256'])
            output = root/'source_decode_nr0'
            new = replay.read_json(output/'predictions.json')
            self.assertEqual(len(new), len(rows))
            for old, current in zip(rows, new):
                self.assertEqual({k:v for k,v in old.items() if k != 'pred'}, {k:v for k,v in current.items() if k != 'pred'})
            saved = replay.read_json(output/'inference_config.json')
            self.assertEqual(saved['no_repeat_ngram_size'], 0)
            self.assertEqual(saved['replay_status'], 'complete')
            self.assertEqual(replay.read_json(source/'predictions.json'), rows)
            with self.assertRaises(FileExistsError):
                replay.rerun(source)


if __name__ == '__main__':
    unittest.main()
