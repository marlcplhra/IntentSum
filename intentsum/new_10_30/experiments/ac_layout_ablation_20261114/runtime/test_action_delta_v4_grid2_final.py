"""Final-method geometry, parent invariants, caches and checkpoint integration."""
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

import action_delta_v4_context as base
import action_delta_v4_grid2_final_context as final
from action_delta_v3_font import FontSettings
from action_delta_v4_data import ActionEventV4
from action_delta_v4_grid2_final_cache import build_evidence_records
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from source_tokenization import configure_tokenizer, tokenize_sources, decode_source
from test_action_delta import cell, obs, action, count
from test_action_delta_v2 import fixture
import train_text_t5_only_ocr as trainer

MODEL = Path(__file__).resolve().parents[3] / 'LLM/flan-t5-base'


class LayoutTests(unittest.TestCase):
    def test_boxes_partition_before_merge_and_empty_regions_are_explicit(self):
        screen = obs('o0', 0, [cell(0, 'Left item', x=.05), cell(1, 'Right item', x=.7),
                               cell(2, 'left price', x=.2)])
        result = final.compress_trajectory([screen], [], count)
        regions = result['initial_regions']
        self.assertEqual(tuple(regions), final.REGIONS)
        self.assertEqual([x['text'] for x in regions['TOP LEFT']], ['Left item left price'])
        self.assertEqual([x['text'] for x in regions['TOP RIGHT']], ['Right item'])
        self.assertIn('BOTTOM RIGHT:\nNONE', result['input_prompt'])
        self.assertEqual(result['input_prompt'].count('"Right item"'), 1)

    def test_boundaries_and_box_center_assignment(self):
        for xy, expected in [((0, 0), 'TOP LEFT'), ((.5, 1/3), 'MIDDLE RIGHT'),
                             ((.4999, 2/3), 'BOTTOM LEFT'), ((1, 1), 'BOTTOM RIGHT')]:
            self.assertEqual(final.grid_region(xy), expected)
        result = final.compress_trajectory([obs('o0', 0, [cell(0, 'Across midpoint', x=.45, w=.2)])], [], count)
        self.assertEqual(result['initial_regions']['TOP RIGHT'][0]['cell_ids'], [0])
        self.assertFalse(result['initial_regions']['TOP LEFT'])

    def test_parent_targets_transitions_and_retained_cells_are_preserved(self):
        screens = [obs('o0', 0, [cell(0, 'nearby', x=.4, y=.25, w=.4, h=.04),
                                 cell(1, 'distant row', x=.02, y=.3)]),
                   obs('o1', 1, [cell(0, 'nearby', x=.4, y=.25, w=.4, h=.04), cell(2, 'Added', y=.7)]),
                   obs('o3', 3, [cell(0, 'Destination', x=.7)])]
        actions = [action('click', 0, 'o0', 'o1', (.49, .3)), action('wait', 1, 'o1', 'o3')]
        parent = base.compress_trajectory(screens, actions, count)
        result = final.compress_trajectory(screens, actions, count)
        self.assertEqual(parent['selected_pages'], result['selected_pages'])
        for old, new in zip(parent['selected_events'], result['selected_events']):
            for key in ('action_type', 'before', 'after', 'matches', 'page_kind', 'reason', 'typed_text'):
                self.assertEqual(old[key], new[key])
            for key in ('kind', 'rule', 'cell_ids', 'text'):
                self.assertEqual(old['target'][key], new['target'][key])
        first = result['selected_events'][0]
        self.assertEqual(first['target']['rule'], 'nearby')
        self.assertEqual(first['action_region'], 'TOP LEFT')  # target box center is on the right
        self.assertEqual(first['regions']['BOTTOM LEFT'][0]['text'], 'Added')
        self.assertIn('the result is not observed.', result['input_prompt'])
        self.assertIn('UNKNOWN_TRANSITION', result['input_prompt'])
        self.assertNotIn('Final observed screen:', result['input_prompt'])

    def test_type_literals_and_missing_coordinates(self):
        payload = '00123 in the TOP region "quoted"\nnext'
        for xy in ((.9, .8), None):
            event = ActionEventV4('a0', 'input_text', 0, xy=xy, before_obs_id='o0', typed_text=payload)
            result = final.compress_trajectory([obs('o0', 0, [])], [event], count)
            self.assertIn('TYPE ' + json.dumps(payload), result['input_prompt'])
            self.assertEqual(result['selected_events'][0]['action_region'], 'BOTTOM RIGHT' if xy else None)

    def test_no_font_filter_or_repeated_final_screen_even_over_budget(self):
        screens = [obs('o0', 0, [cell(0, 'Anchor'), cell(1, 'Tiny', y=.6, h=.002)]),
                   obs('o1', 1, [cell(0, 'Anchor'), cell(1, 'Tiny', y=.6, h=.002), cell(2, 'New', y=.8)])]
        result = final.compress_trajectory(screens, [action('wait', 0, 'o0', 'o1')], count, token_budget=1)
        self.assertEqual(result['input_prompt'].count('"Tiny"'), 1)
        self.assertEqual(result['input_prompt'].count('"New"'), 1)
        self.assertFalse(result['stats']['font_filter_enabled'])
        self.assertEqual(result['stats']['input_tokens'], count(result['input_prompt']))
        self.assertNotIn('final_screen', result)
        with self.assertRaises(ValueError):
            final.compress_trajectory(screens, [], count, font_settings=FontSettings(mode='over_budget'))


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(str(MODEL), local_files_only=True), final.VERSION)

    def test_grid_prefix_tail_and_newline_survive_truncation(self):
        ending = 'After TYPE "END_LITERAL" in the BOTTOM RIGHT region, no new text.'
        prompt = final.PREFIX + '\n\n0. Initial screen:\n' + '"history"\n' * 1000 + ending
        ids = tokenize_sources(self.tokenizer, [prompt], 192)['input_ids'][0]
        self.assertEqual(len(ids), 192)
        self.assertEqual(ids[:len(self.tokenizer.protected_prefix_ids)], self.tokenizer.protected_prefix_ids)
        decoded = decode_source(self.tokenizer, ids)
        self.assertIn('all six regions', decoded)
        self.assertIn('END_LITERAL', decoded)
        self.assertIn('\n', decoded)
        with self.assertRaises(ValueError):
            tokenize_sources(self.tokenizer, [base.PREFIX + '\n\nwrong version'], 192)

    def test_cache_workers_dataset_dispatch_and_parent_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episodes = [fixture(root, 'android_control', name) for name in ('b', 'a')]
            with patch.dict(os.environ, dict(EVIDENCE_WORKERS='2', EVIDENCE_CACHE='1')):
                rows, first = build_evidence_records(episodes, root/'ocr', self.tokenizer, 192, .8, True, 'test', 'android_control')
                _, second = build_evidence_records(episodes, root/'ocr', self.tokenizer, 192, .8, True, 'test', 'android_control')
                dataset = OCRTextGUITrajectoryDataset(str(root/'data/train'), str(root/'ocr'),
                    dataset_mode='android_control', context_mode=final.VERSION,
                    context_token_budget=192, context_tokenizer=self.tokenizer)
            self.assertEqual([Path(r['traj_path']).name for r in rows], ['b', 'a'])
            self.assertEqual(first['built'], 2)
            self.assertEqual(second['cache_hits'], 2)
            self.assertIn('action_delta_v4_grid2_final_cache', first['cache_root'])
            self.assertEqual(len(dataset), 2)
            for row in rows:
                self.assertEqual(row['context_compression']['version'], final.VERSION)
                self.assertTrue(row['input_prompt'].startswith(final.PREFIX + '\n\n'))

    def test_tiny_training_reload_and_inference_record_final_method(self):
        def tiny(*args, **kwargs):
            return T5ForConditionalGeneration(T5Config(
                vocab_size=len(self.tokenizer), d_model=16, d_ff=32, num_layers=1,
                num_decoder_layers=1, num_heads=2, d_kv=8, dropout_rate=0.,
                decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))
        prompt = final.compress_trajectory([obs('o0', 0, [cell(0, 'Find shoes', x=.7)])], [], count)['input_prompt']
        rows = [dict(input_prompt=prompt, target_intent='Find shoes', traj_path='fixture')]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'build_training_datasets', return_value=(rows, rows)), \
                patch.object(trainer.T5ForConditionalGeneration, 'from_pretrained', side_effect=tiny), \
                patch('torch.cuda.is_available', return_value=False), patch.object(trainer.plt, 'savefig'), \
                contextlib.redirect_stdout(io.StringIO()):
            checkpoint = Path(trainer.train(ocr_root='fixture', epochs=1, note='final-test', subset_size=-1,
                patience=1, batch_size=1, model_name=str(MODEL), ocr_thresh=.8, max_history_steps=3,
                top_k=15, compress_history=False, seed=42, dataset_mode='android_control',
                context_mode=final.VERSION, max_source_length=192, max_target_length=8,
                eval_steps=0, ckpt_base=directory))
            self.assertIn(final.VERSION, checkpoint.name)
            config = json.loads((checkpoint/'training_config.json').read_text())
            self.assertEqual(config['context_options']['base_revision'], final.BASE_REVISION)
            self.assertEqual(config['context_options']['layout_columns'], 2)
            self.assertEqual(config['no_repeat_ngram_size'], 0)
            with patch.object(trainer, 'OCRTextGUITrajectoryDataset', return_value=rows):
                trainer.inference(str(checkpoint), str(MODEL), 'fixture', 'fixture', .8, 3, 15,
                    False, 1, 'beam', 2, .7, .9, False, dataset_mode='android_control',
                    output_dir=str(Path(directory)/'inference'), context_mode=final.VERSION,
                    max_source_length=192, max_target_length=8)
            inference = json.loads((Path(directory)/'inference/inference_config.json').read_text())
            self.assertEqual(inference['context_version'], final.VERSION)
            self.assertEqual(inference['context_options'], config['context_options'])


if __name__ == '__main__':
    unittest.main()
