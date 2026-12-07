"""v4 target, native-input, cache and model-entry regression checks."""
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

from action_delta_v4_context import PREFIX, Settings, compress_trajectory, configuration, target
from action_delta_v4_data import ActionEventV4, load_action_delta, native_type_texts, episode_identity
from action_delta_v4_cache import build_evidence_records
from action_delta_v3_context import compress_trajectory as render_v3
from action_delta_v3_font import FontSettings
from evidence_cache import episode_identity as v3_episode_identity
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from source_tokenization import configure_tokenizer, tokenize_sources, decode_source
from test_action_delta import cell, obs, action, count
from test_action_delta_v2 import fixture
import train_text_t5_only_ocr as trainer


MODEL = Path(__file__).resolve().parents[3] / 'LLM/flan-t5-base'


class TargetTests(unittest.TestCase):
    def test_nearby_beats_distant_same_row_but_uses_box_edges(self):
        cells = [cell(0, 'nearby', x=.4, y=.25, w=.4, h=.04),
                 cell(1, 'same row', x=.02, y=.3)]
        result = target(cells, (.49, .3), Settings())
        self.assertEqual((result['text'], result['rule']), ('nearby', 'nearby'))

    def test_same_row_beats_other_row_outside_near_radius_without_horizontal_cutoff(self):
        cells = [cell(0, 'Recent Searches', x=.44, y=.22), cell(1, 'Knoxville', x=.02, y=.27)]
        result = target(cells, (.49, .28), Settings())
        self.assertEqual((result['text'], result['rule']), ('Knoxville', 'same_row'))

    def test_nearby_radius_boundary_and_stable_top1_tie(self):
        cells = [cell(8, 'later ID', x=.25, y=.25, w=.125, h=.125),
                 cell(3, 'first ID', x=.25, y=.25, w=.125, h=.125),
                 cell(9, 'far same row', x=.75, y=.390625)]
        settings = Settings(near_radius=.03125)
        self.assertEqual(target(cells, (.3125, .40625), settings)['cell_ids'], [3])
        self.assertEqual(target(cells, (.3125, .406251), settings)['rule'], 'same_row')
        for value in (-.01, .061, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                Settings(near_radius=value)

    def test_same_row_selects_one_nearest_box_and_inside_selects_smallest(self):
        cells = [cell(0, 'left', x=.05), cell(1, 'right', x=.75)]
        self.assertEqual(target(cells, (.6, .21), Settings())['cell_ids'], [1])
        cells += [cell(2, 'container', x=.5, y=.1, w=.5, h=.4), cell(3, 'inside', x=.55)]
        self.assertEqual(target(cells, (.6, .21), Settings())['cell_ids'], [3])

    def test_vertical_bounds_are_inclusive_and_not_expanded(self):
        c = cell(0, 'label', x=.02, y=.2)
        for y in (c.bbox[1], c.bbox[3]):
            self.assertEqual(target([c], (.9, y), Settings())['rule'], 'same_row')
        self.assertEqual(target([c], (.9, c.bbox[3] + .0001), Settings())['kind'], 'region')

    def test_fallback_top1_and_original_radius(self):
        cells = [cell(0, 'Search', x=.3, y=.90, h=.01), cell(1, 'Texas school', x=.3, y=.95)]
        result = target(cells, (.35, .925), Settings())
        self.assertEqual((result['text'], result['cell_ids'], result['rule']), ('Search', [0], 'nearby'))
        self.assertEqual(target([cells[0]], (.35, .95), Settings())['rule'], 'nearest')
        self.assertEqual(target(cells, (.9, .7), Settings())['kind'], 'region')
        with self.assertRaises(ValueError):
            Settings(target_k=2)

    def test_region_comes_from_action_even_when_target_crosses_region_boundary(self):
        screens = [obs('o0', 0, [cell(0, 'school', y=.32, h=.005)]), obs('o1', 1, [cell(0, 'New page')])]
        result = compress_trajectory(screens, [action('click', 0, 'o0', 'o1', (.15, .34))], count)
        self.assertIn('After TAP on "school" in the MIDDLE region, a new page appears:', result['input_prompt'])
        result = compress_trajectory(screens, [action('click', 0, 'o0', 'o1', (.9, .8))], count)
        self.assertIn('After TAP in the BOTTOM region, a new page appears:', result['input_prompt'])

    def test_missing_or_invalid_coordinates_do_not_invent_regions(self):
        for xy in (None, (-1, .5), (.5, float('nan')), (2, .5)):
            self.assertEqual(target([], xy, Settings())['region'], None)
        screens = [obs('o0', 0, [cell(0, 'Anchor')])]
        result = compress_trajectory(screens, [action('navigate_back', 0, 'o0')], count)
        self.assertIn('After PRESS_BACK, the result is not observed.', result['input_prompt'])

    def test_type_payload_is_literal_and_optional(self):
        screens = [obs('o0', 0, [cell(0, 'Anchor')]), obs('o1', 1, [cell(0, 'Anchor'), cell(1, 'Added', y=.5)])]
        for payload in ('Superstar Shoes', '00123', 'A  "B"\nC\\D', '', None):
            a = ActionEventV4('a0', 'input_text', 0, before_obs_id='o0', after_obs_id='o1', typed_text=payload)
            result = compress_trajectory(screens, [a], count)
            expected = 'TYPE' + (' ' + json.dumps(payload) if payload is not None else '')
            self.assertIn('After ' + expected + ', these are added:', result['input_prompt'])

    def test_page_diff_and_unknown_transition_decisions_are_unchanged(self):
        screens = [obs('o0', 0, [cell(0, 'Anchor')]), obs('o1', 1, [cell(0, 'Anchor'), cell(1, 'New')]),
                   obs('o3', 3, [cell(2, 'Another page')])]
        actions = [action('click', 0, 'o0', 'o1', (.9, .21)), action('wait', 1, 'o1', 'o3')]
        v3 = render_v3(screens, actions, count, font_settings=FontSettings(mode='off'))
        v4 = compress_trajectory(screens, actions, count, font_settings=FontSettings(mode='off'))
        self.assertEqual(v3['initial_regions'], v4['initial_regions'])
        for a, b in zip(v3['selected_events'], v4['selected_events']):
            for key in ('before', 'after', 'matches', 'page_kind', 'reason', 'regions'):
                self.assertEqual(a[key], b[key])
        self.assertEqual(v4['stats']['unknown_transitions'], 1)

    def test_font_filter_is_disabled_even_over_budget_and_with_old_environment(self):
        cells = [cell(i, value, y=.1+i*.1) for i, value in enumerate(('Heading', 'Normal', 'Body'))]
        cells += [cell(3, 'tiny unselected text must remain visible', x=.01, y=.7, h=.005)]
        for mode in ('all', 'over_budget'):
            with patch.dict(os.environ, {'ACTION_DELTA_V3_FONT_MODE': mode}):
                result = compress_trajectory([obs('o0', 0, cells)], [], count, token_budget=1)
                self.assertEqual(configuration()['font_filter']['mode'], 'off')
            self.assertIn('tiny unselected text must remain visible', result['input_prompt'])
            self.assertEqual(result['stats']['font_filtered_lines'], 0)
            self.assertFalse(result['stats']['font_filter_enabled'])
            self.assertEqual(result['stats']['input_tokens'], count(result['input_prompt']))
        with self.assertRaisesRegex(ValueError, 'disables font filtering'):
            compress_trajectory([obs('o0', 0, cells)], [], count, font_settings=FontSettings(mode='all'))


class FinalScreenTests(unittest.TestCase):
    def test_last_screen_additions_remain_without_repeating_unchanged_text(self):
        screens = [obs('o0', 0, [cell(0, 'Home'), cell(1, 'Destination', y=.5)]),
                   obs('o1', 1, [cell(0, 'Home'), cell(1, 'Destination', y=.5),
                                  cell(2, '6 min (0.3 mi)', y=.8)])]
        result = compress_trajectory(screens, [action('wait', 0, 'o0', 'o1')], count)
        prompt = result['input_prompt']
        self.assertNotIn('Final observed screen:', prompt)
        self.assertEqual(prompt.count('"Home"'), 1)
        self.assertEqual(prompt.count('"Destination"'), 1)
        self.assertTrue(prompt.endswith('1. After WAIT, these are added:\nBOTTOM:\n"6 min (0.3 mi)"'))
        self.assertEqual(len(result['selected_events']), 1)
        self.assertEqual(result['selected_events'][0]['page_kind'], 'same')
        self.assertEqual(result['selected_pages'][-1]['cell_ids'], [2])

    def test_missing_after_screen_is_not_presented_as_an_observed_result(self):
        result = compress_trajectory([obs('o0', 0, [cell(0, 'Before tap')])],
                                     [action('click', 0, 'o0', xy=(.15, .21))], count)
        self.assertIn('After TAP on "Before tap" in the TOP region, the result is not observed.', result['input_prompt'])
        self.assertTrue(result['input_prompt'].endswith('the result is not observed.'))
        self.assertNotIn('Final observed screen:', result['input_prompt'])
        self.assertIsNone(result['selected_events'][0]['after'])

    def test_empty_latest_screen_does_not_reuse_older_text(self):
        screens = [obs('o1', 1, []), obs('o0', 0, [cell(0, 'Older text')])]
        result = compress_trajectory(screens, [action('wait', 0, 'o0', 'o1')], count)
        self.assertTrue(result['input_prompt'].endswith('1. After WAIT, a new page appears:\nTOP:\nNONE\nMIDDLE:\nNONE\nBOTTOM:\nNONE'))
        self.assertEqual(result['selected_events'][0]['after'], 'o1')

    def test_gap_does_not_turn_unknown_transition_into_last_action_result(self):
        screens = [obs('o0', 0, [cell(0, 'Before')]), obs('o3', 3, [cell(0, 'Later')])]
        result = compress_trajectory(screens, [action('click', 0, 'o0', 'o3')], count)
        self.assertEqual(result['selected_events'][-1]['action_type'], 'unknown_transition')
        self.assertEqual(result['selected_events'][-1]['after'], 'o3')
        self.assertIsNone(result['selected_events'][0]['after'])
        self.assertIn('"Later"', result['input_prompt'])
        self.assertNotIn('Final observed screen:', result['input_prompt'])

    def test_no_actions_shows_initial_observation_once(self):
        result = compress_trajectory([obs('o0', 0, [cell(0, 'Visible')])], [], count)
        self.assertEqual(result['stats']['selected_events'], 0)
        self.assertEqual(result['input_prompt'].count('"Visible"'), 1)
        self.assertNotIn('Final observed screen:', result['input_prompt'])


class AdapterTests(unittest.TestCase):
    def test_native_text_is_whitelisted_and_preserves_numeric_strings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = fixture(root, 'android_control')
            path = next(episode.glob('*.json'))
            records = json.loads(path.read_text())
            records[0].update(action_text='00123', action='{"action_type":"input_text","text":"Superstar Shoes"}')
            path.write_text(json.dumps(records))
            self.assertEqual(native_type_texts(episode, 'android_control'), ['Superstar Shoes'])
            records[0].pop('action')
            path.write_text(json.dumps(records))
            self.assertEqual(native_type_texts(episode, 'android_control'), ['00123'])
            observations, actions, _ = load_action_delta(episode, root/'ocr', 'android_control')
            self.assertIsNone(actions[0].xy)
            result = compress_trajectory(observations, actions, count)
            self.assertIn('TYPE "00123"', result['input_prompt'])
            for forbidden in ('GOLD_SECRET', 'STEP_SECRET', 'COT_SECRET', 'TYPED_SECRET'):
                self.assertNotIn(forbidden, result['input_prompt'])
            records[0].pop('action_text')
            path.write_text(json.dumps(records))
            self.assertEqual(native_type_texts(episode, 'android_control'), [None])

    def test_type_does_not_inherit_previous_tap_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            episode = fixture(root, 'android_control')
            path = next(episode.glob('*.json'))
            records = json.loads(path.read_text())
            second = dict(records[0], step_id=1, image_path='episode/episode_1.png', action_text='hello')
            name = episode.name
            second['image_path'] = f'{name}/{name}_1.png'
            records[0].update(action_type='click', action_x=30, action_y=90)
            records.append(second)
            path.write_text(json.dumps(records))
            (episode/f'{name}_2.png').write_bytes((episode/f'{name}_1.png').read_bytes())
            ocr = root/'ocr'/name
            (ocr/f'{name}_2_res.json').write_bytes((ocr/f'{name}_1_res.json').read_bytes())
            _, actions, _ = load_action_delta(episode, root/'ocr', 'android_control')
            self.assertIsNotNone(actions[0].xy)
            self.assertIsNone(actions[1].xy)
            self.assertEqual(actions[1].typed_text, 'hello')

    def test_payload_changes_cache_key_but_labels_do_not(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); episode = fixture(root, 'android_control')
            path = next(episode.glob('*.json')); records = json.loads(path.read_text())
            old_v3, _ = v3_episode_identity(episode, root/'ocr', 'android_control')
            old_v4, _ = episode_identity(episode, root/'ocr', 'android_control')
            records[0]['action_text'] = 'first'; path.write_text(json.dumps(records))
            new_v3, _ = v3_episode_identity(episode, root/'ocr', 'android_control')
            new_v4, _ = episode_identity(episode, root/'ocr', 'android_control')
            self.assertEqual(old_v3, new_v3)
            self.assertNotEqual(old_v4, new_v4)
            records[0].update(cleaned_intent='App; UPDATED_GOAL', step_instruction='CHANGED_STEP')
            path.write_text(json.dumps(records))
            changed, label = episode_identity(episode, root/'ocr', 'android_control')
            self.assertEqual(new_v4, changed)
            self.assertEqual(label['goal'], 'UPDATED_GOAL')


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not MODEL.is_dir():
            raise unittest.SkipTest('Local T5 tokenizer unavailable')
        cls.tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(str(MODEL), local_files_only=True), 'action_delta_v4')
        cls.previous_threads = torch.get_num_threads(); torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_dataset_routes_to_v4_and_cache_rebuilds_when_type_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); episode = fixture(root, 'android_control')
            path = next(episode.glob('*.json')); records = json.loads(path.read_text())
            records[0]['action_text'] = 'FIRST_LITERAL'; path.write_text(json.dumps(records))
            def build(mode='action_delta_v4'):
                return OCRTextGUITrajectoryDataset(root/'data/train', root/'ocr', dataset_mode='android_control',
                    context_mode=mode, context_tokenizer=self.tokenizer, context_token_budget=4096)
            with patch.dict(os.environ, dict(EVIDENCE_WORKERS='1', EVIDENCE_CACHE='1')), contextlib.redirect_stdout(io.StringIO()):
                first = build(); second = build(); old = build('action_delta_v3')
                records[0]['action_text'] = 'SECOND_LITERAL'; path.write_text(json.dumps(records))
                changed = build()
                records[0]['cleaned_intent'] = 'App; CHANGED_GOAL'; path.write_text(json.dumps(records))
                relabeled = build()
            self.assertIn('TYPE "FIRST_LITERAL"', first[0]['input_prompt'])
            self.assertNotIn('FIRST_LITERAL', old[0]['input_prompt'])
            self.assertEqual(second.evidence_preprocessing_stats['cache_hits'], 1)
            self.assertEqual(changed.evidence_preprocessing_stats['built'], 1)
            self.assertIn('TYPE "SECOND_LITERAL"', changed[0]['input_prompt'])
            self.assertEqual(relabeled.evidence_preprocessing_stats['cache_hits'], 1)
            self.assertEqual(relabeled[0]['target_intent'], 'CHANGED_GOAL')
            self.assertNotEqual(first.evidence_preprocessing_stats['cache_root'], old.evidence_preprocessing_stats['cache_root'])
            self.assertNotIn('Final observed screen:', first[0]['input_prompt'])
            with patch.dict(os.environ, dict(EVIDENCE_WORKERS='1', EVIDENCE_CACHE='1', ACTION_DELTA_V4_NEAR_RADIUS='.01')), contextlib.redirect_stdout(io.StringIO()):
                new_radius = build()
            self.assertEqual(new_radius.evidence_preprocessing_stats['built'], 1)
            self.assertNotEqual(new_radius.evidence_preprocessing_stats['cache_root'], first.evidence_preprocessing_stats['cache_root'])

    def test_worker_processes_keep_episode_order_and_native_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); episodes = [fixture(root, 'android_control', name) for name in ('b', 'a')]
            for episode in episodes:
                path = next(episode.glob('*.json')); records = json.loads(path.read_text())
                records[0]['action_text'] = episode.name; path.write_text(json.dumps(records))
            with patch.dict(os.environ, dict(EVIDENCE_WORKERS='2', EVIDENCE_CACHE='0')), contextlib.redirect_stdout(io.StringIO()):
                rows, stats = build_evidence_records(episodes, root/'ocr', self.tokenizer, 4096, .8, True, 'train', 'android_control')
            self.assertEqual([Path(row['traj_path']).name for row in rows], ['b', 'a'])
            for row, name in zip(rows, ('b', 'a')):
                self.assertIn(f'TYPE "{name}"', row['input_prompt'])
            self.assertEqual(stats['workers'], 2)

    def test_v4_protected_prefix_newlines_and_model_defaults(self):
        ending = '1. After TYPE "END_LITERAL", these are added:\nMIDDLE:\n"END_LITERAL"'
        prompt = PREFIX + '\n\n0. Initial screen:\n' + '"history"\n' * 1800 + ending
        ids = tokenize_sources(self.tokenizer, [prompt], 4096)['input_ids'][0]
        self.assertEqual(len(ids), 4096)
        self.assertEqual(ids[:len(self.tokenizer.protected_prefix_ids)], self.tokenizer.protected_prefix_ids)
        self.assertIn('\n', decode_source(self.tokenizer, ids))
        self.assertIn('END_LITERAL', decode_source(self.tokenizer, ids))
        ending_ids = self.tokenizer.encode(ending, add_special_tokens=True)
        self.assertEqual(ids[-len(ending_ids):], ending_ids)
        self.assertEqual(trainer.context_version('action_delta_v4'), 'action_delta_v4')
        self.assertEqual(trainer.resolve_no_repeat_ngram_size(None, 'action_delta_v4'), 0)
        self.assertEqual(trainer.context_options('action_delta_v4', 4096)['target_k'], 1)
        self.assertEqual(trainer.context_options('action_delta_v4', 4096)['near_radius'], .02)
        self.assertEqual(trainer.context_options('action_delta_v4', 4096)['font_filter']['mode'], 'off')
        self.assertEqual(trainer.context_options('action_delta_v4', 4096)['final_screen_policy'],
                         'no_extra_snapshot; retain_per_action_deltas')

    def test_tiny_cpu_checkpoint_reload_and_inference_use_v4(self):
        def tiny(*args, **kwargs):
            return T5ForConditionalGeneration(T5Config(
                vocab_size=len(self.tokenizer), d_model=16, d_ff=32, num_layers=1,
                num_decoder_layers=1, num_heads=2, d_kv=8, dropout_rate=0.,
                decoder_start_token_id=0, pad_token_id=0, eos_token_id=1))
        prompt = compress_trajectory(
            [obs('o0', 0, [cell(0, 'Search')]), obs('o1', 1, [cell(0, 'Shoes')])],
            [ActionEventV4('a0', 'input_text', 0, before_obs_id='o0', after_obs_id='o1', typed_text='shoes')], count)['input_prompt']
        rows = [dict(input_prompt=prompt, target_intent='Find shoes', traj_path='fixture')]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(trainer, 'build_training_datasets', return_value=(rows, rows)), \
                patch.object(trainer.T5ForConditionalGeneration, 'from_pretrained', side_effect=tiny), \
                patch('torch.cuda.is_available', return_value=False), patch.object(trainer.plt, 'savefig'), \
                contextlib.redirect_stdout(io.StringIO()):
            checkpoint = Path(trainer.train(ocr_root='fixture', epochs=1, note='v4-test', subset_size=-1,
                patience=1, batch_size=1, model_name=str(MODEL), ocr_thresh=.8, max_history_steps=3,
                top_k=15, compress_history=False, seed=42, dataset_mode='android_control',
                context_mode='action_delta_v4', max_source_length=128, max_target_length=8,
                eval_steps=0, ckpt_base=directory))
            self.assertIn('action_delta_v4', checkpoint.name)
            self.assertTrue((checkpoint/'tokenizer/added_tokens.json').is_file())
            config = json.loads((checkpoint/'training_config.json').read_text())
            self.assertEqual(config['context_options']['typed_text_source'], 'native_input_text_action_only')
            self.assertEqual(config['context_options']['revision'], 'nearby_first_no_final_screen_no_font')
            with patch.object(trainer, 'OCRTextGUITrajectoryDataset', return_value=rows):
                trainer.inference(str(checkpoint), str(MODEL), 'fixture', 'fixture', .8, 3, 15,
                    False, 1, 'beam', 2, .7, .9, False, dataset_mode='android_control',
                    output_dir=str(Path(directory)/'inference'), context_mode='action_delta_v4',
                    max_source_length=128, max_target_length=8)
            config = json.loads((Path(directory)/'inference/inference_config.json').read_text())
            self.assertEqual(config['context_version'], 'action_delta_v4')


if __name__ == '__main__':
    unittest.main()
