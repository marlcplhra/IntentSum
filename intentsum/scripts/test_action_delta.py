"""Behavioral checks for OCR correspondences, focus, budgets, and adapters."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from action_delta_context import (Cell, Settings, compress_trajectory, polygon_height,
                                  scroll_matches, strict_matches)
from evidence_context import ActionEvent, Observation
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset


def cell(i, text, x=.1, y=.2, w=.12, h=.03):
    polygon = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    return Cell(i, text, (x, y, x + w, y + h), 1., polygon, h)


def obs(name, step, cells):
    return Observation(name, step, step, cells)


def action(name, step, before, after=None, xy=None):
    return ActionEvent(f'a{step}', name, step, xy, before, after, 'explicit')


def count(s):
    return len(s.split()) + 1


class Tokenizer:
    def encode(self, s, **kwargs):
        return list(range(count(s)))


class ActionDeltaTests(unittest.TestCase):
    def build(self, observations, actions, budget=2000, **settings):
        return compress_trajectory(observations, actions, count, budget, Settings(**settings))

    def test_strict_matching_preserves_multiplicity_and_coordinate_jitter(self):
        a = [cell(0, 'Add'), cell(1, 'Add', y=.4)]
        b = [cell(0, 'Add')]
        self.assertEqual(strict_matches(a, b), [(0, 0)])
        self.assertEqual(strict_matches(a, [cell(0, 'add')]), [])
        self.assertEqual(strict_matches(a, [cell(0, 'Add', x=.10001)]), [])

    def test_polygon_geometry_is_preserved_beyond_bounding_box(self):
        a = cell(0, 'A')
        b = replace(a, polygon=((.1, .2), (.22, .201), (.22, .23), (.1, .23)))
        self.assertEqual(a.bbox, b.bbox)
        self.assertEqual(strict_matches([a], [b]), [])

    def test_narrow_digit_uses_line_side_not_shortest_polygon_edge(self):
        polygon = ((.1, .2), (.11, .2), (.11, .25), (.1, .25))
        self.assertAlmostEqual(polygon_height(polygon, 1000, 1000), .05)

    def test_scroll_reuses_translated_neighbor_groups(self):
        old = [cell(0, 'Shoes', y=.2), cell(1, '49.99', y=.25), cell(2, 'Add', y=.30)]
        new = [cell(0, 'Shoes', y=.4), cell(1, '49.99', y=.45), cell(2, 'Add', y=.50)]
        self.assertEqual(scroll_matches(old, new, .01), [(0, 0), (1, 1), (2, 2)])

    def test_scroll_does_not_erase_shared_price_and_button_for_a_new_item(self):
        old = [cell(0, 'Shoes', y=.2), cell(1, '49.99', y=.25), cell(2, 'Add', y=.30)]
        new = [cell(0, 'Socks', y=.2), cell(1, '49.99', y=.25), cell(2, 'Add', y=.30)]
        self.assertEqual(scroll_matches(old, new, .01), [])

    def test_ambiguous_repeated_scroll_groups_are_retained(self):
        old = [cell(0, 'Shoes', y=.2), cell(1, 'Add', y=.25)]
        new = [cell(0, 'Shoes', y=.2), cell(1, 'Add', y=.25),
               cell(2, 'Shoes', y=.7), cell(3, 'Add', y=.75)]
        self.assertEqual(scroll_matches(old, new, .01), [])

    def test_labeled_value_change_is_atomic_and_protected_from_font_filter(self):
        a = obs('o0', 0, [cell(0, 'Quantity', h=.05), cell(1, '2', x=.25, h=.015)])
        b = obs('o1', 1, [cell(0, 'Quantity', h=.05), cell(1, '1', x=.25, h=.015)])
        r = self.build([a, b], [action('click', 0, 'o0', 'o1', (.27, .205))])
        changed = [f for f in r['facts'] if f['kind'] == 'CHANGED']
        self.assertEqual(len(changed), 1)
        self.assertEqual([s['text'] for s in changed[0]['sources']], ['2', '1'])
        self.assertTrue(changed[0]['protected'])
        self.assertEqual(changed[0]['status'], 'selected')
        self.assertIn('CONTEXT: "Quantity"', r['input_prompt'])

    def test_unanchored_different_views_are_not_called_field_changes(self):
        a, b = obs('o0', 0, [cell(0, 'Shoes')]), obs('o1', 1, [cell(0, 'Socks')])
        r = self.build([a, b], [action('click', 0, 'o0', 'o1')])
        self.assertEqual(r['selected_events'][0]['state'], 'RESET_VIEW')
        self.assertFalse(any(f['kind'] == 'CHANGED' for f in r['facts']))

    def test_identical_ocr_keeps_action_and_does_not_claim_visual_equality(self):
        a, b = obs('o0', 0, [cell(0, 'Option')]), obs('o1', 1, [cell(0, 'Option')])
        r = self.build([a, b], [action('click', 0, 'o0', 'o1', (.9, .9))])
        self.assertIn('TAP', r['input_prompt'])
        self.assertIn('TARGET=UNKNOWN', r['input_prompt'])
        self.assertIn('NO_OBSERVED_TEXT_CHANGE', r['input_prompt'])

    def test_empty_ocr_does_not_fabricate_deletion(self):
        r = self.build([obs('o0', 0, [cell(0, 'File')]), obs('o1', 1, [])],
                       [action('click', 0, 'o0', 'o1')])
        self.assertEqual(r['selected_events'][0]['state'], 'OCR_EMPTY')
        self.assertFalse(any(f['kind'] == 'REMOVED' for f in r['facts']))

    def test_gap_preserves_real_action_and_inserts_unknown_without_changed_pair(self):
        a = obs('o0', 0, [cell(0, 'Quantity'), cell(1, '2', x=.25)])
        b = obs('o3', 3, [cell(0, 'Quantity'), cell(1, '1', x=.25)])
        r = self.build([a, b], [action('click', 0, 'o0', xy=(.13, .21))])
        self.assertEqual([e['action_type'] for e in r['selected_events']], ['click', 'unknown_transition'])
        self.assertEqual(r['selected_events'][0]['state'], 'UNOBSERVED')
        self.assertFalse(any(f['kind'] == 'CHANGED' for f in r['facts']))
        self.assertIn('UNKNOWN_TRANSITION', r['input_prompt'])
        self.assertIn('@0->3', r['input_prompt'])

    def test_type_inherits_valid_ocr_target_but_clears_focus_after_a_gap(self):
        observations = [obs('o0', 0, [cell(0, 'Search')]),
                        obs('o1', 1, [cell(0, 'Search')]),
                        obs('o3', 3, [cell(0, 'Search')]),
                        obs('o4', 4, [cell(0, 'Result')])]
        actions = [action('click', 0, 'o0', 'o1', (.13, .21)),
                   action('input_text', 1, 'o1'), action('input_text', 3, 'o3', 'o4')]
        r = self.build(observations, actions)
        types = [e for e in r['selected_events'] if e['action_type'] == 'input_text']
        self.assertEqual(types[0]['target_confidence'], 'previous_tap')
        self.assertEqual(types[1]['target_confidence'], 'unknown')

    def test_small_font_filter_does_not_change_delta_matching(self):
        cells = [cell(0, 'Title', h=.06), cell(1, 'Heading', y=.3, h=.06),
                 cell(2, 'tiny footnote', y=.8, h=.01)]
        observations = [obs('o0', 0, cells), obs('o1', 1, cells)]
        actions = [action('wait', 0, 'o0', 'o1')]
        filtered = self.build(observations, actions)
        unfiltered = self.build(observations, actions, font_alpha=0)
        self.assertEqual(filtered['selected_events'], unfiltered['selected_events'])
        self.assertGreater(filtered['stats']['font_filtered_facts'], 0)
        self.assertNotIn('tiny footnote', filtered['input_prompt'])

    def test_regions_and_exact_budget(self):
        cells = [cell(i, f'text {i}', y=.1 + i * .08) for i in range(10)]
        r = self.build([obs('o0', 0, cells)], [], budget=80, layout='regions')
        self.assertLessEqual(count(r['input_prompt']), 80)
        self.assertIn('TRACE_END', r['input_prompt'])
        self.assertTrue(any(word in r['input_prompt'] for word in ['TOP:', 'MIDDLE:', 'BOTTOM:']))

    def test_skeleton_overflow_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'cannot fit action skeleton'):
            self.build([obs('o0', 0, [cell(0, 'Text')])], [], budget=3)

    def test_long_trace_uses_documented_codes_and_keeps_every_action(self):
        observations = [obs(f'o{i}', i, [cell(0, f'View {i}')]) for i in range(81)]
        actions = [action('wait', i, f'o{i}', f'o{i+1}') for i in range(80)]
        r = self.build(observations, actions, budget=430)
        self.assertEqual(r['stats']['skeleton_style'], 'compact')
        self.assertEqual(r['stats']['selected_events'], 80)
        self.assertIn('W=WAIT', r['input_prompt'])
        self.assertIn('79:W!', r['input_prompt'])
        self.assertGreater(r['stats']['selected_facts'], 0)

    def test_same_price_on_another_page_does_not_inherit_protection_by_text(self):
        a = obs('o0', 0, [cell(0, 'Old title', y=.1, h=.06),
                          cell(1, 'Old heading', y=.4, h=.06), cell(2, '49.99', y=.8, h=.01)])
        b = obs('o1', 1, [cell(0, 'New title', y=.15, h=.06),
                          cell(1, 'New heading', y=.45, h=.06), cell(2, '49.99', y=.7, h=.01)])
        r = self.build([a, b], [action('click', 0, 'o0', 'o1', (.13, .805))])
        final_price = next(f for f in r['facts'] if f['kind'] == 'FINAL' and f['sources'][0]['text'] == '49.99')
        self.assertFalse(final_price['protected'])
        self.assertEqual(final_price['status'], 'font_filtered')

    def test_invalid_settings_fail(self):
        for kwargs in [dict(layout='wrong'), dict(font_alpha=-1), dict(scroll_tolerance=float('nan'))]:
            with self.assertRaises(ValueError):
                Settings(**kwargs)


class AdapterAndCacheTests(unittest.TestCase):
    def test_all_three_adapters_keep_plain_labels_and_exclude_private_strings(self):
        for mode in ('memgui3k', 'aitz', 'android_control'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                episode = root / 'data/train' / ('general/ep' if mode == 'aitz' else 'ep')
                episode.mkdir(parents=True)
                ocr = root / 'ocr' / ('general/ep' if mode == 'aitz' else 'ep')
                ocr.mkdir(parents=True)
                for i in range(2):
                    Image.new('RGB', (200, 400), 'white').save(episode / f'ep_{i}.png')
                    (ocr / f'ep_{i}_res.json').write_text(json.dumps(dict(
                        rec_texts=['VISIBLE', 'Before' if i == 0 else 'After'], rec_scores=[1., 1.],
                        rec_polys=[[[20, 80], [70, 80], [70, 100], [20, 100]],
                                   [[80, 80], [150, 80], [150, 100], [80, 100]]])))
                if mode == 'memgui3k':
                    (episode / 'input.json').write_text(json.dumps(dict(image_root=str(episode), trajectory=[
                        dict(step=i, screenshot=f'ep_{i}.png', action=dict(action_type='input_text', text='TYPED_SECRET'))
                        for i in range(2)])))
                    (episode / 'label.json').write_text(json.dumps(dict(
                        goal='GOLD_SECRET', terminal_status='success', evaluation_decision=1)))
                else:
                    records = [dict(step_id=i, instruction='GOLD_SECRET', cleaned_intent='App; GOLD_SECRET',
                                    step_instruction='STEP_SECRET', coat_action_think='COT_SECRET',
                                    image_path=('general/' if mode == 'aitz' else '') + f'ep/ep_{i}.png',
                                    result_action_type=3 if i == 0 else 10, result_action_text='TYPED_SECRET',
                                    result_touch_yx=[-1, -1], result_lift_yx=[-1, -1],
                                    action_type='input_text', action='{"text":"TYPED_SECRET"}')
                               for i in range(2 if mode == 'aitz' else 1)]
                    (episode / 'ep.json').write_text(json.dumps(records))
                options = dict(dataset_mode=mode, context_mode='action_delta',
                               context_tokenizer=Tokenizer(), context_token_budget=500)
                environment = dict(EVIDENCE_WORKERS='1', EVIDENCE_CACHE='1', ACTION_DELTA_FONT_ALPHA='0.7')
                with patch.dict(os.environ, environment), contextlib.redirect_stdout(io.StringIO()):
                    first = OCRTextGUITrajectoryDataset(root / 'data/train', root / 'ocr', **options)
                    second = OCRTextGUITrajectoryDataset(root / 'data/train', root / 'ocr', **options)
                    with patch.dict(os.environ, {'ACTION_DELTA_FONT_ALPHA': '0'}):
                        changed = OCRTextGUITrajectoryDataset(root / 'data/train', root / 'ocr', **options)
                self.assertEqual(first[0]['target_intent'], 'GOLD_SECRET')
                self.assertEqual(first[0]['input_prompt'], second[0]['input_prompt'])
                self.assertEqual(second.evidence_preprocessing_stats['cache_hits'], 1)
                self.assertEqual(changed.evidence_preprocessing_stats['built'], 1)
                for private in ('GOLD_SECRET', 'TYPED_SECRET', 'STEP_SECRET', 'COT_SECRET'):
                    self.assertNotIn(private, first[0]['input_prompt'])
                self.assertEqual(first[0]['context_compression']['stats']['raw_observations'], 2)
                self.assertTrue((root / 'action_delta_cache').is_dir())


if __name__ == '__main__':
    unittest.main()
