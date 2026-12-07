"""CPU checks for full-history compression, alignment, and budget invariants."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from evidence_context import (
    ActionEvent, Observation, OCRCell, build_layout_blocks, compress_evidence,
    fold_repeated_observations,
)
from evidence_data import load_memgui_evidence
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset


def observation(index: int, text: str, signature: str | None = None) -> Observation:
    """Create a visible text state; synthetic signatures stand for equal pixels."""
    return Observation(f'o{index}', index, index + 1,
                       [OCRCell(0, text, (0.1, 0.2, 0.8, 0.23))],
                       visual_signature=signature)


def count_tokens(text: str) -> int:
    return len(text.split()) + 1


class DummyTokenizer:
    def encode(self, text, **kwargs):
        return list(range(count_tokens(text)))


class EvidenceCompressionTests(unittest.TestCase):
    def test_row_preserves_single_digit_and_its_neighbor(self):
        obs = observation(0, 'Entity')
        obs.cells.append(OCRCell(1, '9', (0.85, 0.2, 0.9, 0.23)))
        blocks = build_layout_blocks(obs)
        self.assertEqual(len(blocks), 1)
        self.assertEqual([c.text for c in blocks[0].rows[0]], ['Entity', '9'])
        result = compress_evidence([obs], [], count_tokens, 100)
        self.assertIn('[b0] Entity 9', result['input_prompt'])
        self.assertEqual(result['selected_pages'][0]['selected_blocks'][0]['text'], 'Entity 9')

    def test_ambiguous_multiline_chain_does_not_merge_whole_page(self):
        obs = observation(0, 'Row0')
        obs.cells = [OCRCell(i, f'Row{i}', (0.1, 0.2 + i * 0.04, 0.7, 0.23 + i * 0.04))
                     for i in range(5)]
        blocks = build_layout_blocks(obs)
        self.assertTrue(all(len(block.rows) <= 2 for block in blocks))
        self.assertGreater(len(blocks), 1)

    def test_empty_first_and_last_observations_are_not_mandatory(self):
        observations = [observation(0, ''), observation(1, 'visible evidence'), observation(2, '')]
        result = compress_evidence(observations, [], count_tokens, 100)
        self.assertEqual([p['source_step'] for p in result['selected_pages']], [2])

    def test_page_count_is_not_capped_at_seven(self):
        observations = [observation(i, f'Unique field {i}') for i in range(12)]
        result = compress_evidence(observations, [], count_tokens, 500)
        self.assertEqual(result['stats']['selected_observations'], 12)

    def test_budget_preserves_whole_blocks_and_original_order(self):
        observations = [observation(i, f'Entity{i} value {i}') for i in range(15)]
        result = compress_evidence(observations, [], count_tokens, 70)
        self.assertLessEqual(count_tokens(result['input_prompt']), 70)
        orders = [p['source_step'] for p in result['selected_pages']]
        self.assertEqual(orders, sorted(orders))
        for page in result['selected_pages']:
            for block in page['selected_blocks']:
                self.assertEqual(block['cell_ids'], [0])

    def test_changed_numbers_are_not_folded(self):
        observations = [observation(i, f'Value {i}', 'same-pixels') for i in range(6)]
        retained, _ = fold_repeated_observations(observations, [])
        self.assertEqual(len(retained), 6)

    def test_identical_ocr_with_one_pixel_change_is_not_folded(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = []
            for i in range(2):
                image = Image.new('RGB', (20, 20), 'white')
                image.putpixel((10, 10), (i, 0, 0))
                path = Path(temp) / f'{i}.png'; image.save(path); paths.append(path)
            observations = [observation(i, 'same OCR') for i in range(2)]
            for obs, path in zip(observations, paths):
                obs.image_path = path
            retained, _ = fold_repeated_observations(observations, [])
            self.assertEqual(len(retained), 2)

    def test_verified_repeat_fold_has_complete_provenance(self):
        observations = [observation(i, 'same content', 'same-pixels') for i in range(6)]
        actions = [ActionEvent(f'a{i}', 'wait', i + 1, before_obs_id=f'o{i}', alignment='explicit')
                   for i in range(6)]
        result = compress_evidence(observations, actions, count_tokens, 200)
        self.assertEqual(result['stats']['after_repeat_folding'], 1)
        self.assertEqual(result['repeat_groups']['o0'], [f'o{i}' for i in range(6)])
        self.assertIn('repeated 6x', result['input_prompt'])

    def test_after_only_action_is_not_grounded_on_after_page(self):
        obs = observation(0, 'After page text')
        action = ActionEvent('a0', 'click', 1, (0.2, 0.21), after_obs_id='o0', alignment='explicit')
        result = compress_evidence([obs], [action], count_tokens, 200)
        self.assertIn('Preceding action: TAP', result['input_prompt'])
        self.assertNotIn('TAP on', result['input_prompt'])

    def test_unknown_timing_action_is_kept_without_claiming_an_outcome(self):
        obs = observation(0, 'visible')
        action = ActionEvent('a0', 'click', 1, observed_at_id='o0')
        result = compress_evidence([obs], [action], count_tokens, 200)
        self.assertIn('timing unknown', result['input_prompt'])
        self.assertNotIn('success', result['input_prompt'])

    def test_without_pixels_no_dedup_claim_is_made(self):
        observations = [observation(i, 'same text') for i in range(8)]
        result = compress_evidence(observations, [], count_tokens, 200)
        self.assertEqual(result['stats']['after_repeat_folding'], 8)
        self.assertEqual(result['repeat_groups'], {})

    def test_distinct_ocr_skips_pixel_decoding(self):
        observations = [observation(i, f'unique value {i}') for i in range(8)]
        for obs in observations:
            obs.image_path = Path('/not_read_for_distinct_ocr.png')
        with patch('evidence_context.Image.open', side_effect=AssertionError('unexpected pixel decode')):
            retained, groups = fold_repeated_observations(observations, [])
        self.assertEqual(len(retained), 8)
        self.assertTrue(all(len(group) == 1 for group in groups.values()))


class EvidenceAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.episode = self.root / 'test/episode'
        self.episode.mkdir(parents=True)
        self.images = self.root / 'images'; self.images.mkdir()
        self.ocr = self.root / 'ocr/episode'; self.ocr.mkdir(parents=True)
        steps = []
        for i in range(4):
            Image.new('RGB', (200, 400), 'white').save(self.images / f'{i}.png')
            steps.append({'step': i + 1, 'screenshot': f'{i}.png',
                          'action': {'action_type': 'click', 'x': 40, 'y': 120,
                                     'text': 'TYPED_SENTINEL'},
                          'assistant_response': 'THINKING_SENTINEL'})
            (self.ocr / f'{i}_res.json').write_text(json.dumps({
                'rec_texts': [f'VISIBLE_{i}', '9'], 'rec_scores': [1.0, 1.0],
                'rec_polys': [[[20, 100], [80, 100], [80, 130], [20, 130]],
                              [[100, 100], [120, 100], [120, 130], [100, 130]]],
            }))
        (self.episode / 'input.json').write_text(json.dumps({'image_root': str(self.images), 'trajectory': steps}))
        (self.episode / 'label.json').write_text(json.dumps({
            'goal': 'GOLD_SENTINEL', 'terminal_status': 'success', 'evaluation_decision': 1,
            'trajectory_id': 'test/episode', 'source_split': 'test',
        }))

    def tearDown(self):
        self.temp.cleanup()

    def test_full_history_and_no_privileged_text(self):
        with contextlib.redirect_stdout(io.StringIO()):
            dataset = OCRTextGUITrajectoryDataset(
                self.root / 'test', self.root / 'ocr', dataset_mode='memgui3k',
                context_mode='evidence', context_tokenizer=DummyTokenizer(),
                context_token_budget=300, max_history_steps=1, top_k=1,
            )
        row = dataset[0]
        for forbidden in ['GOLD_SENTINEL', 'TYPED_SENTINEL', 'THINKING_SENTINEL']:
            self.assertNotIn(forbidden, row['input_prompt'])
        self.assertEqual(row['target_intent'], 'GOLD_SENTINEL')
        self.assertEqual(row['context_compression']['stats']['raw_observations'], 4)
        self.assertIn('9', row['input_prompt'])

    def test_missing_early_ocr_fails_despite_complete_last_step(self):
        (self.ocr / '0_res.json').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'complete-history OCR'):
            load_memgui_evidence(self.episode, self.root / 'ocr')

    def test_index_gap_does_not_create_a_fake_transition(self):
        data = json.loads((self.episode / 'input.json').read_text())
        data['trajectory'][1]['step'] = 8
        (self.episode / 'input.json').write_text(json.dumps(data))
        obs, actions, _ = load_memgui_evidence(self.episode, self.root / 'ocr')
        self.assertIsNone(actions[0].after_obs_id)
        self.assertIsNone(obs[1].previous_id)

    def cached_dataset(self, budget=300):
        with patch.dict(os.environ, {'EVIDENCE_WORKERS': '1', 'EVIDENCE_CACHE': '1'}):
            return OCRTextGUITrajectoryDataset(
                self.root / 'test', self.root / 'ocr', dataset_mode='memgui3k',
                context_mode='evidence', context_tokenizer=DummyTokenizer(),
                context_token_budget=budget,
            )

    def test_warm_cache_skips_compression_and_refreshes_label(self):
        first = self.cached_dataset()
        label_path = self.episode / 'label.json'
        label = json.loads(label_path.read_text())
        label['goal'] = 'NEW_GOLD_SENTINEL'
        label_path.write_text(json.dumps(label))
        with patch('evidence_context.compress_evidence', side_effect=AssertionError('cache miss')):
            second = self.cached_dataset()
        self.assertEqual(second.evidence_preprocessing_stats['cache_hits'], 1)
        self.assertEqual(first[0]['input_prompt'], second[0]['input_prompt'])
        self.assertEqual(second[0]['target_intent'], 'NEW_GOLD_SENTINEL')

    def test_changed_ocr_invalidates_cache(self):
        first = self.cached_dataset()
        path = self.ocr / '0_res.json'
        data = json.loads(path.read_text())
        data['rec_texts'][0] = 'NEW_OBSERVABLE_TEXT'
        path.write_text(json.dumps(data))
        second = self.cached_dataset()
        self.assertEqual(second.evidence_preprocessing_stats['built'], 1)
        self.assertNotEqual(first[0]['input_prompt'], second[0]['input_prompt'])

    def test_missing_ocr_fails_even_with_a_warm_cache(self):
        self.cached_dataset()
        (self.ocr / '0_res.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.cached_dataset()

    def test_changed_pixels_and_token_budget_invalidate_cache(self):
        self.cached_dataset()
        image_path = self.images / '0.png'
        with Image.open(image_path) as image:
            image.putpixel((30, 200), (1, 0, 0))
            image.save(image_path)
        second = self.cached_dataset()
        third = self.cached_dataset(budget=100)
        self.assertEqual(second.evidence_preprocessing_stats['built'], 1)
        self.assertEqual(third.evidence_preprocessing_stats['built'], 1)
        self.assertLessEqual(third[0]['context_compression']['stats']['input_tokens'], 100)

    def test_corrupt_cache_is_rebuilt(self):
        self.cached_dataset()
        cache = next((self.root / 'evidence_cache').glob('*/*.json'))
        cache.write_text('{')
        rebuilt = self.cached_dataset()
        self.assertEqual(rebuilt.evidence_preprocessing_stats['built'], 1)

    def test_relative_ocr_path_reuses_the_same_cache(self):
        self.cached_dataset()
        with patch.dict(os.environ, {'EVIDENCE_WORKERS': '1', 'EVIDENCE_CACHE': '1'}):
            second = OCRTextGUITrajectoryDataset(
                self.root / 'test', os.path.relpath(self.root / 'ocr'),
                dataset_mode='memgui3k', context_mode='evidence',
                context_tokenizer=DummyTokenizer(), context_token_budget=300,
            )
        self.assertEqual(second.evidence_preprocessing_stats['cache_hits'], 1)


if __name__ == '__main__':
    unittest.main()
