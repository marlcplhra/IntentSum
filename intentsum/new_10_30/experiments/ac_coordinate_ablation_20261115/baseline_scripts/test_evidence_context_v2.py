"""Regression tests for the parallel evidence_v2 context path."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from evidence_context import ActionEvent, Observation, OCRCell
from evidence_context_v2 import (
    VERSION, compress_evidence, detect_keyboard_blocks, table_supported_cells, target_block,
)
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset


def count_tokens(text: str) -> int:
    return len(text.split()) + 1


class DummyTokenizer:
    def encode(self, text, **kwargs):
        return list(range(count_tokens(text)))


def cell(index, text, x1, y1, x2, y2):
    return OCRCell(index, text, (x1, y1, x2, y2))


class EvidenceV2CompressionTests(unittest.TestCase):
    def test_keyboard_grid_is_suppressed_but_query_survives(self):
        cells = [cell(0, 'Search oats', 0.08, 0.08, 0.55, 0.12)]
        index = 1
        for row_index, values in enumerate(['123456789', 'qwertyuip', 'asdfghjkl']):
            y = 0.64 + row_index * 0.08
            for column, value in enumerate(values):
                x = 0.03 + column * 0.1
                cells.append(cell(index, value, x, y, x + 0.05, y + 0.03))
                index += 1
        observation = Observation('o0', 0, 1, cells, visual_signature='pixels')
        result = compress_evidence([observation], [], count_tokens, 200)
        self.assertEqual(result['version'], VERSION)
        self.assertIn('Search oats', result['input_prompt'])
        self.assertNotIn('q | w | e', result['input_prompt'])
        self.assertGreater(result['stats']['keyboard_blocks_suppressed'], 0)

    def test_clicked_single_letter_is_preserved(self):
        observation = Observation(
            'o0', 0, 1, [cell(0, 'L', 0.35, 0.4, 0.42, 0.45)], visual_signature='pixels',
        )
        action = ActionEvent(
            'a0', 'click', 1, (0.39, 0.425), before_obs_id='o0', alignment='explicit',
        )
        result = compress_evidence([observation], [action], count_tokens, 100)
        self.assertIn('[b0] L', result['input_prompt'])
        self.assertIn('Action: TAP on [b0]', result['input_prompt'])
        self.assertGreater(result['stats']['short_cells_protected'], 0)

    def test_aligned_table_protects_single_letter_header(self):
        observation = Observation('o0', 0, 1, [
            cell(0, 'Team', 0.05, 0.2, 0.2, 0.23),
            cell(1, 'P', 0.45, 0.2, 0.49, 0.23),
            cell(2, 'W', 0.65, 0.2, 0.69, 0.23),
            cell(3, 'Arsenal', 0.05, 0.26, 0.2, 0.29),
            cell(4, '9', 0.45, 0.26, 0.49, 0.29),
            cell(5, '7', 0.65, 0.26, 0.69, 0.29),
        ], visual_signature='pixels')
        result = compress_evidence([observation], [], count_tokens, 150)
        self.assertIn('Team | P | W', result['input_prompt'])
        self.assertGreaterEqual(result['stats']['table_cells_protected'], 6)

    def test_status_glyph_is_removed_without_cropping_title(self):
        observation = Observation('o0', 0, 1, [
            cell(0, '4', 0.9, 0.005, 0.93, 0.02),
            cell(1, 'Settings', 0.1, 0.01, 0.4, 0.035),
        ], visual_signature='pixels')
        result = compress_evidence([observation], [], count_tokens, 100)
        self.assertIn('Settings', result['input_prompt'])
        self.assertNotIn('[b1] 4', result['input_prompt'])

    def test_nearby_action_recovers_displaced_ocr_box(self):
        observation = Observation(
            'o0', 0, 1, [cell(0, 'Checkout', 0.4, 0.4, 0.6, 0.44)], visual_signature='pixels',
        )
        blocks = __import__('evidence_context').build_layout_blocks(observation)
        action = ActionEvent('a0', 'click', 1, (0.62, 0.42), alignment='explicit')
        self.assertEqual(target_block(action, blocks).text, 'Checkout')

    def test_trace_end_is_explicit_for_every_trajectory(self):
        observation = Observation(
            'o0', 0, 1, [cell(0, 'Saved successfully', 0.1, 0.2, 0.8, 0.24)],
            visual_signature='pixels',
        )
        result = compress_evidence([observation], [], count_tokens, 100)
        self.assertIn('Action: TRACE_END', result['input_prompt'])
        self.assertTrue(result['stats']['trace_end_selected'])


class EvidenceV2AdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.episode = self.root / 'test/episode'
        self.episode.mkdir(parents=True)
        self.images = self.root / 'images'
        self.images.mkdir()
        self.ocr = self.root / 'ocr/episode'
        self.ocr.mkdir(parents=True)
        steps = []
        for index in range(2):
            Image.new('RGB', (200, 400), 'white').save(self.images / f'{index}.png')
            steps.append({
                'step': index + 1, 'screenshot': f'{index}.png',
                'action': {'action_type': 'click', 'x': 40, 'y': 120},
            })
            (self.ocr / f'{index}_res.json').write_text(json.dumps({
                'rec_texts': [f'VISIBLE_{index}'], 'rec_scores': [1.0],
                'rec_polys': [[[20, 100], [100, 100], [100, 130], [20, 130]]],
            }))
        (self.episode / 'input.json').write_text(json.dumps({
            'image_root': str(self.images), 'trajectory': steps,
        }))
        (self.episode / 'label.json').write_text(json.dumps({
            'goal': 'GOLD', 'terminal_status': 'success', 'evaluation_decision': 1,
            'trajectory_id': 'test/episode', 'source_split': 'test',
        }))

    def tearDown(self):
        self.temp.cleanup()

    def test_v2_uses_an_independent_cache_and_keeps_v1_available(self):
        environment = {'EVIDENCE_WORKERS': '1', 'EVIDENCE_CACHE': '1'}
        with patch.dict(os.environ, environment), contextlib.redirect_stdout(io.StringIO()):
            v2 = OCRTextGUITrajectoryDataset(
                self.root / 'test', self.root / 'ocr', dataset_mode='memgui3k',
                context_mode='evidence_v2', context_tokenizer=DummyTokenizer(),
                context_token_budget=200,
            )
            v1 = OCRTextGUITrajectoryDataset(
                self.root / 'test', self.root / 'ocr', dataset_mode='memgui3k',
                context_mode='evidence', context_tokenizer=DummyTokenizer(),
                context_token_budget=200,
            )
        self.assertEqual(v2[0]['context_compression']['version'], 'evidence_v2')
        self.assertEqual(v1[0]['context_compression']['version'], 'evidence_v1_ocr960_space_nokbd')
        self.assertTrue((self.root / 'evidence_cache_v2').is_dir())
        self.assertTrue((self.root / 'evidence_cache').is_dir())


if __name__ == '__main__':
    unittest.main()
