"""Regression tests for transition-centric evidence_v3 and factored targets."""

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
from evidence_context_v3 import VERSION, compress_evidence
from intent_schema_v3 import (
    SCHEMA_VERSION, factor_intent, format_structured_target, parse_structured_prediction,
)
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset, text_collate_fn


def count_tokens(text: str) -> int:
    return len(text.split()) + 1


class DummyTokenizer:
    def encode(self, text, **kwargs):
        return list(range(count_tokens(text)))


def cell(index, text, x1, y1, x2, y2):
    return OCRCell(index, text, (x1, y1, x2, y2))


class EvidenceV3CompressionTests(unittest.TestCase):
    def test_transition_records_changed_controls_and_terminal_state(self):
        before = Observation('o0', 0, 0, [
            cell(0, 'Timer 10:00', 0.1, 0.2, 0.45, 0.25),
            cell(1, 'PAUSE', 0.6, 0.7, 0.82, 0.76),
        ], visual_signature='before')
        after = Observation('o1', 1, 1, [
            cell(0, 'Timer 09:59', 0.1, 0.2, 0.45, 0.25),
            cell(1, 'START', 0.6, 0.7, 0.82, 0.76),
        ], visual_signature='after', previous_id='o0')
        action = ActionEvent(
            'a0', 'click', 0, (0.7, 0.73), before_obs_id='o0',
            after_obs_id='o1', alignment='explicit',
        )
        result = compress_evidence([before, after], [action], count_tokens, 200)
        self.assertEqual(result['version'], VERSION)
        self.assertIn('ACTION: TAP', result['input_prompt'])
        self.assertIn('CHANGED: PAUSE -> START', result['input_prompt'])
        self.assertIn('CHANGED: Timer 10:00 -> Timer 09:59', result['input_prompt'])
        self.assertIn('TRACE_END', result['input_prompt'])
        self.assertTrue(result['stats']['trace_end_selected'])
        self.assertLessEqual(result['stats']['input_tokens'], 200)

    def test_disappeared_object_survives_icon_only_action(self):
        before = Observation(
            'o0', 0, 0, [cell(0, 'Shopping List reminder', 0.1, 0.3, 0.7, 0.36)],
            visual_signature='before',
        )
        after = Observation('o1', 1, 1, [], visual_signature='after', previous_id='o0')
        action = ActionEvent(
            'a0', 'click', 0, (0.05, 0.33), before_obs_id='o0',
            after_obs_id='o1', alignment='explicit',
        )
        result = compress_evidence([before, after], [action], count_tokens, 120)
        self.assertIn('AFTER_DISAPPEARED: Shopping List reminder', result['input_prompt'])
        self.assertIn('confidence=', result['input_prompt'])

    def test_long_trace_uses_compact_skeleton_without_dropping_actions(self):
        actions = [
            ActionEvent(
                f'a{index}', 'click', index, None, before_obs_id=None,
                after_obs_id=None, alignment='unknown',
            )
            for index in range(91)
        ]
        result = compress_evidence([], actions, count_tokens, 600)
        self.assertEqual(result['stats']['transition_skeleton_style'], 'compact')
        self.assertEqual(result['stats']['candidate_events'], 91)
        self.assertEqual(result['stats']['selected_events'], 91)
        self.assertIn('E0@0 ACTION=TAP target=-', result['input_prompt'])
        self.assertIn('E90@90 ACTION=TAP target=-', result['input_prompt'])
        self.assertIn('TRACE_END', result['input_prompt'])
        self.assertLessEqual(result['stats']['input_tokens'], 600)


class IntentSchemaV3Tests(unittest.TestCase):
    def test_factored_target_emphasizes_operation_and_multiple_scope(self):
        intent = 'Add headphones and earphones to the cart.'
        fields = factor_intent(intent)
        self.assertEqual(fields['operation'], 'add')
        self.assertEqual(fields['scope'], 'multiple')
        target = format_structured_target(intent)
        parsed, generated = parse_structured_prediction(target)
        self.assertEqual(parsed, intent)
        self.assertEqual(generated['operation'], 'add')

    def test_parser_reconstructs_early_generation_without_intent_field(self):
        parsed, fields = parse_structured_prediction(
            'OPERATION=pause SCOPE=single DETAILS=the current timer'
        )
        self.assertEqual(parsed, 'pause the current timer')
        self.assertEqual(fields['scope'], 'single')


class EvidenceV3AdapterTests(unittest.TestCase):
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
        for index, text in enumerate(('PAUSE', 'START')):
            Image.new('RGB', (200, 400), 'white').save(self.images / f'{index}.png')
            steps.append({
                'step': index + 1, 'screenshot': f'{index}.png',
                'action': {'action_type': 'click', 'x': 40, 'y': 120},
            })
            (self.ocr / f'{index}_res.json').write_text(json.dumps({
                'rec_texts': [text], 'rec_scores': [1.0],
                'rec_polys': [[[20, 100], [100, 100], [100, 130], [20, 130]]],
            }))
        (self.episode / 'input.json').write_text(json.dumps({
            'image_root': str(self.images), 'trajectory': steps,
        }))
        (self.episode / 'label.json').write_text(json.dumps({
            'goal': 'Pause the timer.', 'terminal_status': 'success',
            'evaluation_decision': 1, 'trajectory_id': 'test/episode',
            'source_split': 'test',
        }))

    def tearDown(self):
        self.temp.cleanup()

    def test_v3_cache_and_targets_are_independent(self):
        environment = {'EVIDENCE_WORKERS': '1', 'EVIDENCE_CACHE': '1'}
        with patch.dict(os.environ, environment), contextlib.redirect_stdout(io.StringIO()):
            dataset = OCRTextGUITrajectoryDataset(
                self.root / 'test', self.root / 'ocr', dataset_mode='memgui3k',
                context_mode='evidence_v3', context_tokenizer=DummyTokenizer(),
                context_token_budget=200,
            )
        row = dataset[0]
        self.assertEqual(row['context_compression']['version'], 'evidence_v3')
        self.assertEqual(row['gold_intent'], 'Pause the timer.')
        self.assertEqual(row['target_schema'], SCHEMA_VERSION)
        self.assertTrue(row['target_intent'].startswith('OPERATION=pause'))
        batch = text_collate_fn([row])
        self.assertEqual(batch['gold_targets'], ['Pause the timer.'])
        self.assertTrue((self.root / 'evidence_cache_v3').is_dir())


if __name__ == '__main__':
    unittest.main()
