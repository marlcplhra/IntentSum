"""Adapter checks for AitZ and AndroidControl evidence-context inputs."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset


class DummyTokenizer:
    def encode(self, text, **kwargs):
        return list(range(len(text.split()) + 1))


def write_ocr(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        'rec_texts': [text, '9'],
        'rec_scores': [1.0, 1.0],
        'rec_polys': [
            [[20, 100], [100, 100], [100, 130], [20, 130]],
            [[110, 100], [125, 100], [125, 130], [110, 130]],
        ],
    }), encoding='utf-8')


class BenchmarkEvidenceAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def build(self, original: Path, ocr: Path, mode: str):
        with patch.dict(os.environ, {'EVIDENCE_WORKERS': '1', 'EVIDENCE_CACHE': '0'}):
            with contextlib.redirect_stdout(io.StringIO()):
                return OCRTextGUITrajectoryDataset(
                    original, ocr, dataset_mode=mode, context_mode='evidence',
                    context_tokenizer=DummyTokenizer(), context_token_budget=300,
                    max_history_steps=1, top_k=1,
                )

    def test_aitz_uses_full_history_without_private_fields_or_typed_text(self):
        split = self.root / 'aitz/train'
        episode = split / 'general/GENERAL-1'
        episode.mkdir(parents=True)
        ocr = self.root / 'aitz_ocr/train'
        steps = []
        for index, action in enumerate((4, 3, 10)):
            name = f'GENERAL-1_{index}.png'
            Image.new('RGB', (200, 400), (255 - index, 255, 255)).save(episode / name)
            write_ocr(ocr / 'general/GENERAL-1' / f'GENERAL-1_{index}_res.json', f'VISIBLE_{index}')
            steps.append({
                'step_id': index, 'instruction': 'GOLD_AITZ',
                'image_path': f'general/GENERAL-1/{name}',
                'result_action_type': action,
                'result_touch_yx': [0.3, 0.2] if action == 4 else [-1, -1],
                'result_lift_yx': [0.3, 0.2] if action == 4 else [-1, -1],
                'result_action_text': 'TYPED_SECRET',
                'coat_action_think': 'COT_SECRET',
            })
        (episode / 'GENERAL-1.json').write_text(json.dumps(steps), encoding='utf-8')

        row = self.build(split, ocr, 'aitz')[0]
        self.assertEqual(row['target_intent'], 'GOLD_AITZ')
        self.assertEqual(row['context_compression']['stats']['raw_observations'], 3)
        self.assertIn('VISIBLE_0', row['input_prompt'])
        self.assertIn('VISIBLE_2', row['input_prompt'])
        self.assertIn('9', row['input_prompt'])
        self.assertIn('Action: TYPE', row['input_prompt'])
        self.assertNotIn('GOLD_AITZ', row['input_prompt'])
        self.assertNotIn('TYPED_SECRET', row['input_prompt'])
        self.assertNotIn('COT_SECRET', row['input_prompt'])

    def test_android_control_adds_final_screen_and_uses_cleaned_goal(self):
        split = self.root / 'control/train'
        episode = split / 'episode_1'
        episode.mkdir(parents=True)
        ocr = self.root / 'control_ocr/train'
        steps = []
        for index, action in enumerate(('open_app', 'click')):
            name = f'episode_1_{index}.png'
            Image.new('RGB', (200, 400), (255, 255 - index, 255)).save(episode / name)
            write_ocr(ocr / 'episode_1' / f'episode_1_{index}_res.json', f'BEFORE_{index}')
            steps.append({
                'episode_id': 1, 'step_id': index,
                'instruction': 'PRIVATE_ORIGINAL_GOAL',
                'step_instruction': 'PRIVATE_STEP_GOAL',
                'cleaned_intent': 'Example App; GOLD_CONTROL',
                'image_path': f'episode_1/{name}', 'action_type': action,
                'action_x': 50 if action == 'click' else None,
                'action_y': 120 if action == 'click' else None,
            })
        final = episode / 'episode_1_2.png'
        Image.new('RGB', (200, 400), (255, 253, 255)).save(final)
        write_ocr(ocr / 'episode_1/episode_1_2_res.json', 'FINAL_STATE')
        (episode / 'episode_1.json').write_text(json.dumps(steps), encoding='utf-8')

        row = self.build(split, ocr, 'android_control')[0]
        self.assertEqual(row['target_intent'], 'GOLD_CONTROL')
        self.assertEqual(row['context_compression']['stats']['raw_observations'], 3)
        self.assertIn('FINAL_STATE', row['input_prompt'])
        self.assertIn('Action: OPEN_APP', row['input_prompt'])
        self.assertIn('Action: TAP', row['input_prompt'])
        self.assertNotIn('PRIVATE_ORIGINAL_GOAL', row['input_prompt'])
        self.assertNotIn('PRIVATE_STEP_GOAL', row['input_prompt'])
        self.assertNotIn('GOLD_CONTROL', row['input_prompt'])

    def test_android_control_requires_every_ocr_file(self):
        split = self.root / 'control/train'
        episode = split / 'episode_2'
        episode.mkdir(parents=True)
        for index in range(2):
            Image.new('RGB', (200, 400), 'white').save(episode / f'episode_2_{index}.png')
        (episode / 'episode_2.json').write_text(json.dumps([{
            'step_id': 0, 'cleaned_intent': 'App; Goal',
            'image_path': 'episode_2/episode_2_0.png', 'action_type': 'wait',
        }]), encoding='utf-8')
        ocr = self.root / 'control_ocr/train'
        write_ocr(ocr / 'episode_2/episode_2_1_res.json', 'FINAL_ONLY')
        with self.assertRaisesRegex(FileNotFoundError, 'complete-history'):
            self.build(split, ocr, 'android_control')


if __name__ == '__main__':
    unittest.main()
