"""Check the plain baseline's information boundary, ordering, cache and truncation."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from transformers import T5Tokenizer

from concat_context import concatenate
from evidence_context import ActionEvent, Observation, OCRCell
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from t5_training import TokenizedDataset


class DummyTokenizer:
    def encode(self, text, **kwargs):
        return list(range(len(text.split()) + 1))


class ConcatTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.env = patch.dict(os.environ, {'EVIDENCE_WORKERS': '2', 'EVIDENCE_CACHE': '1',
                                           'CONCAT_CACHE_DIR': str(self.root / 'cache')})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.temporary.cleanup()

    def fixture(self, mode):
        split = self.root / mode / 'train'
        episode = split / ('general/GENERAL-1' if mode == 'aitz' else 'episode_1')
        episode.mkdir(parents=True)
        ocr = self.root / mode / 'ocr'
        steps = []
        total = 2 if mode == 'aitz' else 3
        for index in range(total):
            stem = f'{episode.name}_{index}'
            Image.new('RGB', (200, 400), 'white').save(episode / f'{stem}.png')
            cache = ocr / ('general' if mode == 'aitz' else '') / episode.name / f'{stem}_res.json'
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(dict(
                rec_texts=[f'VISIBLE_{index}', 'DUPLICATE', 'DUPLICATE', 'low_score', '9', '12:30'],
                rec_scores=[1, 1, 1, 0.1, 1, 1],
                rec_polys=[[[20, 100], [100, 100], [100, 130], [20, 130]]] * 6,
            )))
            if index < 2:
                steps.append(dict(
                    step_id=index,
                    image_path=f'general/{episode.name}/{stem}.png' if mode == 'aitz' else f'{episode.name}/{stem}.png',
                    instruction='GOLD', cleaned_intent='App; GOLD', step_instruction='PRIVATE_STEP',
                    coat_action_think='PRIVATE_COT', result_action_text='PRIVATE_TYPED',
                    action_type='click' if index == 0 else 'input_text',
                    action_x=50, action_y=120,
                    result_action_type=4 if index == 0 else 3,
                    result_touch_yx=[0.3, 0.25], result_lift_yx=[0.3, 0.25],
                ))
        source = episode / f'{episode.name}.json'
        source.write_text(json.dumps(steps))
        return split, episode, ocr, source

    def build(self, split, ocr, mode, threshold=0.0):
        with contextlib.redirect_stdout(io.StringIO()):
            return OCRTextGUITrajectoryDataset(
                split, ocr, dataset_mode=mode, context_mode='concat',
                context_tokenizer=DummyTokenizer(), context_token_budget=5,
                ocr_thresh=threshold, max_history_steps=1, top_k=1,
            )

    def test_exact_newline_format_and_repetitions(self):
        pages = [Observation('o0', 0, 0, [OCRCell(0, 'B', (0, .8, 1, 1)),
                                         OCRCell(1, 'A', (0, 0, 1, .2)),
                                         OCRCell(2, 'A', (0, 0, 1, .2))]),
                 Observation('o1', 1, 1, [OCRCell(0, 'B', (0, .8, 1, 1))])]
        actions = [ActionEvent('a0', 'click', 0, before_obs_id='o0')]
        result = concatenate(pages, actions, DummyTokenizer(), 2)
        self.assertEqual(result['input_prompt'], 'B\nA\nA\nAction: CLICK\nB')
        self.assertTrue(result['stats']['truncated'])
        # Preprocessing must keep the full source even when it exceeds the limit.
        self.assertEqual(result['stats']['raw_cells'], 4)

    def test_all_pages_and_text_without_label_leakage(self):
        for mode in ('android_control', 'aitz'):
            with self.subTest(mode=mode):
                split, episode, ocr, _ = self.fixture(mode)
                dataset = self.build(split, ocr, mode)
                row = dataset[0]
                prompt = row['input_prompt']
                pages = 2 if mode == 'aitz' else 3
                self.assertEqual(row['target_intent'], 'GOLD')
                self.assertEqual(prompt.count('DUPLICATE'), pages * 2)
                self.assertEqual(prompt.count('low_score'), pages)
                self.assertEqual(prompt.count('12:30'), pages)
                self.assertEqual(prompt.count('Action:'), 2)
                self.assertLess(prompt.index('VISIBLE_0'), prompt.index('Action: CLICK'))
                self.assertLess(prompt.index('Action: CLICK'), prompt.index('VISIBLE_1'))
                self.assertIn('Action: INPUT_TEXT', prompt)
                self.assertNotIn('GOLD', prompt)
                self.assertNotIn('PRIVATE', prompt)
                self.assertFalse(dataset.remove_debug_overlay)
                self.assertTrue(row['context_compression']['stats']['truncated'])
                if mode == 'android_control':
                    self.assertTrue(prompt.endswith('12:30'))  # final screen has no invented action

    def test_cache_reuse_fresh_labels_and_threshold(self):
        split, episode, ocr, source = self.fixture('android_control')
        first = self.build(split, ocr, 'android_control')
        data = json.loads(source.read_text())
        data[0]['cleaned_intent'] = 'App; NEW_GOLD'
        source.write_text(json.dumps(data))
        second = self.build(split, ocr, 'android_control')
        self.assertEqual(second.evidence_preprocessing_stats['cache_hits'], 1)
        self.assertEqual(second[0]['target_intent'], 'NEW_GOLD')
        self.assertEqual(first[0]['input_prompt'], second[0]['input_prompt'])
        third = self.build(split, ocr, 'android_control', 0.8)
        self.assertNotIn('low_score', third[0]['input_prompt'])
        self.assertEqual(third.evidence_preprocessing_stats['built'], 1)
        for cache in (self.root / 'cache').glob('*/*.json'):
            self.assertNotIn('NEW_GOLD', cache.read_text())

    def test_missing_ocr_fails_even_with_cached_prompt(self):
        split, episode, ocr, _ = self.fixture('android_control')
        self.build(split, ocr, 'android_control')
        (ocr / episode.name / f'{episode.name}_0_res.json').unlink()
        with self.assertRaisesRegex(FileNotFoundError, 'complete-history'):
            self.build(split, ocr, 'android_control')

    def test_tokenized_training_uses_same_left_truncation_as_inference(self):
        model = Path(__file__).resolve().parents[3] / 'LLM/flan-t5-base'
        tokenizer = T5Tokenizer.from_pretrained(str(model), local_files_only=True)
        tokenizer.truncation_side = 'left'
        source = '\n'.join(f'Page {index} repeated content\nAction: CLICK' for index in range(100))
        row = dict(input_prompt=source, target_intent='Open a page', traj_path='fixture')
        tokens = TokenizedDataset([row], tokenizer, 24, 16)[0]['input_ids']
        full = tokenizer.encode(source)
        expected = full[:-1][-23:] + [tokenizer.eos_token_id]
        self.assertEqual(tokens, expected)
        self.assertEqual(tokens, tokenizer(source, truncation=True, max_length=24)['input_ids'])


if __name__ == '__main__':
    unittest.main()
