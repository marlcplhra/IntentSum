"""Check whole-row packing and exact budget guards independently of a model."""

import unittest

from audit_memgui_context import build_candidate
from gui_context import group_ocr_rows


def sample_frame() -> dict:
    """Give each entity a separate numeric value in the same visible row."""
    positions, texts = [], []
    for number in range(12):
        top = 0.15 + number * 0.05
        positions.extend([[top, 0.1, top + 0.02, 0.4],
                          [top, 0.6, top + 0.02, 0.8]])
        texts.extend([f'Product {number}', f'Price {number * 100}'])
    return {'source_step': 1, 'positions': positions, 'texts': texts,
            'action': {'action_type': 'click'}, 'anchor': (0.36, 0.2),
            'width': 1080, 'height': 2340}


class ContextBudgetTests(unittest.TestCase):
    def test_all_row_candidates_fit_budget_without_partial_rows(self):
        frames = [sample_frame(), sample_frame()]
        count = lambda text: len(text.split()) + 1
        for strategy in ['rows', 'ratio', 'capacity']:
            with self.subTest(strategy=strategy):
                prompt, selected = build_candidate(frames, strategy, 10, 0.35, count, 100)
                self.assertLessEqual(count(prompt), 100)
                self.assertTrue(any(selected))
                for frame, ids in zip(frames, selected):
                    for row in group_ocr_rows(frame['positions'], frame['texts']):
                        self.assertTrue(not ids.intersection(row) or set(row).issubset(ids))

    def test_empty_screen_still_preserves_action(self):
        frame = {**sample_frame(), 'texts': [], 'positions': []}
        prompt, selected = build_candidate([frame], 'capacity', 10, 0.35, len, 200)
        self.assertIn('Action: TAP', prompt)
        self.assertEqual(selected, [set()])

    def test_action_skeleton_cannot_be_silently_truncated(self):
        with self.assertRaisesRegex(ValueError, 'action skeleton'):
            build_candidate([sample_frame()], 'capacity', 10, 0.35, len, 10)


if __name__ == '__main__':
    unittest.main()
