"""CPU tests for preserving observable evidence during context preprocessing."""

import unittest

from gui_context import (
    compress_repeated_blocks, filter_pointer_overlay, group_ocr_rows,
    pointer_overlay_indices, select_history,
)


def frame(number: int, text: str, action: str = 'input_text') -> dict:
    """Create a visible field state without any typed-string or goal metadata."""
    return {
        'source_step': number, 'positions': [[0.2, 0.1, 0.23, 0.8]],
        'texts': [text], 'action': {'action_type': action}, 'anchor': (0.21, 0.3),
    }


class GUIContextTests(unittest.TestCase):
    def test_pointer_strip_removed_at_variable_height_and_ui_preserved(self):
        for top in (0.0, 0.04, 0.10):
            positions = [[top, i / 5, top + 0.01, (i + 1) / 5] for i in range(4)]
            positions.extend([[0.3, 0.1, 0.32, 0.5], [0.4, 0.1, 0.42, 0.5]])
            texts = ['P:0 / 1', 'ldY: 0.0', '[Prs:0.0', 'unrecognized fragment',
                     'Size: 10', 'Arsenal']
            clean_positions, clean_texts = filter_pointer_overlay(positions, texts)
            self.assertEqual(clean_texts, ['Size: 10', 'Arsenal'])
            self.assertEqual(clean_positions, positions[-2:])

    def test_isolated_product_size_and_fields_outside_top_are_kept(self):
        self.assertEqual(pointer_overlay_indices([[0.04, 0, 0.05, 0.2]], ['Size: 10']), set())
        boxes = [[0.5, i / 3, 0.52, (i + 1) / 3] for i in range(3)]
        self.assertEqual(pointer_overlay_indices(boxes, ['P:0/1', 'dX:0', 'dY:0']), set())

    def test_table_rows_keep_entity_value_associations_and_single_digits(self):
        boxes = [[0.2, 0.1, 0.22, 0.4], [0.201, 0.6, 0.221, 0.8],
                 [0.3, 0.1, 0.32, 0.4], [0.301, 0.6, 0.321, 0.8]]
        self.assertEqual(group_ocr_rows(boxes, ['Arsenal', '9', 'Chelsea', '8']), [[0, 1], [2, 3]])

    def test_repeated_typing_cycle_preserves_ends_and_provenance(self):
        frames = [frame(i, 'same query', 'click' if i % 2 else 'input_text')
                  for i in range(1, 13)]
        compressed = compress_repeated_blocks(frames)
        self.assertEqual([f['source_step'] for f in compressed], [1, 2, 11, 12])
        self.assertEqual(compressed[0]['repeat_count'], 6)
        self.assertEqual(compressed[0]['repeated_source_steps'], [1, 3, 5, 7, 9, 11])
        self.assertNotIn('repeat_count', frames[0])

    def test_one_digit_value_changes_never_folded(self):
        frames = [frame(i, f'Price: {i}') for i in range(1, 9)]
        self.assertEqual(len(compress_repeated_blocks(frames)), 8)

    def test_clicks_on_distinct_fields_are_preserved(self):
        frames = [frame(i, 'same form', 'click') for i in range(1, 7)]
        for i, item in enumerate(frames):
            item['anchor'] = (0.1 * i, 0.3)
        self.assertEqual(len(compress_repeated_blocks(frames)), 6)

    def test_coverage_keeps_initial_query_terminal_and_middle_comparison(self):
        frames = [frame(1, 'Amazon search query', 'click')]
        frames.extend(frame(i, 'Price 99 | Price 50', 'click') for i in range(2, 6))
        frames.extend(frame(i, 'Joplin note', 'input_text') for i in range(6, 12))
        frames.append(frame(12, 'Joplin saved', 'status'))
        selected = select_history(frames, 4, 'coverage')
        steps = [f['source_step'] for f in selected]
        self.assertEqual(steps, sorted(steps))
        self.assertEqual(steps[0], 1)
        self.assertEqual(steps[-1], 12)
        self.assertTrue(any('Price' in f['texts'][0] for f in selected))

    def test_private_fields_do_not_influence_selection(self):
        frames = [frame(i, f'Visible page {i}') for i in range(1, 12)]
        before = select_history(frames, 4, 'coverage')
        for item in frames:
            item.update(goal='GOLD_SENTINEL', assistant_response='THINKING_SENTINEL',
                        text='TYPED_SENTINEL', is_reasonable=False)
        after = select_history(frames, 4, 'coverage')
        self.assertEqual([f['source_step'] for f in before], [f['source_step'] for f in after])


if __name__ == '__main__':
    unittest.main()
