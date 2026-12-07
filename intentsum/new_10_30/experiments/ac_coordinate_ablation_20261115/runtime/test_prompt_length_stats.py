"""Length reports count selected prompts before model truncation."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from torch.utils.data import Subset

from prompt_length_stats import (
    collect_prompt_length_stats, load_prompt_length_stats, save_prompt_length_stats,
)


class PromptLengthStatsTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = SimpleNamespace(truncation_side='left', encode=Mock())

    def rows(self, lengths):
        return [dict(input_prompt='cached prompt', traj_path=f'episode-{index}',
                     context_compression=dict(stats=dict(input_tokens=length)))
                for index, length in enumerate(lengths)]

    def test_cached_lengths_count_only_strictly_exceeding_the_current_limit(self):
        self.tokenizer.encode.side_effect = AssertionError('Cached lengths must not be tokenized again')
        stats = collect_prompt_length_stats(self.rows([4095, 4096, 4097]), self.tokenizer, 4096)
        self.assertEqual(stats['sample_count'], 3)
        self.assertEqual(stats['over_limit_count'], 1)
        self.assertAlmostEqual(stats['over_limit_percent'], 100/3)
        self.assertEqual(stats['mean_prompt_tokens'], 4096)
        self.assertEqual(stats['max_prompt_tokens'], 4097)
        self.assertEqual(stats['discarded_tokens'], 1)
        self.assertEqual(stats['total_model_input_tokens'], 4095+4096+4096)
        self.assertEqual(stats['over_limit_samples'], [dict(traj_path='episode-2', prompt_tokens=4097,
                                                          discarded_tokens=1)])
        self.assertEqual(stats['cached_length_count'], 3)
        self.assertEqual(stats['encoded_length_count'], 0)
        self.tokenizer.encode.assert_not_called()

    def test_subset_report_excludes_unselected_episodes(self):
        dataset = Subset(self.rows([9800, 1024, 4096]), [1, 2])
        stats = collect_prompt_length_stats(dataset, self.tokenizer, 4096)
        self.assertEqual(stats['sample_count'], 2)
        self.assertEqual(stats['over_limit_count'], 0)
        self.assertEqual(stats['max_prompt_tokens'], 4096)
        self.assertEqual(stats['over_limit_samples'], [])

    def test_uncached_length_includes_special_tokens_without_truncation(self):
        self.tokenizer.encode.return_value = [10, 20, 30, 1]
        stats = collect_prompt_length_stats([dict(input_prompt='Raw prompt', traj_path='raw')],
                                            self.tokenizer, 3)
        self.tokenizer.encode.assert_called_once_with('Raw prompt', add_special_tokens=True, verbose=False)
        self.assertEqual(stats['max_prompt_tokens'], 4)
        self.assertEqual(stats['over_limit_count'], 1)
        self.assertEqual(stats['encoded_length_count'], 1)

    def test_empty_dataset_is_reported_without_division_by_zero(self):
        stats = collect_prompt_length_stats([], self.tokenizer, 4096)
        self.assertEqual(stats['sample_count'], 0)
        self.assertEqual(stats['over_limit_percent'], 0)
        self.assertEqual(stats['max_prompt_tokens'], 0)
        self.assertEqual(stats['percentiles']['p99'], 0)

    def test_saved_report_preserves_split_names_and_measurement_definition(self):
        stats = collect_prompt_length_stats(self.rows([5000]), self.tokenizer, 4096)
        with tempfile.TemporaryDirectory() as directory:
            save_prompt_length_stats(directory, dict(train=stats, validation=stats))
            payload = json.loads((Path(directory)/'prompt_length_stats.json').read_text())
            self.assertTrue(payload['includes_special_tokens'])
            self.assertFalse(payload['includes_padding'])
            self.assertTrue(payload['measured_before_truncation'])
            self.assertEqual(load_prompt_length_stats(directory), dict(train=stats, validation=stats))


if __name__ == '__main__':
    unittest.main()
