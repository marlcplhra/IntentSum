"""Recovery must not silently switch preprocessing for existing checkpoints."""
from copy import deepcopy
import unittest

from inference_compatibility import validate_inference_config


class InferenceCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(dataset='memgui3k', max_source_length=4096,
                          max_target_length=500, ocr_thresh=.8,
                          context_mode='action_delta_v3', context_options={
                              'implementation_sha256': 'old', 'font_filter': False,
                              'protected_prefix': 'instruction', 'newline_token': '\n',
                              'truncation_policy': 'preserve_prefix_keep_tail'})
        self.current = deepcopy(self.saved)
        self.current['context_options'].update(
            implementation_sha256='new',
            font_filter=dict(mode='off', alpha=.7, min_reference_lines=3),
            font_filter_unit='whole_row_after_screen_diff')

    def check(self, allow=False):
        return validate_inference_config(
            self.saved, self.current, 'training_config.json',
            allow_context_implementation_mismatch=allow)

    def test_same_configuration_needs_no_override(self):
        self.current = deepcopy(self.saved)
        self.assertIsNone(self.check()['context_implementation_override'])

    def test_hash_mismatch_remains_strict_by_default(self):
        with self.assertRaisesRegex(ValueError, 'implementation_sha256'):
            self.check()

    def test_explicit_override_preserves_provenance_and_inputs(self):
        before = deepcopy((self.saved, self.current))
        with self.assertWarns(RuntimeWarning):
            report = self.check(True)
        self.assertEqual(report['context_implementation_override'],
                         dict(checkpoint='old', inference='new'))
        self.assertEqual(report['checkpoint_context_options'], self.saved['context_options'])
        self.assertEqual((self.saved, self.current), before)

    def test_off_representation_is_compatible_without_hash_override(self):
        self.current['context_options']['implementation_sha256'] = 'old'
        self.assertIsNone(self.check()['context_implementation_override'])

    def test_override_rejects_enabled_font_filter(self):
        for mode in ('over_budget', 'all'):
            with self.subTest(mode=mode):
                self.current['context_options']['font_filter']['mode'] = mode
                with self.assertRaisesRegex(ValueError, 'font_filter'):
                    self.check(True)

    def test_override_rejects_behavioral_changes(self):
        for key, value in (('max_source_length', 2048), ('max_target_length', 64),
                           ('ocr_thresh', .9), ('dataset', 'aitz')):
            with self.subTest(key=key):
                previous = self.current[key]
                self.current[key] = value
                with self.assertRaisesRegex(ValueError, key):
                    self.check(True)
                self.current[key] = previous
        for key in ('protected_prefix', 'newline_token', 'truncation_policy'):
            with self.subTest(key=key):
                previous = self.current['context_options'][key]
                self.current['context_options'][key] = 'different'
                with self.assertRaisesRegex(ValueError, key):
                    self.check(True)
                self.current['context_options'][key] = previous

    def test_unknown_new_setting_is_not_ignored(self):
        self.current['context_options']['new_filter'] = True
        with self.assertRaisesRegex(ValueError, 'new_filter'):
            self.check(True)

    def test_missing_hash_is_not_treated_as_a_known_override(self):
        del self.saved['context_options']['implementation_sha256']
        with self.assertRaisesRegex(ValueError, 'implementation_sha256'):
            self.check(True)


if __name__ == '__main__':
    unittest.main()
