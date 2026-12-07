"""Strict checkpoint checks with an explicit, recorded source-code override."""
from copy import deepcopy
import json
import warnings


def _comparable_context(options, context_mode):
    result = deepcopy(options)
    if context_mode == 'action_delta_v3' and isinstance(result, dict):
        font = result.get('font_filter')
        # v3 checkpoints before whole-row filtering used the boolean False.
        # With filtering off, its thresholds and audit-unit label have no effect.
        if font is False or (isinstance(font, dict) and font.get('mode') == 'off'):
            result['font_filter'] = False
            result.pop('font_filter_unit', None)
    return result


def validate_inference_config(training_config, expected, config_path, *,
                              allow_context_implementation_mismatch=False):
    """Return provenance; never exempt behavioral settings from validation."""
    saved = deepcopy(training_config)
    current = deepcopy(expected)
    mode = expected.get('context_mode')
    for config in (saved, current):
        if 'context_options' in config:
            config['context_options'] = _comparable_context(config['context_options'], mode)
    old_options = saved.get('context_options')
    new_options = current.get('context_options')
    override = None
    if isinstance(old_options, dict) and isinstance(new_options, dict):
        old_hash = old_options.get('implementation_sha256')
        new_hash = new_options.get('implementation_sha256')
        if (allow_context_implementation_mismatch and old_hash and new_hash
                and old_hash != new_hash):
            override = {'checkpoint': old_hash, 'inference': new_hash}
            old_options.pop('implementation_sha256')
            new_options.pop('implementation_sha256')
    mismatches = {
        key: {'checkpoint': saved.get(key), 'inference': value}
        for key, value in current.items()
        if key in saved and saved.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f'Inference settings do not match {config_path}: '
            f'{json.dumps(mismatches, ensure_ascii=False, sort_keys=True)}. '
            'Restore checkpoint preprocessing settings. If only implementation_sha256 '
            'differs, verify input compatibility before using '
            '--allow_context_implementation_mismatch.'
        )
    if override:
        warnings.warn(
            'Explicitly allowing context implementation mismatch: '
            f'checkpoint={override["checkpoint"]}, inference={override["inference"]}. '
            'Matching settings alone do not prove identical model inputs.',
            RuntimeWarning, stacklevel=2,
        )
    return {
        'training_config_path': str(config_path),
        'checkpoint_context_options': deepcopy(training_config.get('context_options')),
        'allow_context_implementation_mismatch': allow_context_implementation_mismatch,
        'context_implementation_override': override,
    }
