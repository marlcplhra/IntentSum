"""Ablation variants supported by the shared training and inference pipeline."""
from importlib import import_module

ABLATION_MODES = (
    'action_delta_v3_layout_type',
    'action_delta_v3_modules',
    'action_delta_v3_xy_type',
)


def context_module(mode):
    if mode not in ABLATION_MODES:
        raise ValueError(f'Unknown ablation context: {mode}')
    return import_module(f'{mode}_context')


def cache_builder(mode):
    if mode not in ABLATION_MODES:
        raise ValueError(f'Unknown ablation context: {mode}')
    return import_module(f'{mode}_cache').build_evidence_records
