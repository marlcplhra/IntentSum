"""Reuse v4 clean prompt caches. Random augmentation never enters a disk cache."""
from action_delta_v4_cache import build_evidence_records as build_v4


def build_evidence_records(*args, **kwargs):
    rows, stats = build_v4(*args, **kwargs)
    # Preserve the exact clean text and provenance. Only the training wrapper augments it.
    rows = [dict(row, context_compression=dict(row['context_compression'],
                                              version='action_delta_v5')) for row in rows]
    return rows, dict(stats, clean_context_version='action_delta_v4', augmentation_cached=False)
