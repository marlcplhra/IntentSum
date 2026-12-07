"""Restore raw OCR geometry for action_delta without expanding observable input."""

import json
import math
import re
from dataclasses import replace
from pathlib import Path

from action_delta_context import Cell, polygon_height
from evidence_data import evidence_episode_identity_inputs, load_evidence


def load_action_delta(episode, ocr_root, dataset_mode, ocr_thresh=0.8, remove_debug_overlay=True):
    observations, actions, label = load_evidence(
        Path(episode), Path(ocr_root), dataset_mode, ocr_thresh, remove_debug_overlay,
        filter_keyboard=True,
    )
    fingerprint, sources, _ = evidence_episode_identity_inputs(Path(episode), Path(ocr_root), dataset_mode)
    for obs, cache in zip(observations, sources[1::2]):
        raw = json.loads(cache.read_text(encoding='utf-8'))
        cells = []
        for cell in obs.cells:
            polygon = tuple((float(x) / obs.width, float(y) / obs.height)
                            for x, y in raw['rec_polys'][cell.id])
            # A narrow clock at the very top is fixed phone status, not task text.
            if (cell.bbox[3] <= 0.055 and cell.bbox[2] - cell.bbox[0] <= 0.25
                    and re.fullmatch(r'\s*\d{1,2}[:·]\d{2}\s*(?:[aApP][mM])?\s*', cell.text)):
                continue
            cells.append(Cell(cell.id, cell.text, cell.bbox, cell.confidence, polygon,
                              polygon_height(polygon, obs.width, obs.height)))
        obs.cells = cells

    # Existing adapters inherit TYPE anchors eagerly.  Restore only native
    # coordinates here; the new engine validates and clears inherited focus.
    raw_steps = fingerprint.get('trajectory', fingerprint.get('observable_steps', []))
    for index, action in enumerate(actions):
        if action.action_type != 'input_text':
            continue
        step = raw_steps[index]
        point = None
        if dataset_mode == 'memgui3k':
            raw_action = step['action']
            x, y = raw_action.get('x'), raw_action.get('y')
            if x is not None and y is not None:
                point = float(x) / observations[index].width, float(y) / observations[index].height
        elif dataset_mode == 'android_control':
            x, y = step.get('action_x'), step.get('action_y')
            if x is not None and y is not None:
                point = float(x) / observations[index].width, float(y) / observations[index].height
        else:
            touch = step.get('touch_yx') or []
            if len(touch) >= 2:
                point = float(touch[1]), float(touch[0])
        if point is not None and not all(math.isfinite(v) and 0 <= v <= 1 for v in point):
            point = None
        actions[index] = replace(action, xy=point)
    return observations, actions, label
