"""Load complete OCR geometry and native action payloads without label leakage."""

import json
import hashlib
import math
import re
from dataclasses import replace
from pathlib import Path

from trajectory_types import Cell, polygon_height
from dataset_adapters import episode_identity_inputs, load_evidence


def _load_geometry(episode, ocr_root, dataset_mode, ocr_thresh=0.8, remove_debug_overlay=True):
    observations, actions, label = load_evidence(
        Path(episode), Path(ocr_root), dataset_mode, ocr_thresh, remove_debug_overlay,
        filter_keyboard=True,
    )
    fingerprint, sources, _ = episode_identity_inputs(Path(episode), Path(ocr_root), dataset_mode)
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
    # coordinates here; only explicit coordinates enter target grounding.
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


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')


def base_episode_identity(episode: Path, ocr_root: Path, dataset_mode: str = 'memgui3k') -> tuple[str, dict]:
    """Check observable source files; labels are read fresh and never cached."""
    from dataset_adapters import episode_identity_inputs

    fingerprint, sources, label = episode_identity_inputs(episode, ocr_root, dataset_mode)
    signature = hashlib.sha256(_json_bytes(fingerprint))
    for source in sources:
        try:
            stat = source.stat()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f'Evidence mode requires complete-history data; missing {source}'
            ) from exc
        signature.update(_json_bytes((str(source.resolve()), stat.st_size, stat.st_mtime_ns)))
    return signature.hexdigest(), label


def native_type_texts(episode, dataset_mode):
    """Return one optional literal payload per step, preserving string contents.

    Read JSON directly: a generic numeric parser converts numeric-looking
    strings (such as a typed ZIP code) to numbers. No instruction/label fallback.
    Prepared MemGUI inputs usually omit typed strings; those remain unavailable.
    """
    episode = Path(episode)
    if dataset_mode == 'memgui3k':
        steps = json.loads((episode / 'input.json').read_text(encoding='utf-8'))['trajectory']
    else:
        files = sorted(episode.glob('*.json'))
        if len(files) != 1:
            raise ValueError(f'Expected one trajectory JSON in {episode}, found {len(files)}')
        steps = json.loads(files[0].read_text(encoding='utf-8'))
    payloads = []
    for step in steps:
        raw_action = step.get('action')
        if isinstance(raw_action, str):
            try:
                raw_action = json.loads(raw_action)
            except (ValueError, TypeError):
                raw_action = None
        raw_action = raw_action if isinstance(raw_action, dict) else {}
        value = None
        if dataset_mode == 'aitz':
            if str(step.get('result_action_type')) == '3':
                value = step.get('result_action_text')
        elif (step.get('action_type') if dataset_mode == 'android_control'
              else raw_action.get('action_type')) == 'input_text':
            if raw_action.get('action_type', 'input_text') == 'input_text':
                value = raw_action.get('text')
            if not isinstance(value, str) and dataset_mode == 'android_control':
                value = step.get('action_text')
        payloads.append(value if isinstance(value, str) else None)
    return payloads


def load_action_delta(episode, ocr_root, dataset_mode, ocr_thresh=.8, remove_debug_overlay=True):
    observations, actions, label = _load_geometry(
        episode, ocr_root, dataset_mode, ocr_thresh, remove_debug_overlay)
    payloads = native_type_texts(episode, dataset_mode)
    if len(payloads) != len(actions):
        raise ValueError(f'Native action alignment differs for {episode}')
    actions = [replace(action, typed_text=payload if action.action_type == 'input_text' else None)
               for action, payload in zip(actions, payloads)]
    return observations, actions, label


def episode_identity(episode, ocr_root, dataset_mode='memgui3k'):
    key, label = base_episode_identity(Path(episode), Path(ocr_root), dataset_mode)
    material = dict(observable_key=key, native_type_texts=native_type_texts(episode, dataset_mode))
    return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode()).hexdigest(), label
