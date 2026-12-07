"""v4 observable actions: v3 geometry plus native TYPE payloads, never goals."""
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from action_delta_data import load_action_delta as load_v3
from evidence_cache import episode_identity as base_episode_identity
from evidence_context import ActionEvent


@dataclass
class ActionEventV4(ActionEvent):
    typed_text: str | None = None


def native_type_texts(episode, dataset_mode):
    """Return one optional literal payload per step, preserving string contents.

    Read JSON directly: the legacy generic parser converts numeric-looking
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
    observations, actions, label = load_v3(
        episode, ocr_root, dataset_mode, ocr_thresh, remove_debug_overlay)
    payloads = native_type_texts(episode, dataset_mode)
    if len(payloads) != len(actions):
        raise ValueError(f'Native action alignment differs for {episode}')
    actions = [ActionEventV4(**asdict(action), typed_text=payload if action.action_type == 'input_text' else None)
               for action, payload in zip(actions, payloads)]
    return observations, actions, label


def episode_identity(episode, ocr_root, dataset_mode='memgui3k'):
    key, label = base_episode_identity(Path(episode), Path(ocr_root), dataset_mode)
    material = dict(observable_key=key, native_type_texts=native_type_texts(episode, dataset_mode))
    return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode()).hexdigest(), label
