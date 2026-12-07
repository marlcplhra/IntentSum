"""Dataset adapters: observable screenshot/action inputs and separate intent labels."""

import ast
import json
import math
import re
from pathlib import Path
from typing import Any

from PIL import Image

from memgui3k_data import action_anchor
from trajectory_types import ActionEvent, Observation, OCRCell
from keyboard_filter import filter_keyboard_cells
from memgui3k_data import image_path as memgui_image_path, read_episode as read_memgui_episode


_POINTER_FIELD = re.compile(
    r"^[\s\[({|]*(?:[lI]?(d[xy])|([xy]v)|(prs)|(size)|(p))\s*[:：]",
    re.IGNORECASE,
)
def pointer_overlay_indices(positions: list, texts: list[str]) -> set[int]:
    """Find a debug strip from >=3 distinct aligned fields near the screen top.

    Require corroborating fields so normal product text such as 'Size: 10' is
    preserved. Infer the strip per screenshot rather than assuming a crop size.
    """
    candidates = []
    for index, (box, text) in enumerate(zip(positions, texts)):
        match = _POINTER_FIELD.match(text)
        if len(box) != 4 or not match or (box[0] + box[2]) / 2 > 0.15:
            continue
        key = next(group.lower() for group in match.groups() if group)
        candidates.append((index, key, (box[0] + box[2]) / 2))
    removed = set()
    for index, _, center in candidates:
        height = max(0.001, positions[index][2] - positions[index][0])
        band = [item for item in candidates if abs(item[2] - center) <= height / 2]
        if len({item[1] for item in band}) < 3:
            continue
        top = min(positions[item[0]][0] for item in band)
        bottom = max(positions[item[0]][2] for item in band)
        for other, box in enumerate(positions):
            overlap = max(0, min(bottom, box[2]) - max(top, box[0]))
            if overlap / max(0.001, box[2] - box[0]) >= 0.5:
                removed.add(other)
    return removed


AITZ_CATEGORIES = ('general', 'google_apps', 'install', 'single', 'web_shopping')


def _parsed(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value


def _read_steps_file(episode: Path) -> tuple[Path, list[dict[str, Any]]]:
    files = sorted(episode.glob('*.json'))
    if len(files) != 1:
        raise ValueError(f'Expected one trajectory JSON in {episode}, found {len(files)}')
    data = json.loads(files[0].read_text(encoding='utf-8'))
    if not isinstance(data, list) or not data:
        raise ValueError(f'Empty or invalid trajectory: {files[0]}')
    return files[0], [{key: _parsed(value) for key, value in step.items()} for step in data]


def _safe_episode_image(episode: Path, relative_name: str | None, fallback: str) -> Path:
    """Resolve a benchmark screenshot while preventing cross-episode paths."""
    if relative_name:
        # Both datasets store image paths relative to the split directory.
        split_root = episode.parent if episode.parent.name not in AITZ_CATEGORIES else episode.parents[1]
        candidate = (split_root / relative_name).resolve()
    else:
        candidate = (episode / fallback).resolve()
    if not candidate.is_relative_to(episode.resolve()) or not candidate.is_file():
        raise ValueError(f'Invalid screenshot reference in {episode}: {relative_name or fallback}')
    return candidate


def _ocr_path(dataset_mode: str, episode: Path, image: Path, ocr_root: Path) -> Path:
    if dataset_mode == 'aitz':
        return ocr_root / episode.parent.name / episode.name / f'{image.stem}_res.json'
    return ocr_root / episode.name / f'{image.stem}_res.json'


def _label(dataset_mode: str, episode: Path, steps: list[dict[str, Any]]) -> dict[str, Any]:
    if dataset_mode == 'aitz':
        goal = steps[0].get('instruction')
    else:
        cleaned = steps[0].get('cleaned_intent')
        if isinstance(cleaned, str) and ';' in cleaned:
            goal = cleaned.split(';', 1)[1].strip()
        else:
            goal = cleaned or steps[0].get('instruction')
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError(f'Missing intent label: {episode}')
    return {
        'goal': goal.strip(),
        'trajectory_id': episode.name,
        'source_split': episode.parents[1].name if dataset_mode == 'aitz' else episode.parent.name,
    }


def discover_episodes(root: Path, dataset_mode: str) -> list[Path]:
    """Enumerate episodes in stable order for every supported benchmark."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f'Dataset split does not exist: {root}')
    if dataset_mode in {'memgui3k'}:
        from memgui3k_data import episode_dirs
        return episode_dirs(root)
    if dataset_mode == 'android_control':
        candidates = [path for path in sorted(root.iterdir())
                      if path.is_dir() and any(path.glob('*.json'))]
    elif dataset_mode == 'aitz':
        candidates = []
        for category in AITZ_CATEGORIES:
            category_root = root / category
            if category_root.is_dir():
                candidates.extend(path for path in sorted(category_root.iterdir())
                                  if path.is_dir() and any(path.glob('*.json')))
    else:
        raise ValueError(f'Evidence context is not supported for dataset: {dataset_mode}')
    episodes = []
    for episode in candidates:
        files = sorted(episode.glob('*.json'))
        if len(files) != 1:
            raise ValueError(f'Expected one trajectory JSON in {episode}, found {len(files)}')
        data = json.loads(files[0].read_text(encoding='utf-8'))
        if data:  # AndroidControl contains a few released zero-step records.
            if not isinstance(data, list):
                raise ValueError(f'Invalid trajectory: {files[0]}')
            episodes.append(episode)
    if not episodes:
        raise ValueError(f'No {dataset_mode} trajectories found in {root}')
    return episodes


def _episode_spec(
    episode: Path, ocr_root: Path, dataset_mode: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[tuple[Path, Path]], dict[str, Any]]:
    source_json, steps = _read_steps_file(episode)
    label = _label(dataset_mode, episode, steps)
    pairs = []
    observable_steps = []
    for index, step in enumerate(steps):
        step_id = int(step.get('step_id', index))
        image = _safe_episode_image(
            episode, step.get('image_path'), f'{episode.name}_{step_id}.png',
        )
        pairs.append((image, _ocr_path(dataset_mode, episode, image, ocr_root)))
        if dataset_mode == 'aitz':
            observable_steps.append({
                'step_id': step_id,
                'image': image.name,
                'action_type': step.get('result_action_type'),
                'touch_yx': step.get('result_touch_yx'),
                'lift_yx': step.get('result_lift_yx'),
            })
        else:
            observable_steps.append({
                'step_id': step_id,
                'image': image.name,
                'action_type': step.get('action_type'),
                'action_x': step.get('action_x'),
                'action_y': step.get('action_y'),
            })
    if dataset_mode == 'android_control':
        # AndroidControl stores one post-action screenshot after the final
        # declared step. It is observable evidence, but has no fabricated
        # action attached to it.
        final_id = len(steps)
        final_image = _safe_episode_image(episode, None, f'{episode.name}_{final_id}.png')
        if final_image not in {image for image, _ in pairs}:
            pairs.append((final_image, _ocr_path(dataset_mode, episode, final_image, ocr_root)))
            observable_steps.append({'step_id': final_id, 'image': final_image.name, 'action_type': None})
    fingerprint = {'source': source_json.name, 'observable_steps': observable_steps}
    return steps, label, pairs, fingerprint


def episode_identity_inputs(
    episode: Path, ocr_root: Path, dataset_mode: str,
) -> tuple[dict[str, Any], list[Path], dict[str, Any]]:
    """Return goal-free identity material, source files, and a fresh label."""
    if dataset_mode == 'memgui3k':
        steps, label, image_root = read_memgui_episode(episode)
        pairs = []
        for step in steps:
            image = memgui_image_path(image_root, step['screenshot'])
            pairs.append((image, ocr_root / episode.name / f'{image.stem}_res.json'))
        fingerprint = json.loads((episode / 'input.json').read_text(encoding='utf-8'))
    elif dataset_mode in {'aitz', 'android_control'}:
        _, label, pairs, fingerprint = _episode_spec(episode, ocr_root, dataset_mode)
    else:
        raise ValueError(f'Evidence context is not supported for dataset: {dataset_mode}')
    files = [source for pair in pairs for source in pair]
    return fingerprint, files, label


def _read_ocr_cells(
    cache: Path, width: int, height: int, threshold: float, remove_debug_overlay: bool,
    filter_keyboard: bool = False,
) -> tuple[list[OCRCell], list[tuple[float, float]], dict | None]:
    if not cache.is_file():
        raise FileNotFoundError(f'Evidence mode requires complete-history OCR; missing {cache}')
    data = json.loads(cache.read_text(encoding='utf-8'))
    fields = ('rec_texts', 'rec_scores', 'rec_polys')
    if any(not isinstance(data.get(key), list) for key in fields) or len({len(data[key]) for key in fields}) != 1:
        raise ValueError(f'Invalid OCR arrays: {cache}')
    cells = []
    for cell_id, (text, confidence, polygon) in enumerate(zip(*(data[key] for key in fields))):
        confidence = float(confidence)
        if not math.isfinite(confidence) or not str(text).strip():
            continue
        if confidence < threshold and not filter_keyboard:
            continue
        if (not isinstance(polygon, (list, tuple)) or len(polygon) < 4
                or any(not isinstance(point, (list, tuple)) or len(point) != 2 for point in polygon)):
            if confidence < threshold:
                continue
            raise ValueError(f'Invalid OCR polygon: {cache}, cell {cell_id}')
        xs, ys = zip(*polygon)
        bbox = (min(xs) / width, min(ys) / height, max(xs) / width, max(ys) / height)
        if not all(math.isfinite(value) for value in bbox):
            if confidence < threshold:
                continue
            raise ValueError(f'Invalid OCR coordinates: {cache}, cell {cell_id}')
        cells.append(OCRCell(cell_id, str(text), bbox, confidence))
    # Keep the existing pointer-overlay heuristic's confidence-qualified input.
    visible = [cell for cell in cells if cell.confidence >= threshold]
    positions = [[c.bbox[1], c.bbox[0], c.bbox[3], c.bbox[2]] for c in visible]
    texts = [cell.text for cell in visible]
    removed = pointer_overlay_indices(positions, texts) if remove_debug_overlay else set()
    bands = ([(min(positions[i][0] for i in removed), max(positions[i][2] for i in removed))]
             if removed else [])
    pointer_ids = {visible[index].id for index in removed}
    cells = [cell for cell in cells if cell.id not in pointer_ids]
    report = None
    if filter_keyboard:
        cells, report = filter_keyboard_cells(cells)
        report['confidence_threshold'] = threshold
        report['removed_above_threshold'] = sum(
            cell['confidence'] >= threshold for cell in report['removed_cells'])
    return [cell for cell in cells if cell.confidence >= threshold], bands, report


def missing_ocr_paths(episode: Path, ocr_root: Path, dataset_mode: str = 'memgui3k') -> list[Path]:
    """Inspect the complete trajectory; evidence mode never falls back to last-N."""
    _, files, _ = episode_identity_inputs(episode, ocr_root, dataset_mode)
    return [path for path in files[1::2] if not path.is_file()]


def load_memgui_evidence(
    episode: Path, ocr_root: Path, ocr_thresh: float = 0.8,
    remove_debug_overlay: bool = True,
    filter_keyboard: bool = False,
) -> tuple[list[Observation], list[ActionEvent], dict]:
    """Read MemGUI OCR and observable actions, keeping labels separate."""
    missing = missing_ocr_paths(episode, ocr_root, 'memgui3k')
    if missing:
        raise FileNotFoundError(
            f'Evidence mode requires complete-history OCR: {episode.name}, '
            f'{len(missing)} missing files; first={missing[0]}'
        )
    steps, label, image_root = read_memgui_episode(episode)
    observations, actions = [], []
    for index, step in enumerate(steps):
        source = memgui_image_path(image_root, step['screenshot'])
        with Image.open(source) as image:
            width, height = image.size
        cache = ocr_root / episode.name / f'{source.stem}_res.json'
        cells, bands, keyboard = _read_ocr_cells(
            cache, width, height, ocr_thresh, remove_debug_overlay, filter_keyboard)
        previous_id = observations[-1].id if index and step['step'] == steps[index - 1]['step'] + 1 else None
        observations.append(Observation(
            id=f'o{index}', order=index, source_step=step['step'], cells=cells,
            width=width, height=height, image_path=source, mask_bands=bands,
            previous_id=previous_id, keyboard_filter=keyboard,
        ))
        action = step['action']
        anchor = action_anchor(step, width, height)
        xy = (anchor[1], anchor[0]) if anchor is not None else None
        after = f'o{index + 1}' if index + 1 < len(steps) and steps[index + 1]['step'] == step['step'] + 1 else None
        actions.append(ActionEvent(
            id=f'a{index}', action_type=action['action_type'], source_step=step['step'],
            xy=xy, before_obs_id=f'o{index}', after_obs_id=after,
            alignment='explicit', observed_at_id=f'o{index}',
        ))
    return observations, actions, label


def _aitz_action(step: dict[str, Any], previous_point: tuple[float, float] | None) -> tuple[str, tuple[float, float] | None]:
    try:
        action_int = int(step.get('result_action_type', 0))
    except (TypeError, ValueError):
        action_int = 0
    touch, lift = step.get('result_touch_yx') or [], step.get('result_lift_yx') or []
    point = None
    if len(touch) >= 2:
        y, x = float(touch[0]), float(touch[1])
        if all(math.isfinite(value) and 0 <= value <= 1 for value in (x, y)):
            point = (x, y)
    if action_int == 4:
        if len(touch) >= 2 and len(lift) >= 2:
            distance = math.hypot(float(touch[0]) - float(lift[0]), float(touch[1]) - float(lift[1]))
            return ('click', point) if distance < 0.05 else ('scroll', None)
        return 'click', point
    names = {3: 'input_text', 5: 'navigate_back', 6: 'navigate_home',
             7: 'keyboard_enter', 10: 'status'}
    action_type = names.get(action_int, f'unknown_{action_int}')
    return action_type, previous_point if action_type == 'input_text' else None


def load_aitz_evidence(
    episode: Path, ocr_root: Path, ocr_thresh: float = 0.8,
    remove_debug_overlay: bool = False,
    filter_keyboard: bool = False,
) -> tuple[list[Observation], list[ActionEvent], dict]:
    """Adapt Android-in-the-Zoo/AitZ before-action screenshot trajectories."""
    steps, label, pairs, _ = _episode_spec(episode, ocr_root, 'aitz')
    observations, actions = [], []
    previous_point = None
    for index, (step, (source, cache)) in enumerate(zip(steps, pairs)):
        with Image.open(source) as image:
            width, height = image.size
        cells, bands, keyboard = _read_ocr_cells(
            cache, width, height, ocr_thresh, remove_debug_overlay, filter_keyboard)
        source_step = int(step.get('step_id', index))
        previous_id = None
        if index and source_step == int(steps[index - 1].get('step_id', index - 1)) + 1:
            previous_id = f'o{index - 1}'
        observations.append(Observation(
            id=f'o{index}', order=index, source_step=source_step, cells=cells,
            width=width, height=height, image_path=source, mask_bands=bands,
            previous_id=previous_id, keyboard_filter=keyboard,
        ))
        action_type, xy = _aitz_action(step, previous_point)
        if action_type == 'click' and xy is not None:
            previous_point = xy
        after = None
        if index + 1 < len(steps) and int(steps[index + 1].get('step_id', index + 1)) == source_step + 1:
            after = f'o{index + 1}'
        actions.append(ActionEvent(
            id=f'a{index}', action_type=action_type, source_step=source_step, xy=xy,
            before_obs_id=f'o{index}', after_obs_id=after,
            alignment='explicit', observed_at_id=f'o{index}',
        ))
    return observations, actions, label


def load_android_control_evidence(
    episode: Path, ocr_root: Path, ocr_thresh: float = 0.8,
    remove_debug_overlay: bool = False,
    filter_keyboard: bool = False,
) -> tuple[list[Observation], list[ActionEvent], dict]:
    """Adapt AndroidControl before-action screens plus its final after screen."""
    steps, label, pairs, _ = _episode_spec(episode, ocr_root, 'android_control')
    observations, actions = [], []
    previous_point = None
    for index, (source, cache) in enumerate(pairs):
        with Image.open(source) as image:
            width, height = image.size
        cells, bands, keyboard = _read_ocr_cells(
            cache, width, height, ocr_thresh, remove_debug_overlay, filter_keyboard)
        source_step = int(steps[index].get('step_id', index)) if index < len(steps) else len(steps)
        observations.append(Observation(
            id=f'o{index}', order=index, source_step=source_step, cells=cells,
            width=width, height=height, image_path=source, mask_bands=bands,
            previous_id=f'o{index - 1}' if index else None, keyboard_filter=keyboard,
        ))
        if index >= len(steps):
            continue
        step = steps[index]
        action_type = str(step.get('action_type') or 'unknown')
        xy = None
        if action_type in {'click', 'long_press', 'input_text'}:
            x, y = step.get('action_x'), step.get('action_y')
            if x is not None and y is not None:
                candidate = float(x) / width, float(y) / height
                if all(math.isfinite(value) and 0 <= value <= 1 for value in candidate):
                    xy = candidate
            if action_type == 'input_text' and xy is None:
                xy = previous_point
            if xy is not None:
                previous_point = xy
        actions.append(ActionEvent(
            id=f'a{index}', action_type=action_type, source_step=source_step, xy=xy,
            before_obs_id=f'o{index}', after_obs_id=f'o{index + 1}',
            alignment='explicit', observed_at_id=f'o{index}',
        ))
    return observations, actions, label


def load_evidence(
    episode: Path, ocr_root: Path, dataset_mode: str, ocr_thresh: float = 0.8,
    remove_debug_overlay: bool = False,
    filter_keyboard: bool = False,
) -> tuple[list[Observation], list[ActionEvent], dict]:
    loaders = {
        'memgui3k': load_memgui_evidence,
        'aitz': load_aitz_evidence,
        'android_control': load_android_control_evidence,
    }
    try:
        loader = loaders[dataset_mode]
    except KeyError as exc:
        raise ValueError(f'Evidence context is not supported for dataset: {dataset_mode}') from exc
    return loader(episode, ocr_root, ocr_thresh, remove_debug_overlay, filter_keyboard)
