"""Dataset-agnostic, structure-aware GUI evidence compression.

Version 2 keeps the complete observable trajectory used by evidence_v1, but
prevents virtual keyboards, status chrome, and unsupported one-character OCR
from earning semantic coverage.  Short values remain available when they are
grounded by an action, a table, or numeric structure.  Selection uses one
fixed marginal-density rule and one hard token cap for every dataset.
"""

import math
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Callable

from evidence_context import (
    ActionEvent,
    LayoutBlock,
    Observation,
    build_layout_blocks,
    fold_repeated_observations,
)


VERSION = 'evidence_v2'
PROMPT_PREFIX = 'Task: Predict user intent from GUI history.'
# Keep the first training release conservative: structure removes known noise,
# while every remaining positive-gain unit may compete up to the shared cap.
# A non-zero value remains available as an explicit future ablation.
MIN_MARGINAL_DENSITY = 0.0
_FEATURE_WEIGHTS = {'C': 1.0, 'R': 0.5, 'A': 4.0, 'D': 2.0}
_TOKENS = re.compile(r'\d+(?:[.,]\d+)*|[^\W\d_]+|[^\w\s]', re.UNICODE)
_CJK = re.compile(r'[\u3400-\u9fff]')
_CLOCK_OR_STATUS = re.compile(
    r'^\s*\d{1,2}[:\u00b7]\d{2}(?:\s*[apm]+)?(?:\s+\d{1,3}\s*\u00b0)?\s*$',
    re.IGNORECASE,
)
_KEYBOARD_CONTROL = re.compile(
    r'^(?:\?123|123|abc|space|shift|enter|return|done|next|go|search|[\u2190\u2191\u2192\u2193\u21b5\u232b]+)$',
    re.IGNORECASE,
)
_ACTION_NAMES = {
    'click': 'TAP', 'input_text': 'TYPE', 'scroll': 'SCROLL',
    'keyboard_enter': 'PRESS_ENTER', 'status': 'TASK_COMPLETE',
    'navigate_back': 'PRESS_BACK', 'navigate_home': 'PRESS_HOME',
    'long_press': 'LONG_PRESS', 'open_app': 'OPEN_APP', 'wait': 'WAIT',
}
_POINT_ACTIONS = {'click', 'input_text', 'long_press'}


@dataclass
class EvidenceUnitV2:
    id: str
    obs_id: str
    block: LayoutBlock | None
    features: dict[str, set[str]]
    role: str = 'content'


def normalize_text(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def _visible_length(text: str) -> int:
    return len(''.join(normalize_text(text).split()))


def _is_ascii_single_alpha(text: str) -> bool:
    value = normalize_text(text)
    return len(value) == 1 and value.isascii() and value.isalpha()


def _is_single_digit(text: str) -> bool:
    value = normalize_text(text)
    return len(value) == 1 and value.isdigit()


def _is_weak_single(text: str) -> bool:
    """ASCII letters and symbols need structural support; CJK stays semantic."""
    value = normalize_text(text)
    if len(value) != 1:
        return False
    if _CJK.fullmatch(value):
        return False
    return not value.isdigit()


def _block_cells(block: LayoutBlock) -> list:
    return [cell for row in block.rows for cell in row]


def _block_center_y(block: LayoutBlock) -> float:
    return (block.bbox[1] + block.bbox[3]) / 2


def _keyboard_seed(block: LayoutBlock) -> bool:
    cells = _block_cells(block)
    if len(cells) < 5 or _block_center_y(block) < 0.45 or block.bbox[2] - block.bbox[0] < 0.3:
        return False
    alpha = sum(_is_ascii_single_alpha(cell.text) for cell in cells)
    digits = sum(_is_single_digit(cell.text) for cell in cells)
    weak_or_digit = sum(_is_weak_single(cell.text) or _is_single_digit(cell.text) for cell in cells)
    return weak_or_digit / len(cells) >= 0.7 and (alpha >= 4 or digits >= 5)


def detect_keyboard_blocks(blocks: list[LayoutBlock]) -> set[str]:
    """Find a lower-screen character grid without relying on an app/dataset name."""
    seeds = [block for block in blocks if _keyboard_seed(block)]
    if not seeds:
        return set()
    strong_grid = len(seeds) >= 2 or any(len(block.rows) >= 2 and len(_block_cells(block)) >= 8
                                       for block in seeds)
    if not strong_grid:
        return set()
    top = max(0.45, min(block.bbox[1] for block in seeds) - 0.025)
    detected = {block.id for block in seeds}
    for block in blocks:
        if _block_center_y(block) < top:
            continue
        cells = _block_cells(block)
        values = [normalize_text(cell.text) for cell in cells]
        weak = sum(_is_weak_single(cell.text) or _is_single_digit(cell.text) for cell in cells)
        controls = values and all(_KEYBOARD_CONTROL.fullmatch(value) for value in values)
        if (cells and weak / len(cells) >= 0.7) or controls:
            detected.add(block.id)
    return detected


def _status_chrome(block: LayoutBlock) -> bool:
    if block.bbox[3] > 0.04:
        return False
    values = [normalize_text(cell.text) for cell in _block_cells(block)]
    if not values:
        return False
    if _CLOCK_OR_STATUS.fullmatch(' '.join(values)):
        return True
    return all(_visible_length(value) <= 2 for value in values)


def _row_centers(row: list) -> list[float]:
    return sorted((cell.bbox[0] + cell.bbox[2]) / 2 for cell in row)


def _aligned_columns(left: list, right: list, tolerance: float = 0.035) -> int:
    matches = 0
    used = set()
    for value in _row_centers(left):
        options = [(abs(value - other), index) for index, other in enumerate(_row_centers(right))
                   if index not in used and abs(value - other) <= tolerance]
        if options:
            _, index = min(options)
            used.add(index)
            matches += 1
    return matches


def table_supported_cells(blocks: list[LayoutBlock], excluded: set[str]) -> set[int]:
    """Protect compact values in repeated, x-aligned rows such as standings/calendars."""
    rows = [(block.id, row) for block in blocks if block.id not in excluded
            for row in block.rows if len(row) >= 3]
    protected = set()
    for index, (block_id, row) in enumerate(rows):
        for other_id, other in rows[index + 1:]:
            if block_id == other_id:
                vertical_gap = abs(median((c.bbox[1] + c.bbox[3]) / 2 for c in row)
                                   - median((c.bbox[1] + c.bbox[3]) / 2 for c in other))
                if vertical_gap > 0.12:
                    continue
            matches = _aligned_columns(row, other)
            required = max(3, math.ceil(0.6 * min(len(row), len(other))))
            if matches >= required:
                protected.update(cell.id for cell in row)
                protected.update(cell.id for cell in other)
    return protected


def _point_distance(block: LayoutBlock, x: float, y: float) -> float:
    dx = max(block.bbox[0] - x, 0, x - block.bbox[2])
    dy = max(block.bbox[1] - y, 0, y - block.bbox[3])
    return math.hypot(dx, dy)


def target_block(action: ActionEvent, blocks: list[LayoutBlock]) -> LayoutBlock | None:
    """Ground exact hits first, then tolerate a small OCR-box displacement."""
    if action.action_type not in _POINT_ACTIONS or action.xy is None or action.alignment == 'unknown':
        return None
    x, y = action.xy
    matched = [block for block in blocks if block.bbox[0] <= x <= block.bbox[2]
               and block.bbox[1] <= y <= block.bbox[3]]
    if matched:
        return min(matched, key=lambda block: (block.bbox[2] - block.bbox[0])
                   * (block.bbox[3] - block.bbox[1]))
    if not blocks:
        return None
    typical_height = median(max(0.005, block.bbox[3] - block.bbox[1]) for block in blocks)
    nearest = min(blocks, key=lambda block: (_point_distance(block, x, y), block.id))
    return nearest if _point_distance(nearest, x, y) <= max(0.035, 2 * typical_height) else None


def _cell_tokens(text: str, allow_weak_single: bool = False) -> list[str]:
    tokens = []
    for token in _TOKENS.findall(normalize_text(text)):
        if token.isdigit() or re.fullmatch(r'\d+(?:[.,]\d+)+', token):
            tokens.append(token)
        elif len(token) > 1 and all(_CJK.fullmatch(char) for char in token):
            tokens.extend(token[index:index + 2] for index in range(len(token) - 1))
        elif _CJK.fullmatch(token) or len(token) > 1 or (allow_weak_single and token.isalnum()):
            tokens.append(token)
    return tokens


def _content_features(block: LayoutBlock, protected_ids: set[int]) -> set[str]:
    features = set()
    for cell in _block_cells(block):
        tokens = _cell_tokens(cell.text, cell.id in protected_ids)
        features.update('w:' + token for token in tokens)
        features.update('p:' + left + '\x1f' + right for left, right in zip(tokens, tokens[1:]))
    return features


def _relation_features(block: LayoutBlock, protected_ids: set[int]) -> set[str]:
    values = set()
    for row in block.rows:
        semantic = [(cell, normalize_text(cell.text)) for cell in row
                    if _cell_tokens(cell.text, cell.id in protected_ids)]
        values.update('right:' + left[1] + '\x1f' + right[1]
                      for left, right in zip(semantic, semantic[1:]))
    if len(block.rows) == 2:
        upper = [normalize_text(cell.text) for cell in block.rows[0]
                 if _cell_tokens(cell.text, cell.id in protected_ids)]
        lower = [normalize_text(cell.text) for cell in block.rows[1]
                 if _cell_tokens(cell.text, cell.id in protected_ids)]
        if upper and lower:
            values.add('below:' + ' '.join(upper) + '\x1f' + ' '.join(lower))
    return values


def _semantic_cell(cell, protected_ids: set[int]) -> bool:
    return bool(_cell_tokens(cell.text, cell.id in protected_ids))


def compress_evidence(
    observations: list[Observation], actions: list[ActionEvent],
    token_count: Callable[[str], int], token_budget: int = 4096,
    merge_pairs: bool = True, min_marginal_density: float = MIN_MARGINAL_DENSITY,
) -> dict:
    """Compress observable evidence with one policy shared by every benchmark."""
    if token_budget <= 0 or token_count(PROMPT_PREFIX) > token_budget:
        raise ValueError('Token budget cannot fit the task prefix')
    if min_marginal_density < 0:
        raise ValueError('min_marginal_density must be non-negative')
    original_by_id = {observation.id: observation for observation in observations}
    if len(original_by_id) != len(observations):
        raise ValueError('Observation IDs must be unique')
    retained, groups = fold_repeated_observations(observations, actions)
    by_id = {observation.id: observation for observation in retained}
    representative = {old: rep for rep, members in groups.items() for old in members}
    blocks = {observation.id: build_layout_blocks(observation, merge_pairs) for observation in retained}

    incoming, outgoing, associated = defaultdict(list), defaultdict(list), defaultdict(list)
    seen_actions = set()
    for action in actions:
        before = representative.get(action.before_obs_id)
        after = representative.get(action.after_obs_id)
        related = representative.get(action.observed_at_id)
        key = (before, after, related, action.action_type, action.xy, action.alignment)
        if key in seen_actions:
            continue
        seen_actions.add(key)
        if before:
            outgoing[before].append(action)
        elif after:
            incoming[after].append(action)
        elif related:
            associated[related].append(action)

    visit, visit_ids, previous = 0, {}, None
    for observation in retained:
        words = set().union(*(_content_features(block, set()) for block in blocks[observation.id])) \
            if blocks[observation.id] else set()
        if previous is not None:
            previous_words = set().union(*(_content_features(block, set())
                                           for block in blocks[previous.id])) if blocks[previous.id] else set()
            similarity = len(words & previous_words) / max(1, len(words | previous_words))
            navigation = any(action.action_type in {'navigate_home', 'navigate_back', 'open_app'}
                             for action in outgoing[previous.id])
            if navigation or similarity < 0.3:
                visit += 1
        visit_ids[observation.id] = visit
        previous = observation

    units, targets = [], {}
    keyboard_by_obs, status_by_obs, table_by_obs = {}, {}, {}
    suppressed_weak = 0
    protected_short = 0
    for observation in retained:
        observation_blocks = blocks[observation.id]
        keyboard = detect_keyboard_blocks(observation_blocks)
        status = {block.id for block in observation_blocks if _status_chrome(block)}
        table_ids = table_supported_cells(observation_blocks, keyboard | status)
        keyboard_by_obs[observation.id] = keyboard
        status_by_obs[observation.id] = status
        table_by_obs[observation.id] = table_ids
        for action in outgoing[observation.id]:
            targets[action.id] = target_block(action, observation_blocks)
        targeted = {block.id for action in outgoing[observation.id]
                    if (block := targets.get(action.id)) is not None}

        previous_observation = original_by_id.get(observation.previous_id)
        old_texts = ({normalize_text(cell.text) for cell in previous_observation.cells}
                     if previous_observation is not None else set())
        for block in observation_blocks:
            target_ids = {cell.id for cell in _block_cells(block)} if block.id in targeted else set()
            protected_ids = set(table_ids) | target_ids
            protected_short += sum(_visible_length(cell.text) == 1 and cell.id in protected_ids
                                   for cell in _block_cells(block))
            is_chrome = block.id in keyboard or block.id in status
            if is_chrome and block.id not in targeted and not any(
                cell.id in table_ids for cell in _block_cells(block)
            ):
                continue
            content = _content_features(block, protected_ids)
            relation = _relation_features(block, protected_ids)
            feature_groups = {'C': content, 'R': relation, 'A': set(), 'D': set()}
            for action in outgoing[observation.id]:
                if targets.get(action.id) is block:
                    feature_groups['A'].add(
                        f'{visit_ids[observation.id]}:{action.action_type}:{normalize_text(block.text)}'
                    )
            if previous_observation is not None:
                for cell in _block_cells(block):
                    value = normalize_text(cell.text)
                    if value not in old_texts and _semantic_cell(cell, protected_ids):
                        feature_groups['D'].add(
                            f'appeared:{visit_ids[observation.id]}:{value}'
                        )
            if not any(feature_groups.values()):
                suppressed_weak += 1
                continue
            role = 'target' if block.id in targeted else ('table' if any(
                cell.id in table_ids for cell in _block_cells(block)
            ) else 'content')
            units.append(EvidenceUnitV2(block.id, observation.id, block, feature_groups, role))

        untargeted = ([action for action in outgoing[observation.id]
                       if targets.get(action.id) is None]
                      + incoming[observation.id] + associated[observation.id])
        if untargeted:
            features = {'C': set(), 'R': set(), 'D': set(), 'A': {
                f'{visit_ids[observation.id]}:{action.action_type}:unknown_target'
                for action in untargeted
            }}
            units.append(EvidenceUnitV2(
                f'{observation.id}:actions', observation.id, None, features, 'action',
            ))

    final_obs_id = retained[-1].id if retained else None
    if final_obs_id is not None:
        units.append(EvidenceUnitV2(
            f'{final_obs_id}:trace_end', final_obs_id, None,
            {'C': set(), 'R': set(), 'D': set(), 'A': {'trace:end'}}, 'trace_end',
        ))

    def render(selected: list[EvidenceUnitV2]) -> str:
        chosen = defaultdict(list)
        for unit in selected:
            chosen[unit.obs_id].append(unit)
        parts = [PROMPT_PREFIX]
        for observation in retained:
            if observation.id not in chosen:
                continue
            members = groups[observation.id]
            source_steps = [original_by_id[member].source_step for member in members]
            repeat = f' (repeated {len(members)}x; through {max(source_steps)})' \
                if len(members) > 1 else ''
            parts.append(f'\n--- Step {observation.source_step}{repeat} ---')
            chosen_blocks = [unit.block for unit in chosen[observation.id] if unit.block is not None]
            for block in sorted(chosen_blocks, key=lambda value: (value.bbox[1], value.bbox[0])):
                text = ' / '.join(' | '.join(cell.text.replace('\n', ' ') for cell in row)
                                  for row in block.rows)
                parts.append(f'[{block.id.split(":")[-1]}] {text}')
            for action in outgoing[observation.id]:
                target = targets.get(action.id)
                name = _ACTION_NAMES.get(action.action_type, action.action_type)
                suffix = f' on [{target.id.split(":")[-1]}]' \
                    if target in chosen_blocks and target else ''
                parts.append(f'Action: {name}{suffix}')
            for action in incoming[observation.id]:
                parts.append(f'Preceding action: {_ACTION_NAMES.get(action.action_type, action.action_type)}')
            for action in associated[observation.id]:
                parts.append(
                    f'Associated action (timing unknown): '
                    f'{_ACTION_NAMES.get(action.action_type, action.action_type)}'
                )
            if observation.id == final_obs_id:
                parts.append('Action: TRACE_END')
        return '\n'.join(parts)

    unit_costs = {}
    empty_cost = token_count(PROMPT_PREFIX)
    for unit in units:
        unit_costs[unit.id] = max(1, token_count(render([unit])) - empty_cost)
    feature_ids = {kind: {} for kind in _FEATURE_WEIGHTS}
    unit_masks = {}
    for unit in units:
        masks = {}
        for kind in feature_ids:
            mask = 0
            for feature in unit.features[kind]:
                index = feature_ids[kind].setdefault(feature, len(feature_ids[kind]))
                mask |= 1 << index
            masks[kind] = mask
        unit_masks[unit.id] = masks

    selected = []
    covered = {kind: 0 for kind in _FEATURE_WEIGHTS}
    pending = list(units)
    blocked, rejected_oversized = set(), set()
    selected_obs = set()
    stop_reason = 'exhausted'
    best_remaining_density = 0.0
    while pending:
        counts = {kind: mask.bit_count() for kind, mask in covered.items()}
        base_gains = {kind: math.log1p(count) for kind, count in counts.items()}
        scores = []
        for unit in pending:
            if unit.id in blocked:
                continue
            gain = sum(
                _FEATURE_WEIGHTS[kind] * (
                    math.log1p((covered[kind] | unit_masks[unit.id][kind]).bit_count())
                    - base_gains[kind]
                ) for kind in covered
            )
            estimated = unit_costs[unit.id]
            if unit.obs_id in selected_obs:
                estimated = max(1, estimated - 12)
            if gain > 0:
                scores.append((gain / estimated, -by_id[unit.obs_id].order, unit.id, unit))
        if not scores:
            stop_reason = 'no_gain'
            break
        density, _, _, unit = max(scores, key=lambda item: item[:3])
        best_remaining_density = density
        if density < min_marginal_density:
            stop_reason = 'low_marginal_density'
            break
        proposed = selected + [unit]
        tokens = token_count(render(proposed))
        if tokens > token_budget:
            blocked.add(unit.id)
            if unit_costs[unit.id] + empty_cost > token_budget:
                rejected_oversized.add(unit.id)
            if len(blocked) == len(pending):
                stop_reason = 'token_budget'
                break
            continue
        selected = proposed
        selected_obs.add(unit.obs_id)
        for kind in covered:
            covered[kind] |= unit_masks[unit.id][kind]
        pending.remove(unit)
        blocked.clear()

    prompt = render(selected)
    tokens = token_count(prompt)
    assert tokens <= token_budget
    selected_ids = {unit.id for unit in selected}
    page_records = []
    for observation in retained:
        chosen_units = [unit for unit in selected if unit.obs_id == observation.id]
        chosen_blocks = [unit.block for unit in chosen_units if unit.block is not None]
        if observation.id in selected_obs:
            page_records.append({
                'observation_id': observation.id,
                'source_step': observation.source_step,
                'source_steps_represented': [
                    original_by_id[value].source_step for value in groups[observation.id]
                ],
                'image_path': str(observation.image_path) if observation.image_path else None,
                'selected_blocks': [{
                    'id': block.id, 'bbox': block.bbox, 'grouping': block.grouping,
                    'cell_ids': [cell.id for row in block.rows for cell in row],
                    'text': block.text,
                    'role': next(unit.role for unit in chosen_units if unit.block is block),
                } for block in chosen_blocks],
                'action_only': not chosen_blocks,
                'trace_end': observation.id == final_obs_id,
            })
    return {
        'input_prompt': prompt,
        'version': VERSION,
        'stats': {
            'raw_observations': len(observations),
            'after_repeat_folding': len(retained),
            'selected_observations': len(page_records),
            'selected_pages_with_ocr': sum(not page['action_only'] for page in page_records),
            'selected_action_only_steps': sum(page['action_only'] for page in page_records),
            'candidate_blocks': sum(len(value) for value in blocks.values()),
            'candidate_units_after_denoising': len(units),
            'selected_blocks': sum(unit.block is not None for unit in selected),
            'input_tokens': tokens,
            'token_budget': token_budget,
            'keyboard_blocks_suppressed': sum(len(value) for value in keyboard_by_obs.values()),
            'status_blocks_suppressed': sum(len(value) for value in status_by_obs.values()),
            'weak_blocks_suppressed': suppressed_weak,
            'table_cells_protected': sum(len(value) for value in table_by_obs.values()),
            'short_cells_protected': protected_short,
            'trace_end_selected': final_obs_id in selected_obs if final_obs_id else False,
            'min_marginal_density': min_marginal_density,
            'best_remaining_density': best_remaining_density,
            'stop_reason': stop_reason,
            'oversized_blocks_not_selected': len(rejected_oversized),
            'unselected_units': len(units) - len(selected_ids),
        },
        'selected_pages': page_records,
        'repeat_groups': {key: value for key, value in groups.items() if len(value) > 1},
    }
