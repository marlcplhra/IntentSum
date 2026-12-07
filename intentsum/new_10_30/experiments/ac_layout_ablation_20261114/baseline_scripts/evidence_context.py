"""Opt-in, goal-free GUI evidence compression under an exact token budget.

The engine receives only OCR observations and explicitly aligned GUI actions.
It selects layout blocks from the full trajectory, with no fixed frame count or
mandatory first/last frames. Frame folding requires matching visible pixels.
"""

import hashlib
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median
from typing import Callable

from PIL import Image
from keyboard_filter import filter_keyboard_cells


VERSION = 'evidence_v1_ocr960_space_nokbd'
PROMPT_PREFIX = 'Task: Predict user intent from GUI history.'
_CJK = re.compile(r'[\u3400-\u9fff]')
_TOKENS = re.compile(r'\d+(?:[.,]\d+)*|[^\W\d_]+|[^\w\s]', re.UNICODE)
_CLOCK = re.compile(r'^\d{1,2}[:·]\d{2}(?:\s*[apm\d]+)?$', re.IGNORECASE)
_ACTION_NAMES = {'click': 'TAP', 'input_text': 'TYPE', 'scroll': 'SCROLL',
                 'keyboard_enter': 'PRESS_ENTER', 'status': 'TASK_COMPLETE',
                 'navigate_back': 'PRESS_BACK', 'navigate_home': 'PRESS_HOME',
                 'long_press': 'LONG_PRESS', 'open_app': 'OPEN_APP', 'wait': 'WAIT'}
_POINT_ACTIONS = {'click', 'input_text', 'long_press'}


@dataclass
class OCRCell:
    id: int
    text: str
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float = 1.0


@dataclass
class Observation:
    id: str
    order: int
    source_step: int
    cells: list[OCRCell]
    width: int = 1080
    height: int = 2340
    image_path: Path | None = None
    mask_bands: list[tuple[float, float]] = field(default_factory=list)
    visual_signature: str | None = None
    # None disables temporal inference; records may be filtered or nonadjacent.
    previous_id: str | None = None
    keyboard_filter: dict | None = None


@dataclass
class ActionEvent:
    id: str
    action_type: str
    source_step: int
    xy: tuple[float, float] | None = None
    before_obs_id: str | None = None
    after_obs_id: str | None = None
    alignment: str = 'unknown'
    observed_at_id: str | None = None


@dataclass
class LayoutBlock:
    id: str
    obs_id: str
    rows: list[list[OCRCell]]
    bbox: tuple[float, float, float, float]
    grouping: str = 'row'
    cell_separator: str = ' | '

    @property
    def text(self) -> str:
        return ' / '.join(self.cell_separator.join(cell.text for cell in row) for row in self.rows)


@dataclass
class EvidenceUnit:
    id: str
    obs_id: str
    block: LayoutBlock | None
    features: dict[str, set[str]]


def normalize_text(text: str) -> str:
    """Preserve actual values, currency, signs, and units during comparison."""
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def text_features(text: str) -> set[str]:
    """Extract lexical features without another neural model or goal labels."""
    tokens = _TOKENS.findall(normalize_text(text))
    expanded = []
    for token in tokens:
        if len(token) > 1 and all(_CJK.fullmatch(char) for char in token):
            expanded.extend(token[i:i + 2] for i in range(len(token) - 1))
        else:
            expanded.append(token)
    values = {'w:' + token for token in expanded}
    values.update('p:' + a + '\x1f' + b for a, b in zip(expanded, expanded[1:]))
    return values


def _union_bbox(cells: list[OCRCell]) -> tuple[float, float, float, float]:
    return (min(c.bbox[0] for c in cells), min(c.bbox[1] for c in cells),
            max(c.bbox[2] for c in cells), max(c.bbox[3] for c in cells))


def build_layout_blocks(observation: Observation, merge_pairs: bool = True,
                        cell_separator: str = ' | ') -> list[LayoutBlock]:
    """Group horizontal rows and unambiguous mutual-nearest two-row pairs.

    These are spatial groups, not claims about semantic object identity. There
    is deliberately no transitive closure turning a paragraph into one object.
    """
    cells = [cell for cell in observation.cells if cell.text.strip() and not (
        cell.bbox[3] <= 0.035 and cell.bbox[2] - cell.bbox[0] <= 0.25
        and _CLOCK.fullmatch(normalize_text(cell.text)))]
    if not cells:
        return []
    typical = median(max(1, (c.bbox[3] - c.bbox[1]) * observation.height) for c in cells)
    rows: list[list[OCRCell]] = []
    for cell in sorted(cells, key=lambda c: ((c.bbox[1] + c.bbox[3]) / 2, c.bbox[0])):
        center = (cell.bbox[1] + cell.bbox[3]) * observation.height / 2
        height = max(1, (cell.bbox[3] - cell.bbox[1]) * observation.height)
        options = []
        for index in range(max(0, len(rows) - 3), len(rows)):
            row = rows[index]
            row_center = median((c.bbox[1] + c.bbox[3]) * observation.height / 2 for c in row)
            row_height = median(max(1, (c.bbox[3] - c.bbox[1]) * observation.height) for c in row)
            overlap = max(0, min(center + height / 2, row_center + row_height / 2)
                          - max(center - height / 2, row_center - row_height / 2))
            compatible = 0.67 <= height / row_height <= 1.5
            if compatible and (overlap / min(height, row_height) >= 0.5
                               or abs(center - row_center) <= 0.4 * typical):
                options.append((abs(center - row_center), index))
        if options:
            rows[min(options)[1]].append(cell)
        else:
            rows.append([cell])
    rows = [sorted(row, key=lambda c: c.bbox[0]) for row in rows]
    boxes = [_union_bbox(row) for row in rows]
    nearest = {}
    if merge_pairs:
        for i, a in enumerate(boxes):
            candidates = []
            for j in range(max(0, i - 2), min(len(rows), i + 3)):
                if i == j:
                    continue
                b = boxes[j]
                gap = max(0, max(a[1], b[1]) - min(a[3], b[3])) * observation.height
                overlap = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                overlap /= max(1e-6, min(a[2] - a[0], b[2] - b[0]))
                left_gap = abs(a[0] - b[0]) * observation.width
                # Disjoint columns never merge; unusually broad rows do not
                # absorb a narrow neighbor solely because their left edges align.
                width_ratio = (a[2] - a[0]) / max(1e-6, b[2] - b[0])
                if gap <= 0.8 * typical and 0.5 <= width_ratio <= 2 and (
                    overlap >= 0.8 or (overlap > 0 and left_gap <= 0.5 * typical)
                ):
                    candidates.append((gap + 0.2 * left_gap, j))
            candidates.sort()
            if candidates and (len(candidates) == 1 or candidates[0][0] + 1 < 0.8 * candidates[1][0]):
                nearest[i] = candidates[0][1]
    blocks, used = [], set()
    for i, row in enumerate(rows):
        if i in used:
            continue
        pair = nearest.get(i)
        indices = [i]
        if pair is not None and nearest.get(pair) == i and pair not in used:
            indices.append(pair)
        used.update(indices)
        selected_rows = [rows[j] for j in sorted(indices)]
        blocks.append(LayoutBlock(
            f'{observation.id}:b{len(blocks)}', observation.id, selected_rows,
            _union_bbox([c for r in selected_rows for c in r]),
            'row_pair' if len(indices) == 2 else 'row',
            cell_separator,
        ))
    return blocks


def visual_fingerprint(observation: Observation) -> str | None:
    """Hash exact RGB content after masking detected debug/status-clock regions.

    No thumbnail/perceptual threshold can silently erase a checkbox change. The
    hash is conservative: caret animation or OCR jitter can prevent folding.
    """
    if observation.visual_signature is not None:
        return observation.visual_signature
    if observation.image_path is None:
        return None
    with Image.open(observation.image_path) as image:
        image = image.convert('RGB')
        pixels = bytearray(image.tobytes())
        width, height = image.size
    for top, bottom in observation.mask_bands:
        y1, y2 = max(0, int(top * height)), min(height, math.ceil(bottom * height))
        pixels[y1 * width * 3:y2 * width * 3] = b'\0' * ((y2 - y1) * width * 3)
    for cell in observation.cells:
        x1, y1, x2, y2 = cell.bbox
        if y2 <= 0.035 and x2 - x1 <= 0.25 and _CLOCK.fullmatch(normalize_text(cell.text)):
            left, right = max(0, int(x1 * width)), min(width, math.ceil(x2 * width))
            for y in range(max(0, int(y1 * height)), min(height, math.ceil(y2 * height))):
                start, end = (y * width + left) * 3, (y * width + right) * 3
                pixels[start:end] = b'\0' * (end - start)
    observation.visual_signature = hashlib.sha256(pixels).hexdigest()
    return observation.visual_signature


def _action_key(action: ActionEvent, by_id: dict[str, Observation]) -> tuple:
    before = by_id.get(action.before_obs_id)
    after = by_id.get(action.after_obs_id)
    return (action.action_type, action.xy, action.alignment,
            visual_fingerprint(before) if before else None,
            visual_fingerprint(after) if after else None)


def fold_repeated_observations(
    observations: list[Observation], actions: list[ActionEvent],
) -> tuple[list[Observation], dict[str, list[str]]]:
    """Fold adjacent repeats/short cycles only with identical pixels and actions.

    Preserve every source observation in provenance. Revisit sequences separated
    by unrelated states are not globally deduplicated. Without visual evidence
    this stage leaves the observation intact.
    """
    by_id = {obs.id: obs for obs in observations}
    outgoing = defaultdict(list)
    for action in actions:
        if action.before_obs_id is not None:
            outgoing[action.before_obs_id].append(action)
        elif action.after_obs_id is not None or action.observed_at_id is not None:
            related = action.after_obs_id or action.observed_at_id
            outgoing[related].append(action)
    cheap_signatures = []
    for obs in observations:
        # Clock text is excluded only when its actual tiny status-region pixels
        # are also masked, not whenever an app happens to display a time.
        text = tuple((normalize_text(c.text), tuple(round(x, 3) for x in c.bbox))
                     for c in obs.cells if not (
                         c.bbox[3] <= 0.035 and c.bbox[2] - c.bbox[0] <= 0.25
                         and _CLOCK.fullmatch(normalize_text(c.text))))
        action_structure = tuple((a.action_type, a.xy, a.alignment) for a in outgoing[obs.id])
        has_pixels = obs.visual_signature is not None or obs.image_path is not None
        cheap_signatures.append((text, action_structure) if has_pixels else ('unique', obs.id))
    signatures = {}

    def signature(index: int) -> tuple:
        obs = observations[index]
        if obs.id not in signatures:
            pixels = visual_fingerprint(obs)
            if not pixels:
                return ('unique', obs.id)
            signatures[obs.id] = (
                pixels, cheap_signatures[index][0],
                tuple(_action_key(action, by_id) for action in outgoing[obs.id]),
            )
        return signatures[obs.id]

    def equal_period(left: int, right: int, period: int) -> bool:
        # Original folding also requires identical OCR/layout and action
        # structure. Reject those mismatches before opening any pixel data.
        if cheap_signatures[left:left + period] != cheap_signatures[right:right + period]:
            return False
        return all(signature(a) == signature(b)
                   for a, b in zip(range(left, left + period), range(right, right + period)))
    retained, groups = [], {}
    index = 0
    while index < len(observations):
        best_period, best_end = 1, index + 1
        for period in range(1, 5):
            end = index + period
            if end > len(observations):
                break
            while end + period <= len(observations) and equal_period(index, end, period):
                end += period
            if end - index >= 2 * period and end > best_end:
                best_period, best_end = period, end
        if best_end - index >= 2 * best_period:
            for offset in range(best_period):
                representative = observations[index + offset]
                retained.append(representative)
                groups[representative.id] = [observations[j + offset].id
                                            for j in range(index, best_end, best_period)]
            index = best_end
        else:
            retained.append(observations[index])
            groups[observations[index].id] = [observations[index].id]
            index += 1
    return retained, groups


def _relation_features(block: LayoutBlock) -> set[str]:
    values = set()
    for row in block.rows:
        values.update('right:' + normalize_text(a.text) + '\x1f' + normalize_text(b.text)
                      for a, b in zip(row, row[1:]))
    for a, b in zip(block.rows, block.rows[1:]):
        values.add('below:' + normalize_text(' '.join(c.text for c in a))
                   + '\x1f' + normalize_text(' '.join(c.text for c in b)))
    return values


def _target_block(action: ActionEvent, blocks: list[LayoutBlock]) -> LayoutBlock | None:
    if action.action_type not in _POINT_ACTIONS or action.xy is None or action.alignment == 'unknown':
        return None
    x, y = action.xy
    matched = [block for block in blocks if block.bbox[0] <= x <= block.bbox[2]
               and block.bbox[1] <= y <= block.bbox[3]]
    return min(matched, key=lambda b: (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])) if matched else None


def compress_evidence(
    observations: list[Observation], actions: list[ActionEvent],
    token_count: Callable[[str], int], token_budget: int = 1024,
    merge_pairs: bool = True,
) -> dict:
    """Select full-trajectory evidence and return prompt plus exact provenance."""
    if token_budget <= 0 or token_count(PROMPT_PREFIX) > token_budget:
        raise ValueError('Token budget cannot fit the task prefix')
    original_by_id = {obs.id: obs for obs in observations}
    if len(original_by_id) != len(observations):
        raise ValueError('Observation IDs must be unique')
    # Strip keyboard cells before repeat signatures, row sorting, layout merging,
    # feature extraction, and action grounding. Adapters can supply a raw-OCR
    # report when they already performed this step before confidence filtering.
    cleaned, keyboard_reports = [], []
    for obs in observations:
        if obs.keyboard_filter is None:
            cells, report = filter_keyboard_cells(obs.cells)
            obs = replace(obs, cells=cells, keyboard_filter=report)
        if obs.keyboard_filter['removed_count']:
            keyboard_reports.append({'observation_id': obs.id, 'source_step': obs.source_step,
                                     **obs.keyboard_filter})
        cleaned.append(obs)
    observations = cleaned
    retained, groups = fold_repeated_observations(observations, actions)
    by_id = {obs.id: obs for obs in retained}
    representative = {old: rep for rep, members in groups.items() for old in members}
    blocks = {obs.id: build_layout_blocks(obs, merge_pairs, cell_separator=' ') for obs in retained}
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
    for obs in retained:
        words = set().union(*(text_features(c.text) for c in obs.cells)) if obs.cells else set()
        if previous is not None:
            previous_words = set().union(*(text_features(c.text) for c in previous.cells)) if previous.cells else set()
            similarity = len(words & previous_words) / max(1, len(words | previous_words))
            navigation = any(a.action_type in {'navigate_home', 'navigate_back', 'open_app'}
                             for a in outgoing[previous.id])
            if navigation or similarity < 0.3:
                visit += 1
        visit_ids[obs.id] = visit
        previous = obs
    units, targets = [], {}
    for obs in retained:
        for action in outgoing[obs.id]:
            targets[action.id] = _target_block(action, blocks[obs.id])
        for block in blocks[obs.id]:
            feature_groups = {'C': text_features(block.text), 'R': _relation_features(block), 'A': set(), 'D': set()}
            for action in outgoing[obs.id]:
                if targets[action.id] is block:
                    feature_groups['A'].add(f'{visit_ids[obs.id]}:{action.action_type}:{normalize_text(block.text)}')
            # Compare only a trusted immediate observation, never an arbitrary
            # earlier selected frame. A difference is not a success judgment.
            previous_obs = original_by_id.get(obs.previous_id)
            if previous_obs is not None:
                old_texts = {normalize_text(c.text) for c in previous_obs.cells}
                for cell in [c for row in block.rows for c in row]:
                    value = normalize_text(cell.text)
                    if value not in old_texts:
                        feature_groups['D'].add('appeared:' + str(visit_ids[obs.id]) + ':' + value)
            units.append(EvidenceUnit(block.id, obs.id, block, feature_groups))
        untargeted = ([a for a in outgoing[obs.id] if targets.get(a.id) is None]
                      + incoming[obs.id] + associated[obs.id])
        if untargeted:
            features = {'C': set(), 'R': set(), 'D': set(), 'A': {
                f'{visit_ids[obs.id]}:{a.action_type}:unknown_target' for a in untargeted}}
            units.append(EvidenceUnit(f'{obs.id}:actions', obs.id, None, features))

    def render(selected: list[EvidenceUnit]) -> str:
        chosen = defaultdict(list)
        for unit in selected:
            chosen[unit.obs_id].append(unit)
        parts = [PROMPT_PREFIX]
        for obs in retained:
            if obs.id not in chosen:
                continue
            members = groups[obs.id]
            source_steps = [original_by_id[member].source_step for member in members]
            repeat = f' (repeated {len(members)}x; through {max(source_steps)})' if len(members) > 1 else ''
            parts.append(f'\n--- Step {obs.source_step}{repeat} ---')
            chosen_blocks = [u.block for u in chosen[obs.id] if u.block is not None]
            for block in sorted(chosen_blocks, key=lambda b: (b.bbox[1], b.bbox[0])):
                # Keep each row intact, including single digits and column order.
                text = ' / '.join(' '.join(c.text.replace('\n', ' ') for c in row) for row in block.rows)
                parts.append(f'[{block.id.split(":")[-1]}] {text}')
            for action in outgoing[obs.id]:
                target = targets.get(action.id)
                name = _ACTION_NAMES.get(action.action_type, action.action_type)
                suffix = f' on [{target.id.split(":")[-1]}]' if target in chosen_blocks and target else ''
                parts.append(f'Action: {name}{suffix}')
            for action in incoming[obs.id]:
                parts.append(f'Preceding action: {_ACTION_NAMES.get(action.action_type, action.action_type)}')
            for action in associated[obs.id]:
                parts.append(f'Associated action (timing unknown): {_ACTION_NAMES.get(action.action_type, action.action_type)}')
        return '\n'.join(parts)

    unit_costs = {}
    empty_cost = token_count(PROMPT_PREFIX)
    for unit in units:
        unit_costs[unit.id] = max(1, token_count(render([unit])) - empty_cost)
    # Integer bit sets compute exactly the same coverage cardinalities without
    # allocating a union of thousands of strings for every greedy candidate.
    feature_ids = {kind: {} for kind in 'CRAD'}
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
    selected: list[EvidenceUnit] = []
    covered = {kind: 0 for kind in 'CRAD'}
    pending = list(units)
    blocked = set()
    rejected_oversized = set()
    selected_obs = set()
    current_tokens = empty_cost
    while pending:
        counts = {kind: mask.bit_count() for kind, mask in covered.items()}
        base_gains = {kind: math.log1p(count) for kind, count in counts.items()}
        scores = []
        for unit in pending:
            if unit.id in blocked:
                continue
            gain = sum(math.log1p((covered[kind] | unit_masks[unit.id][kind]).bit_count()) - base_gains[kind]
                       for kind in covered)
            # Rendering an already selected observation shares its page/action
            # overhead. This is a ranking estimate; every accepted result is
            # verified against the exact tokenizer on the whole prompt.
            estimated = unit_costs[unit.id]
            if unit.obs_id in selected_obs:
                estimated = max(1, estimated - 12)
            if gain > 0:
                scores.append((gain / estimated, -by_id[unit.obs_id].order, unit.id, unit))
        if not scores:
            break
        unit = max(scores, key=lambda item: item[:3])[3]
        proposed = selected + [unit]
        tokens = token_count(render(proposed))
        if tokens > token_budget:
            blocked.add(unit.id)
            if unit_costs[unit.id] + empty_cost > token_budget:
                rejected_oversized.add(unit.id)
            continue
        selected = proposed
        current_tokens = tokens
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
    for obs in retained:
        chosen_blocks = [unit.block for unit in selected if unit.obs_id == obs.id and unit.block is not None]
        if obs.id in selected_obs:
            page_records.append({
                'observation_id': obs.id, 'source_step': obs.source_step,
                'source_steps_represented': [original_by_id[i].source_step for i in groups[obs.id]],
                'image_path': str(obs.image_path) if obs.image_path else None,
                'selected_blocks': [{'id': b.id, 'bbox': b.bbox, 'grouping': b.grouping,
                                     'cell_ids': [c.id for row in b.rows for c in row],
                                     'text': b.text} for b in chosen_blocks],
                'action_only': not chosen_blocks,
            })
    return {
        'input_prompt': prompt,
        'version': VERSION,
        'stats': {
            'raw_observations': len(observations), 'after_repeat_folding': len(retained),
            'selected_observations': len(page_records),
            'selected_pages_with_ocr': sum(not p['action_only'] for p in page_records),
            'selected_action_only_steps': sum(p['action_only'] for p in page_records),
            'candidate_blocks': sum(len(value) for value in blocks.values()),
            'selected_blocks': sum(unit.block is not None for unit in selected),
            'input_tokens': tokens, 'token_budget': token_budget,
            'oversized_blocks_not_selected': len(rejected_oversized),
            'unselected_units': len(units) - len(selected_ids),
            'keyboard_observations': len(keyboard_reports),
            'keyboard_cells_removed': sum(r['removed_count'] for r in keyboard_reports),
        },
        'ocr_preprocessing': {'keyboard_filter': keyboard_reports},
        'selected_pages': page_records,
        'repeat_groups': {key: value for key, value in groups.items() if len(value) > 1},
    }
