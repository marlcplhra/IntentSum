"""Transition-centric, goal-free GUI evidence for evidence_v3.

Unlike v1/v2, which rank mostly independent OCR blocks, v3 represents every
observable action together with its before/after state delta.  It records
appeared, disappeared, and spatially changed text, retains local action
context, and always marks the terminal state.  Gold intents and step
instructions are never read here.
"""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import median
from typing import Callable

from evidence_context import ActionEvent, LayoutBlock, Observation, build_layout_blocks
from evidence_context_v2 import detect_keyboard_blocks


VERSION = "evidence_v3"
PROMPT_PREFIX = (
    "Task: Infer the final user intent from action-caused GUI state transitions. "
    "Output OPERATION, SCOPE, DETAILS, and INTENT."
)
_ACTION_NAMES = {
    "click": "TAP", "input_text": "TYPE", "scroll": "SCROLL",
    "keyboard_enter": "PRESS_ENTER", "status": "TASK_COMPLETE",
    "navigate_back": "PRESS_BACK", "navigate_home": "PRESS_HOME",
    "long_press": "LONG_PRESS", "open_app": "OPEN_APP", "wait": "WAIT",
}
_POINT_ACTIONS = {"click", "input_text", "long_press"}
_CLOCK_OR_STATUS = re.compile(
    r"^\s*\d{1,2}[:\u00b7]\d{2}(?:\s*[apm]+)?(?:\s+\d{1,3}\s*\u00b0)?\s*$",
    re.IGNORECASE,
)


@dataclass
class TransitionUnit:
    id: str
    section: str
    order: int
    kind: str
    text: str
    priority: int
    block_refs: list[tuple[str, LayoutBlock, str]] = field(default_factory=list)


def normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _clean_text(text: str) -> str:
    return " ".join(str(text).replace("\r", " ").replace("\n", " ").split())


def _block_cells(block: LayoutBlock) -> list:
    return [cell for row in block.rows for cell in row]


def _block_text(block: LayoutBlock) -> str:
    return " / ".join(" | ".join(_clean_text(cell.text) for cell in row) for row in block.rows)


def _status_chrome(block: LayoutBlock) -> bool:
    if block.bbox[3] > 0.04:
        return False
    values = [normalize_text(cell.text) for cell in _block_cells(block)]
    return bool(values) and (
        _CLOCK_OR_STATUS.fullmatch(" ".join(values)) is not None
        or all(len(value.replace(" ", "")) <= 2 for value in values)
    )


def _block_distance(block: LayoutBlock, point: tuple[float, float]) -> float:
    x, y = point
    dx = max(block.bbox[0] - x, 0, x - block.bbox[2])
    dy = max(block.bbox[1] - y, 0, y - block.bbox[3])
    return math.hypot(dx, dy)


def _ground_target(
    action: ActionEvent, blocks: list[LayoutBlock],
) -> tuple[LayoutBlock | None, str]:
    """Return an exact or conservatively nearby OCR target plus confidence."""
    if action.action_type not in _POINT_ACTIONS or action.xy is None \
            or action.alignment == "unknown" or not blocks:
        return None, "unlabeled"
    x, y = action.xy
    exact = [block for block in blocks if block.bbox[0] <= x <= block.bbox[2]
             and block.bbox[1] <= y <= block.bbox[3]]
    if exact:
        return min(exact, key=lambda block: (
            (block.bbox[2] - block.bbox[0]) * (block.bbox[3] - block.bbox[1]), block.id,
        )), "exact"
    typical_height = median(max(0.005, block.bbox[3] - block.bbox[1]) for block in blocks)
    nearest = min(blocks, key=lambda block: (_block_distance(block, action.xy), block.id))
    if _block_distance(nearest, action.xy) <= max(0.035, 2 * typical_height):
        return nearest, "nearby"
    return None, "unlabeled"


def _active_blocks(
    blocks: list[LayoutBlock], protected: LayoutBlock | None = None,
) -> list[LayoutBlock]:
    excluded = detect_keyboard_blocks(blocks)
    return [block for block in blocks if block is protected or (
        block.id not in excluded and not _status_chrome(block)
    )]


def _center(cell) -> tuple[float, float]:
    return ((cell.bbox[0] + cell.bbox[2]) / 2, (cell.bbox[1] + cell.bbox[3]) / 2)


def _center_distance(left, right) -> float:
    a, b = _center(left), _center(right)
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _iou(left, right) -> float:
    x1, y1 = max(left.bbox[0], right.bbox[0]), max(left.bbox[1], right.bbox[1])
    x2, y2 = min(left.bbox[2], right.bbox[2]), min(left.bbox[3], right.bbox[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if not intersection:
        return 0.0
    left_area = (left.bbox[2] - left.bbox[0]) * (left.bbox[3] - left.bbox[1])
    right_area = (right.bbox[2] - right.bbox[0]) * (right.bbox[3] - right.bbox[1])
    return intersection / max(1e-9, left_area + right_area - intersection)


def _flatten(blocks: list[LayoutBlock]) -> list:
    return [cell for block in blocks for cell in _block_cells(block)]


def _cell_block_map(blocks: list[LayoutBlock]) -> dict[int, LayoutBlock]:
    return {cell.id: block for block in blocks for cell in _block_cells(block)}


def state_delta(before: list, after: list) -> tuple[list[tuple], list, list]:
    """Find spatial changes after removing unchanged text as a multiset."""
    after_by_text = defaultdict(list)
    for index, cell in enumerate(after):
        after_by_text[normalize_text(cell.text)].append(index)
    matched_after = set()
    unmatched_before = []
    for old in before:
        choices = [index for index in after_by_text[normalize_text(old.text)]
                   if index not in matched_after]
        if choices:
            chosen = min(choices, key=lambda index: (_center_distance(old, after[index]), index))
            matched_after.add(chosen)
        else:
            unmatched_before.append(old)
    unmatched_after = [cell for index, cell in enumerate(after) if index not in matched_after]

    candidates = []
    for old_index, old in enumerate(unmatched_before):
        for new_index, new in enumerate(unmatched_after):
            distance = _center_distance(old, new)
            overlap = _iou(old, new)
            if overlap >= 0.15 or distance <= 0.04:
                candidates.append((distance - 0.03 * overlap, old_index, new_index))
    used_old, used_new, changed = set(), set(), []
    for _, old_index, new_index in sorted(candidates):
        if old_index in used_old or new_index in used_new:
            continue
        old, new = unmatched_before[old_index], unmatched_after[new_index]
        if normalize_text(old.text) == normalize_text(new.text):
            continue
        used_old.add(old_index)
        used_new.add(new_index)
        changed.append((old, new))
    disappeared = [cell for index, cell in enumerate(unmatched_before) if index not in used_old]
    appeared = [cell for index, cell in enumerate(unmatched_after) if index not in used_new]
    return changed, appeared, disappeared


def _unique_blocks(blocks: list[LayoutBlock]) -> list[LayoutBlock]:
    seen, result = set(), []
    for block in blocks:
        if block.id not in seen:
            seen.add(block.id)
            result.append(block)
    return result


def compress_evidence(
    observations: list[Observation], actions: list[ActionEvent],
    token_count: Callable[[str], int], token_budget: int = 2048,
    merge_pairs: bool = True,
) -> dict:
    """Render action/state transitions under an exact tokenizer budget."""
    if token_budget <= 0 or token_count(PROMPT_PREFIX) > token_budget:
        raise ValueError("Token budget cannot fit the task prefix")
    by_id = {observation.id: observation for observation in observations}
    if len(by_id) != len(observations):
        raise ValueError("Observation IDs must be unique")
    all_blocks = {
        observation.id: build_layout_blocks(observation, merge_pairs)
        for observation in observations
    }
    ordered_actions = sorted(actions, key=lambda action: (action.source_step, action.id))
    units: list[TransitionUnit] = []
    event_records = []
    delta_totals = Counter()
    target_totals = Counter()
    dropped_delta_units = 0

    def add_unit(section, order, kind, text, priority, refs=()):
        units.append(TransitionUnit(
            id=f"u{len(units)}", section=section, order=order, kind=kind,
            text=text, priority=priority, block_refs=list(refs),
        ))

    for order, action in enumerate(ordered_actions):
        before = by_id.get(action.before_obs_id)
        after = by_id.get(action.after_obs_id)
        before_blocks_all = all_blocks.get(before.id, []) if before else []
        target, target_confidence = _ground_target(action, before_blocks_all)
        target_totals[target_confidence] += 1
        before_blocks = _active_blocks(before_blocks_all, target)
        after_blocks = _active_blocks(all_blocks.get(after.id, [])) if after else []
        before_cell_map = _cell_block_map(before_blocks)
        after_cell_map = _cell_block_map(after_blocks)
        changed, appeared, disappeared = state_delta(
            _flatten(before_blocks), _flatten(after_blocks),
        ) if before and after else ([], [], [])
        delta_totals.update({
            "changed": len(changed), "appeared": len(appeared),
            "disappeared": len(disappeared),
        })
        section = f"event:{order}"
        record = {
            "event_id": f"e{order}", "source_step": action.source_step,
            "action_type": action.action_type,
            "before_observation_id": before.id if before else None,
            "after_observation_id": after.id if after else None,
            "target_block_id": target.id if target else None,
            "target_confidence": target_confidence,
            "changed_count": len(changed), "appeared_count": len(appeared),
            "disappeared_count": len(disappeared),
        }
        event_records.append(record)

        if target is not None and before is not None:
            add_unit(
                section, order, "target", f"BEFORE_TARGET: [{target.id.split(':')[-1]}] {_block_text(target)}",
                100, [(before.id, target, "target")],
            )
        if action.xy is not None and before is not None:
            neighbors = sorted(
                (block for block in before_blocks if block is not target),
                key=lambda block: (_block_distance(block, action.xy), block.id),
            )[:2]
            for block in neighbors:
                add_unit(
                    section, order, "local", f"BEFORE_NEARBY: {_block_text(block)}",
                    55, [(before.id, block, "local")],
                )
        def cell_relevance(pair) -> tuple:
            old, new = pair
            if action.xy is not None:
                x, y = action.xy
                centers = (_center(old), _center(new))
                distance = min(math.hypot(cx - x, cy - y) for cx, cy in centers)
            else:
                distance = min(_center(old)[1], _center(new)[1])
            old_tokens = set(normalize_text(old.text).split())
            new_tokens = set(normalize_text(new.text).split())
            overlap = len(old_tokens & new_tokens) / max(1, len(old_tokens | new_tokens))
            return (distance, -overlap, _clean_text(old.text), _clean_text(new.text))

        limits = {
            "open_app": (2, 8, 0), "wait": (2, 3, 2), "scroll": (0, 6, 2),
        }
        changed_limit, appeared_limit, disappeared_limit = limits.get(
            action.action_type, (6, 6, 6),
        )
        selected_changed = sorted(changed, key=cell_relevance)[:changed_limit]
        dropped_delta_units += max(0, len(changed) - len(selected_changed))
        for old, new in selected_changed:
            refs = []
            if before is not None and old.id in before_cell_map:
                refs.append((before.id, before_cell_map[old.id], "changed_before"))
            if after is not None and new.id in after_cell_map:
                refs.append((after.id, after_cell_map[new.id], "changed_after"))
            add_unit(
                section, order, "changed",
                f"CHANGED: {_clean_text(old.text)} -> {_clean_text(new.text)}", 92, refs,
            )
        delta_prefix = "VIEWPORT" if action.action_type == "scroll" else "AFTER"
        appeared_blocks = _unique_blocks([
            after_cell_map[cell.id] for cell in appeared if cell.id in after_cell_map
        ])
        disappeared_blocks = _unique_blocks([
            before_cell_map[cell.id] for cell in disappeared if cell.id in before_cell_map
        ])

        def block_relevance(block: LayoutBlock) -> tuple:
            if action.xy is not None:
                return (_block_distance(block, action.xy), block.bbox[1], block.bbox[0], block.id)
            return (block.bbox[1], block.bbox[0], block.id)

        appeared_blocks.sort(key=block_relevance)
        disappeared_blocks.sort(key=block_relevance)
        selected_appeared = appeared_blocks[:appeared_limit]
        selected_disappeared = disappeared_blocks[:disappeared_limit]
        dropped_delta_units += len(appeared_blocks) - len(selected_appeared)
        dropped_delta_units += len(disappeared_blocks) - len(selected_disappeared)
        for block in selected_appeared:
            add_unit(
                section, order, "appeared", f"{delta_prefix}_APPEARED: {_block_text(block)}",
                82 if action.action_type != "scroll" else 58,
                [(after.id, block, "appeared")] if after else [],
            )
        for block in selected_disappeared:
            add_unit(
                section, order, "disappeared", f"{delta_prefix}_DISAPPEARED: {_block_text(block)}",
                78 if action.action_type != "scroll" else 54,
                [(before.id, block, "disappeared")] if before else [],
            )

    if observations:
        first, final = observations[0], observations[-1]
        initial_blocks = sorted(
            _active_blocks(all_blocks[first.id]),
            key=lambda block: (block.bbox[1], block.bbox[0], block.id),
        )[:8]
        for block in initial_blocks:
            add_unit(
                "initial", -1, "initial", f"INITIAL_STATE: {_block_text(block)}", 42,
                [(first.id, block, "initial")],
            )
        final_blocks = sorted(
            _active_blocks(all_blocks[final.id]),
            key=lambda block: (block.bbox[1], block.bbox[0], block.id),
        )[:12]
        for block in final_blocks:
            add_unit(
                "final", len(event_records), "final", f"FINAL_STATE: {_block_text(block)}", 88,
                [(final.id, block, "final")],
            )

    action_by_event = {f"event:{index}": action for index, action in enumerate(ordered_actions)}

    def render(selected: list[TransitionUnit], skeleton_style: str) -> str:
        chosen = defaultdict(list)
        for unit in selected:
            chosen[unit.section].append(unit)
        parts = [PROMPT_PREFIX]
        for unit in sorted(chosen.get("initial", []), key=lambda value: value.id):
            parts.append(unit.text)
        for order, record in enumerate(event_records):
            section = f"event:{order}"
            action = action_by_event[section]
            target = record["target_block_id"]
            target_value = f"[{target.split(':')[-1]}]" if target else "unlabeled"
            action_name = _ACTION_NAMES.get(action.action_type, action.action_type)
            if skeleton_style == "verbose":
                parts.append(f"\n--- Event {order}; source step {record['source_step']} ---")
                parts.append(
                    f"ACTION: {action_name} target={target_value} "
                    f"confidence={record['target_confidence']}"
                )
            elif skeleton_style == "compact":
                compact_target = (
                    f"target={target_value}({record['target_confidence']})"
                    if target else "target=-"
                )
                parts.append(
                    f"E{order}@{record['source_step']} ACTION={action_name} {compact_target}"
                )
            else:
                raise ValueError(f"Unknown transition skeleton style: {skeleton_style}")
            for unit in sorted(chosen.get(section, []), key=lambda value: (-value.priority, value.id)):
                parts.append(unit.text)
        final_step = observations[-1].source_step if observations else "none"
        parts.append(f"\n--- TRACE_END; final step {final_step} ---")
        for unit in sorted(chosen.get("final", []), key=lambda value: value.id):
            parts.append(unit.text)
        return "\n".join(parts)

    selected: list[TransitionUnit] = []
    verbose_base_tokens = token_count(render(selected, "verbose"))
    # Switch before the verbose skeleton consumes the entire allowance so a
    # long trace still has room for grounded targets and state-change facts.
    verbose_limit = max(token_count(PROMPT_PREFIX), int(token_budget * 0.8))
    skeleton_style = "verbose" if verbose_base_tokens <= verbose_limit else "compact"
    base_tokens = token_count(render(selected, skeleton_style))
    if base_tokens > token_budget:
        raise ValueError(
            f"Token budget {token_budget} cannot fit {len(event_records)} compact transition "
            f"skeletons ({base_tokens} tokens; verbose={verbose_base_tokens})"
        )

    # First give every event one useful fact when possible, then fill globally
    # by causal priority.  Exact whole-prompt tokenization validates each add.
    selected_ids = set()
    for order in range(len(event_records)):
        candidates = [unit for unit in units if unit.section == f"event:{order}"]
        if not candidates:
            continue
        unit = min(candidates, key=lambda value: (-value.priority, len(value.text), value.id))
        proposed = selected + [unit]
        if token_count(render(proposed, skeleton_style)) <= token_budget:
            selected = proposed
            selected_ids.add(unit.id)
    remaining = [unit for unit in units if unit.id not in selected_ids]
    remaining.sort(key=lambda value: (-value.priority, -value.order, len(value.text), value.id))
    for unit in remaining:
        proposed = selected + [unit]
        if token_count(render(proposed, skeleton_style)) <= token_budget:
            selected = proposed
            selected_ids.add(unit.id)

    prompt = render(selected, skeleton_style)
    tokens = token_count(prompt)
    assert tokens <= token_budget
    refs_by_observation = defaultdict(dict)
    for unit in selected:
        for observation_id, block, role in unit.block_refs:
            refs_by_observation[observation_id].setdefault(block.id, (block, set()))[1].add(role)
    selected_pages = []
    for observation in observations:
        if observation.id not in refs_by_observation:
            continue
        selected_blocks = []
        for block, roles in refs_by_observation[observation.id].values():
            selected_blocks.append({
                "id": block.id, "bbox": block.bbox, "grouping": block.grouping,
                "cell_ids": [cell.id for cell in _block_cells(block)],
                "text": block.text, "roles": sorted(roles),
            })
        selected_pages.append({
            "observation_id": observation.id, "source_step": observation.source_step,
            "source_steps_represented": [observation.source_step],
            "image_path": str(observation.image_path) if observation.image_path else None,
            "selected_blocks": selected_blocks, "action_only": not selected_blocks,
            "trace_end": observation is observations[-1],
        })
    selected_kind_counts = Counter(unit.kind for unit in selected)
    for record in event_records:
        record["selected_fact_kinds"] = sorted({
            unit.kind for unit in selected
            if unit.section == f"event:{record['event_id'][1:]}"
        })
    return {
        "input_prompt": prompt,
        "version": VERSION,
        "stats": {
            "raw_observations": len(observations),
            "after_repeat_folding": len(observations),
            "selected_observations": len(selected_pages),
            "selected_pages_with_ocr": sum(bool(page["selected_blocks"]) for page in selected_pages),
            "selected_action_only_steps": 0,
            "candidate_blocks": sum(len(value) for value in all_blocks.values()),
            "selected_blocks": sum(len(page["selected_blocks"]) for page in selected_pages),
            "candidate_events": len(event_records),
            "selected_events": len(event_records),
            "candidate_units": len(units),
            "selected_units": len(selected),
            "input_tokens": tokens,
            "base_transition_tokens": base_tokens,
            "verbose_base_transition_tokens": verbose_base_tokens,
            "verbose_transition_token_limit": verbose_limit,
            "transition_skeleton_style": skeleton_style,
            "token_budget": token_budget,
            "exact_target_actions": target_totals["exact"],
            "nearby_target_actions": target_totals["nearby"],
            "unlabeled_target_actions": target_totals["unlabeled"],
            "changed_facts": delta_totals["changed"],
            "appeared_facts": delta_totals["appeared"],
            "disappeared_facts": delta_totals["disappeared"],
            "selected_changed_facts": selected_kind_counts["changed"],
            "selected_appeared_facts": selected_kind_counts["appeared"],
            "selected_disappeared_facts": selected_kind_counts["disappeared"],
            "trace_end_selected": True,
            "oversized_blocks_not_selected": 0,
            "unselected_units": len(units) - len(selected),
            "delta_units_dropped_by_event_caps": dropped_delta_units,
        },
        "selected_pages": selected_pages,
        "selected_events": event_records,
        "repeat_groups": {},
    }
