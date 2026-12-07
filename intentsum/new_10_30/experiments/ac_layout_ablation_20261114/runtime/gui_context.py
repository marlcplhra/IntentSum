"""CPU-only GUI context utilities using observable OCR boxes and actions.

Overlay filtering is used in training. Row grouping and history selection are
experimental candidates for the offline audit, not validated training defaults.
"""

import math
import re
from collections import Counter
from statistics import median


_POINTER_FIELD = re.compile(
    r"^[\s\[({|]*(?:[lI]?(d[xy])|([xy]v)|(prs)|(size)|(p))\s*[:：]",
    re.IGNORECASE,
)
_CLOCK = re.compile(r"^\d{1,2}\s*[:·]\s*\d{2}(?:\s*[apm\d]+)?$", re.IGNORECASE)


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


def filter_pointer_overlay(positions: list, texts: list[str]) -> tuple[list, list[str]]:
    """Remove the detected strip without changing coordinates or raw caches."""
    removed = pointer_overlay_indices(positions, texts)
    return (
        [box for index, box in enumerate(positions) if index not in removed],
        [text for index, text in enumerate(texts) if index not in removed],
    )


def group_ocr_rows(positions: list, texts: list[str]) -> list[list[int]]:
    """Group aligned OCR boxes into indivisible rows, preserving cell IDs."""
    indices = [i for i, text in enumerate(texts) if text.strip()]
    if not indices:
        return []
    typical_height = median(max(0.001, positions[i][2] - positions[i][0]) for i in indices)
    tolerance = max(0.002, min(0.012, typical_height * 0.5))
    indices.sort(key=lambda i: ((positions[i][0] + positions[i][2]) / 2, positions[i][1]))
    rows = []
    for index in indices:
        center = (positions[index][0] + positions[index][2]) / 2
        if not rows or abs(center - rows[-1][0]) > tolerance:
            rows.append((center, [index]))
        else:
            rows[-1][1].append(index)
    return [sorted(row, key=lambda i: positions[i][1]) for _, row in rows]


def frame_signature(frame: dict) -> tuple:
    """Describe visible state and outgoing action; never inspect typed strings."""
    cells = []
    for box, text in zip(frame['positions'], frame['texts']):
        clean = ' '.join(text.casefold().split())
        if box[0] < 0.08 and _CLOCK.fullmatch(clean):
            continue
        # Keep numbers and field values exact. A one-digit change prevents merging.
        cells.append((clean, round((box[0] + box[2]) / 2, 2), round(box[1], 2)))
    action = frame['action']
    anchor = frame.get('anchor')
    target = tuple(round(value, 2) for value in anchor) if anchor else None
    return tuple(sorted(cells)), action['action_type'], target


def compress_repeated_blocks(frames: list[dict], max_period: int = 4) -> list[dict]:
    """Fold exact consecutive state/action cycles, preserving first/last cycles.

    Compare bounded periods, not every pair of historical frames. This conservative
    baseline intentionally keeps near duplicates when OCR or field values change.
    Repetition counts and source steps stay in metadata for traceability.
    """
    signatures = [frame_signature(frame) for frame in frames]
    result = []
    index = 0
    while index < len(frames):
        best_period, best_end = 1, index + 1
        for period in range(1, max_period + 1):
            if index + period > len(frames):
                break
            end = index + period
            block = signatures[index:end]
            while end + period <= len(frames) and signatures[end:end + period] == block:
                end += period
            if end - index >= 3 * period and end > best_end:
                best_period, best_end = period, end
        if best_end - index >= 3 * best_period:
            count = (best_end - index) // best_period
            for offset in range(best_period):
                first = dict(frames[index + offset])
                first['repeat_count'] = count
                first['repeated_source_steps'] = [
                    frames[start + offset]['source_step']
                    for start in range(index, best_end, best_period)
                ]
                result.append(first)
            result.extend(frames[best_end - best_period:best_end])
            index = best_end
        else:
            result.append(frames[index])
            index += 1
    return result


def uniform_indices(count: int, limit: int) -> list[int]:
    """Sample chronological endpoints and evenly spaced intermediate states."""
    if count <= limit:
        return list(range(count))
    if limit == 1:
        return [count - 1]
    return [round(index * (count - 1) / (limit - 1)) for index in range(limit)]


def select_history(frames: list[dict], limit: int, policy: str) -> list[dict]:
    """Select observations without knowing the intent label or app metadata."""
    if limit <= 0:
        raise ValueError('History limit must be positive')
    if policy == 'last':
        return frames[-limit:]
    if policy == 'uniform':
        return [frames[i] for i in uniform_indices(len(frames), limit)]
    if policy not in {'dedup_uniform', 'coverage'}:
        raise ValueError(f'Unknown history policy: {policy}')
    frames = compress_repeated_blocks(frames)
    if policy == 'dedup_uniform' or len(frames) <= limit:
        return [frames[i] for i in uniform_indices(len(frames), limit)]
    if limit == 1:
        return frames[-1:]
    features = []
    for frame in frames:
        # Row identity retains the association of an entity and its visible values.
        rows = group_ocr_rows(frame['positions'], frame['texts'])
        values = {'row:' + ' | '.join(frame['texts'][i].casefold() for i in row) for row in rows}
        values.add('action:' + frame['action']['action_type'])
        features.append(values)
    frequency = Counter(feature for values in features for feature in values)
    chosen = {0, len(frames) - 1}
    covered = set.union(*(features[i] for i in chosen))
    while len(chosen) < limit:
        def score(index: int) -> tuple[float, int]:
            gain = sum(1 / math.sqrt(frequency[value]) for value in features[index] - covered)
            cost = max(1, sum(len(text) for text in frames[index]['texts']))
            distance = min(abs(index - selected) for selected in chosen) / len(frames)
            return gain / math.sqrt(cost) + distance, -index
        selected = max((i for i in range(len(frames)) if i not in chosen), key=score)
        chosen.add(selected)
        covered.update(features[selected])
    return [frames[i] for i in sorted(chosen)]
