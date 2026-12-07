"""Deterministic QWERTY OCR filtering in normalized screenshot coordinates.

Inspect raw OCR before confidence filtering, while cell IDs still refer to the
original cache. No screenshot resizing, model calls, or privileged labels enter
these rules. The caller retains the raw cache for inspection.
"""

import re
import unicodedata
from statistics import median
from typing import Protocol, TypeVar

VERSION = 'qwerty_rules_v1'
_KEY_ROWS = ('qwertyuiop', 'asdfghjkl', 'zxcvbnm')
_MODE_KEYS = {'?123', '123', '!#1', '=\\<', 'abc', 'space', '⌫', '⌨'}
_TOOLBAR = {'gif', 'gifs'}


class Cell(Protocol):
    id: int
    text: str
    bbox: tuple[float, float, float, float]
    confidence: float


T = TypeVar('T', bound=Cell)


def _text(text: str) -> str:
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def _key_letters(text: str) -> str:
    text = _text(text)
    # Superscript/digit labels and OCR punctuation on individual keys are common.
    # Never strip arbitrary words down to a coincidental QWERTY substring.
    if not text or any(char.isalpha() and char not in 'abcdefghijklmnopqrstuvwxyz' for char in text):
        return ''
    letters = ''.join(re.findall('[a-z]', text))
    if not letters or len(letters) > 10:
        return ''
    for row in _KEY_ROWS:
        if all(char in row for char in letters):
            indices = [row.index(char) for char in letters]
            if all(0 < b - a <= 3 for a, b in zip(indices, indices[1:])):
                return letters
    return ''


def _box(cells: list[Cell]) -> tuple[float, float, float, float]:
    return (min(c.bbox[0] for c in cells), min(c.bbox[1] for c in cells),
            max(c.bbox[2] for c in cells), max(c.bbox[3] for c in cells))


def filter_keyboard_cells(cells: list[T]) -> tuple[list[T], dict]:
    """Remove confirmed keyboard regions, preserving input order and original IDs.

    A region needs ordered runs of >=4 letters on two QWERTY rows, or a very
    wide >=8-letter row, or an ordered run plus a keyboard mode key. A lone
    short, widely spaced QWER-style fragment removes only its own cells.
    """
    candidates = []
    for cell in cells:
        x1, y1, x2, y2 = cell.bbox
        letters = _key_letters(cell.text)
        if letters and (y1 + y2) / 2 >= .45 and .005 <= y2 - y1 <= .09 and x2 > x1:
            candidates.append((cell, letters))
    rows = []
    for cell, letters in sorted(candidates, key=lambda pair: sum(pair[0].bbox[1::2])):
        center = (cell.bbox[1] + cell.bbox[3]) / 2
        match = next((row for row in reversed(rows[-3:]) if abs(center - median(
            (c.bbox[1] + c.bbox[3]) / 2 for c, _ in row)) <= max(.008, .5 * median(
                c.bbox[3] - c.bbox[1] for c, _ in row))), None)
        if match is None:
            rows.append([(cell, letters)])
        else:
            match.append((cell, letters))
    seeds = []
    for row in rows:
        ordered = sorted(row, key=lambda pair: (pair[0].bbox[0] + pair[0].bbox[2]) / 2)
        glyphs = [(char, cell) for cell, letters in ordered for char in letters]
        for row_index, keyboard_row in enumerate(_KEY_ROWS):
            best, run = [], []
            for char, cell in glyphs:
                if char not in keyboard_row:
                    run = []
                    continue
                position = keyboard_row.index(char)
                if run and not 0 < position - run[-1][0] <= 3:
                    run = []
                run.append((position, cell, char))
                if len(run) > len(best):
                    best = list(run)
            if len(best) < 4 or best[-1][0] - best[0][0] + 1 - len(best) > 2:
                continue
            matched = list({cell.id: cell for _, cell, _ in best}.values())
            bbox = _box(matched)
            pitch = (bbox[2] - bbox[0]) / len(best)
            if bbox[2] - bbox[0] < .25 or not .04 <= pitch <= .16:
                continue
            seeds.append({'row': row_index, 'text': ''.join(char for _, _, char in best),
                          'bbox': bbox, 'cell_ids': [cell.id for cell in matched],
                          'letter_count': len(best)})
    # A query may itself be "qwerty" immediately above the real keyboard.
    # Prefer the lower occurrence of the same row pattern at overlapping x.
    seeds = [seed for seed in seeds if not any(
        other['row'] == seed['row']
        and .025 <= (other['bbox'][1] + other['bbox'][3]
                     - seed['bbox'][1] - seed['bbox'][3]) / 2 <= .18
        and min(seed['bbox'][2], other['bbox'][2]) - max(seed['bbox'][0], other['bbox'][0])
            >= .4 * min(seed['bbox'][2] - seed['bbox'][0], other['bbox'][2] - other['bbox'][0])
        for other in seeds)]
    regions, removed_ids = [], set()
    if seeds:
        # A normal keyboard has successive rows separated by a small vertical gap.
        confirmed = []
        for seed in seeds:
            cy = (seed['bbox'][1] + seed['bbox'][3]) / 2
            partners = [other for other in seeds if other['row'] != seed['row']
                        and 0 < ((other['bbox'][1] + other['bbox'][3]) / 2 - cy)
                        * (other['row'] - seed['row'])
                        and .02 <= abs((other['bbox'][1] + other['bbox'][3]) / 2 - cy) <= .18]
            controls = any(_text(cell.text) in _MODE_KEYS
                           and seed['bbox'][3] <= cell.bbox[1] <= seed['bbox'][3] + .25
                           for cell in cells)
            wide_row = seed['letter_count'] >= 8 and seed['bbox'][2] - seed['bbox'][0] >= .6
            if partners or controls or wide_row:
                confirmed.append(seed)
        if confirmed:
            boxes = [seed['bbox'] for seed in confirmed]
            left, right = min(b[0] for b in boxes), max(b[2] for b in boxes)
            top = min(b[1] for b in boxes)
            heights = [b[3] - b[1] for b in boxes]
            centers = sorted(set((b[1] + b[3]) / 2 for b in boxes))
            gaps = [b - a for a, b in zip(centers, centers[1:]) if .02 <= b - a <= .12]
            pitch = median(gaps) if gaps else max(.045, 1.8 * median(heights))
            # Even if QWERTY was too noisy to seed detection, ASDF + ZXCV imply
            # the missing top row. Do not leave its isolated letters behind.
            top = min(seed['bbox'][1] - seed['row'] * pitch for seed in confirmed)
            bottom = max(seed['bbox'][3] + (3.4 - seed['row']) * pitch for seed in confirmed)
            if right - left >= .6:
                left, right = 0., 1.
            else:
                left, right = max(0., left - .04), min(1., right + .04)
            # Extend upward only with a recognized keyboard toolbar anchor.
            toolbar = [cell for cell in cells if _text(cell.text) in _TOOLBAR
                       and 0 <= top - cell.bbox[3] <= .10
                       and left <= (cell.bbox[0] + cell.bbox[2]) / 2 <= right]
            top = min([top - .015] + [cell.bbox[1] - .01 for cell in toolbar])
            bottom = 1. if bottom >= .92 else min(1., bottom)
            region = (left, max(.45, top), right, bottom)
            regions.append(region)
            for cell in cells:
                x1, y1, x2, y2 = cell.bbox
                overlap = max(0., min(x2, region[2]) - max(x1, region[0])) * max(
                    0., min(y2, region[3]) - max(y1, region[1]))
                area = max(1e-9, (x2 - x1) * (y2 - y1))
                if overlap / area >= .7:
                    removed_ids.add(cell.id)
        else:
            for seed in seeds:
                if (4 <= seed['letter_count'] <= 5 and seed['bbox'][1] >= .6
                        and seed['bbox'][2] - seed['bbox'][0] >= .3):
                    removed_ids.update(seed['cell_ids'])
    kept = [cell for cell in cells if cell.id not in removed_ids]
    report = {'version': VERSION, 'detected': bool(removed_ids),
              'input_cells': len(cells), 'kept_cells': len(kept),
              'removed_count': len(removed_ids), 'regions': regions, 'seeds': seeds,
              'removed_cells': [{'id': cell.id, 'text': cell.text, 'bbox': cell.bbox,
                                 'confidence': cell.confidence,
                                 'reason': 'keyboard_region' if regions else 'keyboard_letter_run'}
                                for cell in cells if cell.id in removed_ids]}
    return kept, report
