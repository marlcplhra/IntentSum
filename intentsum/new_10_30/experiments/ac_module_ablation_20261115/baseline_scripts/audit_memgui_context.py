"""Compare lightweight context candidates on cached MemGUI-3K observations.

This measures input statistics, not intent quality. Candidates do not read gold
goals, agent reasoning, typed action strings, or evaluator step annotations.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

from PIL import Image
from transformers import T5Tokenizer

from androidworld_data import action_anchor, episode_dirs
from gui_context import filter_pointer_overlay, group_ocr_rows, select_history
from memgui3k_data import image_path, read_episode
from OCRTextGUITrajectoryDataset import (
    ANDROID_CONTROL_ACTION_MAP, filter_top_k_elements, find_target_element_id,
)


VARIANTS = [
    ('legacy_box_last', False, 'last', 'boxes'),
    ('clean_box_last', True, 'last', 'boxes'),
    ('clean_row_last', True, 'last', 'rows'),
    ('clean_ratio_last', True, 'last', 'ratio'),
    ('clean_capacity_last', True, 'last', 'capacity'),
    ('clean_box_uniform', True, 'uniform', 'boxes'),
    ('clean_box_dedup_uniform', True, 'dedup_uniform', 'boxes'),
    ('clean_box_coverage', True, 'coverage', 'boxes'),
    ('clean_capacity_coverage', True, 'coverage', 'capacity'),
]
ACTION_NAMES = {**ANDROID_CONTROL_ACTION_MAP, 'status': 'TASK_COMPLETE',
                'keyboard_enter': 'PRESS_ENTER'}


def load_frames(
    episode: Path, ocr_root: Path, threshold: float, window: int | None = None,
) -> list[dict]:
    """Read full released observations; labels are used only by schema validation."""
    steps, _, image_root = read_episode(episode)
    frames = []
    previous_touch = None
    sizes = {}
    offset = max(0, len(steps) - window) if window else 0
    # The production loader propagates touch anchors through the full action
    # history even when only the last N screenshots enter the prompt.
    for prior in steps[:offset]:
        prior_path = image_path(image_root, prior['screenshot'])
        with Image.open(prior_path) as image:
            width, height = image.size
        anchor = action_anchor(prior, width, height)
        if prior['action']['action_type'] == 'input_text' and anchor is None:
            anchor = previous_touch
        if prior['action']['action_type'] in {'click', 'long_press', 'input_text'} and anchor is not None:
            previous_touch = anchor
    for step in steps[offset:]:
        path = image_path(image_root, step['screenshot'])
        if path not in sizes:
            with Image.open(path) as image:
                sizes[path] = image.size
        width, height = sizes[path]
        cache = ocr_root / episode.name / f'{path.stem}_res.json'
        data = json.loads(cache.read_text())
        positions, texts = [], []
        for text, confidence, polygon in zip(data['rec_texts'], data['rec_scores'], data['rec_polys']):
            # Match the production loader; changing the short-text rule is a
            # separate ablation, not silently bundled with row selection.
            if confidence < threshold or len(text.strip()) <= 1:
                continue
            xs, ys = zip(*polygon)
            positions.append([min(ys) / height, min(xs) / width,
                              max(ys) / height, max(xs) / width])
            texts.append(text)
        action = step['action']
        anchor = action_anchor(step, width, height)
        if action['action_type'] == 'input_text' and anchor is None:
            anchor = previous_touch
        if action['action_type'] in {'click', 'long_press', 'input_text'} and anchor is not None:
            previous_touch = anchor
        frames.append({
            'source_step': step['step'], 'ordinal': offset + len(frames),
            'trajectory_steps': len(steps),
            'positions': positions, 'texts': texts, 'action': action,
            'anchor': anchor, 'width': width, 'height': height,
        })
    return frames


def clean_frames(frames: list[dict]) -> list[dict]:
    """Make filtered views while preserving originals for a paired comparison."""
    result = []
    for frame in frames:
        positions, texts = filter_pointer_overlay(frame['positions'], frame['texts'])
        result.append({**frame, 'positions': positions, 'texts': texts})
    return result


def anchor_for(frame: dict) -> tuple[float, float]:
    """Use exactly the production fallback anchors for non-interaction actions."""
    if frame['action']['action_type'] in {'click', 'long_press', 'input_text'} and frame['anchor']:
        return frame['anchor']
    return (0.5, 0.5) if frame['action']['action_type'] == 'status' else (0.2, 0.5)


def render_prompt(frames: list[dict], selected: list[set[int]], start_number: int = 1) -> str:
    """Keep the production text format; change selection rather than wording."""
    parts = ['Task: Predict user intent from GUI history.']
    for number, (frame, ids) in enumerate(zip(frames, selected), start_number):
        original_ids = sorted(ids)
        elements = filter_top_k_elements(
            [frame['positions'][i] for i in original_ids],
            [frame['texts'][i] for i in original_ids], anchor_for(frame),
            strategy='none', img_height=frame['height'], img_width=frame['width'],
        )
        parts.extend([f'\n--- Step {number} ---', 'Context Elements:'])
        for element in elements:
            parts.append(f"[{original_ids[element['id']]}] '{element['text']}'")
        action_type = frame['action']['action_type']
        target = find_target_element_id(frame['positions'], anchor_for(frame)) if action_type in {
            'click', 'long_press', 'input_text',
        } else -1
        action = ACTION_NAMES.get(action_type, action_type)
        parts.append(f'Action: {action} on [{target}]' if target in ids else f'Action: {action}')
    return '\n'.join(parts)


def ranked_rows(frame: dict) -> list[tuple[float, list[int]]]:
    """Rank whole rows by visible position, action locality, and value content."""
    rows = group_ocr_rows(frame['positions'], frame['texts'])
    anchor_y, anchor_x = anchor_for(frame)
    target = find_target_element_id(frame['positions'], (anchor_y, anchor_x)) if frame['anchor'] else -1
    ranked = []
    for number, row in enumerate(rows):
        distance = min(math.hypot(
            ((frame['positions'][i][0] + frame['positions'][i][2]) / 2 - anchor_y)
            * frame['height'] / frame['width'],
            (frame['positions'][i][1] + frame['positions'][i][3]) / 2 - anchor_x,
        ) for i in row)
        has_value = any(any(char.isdigit() for char in frame['texts'][i]) for i in row)
        score = 0.3 / (1 + number) + 0.5 / (1 + 8 * distance) + 0.2 * has_value
        if target in row:
            score += 2
        ranked.append((score, row))
    return sorted(ranked, key=lambda pair: pair[0], reverse=True)


def build_candidate(
    frames: list[dict], strategy: str, top_k: int, ratio: float,
    token_count, budget: int,
) -> tuple[str, list[set[int]]]:
    """Pack rows under an exact tokenizer budget; legacy boxes retain truncation.

    'rows' expands a fixed top-k cell budget to whole rows; 'ratio' chooses a
    bounded proportion of page rows; 'capacity' distributes tokens by sqrt(page
    content capacity), then fills leftover space with complete rows.
    """
    selected = [set() for _ in frames]
    if strategy == 'boxes':
        for frame, ids in zip(frames, selected):
            ids.update(e['id'] for e in filter_top_k_elements(
                frame['positions'], frame['texts'], anchor_for(frame), top_k=top_k,
                strategy='weighted', alpha=0.5,
                img_height=frame['height'], img_width=frame['width'],
            ))
        return render_prompt(frames, selected), selected
    ranked = [ranked_rows(frame) for frame in frames]
    skeleton = render_prompt(frames, selected)
    if token_count(skeleton) > budget:
        raise ValueError('Source budget cannot fit the selected action skeleton')
    remaining = budget - token_count(skeleton)
    estimated_tokens = token_count(skeleton)
    local_costs = [token_count(render_prompt([frame], [set()], i + 1))
                   for i, frame in enumerate(frames)]
    accepted_rows = []

    def try_add(index: int, row: list[int]) -> bool:
        nonlocal estimated_tokens
        selected[index].update(row)
        updated = token_count(render_prompt([frames[index]], [selected[index]], index + 1))
        delta = updated - local_costs[index]
        if estimated_tokens + delta > budget:
            selected[index].difference_update(row)
            return False
        estimated_tokens += delta
        local_costs[index] = updated
        accepted_rows.append((index, row))
        return True

    weights = [math.sqrt(max(1, token_count(' '.join(frame['texts'])) - 1)) for frame in frames]
    quotas = [remaining * weight / max(1, sum(weights)) for weight in weights]
    used = [0] * len(frames)
    rows_added = [0] * len(frames)
    pending = []
    for i, choices in enumerate(ranked):
        row_limit = max(3, min(20, math.ceil(ratio * len(choices))))
        for score, row in choices:
            if strategy == 'rows' and len(selected[i]) >= top_k:
                break
            if strategy == 'ratio' and rows_added[i] >= row_limit:
                break
            text_cost = token_count('\n'.join(f"[{j}] '{frames[i]['texts'][j]}'" for j in row))
            if strategy == 'capacity' and used[i] + text_cost > quotas[i]:
                pending.append((score / math.sqrt(max(1, text_cost)), i, row))
                continue
            if try_add(i, row):
                used[i] += text_cost
                rows_added[i] += 1
    if strategy == 'capacity':
        for _, i, row in sorted(pending, key=lambda item: item[0], reverse=True):
            try_add(i, row)
    prompt = render_prompt(frames, selected)
    # A final whole-prompt check handles tokenizer boundary interactions; repair
    # removes complete rows, never arbitrary leftmost tokens or action headers.
    while token_count(prompt) > budget:
        index, row = accepted_rows.pop()
        selected[index].difference_update(row)
        prompt = render_prompt(frames, selected)
    return prompt, selected


def summarize(rows: list[dict]) -> dict:
    """Aggregate paired descriptive metrics; none is task-level accuracy."""
    summary = {}
    for name, *_ in VARIANTS:
        subset = [row for row in rows if row['variant'] == name]
        summary[name] = {
            'episodes': len(subset),
            'mean_input_tokens': mean(r['tokens_before_truncation'] for r in subset),
            'truncated_fraction': mean(r['tokens_before_truncation'] > r['token_budget'] for r in subset),
            'mean_selected_steps': mean(len(r['selected_source_steps']) for r in subset),
            'mean_temporal_span': mean(r['temporal_span'] for r in subset),
            'mean_whole_row_fraction_before_truncation': mean(r['whole_row_fraction'] for r in subset),
            'mean_build_ms': mean(r['build_ms'] for r in subset),
        }
    return summary


def main() -> None:
    """Audit a seeded train/validation sample without changing model artifacts."""
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, default=project / 'datasets/memgui3k')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    parser.add_argument('--sample', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--history_steps', type=int, default=7)
    parser.add_argument('--history_scope', choices=['window', 'full'], default='window',
                        help='window compares OCR in the last-N window; full requires complete OCR')
    parser.add_argument('--missing_ocr', choices=['error', 'skip_episode'], default='error',
                        help='Explicitly opt into a potentially biased cache-complete subset')
    parser.add_argument('--top_k', type=int, default=10)
    parser.add_argument('--ratio', type=float, default=0.35)
    parser.add_argument('--ocr_thresh', type=float, default=0.8)
    parser.add_argument('--max_source_length', type=int, default=1024)
    parser.add_argument('--model', type=Path, default=project.parent.parent / 'LLM/flan-t5-base')
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()
    if args.sample == 0 or args.sample < -1 or not 0 < args.ratio <= 1:
        parser.error('sample must be -1 or positive; ratio must lie in (0, 1]')
    if args.history_steps <= 0 or args.top_k <= 0 or args.max_source_length <= 0:
        parser.error('history_steps, top_k, and max_source_length must be positive')
    tokenizer = T5Tokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.model_max_length = 10**9  # Count full inputs without truncation warnings.
    def token_count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=True))
    episodes = episode_dirs(args.data_root / args.split)
    if 0 < args.sample < len(episodes):
        episodes = sorted(random.Random(args.seed).sample(episodes, args.sample))
    if not episodes:
        parser.error('No episodes found')
    skipped = []
    available = []
    for episode in episodes:
        steps = json.loads((episode / 'input.json').read_text())['trajectory']
        if args.history_scope == 'window':
            steps = steps[-args.history_steps:]
        missing = [step['screenshot'] for step in steps if not (
            args.data_root / 'ocr' / episode.name / f"{Path(step['screenshot']).stem}_res.json"
        ).is_file()]
        if missing:
            if args.missing_ocr == 'error':
                parser.error(f'{episode.name}: {len(missing)} missing OCR screens. '
                             'Fill uncapped OCR before a full-history comparison, or explicitly '
                             'use --missing_ocr skip_episode for a biased diagnostic subset.')
            skipped.append({'episode_id': episode.name, 'missing_screens': len(missing)})
        else:
            available.append(episode)
    episodes = available
    if not episodes:
        parser.error('No cache-complete episodes remain under the requested scope')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, diagnostics = [], []
    removed, total, started = 0, 0, time.perf_counter()
    for index, episode in enumerate(episodes, 1):
        frames = load_frames(
            episode, args.data_root / 'ocr', args.ocr_thresh,
            args.history_steps if args.history_scope == 'window' else None,
        )
        clean = clean_frames(frames)
        total += sum(len(frame['texts']) for frame in frames)
        removed += sum(len(a['texts']) - len(b['texts']) for a, b in zip(frames, clean))
        for name, denoise, history, strategy in VARIANTS:
            begin = time.perf_counter()
            retained = select_history(clean if denoise else frames, args.history_steps, history)
            prompt, selected = build_candidate(
                retained, strategy, args.top_k, args.ratio, token_count, args.max_source_length,
            )
            elapsed = (time.perf_counter() - begin) * 1000
            full, touched = 0, 0
            for frame, ids in zip(retained, selected):
                for row in group_ocr_rows(frame['positions'], frame['texts']):
                    if ids.intersection(row):
                        touched += 1
                        full += set(row).issubset(ids)
            ordinals = [frame['ordinal'] for frame in retained]
            tokens = token_count(prompt)
            row = {
                'episode_id': episode.name, 'variant': name,
                'raw_steps': frames[0]['trajectory_steps'], 'available_steps': len(frames),
                'selected_source_steps': [frame['source_step'] for frame in retained],
                'tokens_before_truncation': tokens, 'token_budget': args.max_source_length,
                'temporal_span': (max(ordinals) - min(ordinals)) / max(1, frames[0]['trajectory_steps'] - 1),
                'whole_row_fraction': full / max(1, touched), 'build_ms': elapsed,
            }
            rows.append(row)
            if index <= 3:
                diagnostics.append({**row, 'input_prompt': prompt})
        if index % 10 == 0 or index == len(episodes):
            print(f'Audited {index}/{len(episodes)} episodes', flush=True)
    summary = {
        'scope': 'input diagnostics only; no retraining or downstream evaluation',
        'history_scope': args.history_scope, 'skipped_missing_ocr': skipped,
        'split': args.split, 'seed': args.seed, 'model_tokenizer': str(args.model),
        'config': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'episode_ids': [episode.name for episode in episodes],
        'manifest_sha256': hashlib.sha256((args.data_root / 'manifest.json').read_bytes()).hexdigest(),
        'ocr_elements_before_filter': total, 'pointer_overlay_elements_removed': removed,
        'removed_fraction': removed / max(1, total),
        'total_wall_seconds': time.perf_counter() - started,
        'variants': summarize(rows),
        'limitations': [
            'Row completeness and temporal span are structural diagnostics, not critical-event recall.',
            'Row completeness is measured before any legacy tokenizer truncation.',
            'Build times exclude OCR extraction and disk reads and include repeated tokenizer calls.',
            'The shared legacy OCR rule excludes single-character text in every variant.',
            'Candidate parameters are fixed hypotheses, not tuned or validated task-quality winners.',
            'Window-scope results cannot validate full-history compression or recover earlier observations.',
            'Skipping missing OCR selects cache-complete episodes and may bias the length distribution.',
        ],
    }
    for name, data in [('summary.json', summary), ('per_episode.json', rows), ('examples.json', diagnostics)]:
        (args.output_dir / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    with (args.output_dir / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['variant', *next(iter(summary['variants'].values())).keys()])
        writer.writeheader()
        writer.writerows({'variant': name, **values} for name, values in summary['variants'].items())
    lines = [f'# MemGUI-3K 输入对照：{args.split}', '',
             f'{len(episodes)} 条轨迹；seed={args.seed}；token budget={args.max_source_length}。仅输入统计，不代表 BiFact 性能。', '',
             '| 策略 | 平均 token | 超限比例 | 时间覆盖跨度 | 整行比例（截断前） | 构造 ms |',
             '|---|---:|---:|---:|---:|---:|']
    for name, value in summary['variants'].items():
        lines.append(f'| {name} | {value["mean_input_tokens"]:.1f} | {value["truncated_fraction"]:.1%} | '
                     f'{value["mean_temporal_span"]:.3f} | {value["mean_whole_row_fraction_before_truncation"]:.1%} | '
                     f'{value["mean_build_ms"]:.1f} |')
    lines.extend(['', *summary['limitations']])
    (args.output_dir / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'output_dir': str(args.output_dir), 'removed_fraction': summary['removed_fraction'],
                      'wall_seconds': summary['total_wall_seconds']}, indent=2))


if __name__ == '__main__':
    main()
