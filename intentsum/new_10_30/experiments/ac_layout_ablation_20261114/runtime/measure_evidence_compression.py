"""Measure full-history page counts before/after evidence compression on CPU."""

import argparse
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from PIL import Image, ImageDraw
from transformers import T5Tokenizer

from androidworld_data import episode_dirs
from evidence_context import VERSION, compress_evidence
from evidence_data import load_memgui_evidence, missing_ocr_paths


def percentile(values: list[int], fraction: float) -> float:
    """Use a simple nearest-rank statistic without another numerical dependency."""
    return sorted(values)[round((len(values) - 1) * fraction)]


def preview(pages: list[dict], target: Path) -> None:
    """Write a compact diagnostic figure with selected OCR blocks outlined."""
    pages = [page for page in pages if page['image_path']][:12]
    if not pages:
        return
    columns, width, height = min(6, len(pages)), 190, 450
    sheet = Image.new('RGB', (columns * width, ((len(pages) + columns - 1) // columns) * height), '#eef2f6')
    draw = ImageDraw.Draw(sheet)
    for index, page in enumerate(pages):
        with Image.open(page['image_path']) as image:
            image = image.convert('RGB')
            image.thumbnail((180, 410))
        x = index % columns * width + (width - image.width) // 2
        y = index // columns * height + 32
        sheet.paste(image, (x, y))
        for block in page['selected_blocks']:
            x1, y1, x2, y2 = block['bbox']
            draw.rectangle((x + int(x1 * image.width), y + int(y1 * image.height),
                            x + int(x2 * image.width), y + int(y2 * image.height)), outline='#d32f2f', width=2)
        suffix = ' (action only)' if page['action_only'] else ''
        draw.text((index % columns * width + 5, index // columns * height + 8),
                  f'Step {page["source_step"]}{suffix}', fill='black')
    sheet.save(target, quality=92)


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_root', type=Path, default=project / 'datasets/memgui3k')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    parser.add_argument('--sample', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--token_budgets', type=int, nargs='+', default=[1024])
    parser.add_argument('--ocr_thresh', type=float, default=0.8)
    parser.add_argument('--missing_ocr', choices=['error', 'skip_episode'], default='error')
    parser.add_argument('--model', type=Path, default=project.parent.parent / 'LLM/flan-t5-base')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--backup_dir', type=Path)
    args = parser.parse_args()
    if any(budget <= 0 for budget in args.token_budgets) or args.sample == 0 or args.sample < -1:
        parser.error('Budgets/sample must be positive, or sample=-1')
    if (args.output_dir / 'summary.json').exists():
        parser.error('Choose a fresh output directory to preserve previous measurements')
    available, missing = [], []
    episodes = episode_dirs(args.data_root / args.split)
    for episode in episodes:
        absent = missing_ocr_paths(episode, args.data_root / 'ocr')
        if absent:
            missing.append({'episode_id': episode.name, 'missing_ocr_count': len(absent)})
        else:
            available.append(episode)
    if missing and args.missing_ocr == 'error':
        parser.error(f'{len(missing)}/{len(episodes)} episodes lack full-history OCR; '
                     'use explicit --missing_ocr skip_episode only for a partial-cache diagnostic')
    if 0 < args.sample < len(available):
        available = sorted(random.Random(args.seed).sample(available, args.sample))
    if not available:
        parser.error('No complete-history episodes are currently available')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    source_files = ['evidence_context.py', 'evidence_data.py', 'measure_evidence_compression.py']
    config.update(
        version=VERSION, scope='input compression only; no generation quality evaluation',
        split_episodes=len(episodes), tested_episode_ids=[episode.name for episode in available],
        excluded_missing_ocr=missing,
        manifest_sha256=hashlib.sha256((args.data_root / 'manifest.json').read_bytes()).hexdigest(),
        source_sha256={name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                       for name in source_files},
    )
    (args.output_dir / 'run_config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
    print(f'Frozen sample: {len(available)}/{len(episodes)} {args.split} trajectories; '
          f'{len(missing)} missing complete OCR', flush=True)
    tokenizer = T5Tokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.model_max_length = 10**9
    def token_count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=True))
    rows, details, errors = [], [], []
    started = time.perf_counter()
    for index, episode in enumerate(available, 1):
        try:
            begin = time.perf_counter()
            observations, actions, label = load_memgui_evidence(episode, args.data_root / 'ocr', args.ocr_thresh)
            load_ms = (time.perf_counter() - begin) * 1000
            for budget in args.token_budgets:
                begin = time.perf_counter()
                result = compress_evidence(observations, actions, token_count, budget)
                stats = result['stats']
                record = {
                    'episode_id': episode.name, 'token_budget': budget,
                    'released_steps': label.get('released_steps', len(observations)),
                    **stats, 'load_ms': load_ms,
                    'compression_ms': (time.perf_counter() - begin) * 1000,
                    'selected_source_steps': [p['source_step'] for p in result['selected_pages']],
                }
                rows.append(record)
                details.append({**record, **result, 'gold_for_review_only': label['goal']})
        except (OSError, ValueError) as error:
            errors.append({'episode_id': episode.name, 'error': str(error)})
        if index % 10 == 0 or index == len(available):
            print(f'Measured {index}/{len(available)} trajectories; errors={len(errors)}', flush=True)
    (args.output_dir / 'errors.json').write_text(json.dumps(errors, indent=2) + '\n')
    if not rows:
        raise RuntimeError('Every selected trajectory failed; see errors.json')
    by_budget = defaultdict(list)
    for row in rows:
        by_budget[row['token_budget']].append(row)
    summaries = {}
    for budget, subset in by_budget.items():
        raw = [r['raw_observations'] for r in subset]
        selected = [r['selected_observations'] for r in subset]
        summaries[str(budget)] = {
            'episodes': len(subset), 'mean_original_steps': mean(raw),
            'mean_after_repeat_folding': mean(r['after_repeat_folding'] for r in subset),
            'mean_selected_steps': mean(selected), 'median_selected_steps': median(selected),
            'min_selected_steps': min(selected), 'max_selected_steps': max(selected),
            'p90_selected_steps': percentile(selected, 0.9),
            'mean_pages_with_ocr': mean(r['selected_pages_with_ocr'] for r in subset),
            'mean_action_only_steps': mean(r['selected_action_only_steps'] for r in subset),
            'step_reduction_micro': 1 - sum(selected) / sum(raw),
            'repeat_folding_reduction_micro': 1 - sum(r['after_repeat_folding'] for r in subset) / sum(raw),
            'mean_input_tokens': mean(r['input_tokens'] for r in subset),
            'mean_compression_ms': mean(r['compression_ms'] for r in subset),
            'counts_above_seven': sum(value > 7 for value in selected),
        }
    summary = {**config, 'budgets': summaries, 'failed_episodes': errors,
               'wall_seconds': time.perf_counter() - started,
               'limitations': [
                   'Cache-complete subset may be biased; excluded episodes are listed explicitly.',
                   'Original steps exclude previously removed memory actions; released_steps is separate.',
                   'Selected observations retain only selected OCR blocks/actions, not all screenshot content.',
                   'Budget selection is lossy; it is reported separately from verified repeat folding.',
                   'No BiFact/generation performance was measured. More compression does not imply better quality.',
               ]}
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    (args.output_dir / 'per_episode.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
    (args.output_dir / 'details.json').write_text(json.dumps(details, ensure_ascii=False, indent=2) + '\n')
    with (args.output_dir / 'per_episode.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = [f'# Evidence compression: {args.split}', '',
             f'Frozen sample: {len(available)}/{len(episodes)} trajectories; seed={args.seed}; tokenizer={args.model}.',
             f'Excluded for incomplete OCR: {len(missing)}. Failures: {len(errors)}.', '',
             '| Token budget | Episodes | Original mean | After repeat folding | Selected mean | Median | Range | Step reduction |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for budget, values in summaries.items():
        lines.append(f'| {budget} | {values["episodes"]} | {values["mean_original_steps"]:.2f} | '
                     f'{values["mean_after_repeat_folding"]:.2f} | {values["mean_selected_steps"]:.2f} | '
                     f'{values["median_selected_steps"]} | {values["min_selected_steps"]}-{values["max_selected_steps"]} | '
                     f'{values["step_reduction_micro"]:.1%} |')
    main_budget = 1024 if 1024 in by_budget else args.token_budgets[0]
    main_records = sorted([r for r in details if r['token_budget'] == main_budget], key=lambda r: r['raw_observations'])
    selected_examples = [main_records[round((len(main_records) - 1) * fraction)] for fraction in [0, 0.25, 0.5, 0.75, 1]]
    example_lines = ['# Selected layout evidence', '',
                     'Red rectangles mark retained OCR blocks. An observation without rectangles may retain only an action.',
                     'A preview displays at most 12 selected observations; the JSON contains every selected observation.', '']
    seen = set()
    for record in selected_examples:
        if record['episode_id'] in seen:
            continue
        seen.add(record['episode_id'])
        name = record['episode_id']
        image_file = f'{name}_selected.jpg'
        preview(record['selected_pages'], args.output_dir / image_file)
        example_lines.extend([
            f'## {name}', '',
            f'Original {record["raw_observations"]} → repeat-folded {record["after_repeat_folding"]} '
            f'→ selected {record["selected_observations"]}; tokens={record["input_tokens"]}.', '',
            'Selected source steps: ' + str(record['selected_source_steps']), '',
            f'![Selected original screenshots]({image_file})', '',
            'Actual compressed input:', '', '```text', record['input_prompt'], '```', '',
        ])
    (args.output_dir / 'examples.md').write_text('\n'.join(example_lines) + '\n')
    lines.extend(['', '[Selected screenshot/input previews](examples.md)', '', *summary['limitations']])
    (args.output_dir / 'summary.md').write_text('\n'.join(lines) + '\n')
    # A standard standalone research plot, independent of any HTML viewer.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(6, 4))
    for budget, subset in by_budget.items():
        axis.scatter([r['raw_observations'] for r in subset], [r['selected_observations'] for r in subset],
                     s=18, alpha=0.6, label=f'{budget} tokens')
    upper = max(r['raw_observations'] for r in rows)
    axis.plot([0, upper], [0, upper], '--', color='gray', linewidth=1)
    axis.set(xlabel='Original non-memory observations', ylabel='Selected observations',
             title=f'MemGUI-3K {args.split}: {len(available)} cache-complete trajectories')
    axis.legend(); figure.tight_layout(); figure.savefig(args.output_dir / 'compression.png', dpi=180)
    plt.close(figure)
    print(json.dumps({'output_dir': str(args.output_dir), 'budgets': summaries,
                      'failures': len(errors), 'wall_seconds': summary['wall_seconds']}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
