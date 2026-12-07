"""Audit full-trajectory OCR text with the same slow T5 tokenizer as training.

No OCR/model inference, image decoding, confidence filtering, history window,
top-k selection, deduplication, or truncation is performed. The default counts
every cached screenshot within known trajectories. A separate scope reproduces
the project's full-history adapters (which omit some AITZ screenshots).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing
import platform
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


TOKENIZER = None
BUDGETS = (512, 1024, 1536, 2048, 4096, 8192, 16384)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def discover(workspace, scope):
    jobs = []
    variants = []
    for dataset, source_name, ocr_names, splits in (
        ('aitz', 'android_in_the_zoo', ['android_in_the_zoo_ocr_results',
                                      'android_in_the_zoo_ocr_results-960max'], ['train', 'test']),
        ('android_control', 'Android-Control', ['Android-Control-ocr-results',
                                               'Android-Control-ocr-results-960max'],
         ['train', 'validation', 'test']),
    ):
        source_root = workspace / source_name
        for ocr_name in ocr_names:
            ocr_root = workspace / ocr_name
            if not ocr_root.is_dir():
                continue
            variant = dataset + ('_960max' if ocr_name.endswith('-960max') else '_original')
            variants.append(dict(variant=variant, dataset=dataset,
                                 source_root=str(source_root), ocr_root=str(ocr_root)))
            for split in splits:
                pattern = '*/*/*.json' if dataset == 'aitz' else '*/*.json'
                for source in sorted((source_root / split).glob(pattern)):
                    relative = source.parent.relative_to(source_root / split)
                    jobs.append(dict(variant=variant, dataset=dataset, split=split,
                                     trajectory_id=relative.as_posix(), source=str(source),
                                     ocr_dir=str(ocr_root / split / relative)))
    prepared = workspace / 'intentsum/datasets/memgui3k'
    manifest_path = prepared / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for name in ('ocr', 'ocr_960max'):
        ocr_root = prepared / name
        if not ocr_root.is_dir():
            continue
        variant = 'memgui3k_' + ('960max' if name.endswith('960max') else 'original')
        variants.append(dict(variant=variant, dataset='memgui3k',
                             source_root=str(prepared), ocr_root=str(ocr_root),
                             manifest_sha256=sha256(manifest_path.read_bytes()),
                             source_counts=manifest['source_counts'],
                             prepared_summary=manifest['summary']))
        for split, members in sorted(manifest['splits'].items()):
            member_ids = [member['episode_id'] if isinstance(member, dict) else member
                          for member in members]
            for member in sorted(member_ids):
                # Membership is the frozen manifest, never an OCR directory glob.
                source = prepared / 'episodes' / member / 'input.json'
                label = json.loads((source.parent / 'label.json').read_text(encoding='utf-8'))
                if label['terminal_status'] != 'success' or label['evaluation_decision'] != 1:
                    raise ValueError(f'Invalid prepared member: {source}')
                jobs.append(dict(variant=variant, dataset='memgui3k', split=split,
                                 trajectory_id=member, source=str(source),
                                 ocr_dir=str(ocr_root / member)))
    for job in jobs:
        job['scope'] = scope
    return jobs, variants


def screenshot_order(name):
    stem = name.removesuffix('_res.json')
    suffix = stem.rsplit('_', 1)[-1]
    return (0, int(suffix), name) if suffix.isdigit() else (1, 0, name)


def audit_one(job):
    source_bytes = Path(job['source']).read_bytes()
    data = json.loads(source_bytes)
    steps = data['trajectory'] if job['dataset'] == 'memgui3k' else data
    if not isinstance(steps, list):
        raise ValueError(f'Expected step list: {job["source"]}')
    texts, errors, referenced_names = [], [], []
    found = 0
    digest = hashlib.sha256()
    for index, step in enumerate(steps):
        image_name = step.get('screenshot') if job['dataset'] == 'memgui3k' else step.get('image_path')
        stem = (Path(image_name).stem if image_name else
                f'{Path(job["source"]).parent.name}_{step.get("step_id", index)}')
        referenced_names.append(stem + '_res.json')
    if job['dataset'] == 'android_control' and steps:
        # Match evidence_data._legacy_episode_spec: AC also releases the final
        # post-action observation, which has no corresponding action record.
        final_stem = f'{Path(job["source"]).parent.name}_{len(steps)}'
        final_name = final_stem + '_res.json'
        if final_name not in referenced_names:
            if not (Path(job['source']).parent / (final_stem + '.png')).is_file():
                raise FileNotFoundError(f'Missing released final screenshot: {job["source"]}')
            referenced_names.append(final_name)
    project_names = list(referenced_names)
    cached_names = {path.name for path in Path(job['ocr_dir']).glob('*_res.json')}
    if job['scope'] == 'all_ocr_screenshots':
        # ocr_process.py scans all PNGs for AITZ/AC, including PNGs that are
        # absent from AITZ's sparse action JSON and AC's zero-action episodes.
        source_names = (set(project_names) if job['dataset'] == 'memgui3k' else
                        {image.stem + '_res.json' for image in Path(job['source']).parent.glob('*.png')})
        referenced_names = sorted(cached_names | source_names, key=screenshot_order)
    for name in referenced_names:
        path = Path(job['ocr_dir']) / name
        try:
            raw = path.read_bytes()
            ocr = json.loads(raw)
            fragments = ocr['rec_texts']
            if not isinstance(fragments, list) or not all(isinstance(x, str) for x in fragments):
                raise ValueError('rec_texts must be a list of strings')
            for key in ('rec_scores', 'rec_polys'):
                if key in ocr and len(ocr[key]) != len(fragments):
                    raise ValueError(f'{key} is not aligned with rec_texts')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(dict(path=str(path), error=f'{type(exc).__name__}: {exc}'))
            continue
        digest.update(name.encode('utf-8') + b'\0' + bytes.fromhex(sha256(raw)))
        texts.extend(fragments)
        found += 1
    text = '\n'.join(texts)
    ids = TOKENIZER.encode(text, add_special_tokens=False, truncation=False)
    input_ids = TOKENIZER.build_inputs_with_special_tokens(ids)
    row = {key: job[key] for key in ('scope', 'variant', 'dataset', 'split', 'trajectory_id', 'source')}
    row.update(status='empty_source' if not referenced_names else 'incomplete_ocr' if errors else 'complete',
               steps=len(steps), ocr_observations=len(referenced_names),
               unique_screenshots=len(set(referenced_names)),
               source_zero_steps=not bool(steps),
               extra_screenshots_outside_project_history=len(set(referenced_names)-set(project_names)),
               cached_files_outside_project_history=len(cached_names-set(project_names)),
               ocr_files_found=found, ocr_files_missing_or_invalid=len(errors),
               text_fragments=len(texts), text_characters=len(text),
               ocr_text_tokens=len(ids), input_tokens=len(input_ids),
               special_tokens=len(input_ids)-len(ids),
               source_sha256=sha256(source_bytes), ocr_sequence_sha256=digest.hexdigest())
    return row, errors


def percentile(values, probability):
    position = (len(values)-1) * probability
    lo = int(position)
    hi = min(lo+1, len(values)-1)
    return values[lo] + (values[hi]-values[lo]) * (position-lo)


def summarize(rows):
    complete = [row for row in rows if row['status'] == 'complete']
    result = dict(source_trajectories=len(rows), status_counts=dict(Counter(r['status'] for r in rows)),
                  complete_trajectories=len(complete),
                  source_zero_steps=sum(r['source_zero_steps'] for r in rows),
                  extra_screenshots_outside_project_history=sum(r['extra_screenshots_outside_project_history'] for r in rows),
                  expected_ocr_observations=sum(r['ocr_observations'] for r in rows),
                  found_ocr_observations=sum(r['ocr_files_found'] for r in rows),
                  missing_or_invalid_observations=sum(r['ocr_files_missing_or_invalid'] for r in rows))
    if not complete:
        return result
    values = sorted(row['input_tokens'] for row in complete)
    result.update(total_tokens=sum(values), mean_tokens=statistics.mean(values),
                  min_tokens=values[0], max_tokens=values[-1],
                  p50=percentile(values, .50), p90=percentile(values, .90),
                  p95=percentile(values, .95), p99=percentile(values, .99),
                  total_ocr_text_tokens=sum(r['ocr_text_tokens'] for r in complete),
                  mean_steps=statistics.mean(r['steps'] for r in complete),
                  mean_observations=statistics.mean(r['ocr_observations'] for r in complete),
                  empty_ocr_trajectories=sum(r['ocr_text_tokens'] == 0 for r in complete))
    result['budgets'] = {str(budget): dict(
        exceed_count=sum(value > budget for value in values),
        exceed_percent=100 * sum(value > budget for value in values) / len(values),
        discarded_token_percent_if_truncated=100 * sum(max(0, value-budget) for value in values) / sum(values),
    ) for budget in BUDGETS}
    extreme_keys = ('split', 'trajectory_id', 'input_tokens', 'steps', 'ocr_observations', 'source')
    result['longest'] = [{k: row[k] for k in extreme_keys}
                         for row in sorted(complete, key=lambda row: -row['input_tokens'])[:10]]
    result['shortest'] = [{k: row[k] for k in extreme_keys}
                          for row in sorted(complete, key=lambda row: row['input_tokens'])[:3]]
    # Quadratic attention work relative to 4096 tokens, without implying a measured runtime.
    result['mean_squared_length_over_4096_squared'] = statistics.mean((v/4096)**2 for v in values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--model', type=Path, default=Path('/data/zhanyirui/LLM/flan-t5-base'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--scope', choices=('all_ocr_screenshots', 'project_observations'),
                        default='all_ocr_screenshots')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / 'per_trajectory.csv').exists():
        parser.error('Output already exists; choose a new directory to preserve the previous audit')
    import transformers
    from transformers import T5Tokenizer
    global TOKENIZER
    TOKENIZER = T5Tokenizer.from_pretrained(str(args.model), local_files_only=True, legacy=True)
    # This suppresses a 512-token advisory, without truncating or changing any token IDs.
    TOKENIZER.deprecation_warnings['sequence-length-is-longer-than-the-specified-maximum'] = True
    started = time.perf_counter()
    jobs, variants = discover(args.workspace, args.scope)
    print(f'Discovered {len(jobs)} trajectory/cache pairs across {len(variants)} variants', flush=True)
    rows, failures = [], []
    context = multiprocessing.get_context('fork')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        for index, (row, errors) in enumerate(pool.map(audit_one, jobs, chunksize=16), 1):
            rows.append(row)
            if errors:
                failures.append(dict(variant=row['variant'], split=row['split'],
                                     trajectory_id=row['trajectory_id'], errors=errors))
            if index % 1000 == 0 or index == len(jobs):
                print(f'{index}/{len(jobs)}; {time.perf_counter()-started:.1f}s; '
                      f'incomplete={len(failures)}', flush=True)
    with (args.output_dir / 'per_trajectory.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        tokenizer=dict(path=str(args.model.resolve()), tokenizer_class=type(TOKENIZER).__name__,
                       legacy=TOKENIZER.legacy, model_max_length=TOKENIZER.model_max_length,
                       spiece_sha256=sha256((args.model/'spiece.model').read_bytes()),
                       transformers_version=transformers.__version__, python_version=platform.python_version()),
        method=dict(scope=args.scope,
                    sequence='All rec_texts, in numeric screenshot/step order and OCR array order, joined with newline',
                    input_tokens='One tokenizer call over a complete trajectory, including T5 EOS; no padding',
                    ocr_text_tokens='The same trajectory without added special tokens',
                    filters='None: no confidence threshold, pointer/keyboard removal, dedup, history cap, or top-k',
                    excluded_content='No action text, coordinates, OCR JSON keys, scores, or task labels',
                    final_observation='AndroidControl includes the released post-action final screenshot, '
                                      'as in evidence_data._legacy_episode_spec; AITZ and MemGUI use '
                                      'their complete recorded screenshot sequences',
                    coverage='Only trajectories with a complete, nonempty OCR observation sequence enter statistics; '
                             'all_ocr_screenshots includes zero-action episodes with released OCR; '
                             'project_observations omits zero-action episodes, as training does',
                    percentiles='Linear interpolation between adjacent sorted values',
                    budgets='Strictly greater than budget; special EOS included'),
        elapsed_seconds=time.perf_counter()-started, variants={})
    for variant in variants:
        selected = [row for row in rows if row['variant'] == variant['variant']]
        result = dict(**variant, all=summarize(selected), splits={})
        for split in sorted({row['split'] for row in selected}):
            result['splits'][split] = summarize([row for row in selected if row['split'] == split])
        summary['variants'][variant['variant']] = result
    (args.output_dir/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (args.output_dir/'ocr_failures.json').write_text(json.dumps(failures, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    for variant, result in summary['variants'].items():
        print(variant, {key: result['all'][key] for key in (
            'source_trajectories', 'status_counts', 'total_tokens', 'mean_tokens',
            'min_tokens', 'max_tokens', 'expected_ocr_observations')}, flush=True)


if __name__ == '__main__':
    main()
