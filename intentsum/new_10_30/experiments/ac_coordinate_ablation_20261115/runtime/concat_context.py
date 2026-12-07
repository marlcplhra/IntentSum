"""Plain OCR + action concatenation, with no evidence selection or compression."""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from evidence_cache import context_identity, episode_identity, _read_cached, _write_cached
from evidence_data import load_evidence


VERSION = 'concat_v1'


def configuration():
    return dict(ocr_order='cache', page_separator='\n', line_separator='\n',
                action_position='after_page', action_coordinates='normalized_xy',
                filter_keyboard=False, remove_debug_overlay=False,
                temporal_deduplication=False, spatial_filter=False,
                prompt_prefix='', truncation_side='left')


def concatenate(observations, actions, tokenizer, token_budget):
    """Keep every page/cell in adapter order; only the model tokenizer truncates."""
    outgoing = {obs.id: [] for obs in observations}
    for action in actions:
        if action.before_obs_id not in outgoing:
            raise ValueError(f'Action has no source page: {action.id}')
        outgoing[action.before_obs_id].append(action)
    lines = []
    for obs in observations:
        lines.extend(cell.text for cell in obs.cells)
        for action in outgoing[obs.id]:
            text = f'Action: {action.action_type.upper()}'
            if action.xy is not None:
                text += f' (x={action.xy[0]:.4f}, y={action.xy[1]:.4f})'
            lines.append(text)
    prompt = '\n'.join(lines)
    raw_tokens = len(tokenizer.encode(prompt, add_special_tokens=True, verbose=False))
    return dict(
        input_prompt=prompt, version=VERSION,
        selected_pages=[obs.id for obs in observations],
        stats=dict(raw_observations=len(observations), raw_actions=len(actions),
                   raw_cells=sum(len(obs.cells) for obs in observations),
                   raw_prompt_tokens=raw_tokens, prompt_tokens=min(raw_tokens, token_budget),
                   truncated=raw_tokens > token_budget,
                   truncated_tokens=max(0, raw_tokens - token_budget), truncation_side='left'),
    )


def build_evidence_records(episodes, ocr_root, tokenizer, token_budget, ocr_thresh,
                           remove_debug_overlay, split_name, dataset_mode='memgui3k'):
    """Reuse OCR JSON and cache full prompts separately from all other methods.

    Goals are read fresh and attached only to target_intent, never cached in prompts.
    Missing OCR raises an error; this module never invokes an OCR engine.
    """
    if remove_debug_overlay:
        raise ValueError('concat keeps all OCR, including debug overlays')
    if token_budget < 1:
        raise ValueError('token_budget must be positive')
    started = time.perf_counter()
    ocr_root = Path(ocr_root).resolve()
    options = dict(configuration(), dataset_mode=dataset_mode, ocr_root=str(ocr_root),
                   ocr_thresh=ocr_thresh, token_budget=token_budget)
    # Include this implementation and both shared dataset adapters in the identity.
    directory = Path(__file__).parent
    options['sources'] = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ('concat_context.py', 'memgui3k_data.py', 'androidworld_data.py')
    }
    enabled = os.environ.get('EVIDENCE_CACHE', '1') != '0'
    cache_root = None
    if enabled:
        cache_root = Path(os.environ.get('CONCAT_CACHE_DIR', str(ocr_root.parent / 'concat_cache')))
        cache_root = cache_root / context_identity(tokenizer, options)
        cache_root.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get('EVIDENCE_WORKERS', '16'))
    if workers < 1:
        raise ValueError('EVIDENCE_WORKERS must be positive')

    def build(episode):
        episode = Path(episode)
        key, label = episode_identity(episode, ocr_root, dataset_mode)
        path = cache_root / f'{episode.name}-{key}.json' if cache_root else None
        result = _read_cached(path, key) if path else None
        hit = result is not None
        if not hit:
            observations, actions, _ = load_evidence(
                episode, ocr_root, dataset_mode, ocr_thresh,
                remove_debug_overlay=False, filter_keyboard=False,
            )
            result = concatenate(observations, actions, tokenizer, token_budget)
            if path:
                _write_cached(path, key, result)
        metadata = dict(result)
        prompt = metadata.pop('input_prompt')
        row = dict(input_prompt=prompt, target_intent=label['goal'],
                   traj_path=str(episode), context_compression=metadata)
        for name in ('trajectory_id', 'source_split', 'task_template'):
            if name in label:
                row[name] = label[name]
        return row, hit

    # These workers read cached files and tokenize; they never run OCR or T5.
    # map retains input order even if file reads finish out of order.
    print(f'Concat {split_name}: {len(episodes)} trajectories; workers={workers}; cache={cache_root}', flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(tqdm(executor.map(build, episodes), total=len(episodes),
                            desc=f'Concat {split_name}', unit='traj', mininterval=0.5))
    rows = [row for row, _ in results]
    hits = sum(hit for _, hit in results)
    stats = dict(cache_hits=hits, built=len(rows) - hits, workers=workers,
                 elapsed_seconds=time.perf_counter() - started,
                 trajectories=len(rows),
                 truncated_trajectories=sum(row['context_compression']['stats']['truncated'] for row in rows),
                 max_raw_prompt_tokens=max((row['context_compression']['stats']['raw_prompt_tokens'] for row in rows), default=0))
    print(f'Concat {split_name} ready: {json.dumps(stats)}', flush=True)
    return rows, stats
