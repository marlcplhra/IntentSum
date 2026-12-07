"""Independent resumable cache for OCR-only action_delta prompts."""

import hashlib
import importlib.metadata
import importlib.util
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from evidence_cache import _json_bytes, _read_cached, _write_cached, episode_identity
from action_delta_context import Settings
from dataclasses import asdict


_WORKER_TOKENIZER = None
_WORKER_OPTIONS = None


def context_identity(tokenizer, options: dict) -> str:
    """Invalidate only action_delta prompts when rules, tokenizer, or options change."""
    directory = Path(__file__).parent
    sources = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in (
            'action_delta_context.py', 'action_delta_data.py', 'action_delta_cache.py',
            'evidence_context.py', 'evidence_data.py', 'evidence_cache.py',
            'gui_context.py', 'keyboard_filter.py', 'memgui3k_data.py', 'androidworld_data.py',
        )
    }
    vocab_file = getattr(tokenizer, 'vocab_file', None)
    init_kwargs = dict(getattr(tokenizer, 'init_kwargs', {}))
    for name in ('name_or_path', 'cache_dir', 'local_files_only', 'revision', 'token', 'use_auth_token'):
        init_kwargs.pop(name, None)
    for name in ('vocab_file', 'tokenizer_file', 'special_tokens_map_file', 'added_tokens_file'):
        value = init_kwargs.get(name)
        if isinstance(value, (str, Path)) and Path(value).is_file():
            init_kwargs[name] = hashlib.sha256(Path(value).read_bytes()).hexdigest()
    identity = {
        'schema': 2, 'sources': sources, 'options': options,
        'tokenizer_class': f'{type(tokenizer).__module__}.{type(tokenizer).__qualname__}',
        'init_kwargs': init_kwargs,
        'vocab': tokenizer.get_vocab() if hasattr(tokenizer, 'get_vocab') else None,
        'special_tokens': getattr(tokenizer, 'special_tokens_map', {}),
        'vocab_file_sha256': hashlib.sha256(Path(vocab_file).read_bytes()).hexdigest()
        if vocab_file and Path(vocab_file).is_file() else None,
        'versions': {
            name: importlib.metadata.version(name)
            for name in ('transformers', 'sentencepiece')
            if importlib.util.find_spec(name) is not None
        },
    }
    return hashlib.sha256(_json_bytes(identity)).hexdigest()


def _init_worker(tokenizer, options: dict) -> None:
    global _WORKER_TOKENIZER, _WORKER_OPTIONS
    _WORKER_TOKENIZER, _WORKER_OPTIONS = tokenizer, options
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def _build_episode(episode: Path, cache_path: Path | None, key: str) -> dict:
    from action_delta_context import compress_trajectory
    from action_delta_data import load_action_delta

    options = _WORKER_OPTIONS
    observations, actions, _ = load_action_delta(
        episode, Path(options['ocr_root']), options['dataset_mode'],
        options['ocr_thresh'], options['remove_debug_overlay'],
    )

    def token_count(text: str) -> int:
        return len(_WORKER_TOKENIZER.encode(text, add_special_tokens=True, verbose=False))

    try:
        result = compress_trajectory(observations, actions, token_count, options['token_budget'],
                                     Settings(**options['action_delta_settings']))
    except Exception as exc:
        raise RuntimeError(f'action_delta preprocessing failed for {episode}: {exc}') from exc
    if cache_path is not None:
        _write_cached(cache_path, key, result)
    return result


def build_evidence_records(
    episodes: list[Path], ocr_root: Path, tokenizer, token_budget: int,
    ocr_thresh: float, remove_debug_overlay: bool, split_name: str,
    dataset_mode: str = 'memgui3k',
) -> tuple[list[dict], dict]:
    """Build action_delta records; cached prompts never contain label fields."""
    started = time.perf_counter()
    options = dict(
        ocr_root=str(ocr_root.resolve()), token_budget=token_budget,
        ocr_thresh=ocr_thresh, remove_debug_overlay=remove_debug_overlay,
        dataset_mode=dataset_mode, action_delta_settings=asdict(Settings.from_env()),
    )
    enabled = os.environ.get('EVIDENCE_CACHE', '1') != '0'
    identity = context_identity(tokenizer, options) if enabled else None
    cache_root = Path(os.environ.get(
        'ACTION_DELTA_CACHE_DIR', str(ocr_root.parent / 'action_delta_cache'),
    ))
    cache_root = cache_root / identity if enabled else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    workers = int(os.environ.get('EVIDENCE_WORKERS', str(min(4, available))))
    if workers < 1:
        raise ValueError('EVIDENCE_WORKERS must be positive')
    main_file = getattr(sys.modules.get('__main__'), '__file__', None)
    if not main_file or not Path(main_file).is_file() or multiprocessing.current_process().daemon:
        workers = 1
    print(
        f'Action delta {split_name}: {len(episodes)} trajectories; CPU workers={workers}; '
        f'cache={cache_root if enabled else "disabled"}', flush=True,
    )
    records, labels, missing = {}, {}, []
    hits, built = 0, 0
    with tqdm(total=len(episodes), desc=f'Action delta {split_name}', unit='traj', mininterval=0.5) as progress:
        for index, episode in enumerate(episodes):
            key, label = episode_identity(episode, ocr_root, dataset_mode)
            labels[index] = label
            path = cache_root / f'{episode.name}-{key}.json' if cache_root else None
            cached = _read_cached(path, key) if path is not None else None
            if cached is None:
                missing.append((index, episode, path, key))
            else:
                records[index] = cached
                hits += 1
                progress.set_postfix(cached=hits, built=built, refresh=False)
                progress.update()
        if missing:
            workers = min(workers, len(missing))
            if workers == 1:
                _init_worker(tokenizer, options)
                for index, episode, path, key in missing:
                    records[index] = _build_episode(episode, path, key)
                    built += 1
                    progress.set_postfix(cached=hits, built=built, refresh=False)
                    progress.update()
            else:
                executor = ProcessPoolExecutor(
                    max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                    initializer=_init_worker, initargs=(tokenizer, options),
                )
                futures = {
                    executor.submit(_build_episode, episode, path, key): index
                    for index, episode, path, key in missing
                }
                try:
                    for future in as_completed(futures):
                        records[futures[future]] = future.result()
                        built += 1
                        progress.set_postfix(cached=hits, built=built, refresh=False)
                        progress.update()
                finally:
                    executor.shutdown(wait=True, cancel_futures=True)
    rows = []
    for index, episode in enumerate(episodes):
        compressed = dict(records[index])
        prompt = compressed.pop('input_prompt')
        label = labels[index]
        row = {
            'input_prompt': prompt,
            'target_intent': label['goal'],
            'traj_path': str(episode),
            'context_compression': compressed,
        }
        for name in ('trajectory_id', 'source_split', 'task_template'):
            if name in label:
                row[name] = label[name]
        rows.append(row)
    stats = dict(
        cache_hits=hits, built=built, workers=workers,
        elapsed_seconds=time.perf_counter() - started,
    )
    print(
        f'Action delta {split_name} ready: {len(rows)} trajectories; cached={hits}, '
        f'built={built}, elapsed={stats["elapsed_seconds"]:.1f}s', flush=True,
    )
    return rows, stats
