"""Resumable CPU preprocessing for the unchanged evidence selection method."""

import hashlib
import importlib.metadata
import importlib.util
import json
import multiprocessing
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

_WORKER_TOKENIZER = None
_WORKER_OPTIONS = None


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')


def context_identity(tokenizer, options: dict) -> str:
    """Invalidate prompts when selection code, tokenizer, or options change."""
    directory = Path(__file__).parent
    sources = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ('evidence_context.py', 'evidence_data.py', 'evidence_cache.py',
                     'gui_context.py', 'keyboard_filter.py')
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
        'schema': 1, 'sources': sources, 'options': options,
        'tokenizer_class': f'{type(tokenizer).__module__}.{type(tokenizer).__qualname__}',
        'init_kwargs': init_kwargs,
        'vocab': tokenizer.get_vocab() if hasattr(tokenizer, 'get_vocab') else None,
        'special_tokens': getattr(tokenizer, 'special_tokens_map', {}),
        'vocab_file_sha256': hashlib.sha256(Path(vocab_file).read_bytes()).hexdigest()
        if vocab_file and Path(vocab_file).is_file() else None,
        'versions': {name: importlib.metadata.version(name)
                     for name in ('transformers', 'sentencepiece')
                     if importlib.util.find_spec(name) is not None},
    }
    return hashlib.sha256(_json_bytes(identity)).hexdigest()


def episode_identity(episode: Path, ocr_root: Path, dataset_mode: str = 'memgui3k') -> tuple[str, dict]:
    """Check observable source files; labels are read fresh and never cached."""
    from evidence_data import evidence_episode_identity_inputs

    fingerprint, sources, label = evidence_episode_identity_inputs(episode, ocr_root, dataset_mode)
    signature = hashlib.sha256(_json_bytes(fingerprint))
    for source in sources:
        try:
            stat = source.stat()
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f'Evidence mode requires complete-history data; missing {source}'
            ) from exc
        signature.update(_json_bytes((str(source.resolve()), stat.st_size, stat.st_mtime_ns)))
    return signature.hexdigest(), label


def _read_cached(path: Path, key: str) -> dict | None:
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        result = payload['result']
        if payload['key'] != key or payload['checksum'] != hashlib.sha256(_json_bytes(result)).hexdigest():
            return None
        if not {'input_prompt', 'stats', 'selected_pages', 'version'} <= result.keys():
            return None
        return result
    except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _write_cached(path: Path, key: str, result: dict) -> None:
    """Commit each completed episode atomically so interruption keeps progress."""
    payload = {'key': key, 'checksum': hashlib.sha256(_json_bytes(result)).hexdigest(), 'result': result}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=path.parent, prefix='.pending_', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(_json_bytes(payload))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _init_worker(tokenizer, options: dict) -> None:
    global _WORKER_TOKENIZER, _WORKER_OPTIONS
    _WORKER_TOKENIZER, _WORKER_OPTIONS = tokenizer, options
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'


def _build_episode(episode: Path, cache_path: Path | None, key: str) -> dict:
    from evidence_context import compress_evidence
    from evidence_data import load_evidence

    options = _WORKER_OPTIONS
    observations, actions, _ = load_evidence(
        episode, Path(options['ocr_root']), options['dataset_mode'],
        options['ocr_thresh'], options['remove_debug_overlay'],
        filter_keyboard=True,
    )

    def token_count(text: str) -> int:
        return len(_WORKER_TOKENIZER.encode(text, add_special_tokens=True, verbose=False))

    result = compress_evidence(observations, actions, token_count, options['token_budget'])
    if cache_path is not None:
        _write_cached(cache_path, key, result)
    return result


def build_evidence_records(
    episodes: list[Path], ocr_root: Path, tokenizer, token_budget: int,
    ocr_thresh: float, remove_debug_overlay: bool, split_name: str,
    dataset_mode: str = 'memgui3k',
) -> tuple[list[dict], dict]:
    """Load valid cached prompts and parallelize only missing CPU work.

    Records always follow the original episode order, regardless of worker
    completion order. EVIDENCE_CACHE=0 disables persistent caching;
    EVIDENCE_WORKERS=1 disables the process pool.
    """
    started = time.perf_counter()
    options = dict(ocr_root=str(ocr_root.resolve()), token_budget=token_budget,
                   ocr_thresh=ocr_thresh, remove_debug_overlay=remove_debug_overlay,
                   dataset_mode=dataset_mode)
    enabled = os.environ.get('EVIDENCE_CACHE', '1') != '0'
    identity = context_identity(tokenizer, options) if enabled else None
    cache_root = Path(os.environ.get('EVIDENCE_CACHE_DIR', str(ocr_root.parent / 'evidence_cache')))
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
    print(f'Evidence {split_name}: {len(episodes)} trajectories; CPU workers={workers}; '
          f'cache={cache_root if enabled else "disabled"}', flush=True)
    records, labels, missing = {}, {}, []
    hits, built = 0, 0
    with tqdm(total=len(episodes), desc=f'Evidence {split_name}', unit='traj', mininterval=0.5) as progress:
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
                futures = {executor.submit(_build_episode, episode, path, key): index
                           for index, episode, path, key in missing}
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
            'input_prompt': prompt, 'target_intent': label['goal'],
            'traj_path': str(episode), 'context_compression': compressed,
        }
        for name in ('trajectory_id', 'source_split', 'task_template'):
            if name in label:
                row[name] = label[name]
        rows.append(row)
    stats = dict(cache_hits=hits, built=built, workers=workers,
                 elapsed_seconds=time.perf_counter() - started)
    print(f'Evidence {split_name} ready: {len(rows)} trajectories; cached={hits}, '
          f'built={built}, elapsed={stats["elapsed_seconds"]:.1f}s', flush=True)
    return rows, stats
