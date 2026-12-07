"""Parallel, resumable cache of complete natural-language screen updates."""
import multiprocessing
import hashlib
import importlib.metadata
import importlib.util
import json
import tempfile
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from tqdm import tqdm

from page_diff import Settings
from context_modes import context_module
from font_filter import FontSettings
from trajectory_data import episode_identity
from tokenization import configure_tokenizer


_TOKENIZER = None
_OPTIONS = None


def _init_worker(tokenizer, options):
    global _TOKENIZER, _OPTIONS
    _TOKENIZER, _OPTIONS = tokenizer, options
    os.environ['TOKENIZERS_PARALLELISM']='false'


def _build_episode(episode, path, key):
    from trajectory_data import load_action_delta
    compress_trajectory = context_module(_OPTIONS['context_mode']).compress_trajectory
    observations,actions,_=load_action_delta(episode,Path(_OPTIONS['ocr_root']),_OPTIONS['dataset_mode'],
                                            _OPTIONS['ocr_thresh'],_OPTIONS['remove_debug_overlay'])
    count=lambda value:len(_TOKENIZER.encode(value,add_special_tokens=True,verbose=False))
    try:
        result=compress_trajectory(observations,actions,count,Settings(**_OPTIONS['settings']),
                                   font_settings=FontSettings(**_OPTIONS['configuration']['font_filter']),
                                   token_budget=_OPTIONS['token_budget'])
    except Exception as exc:
        raise RuntimeError(f'intentsum failed for {episode}: {exc}') from exc
    if path is not None:
        _write_cached(path,key,result)
    return result


def length_statistics(rows):
    lengths=sorted(row['context_compression']['stats']['input_tokens'] for row in rows)
    def percentile(p):
        if not lengths:
            return 0.
        point=(len(lengths)-1)*p/100
        low=int(point);high=min(len(lengths)-1,low+1)
        return lengths[low]+(lengths[high]-lengths[low])*(point-low)
    return dict(trajectories=len(rows),source_length_limit=None,
                mean_input_tokens=fmean(lengths) if lengths else 0.,
                min_input_tokens=lengths[0] if lengths else 0,max_input_tokens=lengths[-1] if lengths else 0,
                percentiles={f'p{p}':percentile(p) for p in (50,90,95,99)},
                over_limits={str(n):sum(value>n for value in lengths) for n in (512,1024,1536,2048,4096,8192)},
                longest=[dict(episode=Path(row['traj_path']).name,input_tokens=row['context_compression']['stats']['input_tokens'])
                         for row in sorted(rows,key=lambda r:-r['context_compression']['stats']['input_tokens'])[:10]])


def build_records(episodes,ocr_root,tokenizer,token_budget,ocr_thresh,remove_debug_overlay,
                           split_name,dataset_mode='memgui3k', context_mode='intentsum'):
    """Generate/cache complete inputs without a source length limit.

    token_budget triggers whole-row font selection; it never truncates this cache.
    Goals are read fresh, outside cached results.
    """
    module = context_module(context_mode)
    VERSION, configuration = module.VERSION, module.configuration
    started=time.perf_counter()
    configure_tokenizer(tokenizer, VERSION)
    ocr_root=Path(ocr_root).resolve()
    options=dict(context_mode=context_mode,ocr_root=str(ocr_root),dataset_mode=dataset_mode,ocr_thresh=ocr_thresh,
                 remove_debug_overlay=remove_debug_overlay,version=VERSION,
                 settings=asdict(Settings.from_env()),configuration=configuration(), token_budget=token_budget)
    enabled=os.environ.get('CONTEXT_CACHE','1')!='0'
    root=None
    if enabled:
        root=Path(os.environ.get('CONTEXT_CACHE_DIR',str(ocr_root.parent/'context_cache')))
        root=root/context_identity(tokenizer,options)
        root.mkdir(parents=True,exist_ok=True)
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    workers=int(os.environ.get('CONTEXT_WORKERS',str(min(16,available))))
    if workers < 1:
        raise ValueError('CONTEXT_WORKERS must be positive')
    main_file=getattr(sys.modules.get('__main__'),'__file__',None)
    if not main_file or not Path(main_file).is_file() or multiprocessing.current_process().daemon:
        workers=1
    print(f'IntentSum {split_name}: {len(episodes)} trajectories; CPU workers={workers}; cache={root}',flush=True)
    records,labels,missing={},{},[]
    hits,built=0,0
    with tqdm(total=len(episodes),desc=f'IntentSum {split_name}',unit='traj',mininterval=.5) as progress:
        for index,episode in enumerate(episodes):
            episode=Path(episode)
            key,label=episode_identity(episode,ocr_root,dataset_mode)
            labels[index]=label
            path=root/f'{episode.name}-{key}.json' if root else None
            cached=_read_cached(path,key) if path else None
            if cached is not None and cached['version']==VERSION:
                records[index]=cached;hits+=1;progress.update()
            else:
                missing.append((index,episode,path,key))
            progress.set_postfix(cached=hits,built=built,refresh=False)
        if missing:
            if workers==1 or len(missing)==1:
                _init_worker(tokenizer,options)
                for index,episode,path,key in missing:
                    records[index]=_build_episode(episode,path,key)
                    built+=1;progress.update();progress.set_postfix(cached=hits,built=built,refresh=False)
            else:
                with ProcessPoolExecutor(max_workers=min(workers,len(missing)),
                                         mp_context=multiprocessing.get_context('spawn'),
                                         initializer=_init_worker,initargs=(tokenizer,options)) as executor:
                    futures={executor.submit(_build_episode,episode,path,key):index for index,episode,path,key in missing}
                    for future in as_completed(futures):
                        records[futures[future]]=future.result()
                        built+=1;progress.update();progress.set_postfix(cached=hits,built=built,refresh=False)
    rows=[]
    for index,episode in enumerate(episodes):
        result=dict(records[index]);prompt=result.pop('input_prompt');label=labels[index]
        row=dict(input_prompt=prompt,target_intent=label['goal'],traj_path=str(episode),context_compression=result)
        row.update({key:label[key] for key in ('trajectory_id','source_split','task_template') if key in label})
        rows.append(row)
    stats=dict(cache_hits=hits,built=built,workers=workers,cache_root=str(root) if root else None,
               elapsed_seconds=time.perf_counter()-started,**length_statistics(rows))
    print(f'IntentSum {split_name} ready: cached={hits}, built={built}; '
          f'mean={stats["mean_input_tokens"]:.1f}, max={stats["max_input_tokens"]}; '
          f'font selection budget={token_budget}; source token truncation deferred to encoding',flush=True)
    return rows,stats


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')


def context_identity(tokenizer, options: dict) -> str:
    """Invalidate prompts when selection code, tokenizer, or options change."""
    directory = Path(__file__).parent
    sources = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ('trajectory_types.py', 'dataset_adapters.py', 'context_cache.py',
                     'trajectory_data.py', 'keyboard_filter.py')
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
