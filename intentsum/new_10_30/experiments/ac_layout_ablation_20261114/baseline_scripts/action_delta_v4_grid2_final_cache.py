"""Parallel, resumable cache of complete natural-language screen updates."""
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from tqdm import tqdm

from action_delta_v4_grid2_final_context import Settings, VERSION, configuration
from action_delta_v3_font import FontSettings
from evidence_cache import context_identity as base_identity, _read_cached, _write_cached
from source_tokenization import configure_tokenizer
from action_delta_v4_data import episode_identity


_TOKENIZER = None
_OPTIONS = None


def _init_worker(tokenizer, options):
    global _TOKENIZER, _OPTIONS
    _TOKENIZER, _OPTIONS = tokenizer, options
    os.environ['TOKENIZERS_PARALLELISM']='false'


def _build_episode(episode, path, key):
    from action_delta_v4_data import load_action_delta
    from action_delta_v4_grid2_final_context import compress_trajectory
    observations,actions,_=load_action_delta(episode,Path(_OPTIONS['ocr_root']),_OPTIONS['dataset_mode'],
                                            _OPTIONS['ocr_thresh'],_OPTIONS['remove_debug_overlay'])
    count=lambda value:len(_TOKENIZER.encode(value,add_special_tokens=True,verbose=False))
    try:
        result=compress_trajectory(observations,actions,count,Settings(**_OPTIONS['settings']),
                                   font_settings=FontSettings(**_OPTIONS['configuration']['font_filter']),
                                   token_budget=_OPTIONS['token_budget'])
    except Exception as exc:
        raise RuntimeError(f'action_delta_v4_grid2_final failed for {episode}: {exc}') from exc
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


def build_evidence_records(episodes,ocr_root,tokenizer,token_budget,ocr_thresh,remove_debug_overlay,
                           split_name,dataset_mode='memgui3k'):
    """Generate/cache complete inputs without a source length limit.

    Font filtering is disabled; token_budget never truncates this cache.
    Goals are read fresh, outside cached results.
    """
    started=time.perf_counter()
    configure_tokenizer(tokenizer, VERSION)
    ocr_root=Path(ocr_root).resolve()
    options=dict(ocr_root=str(ocr_root),dataset_mode=dataset_mode,ocr_thresh=ocr_thresh,
                 remove_debug_overlay=remove_debug_overlay,version=VERSION,
                 settings=asdict(Settings.from_env()),configuration=configuration(), token_budget=token_budget)
    enabled=os.environ.get('EVIDENCE_CACHE','1')!='0'
    root=None
    if enabled:
        root=Path(os.environ.get('ACTION_DELTA_V4_GRID2_FINAL_CACHE_DIR',str(ocr_root.parent/'action_delta_v4_grid2_final_cache')))
        root=root/base_identity(tokenizer,options)
        root.mkdir(parents=True,exist_ok=True)
    available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    workers=int(os.environ.get('EVIDENCE_WORKERS',str(min(16,available))))
    if workers < 1:
        raise ValueError('EVIDENCE_WORKERS must be positive')
    main_file=getattr(sys.modules.get('__main__'),'__file__',None)
    if not main_file or not Path(main_file).is_file() or multiprocessing.current_process().daemon:
        workers=1
    print(f'Final v4 + 3x2 {split_name}: {len(episodes)} trajectories; CPU workers={workers}; cache={root}',flush=True)
    records,labels,missing={},{},[]
    hits,built=0,0
    with tqdm(total=len(episodes),desc=f'Final v4 + 3x2 {split_name}',unit='traj',mininterval=.5) as progress:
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
    print(f'Final v4 + 3x2 {split_name} ready: cached={hits}, built={built}; '
          f'mean={stats["mean_input_tokens"]:.1f}, max={stats["max_input_tokens"]}; '
          f'font filtering disabled; no extra final-screen snapshot; '
          f'source token truncation deferred to encoding (limit={token_budget})',flush=True)
    return rows,stats
