"""Repeat BiFact judgments with shared, immutable complete-response caches.

Each distinct gold/prediction/fact-set/profile/replicate combination is judged
once. Different experiments and duplicate trajectories reuse that judgment.
Failed responses are retained and never converted to zero scores.
"""
import argparse
import collections
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import re
import statistics
import tempfile
import time
import unicodedata
from datetime import datetime, timezone

import bifact_evaluator as backend
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
PARSER_VERSION = 'bifact_frozen_gold_quote_normalization_v1'
REQUEST_PARAMETERS = {
    'model': 'gpt-4o-2024-11-20', 'temperature': 0.0,
    'response_format': {'type': 'json_object'}, 'max_completion_tokens': 8192,
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':')).encode()).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='.' + path.name, suffix='.tmp', delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def normalize_fact(value):
    value = re.sub(r'\\+"', '"', value)
    return ' '.join(unicodedata.normalize('NFKC', value).split()).casefold().rstrip('." ')


def parse_response(content, gold_facts):
    if not isinstance(content, str) or not content.strip():
        raise ValueError('empty_content')
    value = json.loads(content)
    if not isinstance(value, dict):
        raise ValueError('not_object')
    for name in ('expert_fact_coverage', 'predicted_fact_accuracy'):
        items = value.get(name)
        if not isinstance(items, list) or not items:
            raise ValueError('missing_or_empty_' + name)
        for item in items:
            if not isinstance(item, dict) or item.get('label') not in ('C', 'M'):
                raise ValueError('invalid_label_' + name)
            if not isinstance(item.get('fact'), str) or not item['fact'].strip():
                raise ValueError('invalid_fact_' + name)
    coverage = value['expert_fact_coverage']
    if len(coverage) != len(gold_facts):
        raise ValueError('gold_fact_count_mismatch')
    if collections.Counter(normalize_fact(x['fact']) for x in coverage) != collections.Counter(
            normalize_fact(x) for x in gold_facts):
        raise ValueError('gold_fact_text_mismatch')
    pc = sum(x['label'] == 'C' for x in value['predicted_fact_accuracy'])
    pt = len(value['predicted_fact_accuracy'])
    rc = sum(x['label'] == 'C' for x in coverage)
    rt = len(gold_facts)
    precision, recall = pc / pt, rc / rt
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1,
            'precision_correct': pc, 'precision_total': pt,
            'recall_correct': rc, 'recall_total': rt, 'evaluation_details': value}


def parse_completion(response, gold_facts):
    """Validate the returned content, retaining unusual gateway status metadata.

    This gateway sometimes returns a complete judgment with content_filter.
    Such a response is usable only if it contains no refusal and its complete
    JSON passes the same frozen-fact and label checks as an ordinary response.
    A truncated, missing, or refused response is never repaired or scored.
    """
    choices = response.get('choices') or []
    if not choices or choices[0].get('finish_reason') not in ('stop', 'content_filter'):
        raise ValueError('incomplete_or_refused_response')
    message = choices[0].get('message') or {}
    if message.get('refusal'):
        raise ValueError('refused_response')
    return parse_response(message.get('content'), gold_facts)


def make_request(profile, item):
    prompt = profile['assessment_prompt'].format(
        gold_intent=item['gold'], predicted_intent=item['pred'],
        expert_facts_list=json.dumps(item['gold_facts'], ensure_ascii=False))
    return {**profile['request_parameters'], 'messages': [
        {'role': 'system', 'content': profile['system_prompt']},
        {'role': 'user', 'content': prompt}]}


def prepare(args):
    reference = read(ROOT / 'output/bifact_judge_stability_20261116/protocol.json')
    assert hashlib.sha256(backend.BASE_URL.encode()).hexdigest() == reference['endpoint_sha256']
    assert backend.SYSTEM_PROMPT == reference['system_prompt']
    assert backend.PROMPT_PART_2 == reference['assessment_prompt']
    gold_cache = Path(reference['gold_source']['directory'])
    profile = {'version': 1, 'request_parameters': REQUEST_PARAMETERS,
               'endpoint_sha256': reference['endpoint_sha256'],
               'system_prompt': reference['system_prompt'],
               'assessment_prompt': reference['assessment_prompt'],
               'parser_version': PARSER_VERSION}
    profile_hash = sha(profile)
    runs, unique, facts = [], {}, {}
    for source in read(args.manifest):
        prediction_path = Path(source['predictions_path'])
        raw_rows = read(prediction_path)
        rows = []
        for row in raw_rows:
            assert isinstance(row['gold'], str) and row['gold'].strip()
            assert isinstance(row['pred'], str) and row['pred'].strip()
            goal = row['gold']
            if goal not in facts:
                fact_path = gold_cache / (hashlib.sha256(goal.encode()).hexdigest() + '.json')
                fact_record = read(fact_path)
                assert fact_record['gold_intent'] == goal
                assert fact_record['decomposition'] == reference['gold_source']['decomposition']
                assert fact_record['gold_facts'] and all(isinstance(f, str) and f.strip() for f in fact_record['gold_facts'])
                facts[goal] = {'facts': fact_record['gold_facts'], 'source': str(fact_path),
                               'source_record_sha256': sha(fact_record)}
            item = {'gold': goal, 'pred': row['pred'], 'gold_facts': facts[goal]['facts']}
            key = sha(item)
            unique[key] = item
            rows.append({'sample_idx': row['sample_idx'], 'episode': Path(row['traj_path']).name,
                         'gold': goal, 'pred': row['pred'], 'item_key': key})
        assert len({r['sample_idx'] for r in rows}) == len(rows)
        runs.append({**source, 'predictions_sha256': file_sha(prediction_path), 'records': rows})
    base = {r['sample_idx']: (r['episode'], r['gold']) for r in runs[0]['records']}
    assert all({r['sample_idx']: (r['episode'], r['gold']) for r in run['records']} == base for run in runs)
    inputs = {'runs': runs, 'unique_items': unique, 'gold_provenance': facts}
    protocol = {
        'version': 'shared_complete_bifact_r3_v1', 'created_at_utc': now(),
        'profile': profile, 'profile_sha256': profile_hash, 'input_sha256': sha(inputs),
        'rounds': 3, 'workers': args.workers, 'max_attempts_per_cell': 3,
        'timeout_seconds': 180, 'sdk_retries': 0, 'task_order_seed': 20261116,
        'cache_directory': str((args.cache_root / profile_hash).resolve()),
        'n_per_run': {r['label']: len(r['records']) for r in runs},
        'unique_inputs': len(unique), 'unique_scoring_cells': len(unique) * 3,
        'gold_policy': 'Freeze existing global shared cache facts for both runs before scoring; no new decomposition calls.',
        'gold_source': reference['gold_source'],
        'cache_policy': 'Same exact gold/pred/facts/profile/replicate reuses one response, across runs and duplicate trajectories; replicate IDs 1,2,3 require independent calls.',
        'validation': 'Nonempty C/M fact arrays; frozen gold fact multiset unchanged after NFKC, whitespace, case, redundant quote escaping and trailing quote/period normalization.',
        'retry_policy': 'Retry API, JSON, incomplete response, and fact-schema failures only; never retry based on the score; retain every attempt.',
        'aggregation': 'Mean unrounded per-trajectory F1 across 3 replicates, then macro mean over all trajectories; report precision and recall separately.',
        'required_completion': 'All trajectories and all three replicates; no dropping failed judgments or replacing them by zero.',
        'output_directory_name': 'bifact_gpt4o_t0_r3_shared_20261116',
        'runner_sha256': file_sha(__file__),
    }
    if (args.output_dir / 'protocol.json').exists():
        old = read(args.output_dir / 'protocol.json')
        protocol['created_at_utc'] = old['created_at_utc']
        assert old == protocol, 'Refusing protocol overwrite'
        assert read(args.output_dir / 'inputs.json') == inputs, 'Refusing input overwrite'
    else:
        write(args.output_dir / 'inputs.json', inputs)
        write(args.output_dir / 'protocol.json', protocol)
    cache = Path(protocol['cache_directory'])
    if (cache / 'profile.json').exists():
        assert read(cache / 'profile.json') == profile
    else:
        write(cache / 'profile.json', profile)
    print(json.dumps({k: protocol[k] for k in ('n_per_run', 'unique_inputs', 'unique_scoring_cells', 'cache_directory')}, indent=2), flush=True)


def assess(client, protocol, key, item, replicate):
    profile = protocol['profile']
    request = make_request(profile, item)
    cache_path = Path(protocol['cache_directory']) / key / f'replicate_{replicate:02d}.json'
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache_path.exists():
            record = read(cache_path)
            assert record['profile_sha256'] == protocol['profile_sha256']
            assert record['item_key'] == key == sha(item)
            assert record['replicate'] == replicate and record['request_sha256'] == sha(request)
            if record['status'] == 'complete':
                accepted = record['attempts'][record['accepted_attempt'] - 1]
                parsed = parse_completion(accepted['response'], item['gold_facts'])
                assert parsed == record['metrics'], 'Cached score does not match response'
                return key, replicate, 'complete', True
        else:
            record = {'profile_sha256': protocol['profile_sha256'], 'item_key': key,
                      'item': item, 'replicate': replicate, 'request_sha256': sha(request),
                      'request': request, 'status': 'pending', 'attempts': []}
        for index in range(len(record['attempts']), protocol['max_attempts_per_cell']):
            if index:
                time.sleep(min(2 ** (index + 1), 30))
            started = time.perf_counter()
            attempt = {'attempt': index + 1, 'started_at_utc': now()}
            try:
                response = client.chat.completions.create(**request)
                attempt['response'] = response.model_dump(mode='json')
                metrics = parse_completion(attempt['response'], item['gold_facts'])
                attempt.update(valid=True)
                record.update(status='complete', metrics=metrics, accepted_attempt=index + 1)
            except Exception as exc:
                detail = str(exc).replace(backend.API_KEY, '[REDACTED_KEY]').replace(backend.BASE_URL, '[ENDPOINT]')
                attempt.update(valid=False, error_type=type(exc).__name__, error=detail[:1500])
                record['status'] = 'failed'
            attempt['elapsed_seconds'] = time.perf_counter() - started
            record['attempts'].append(attempt)
            write(cache_path, record)
            if record['status'] == 'complete':
                return key, replicate, 'complete', False
        return key, replicate, 'failed', False


def run(args, preflight=False):
    protocol = read(args.output_dir / 'protocol.json')
    inputs = read(args.output_dir / 'inputs.json')
    assert sha(inputs) == protocol['input_sha256']
    assert sha(protocol['profile']) == protocol['profile_sha256']
    assert hashlib.sha256(backend.BASE_URL.encode()).hexdigest() == protocol['profile']['endpoint_sha256']
    if not backend.API_KEY or backend.API_KEY.startswith('<'):
        raise ValueError('Missing API credential')
    client = OpenAI(api_key=backend.API_KEY, base_url=backend.BASE_URL,
                    max_retries=0, timeout=protocol['timeout_seconds'])
    items = list(inputs['unique_items'].items())
    for replicate in range(1, protocol['rounds'] + 1):
        tasks = items.copy()
        random.Random(protocol['task_order_seed'] + replicate).shuffle(tasks)
        if preflight:
            tasks = tasks[:12]
        done = failed = cached = 0
        started = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=protocol['workers']) as pool:
            futures = [pool.submit(assess, client, protocol, key, item, replicate) for key, item in tasks]
            for future in concurrent.futures.as_completed(futures):
                key, rep, status, hit = future.result()
                done += 1; failed += status != 'complete'; cached += hit
                progress = {'updated_at_utc': now(), 'round': replicate,
                    'completed_in_round': done, 'tasks_in_round': len(tasks),
                    'failed_in_round': failed, 'cache_hits_in_round': cached,
                    'elapsed_in_round_seconds': time.perf_counter() - started,
                    'workers': protocol['workers'], 'preflight': preflight}
                write(args.output_dir / 'progress.json', progress)
                if done % 50 == 0 or done == len(tasks) or status != 'complete':
                    print(json.dumps(progress), flush=True)
        if preflight:
            if failed:
                raise RuntimeError('Preflight failures; inspect raw responses')
            return
    summarize(args)


def summarize(args):
    protocol = read(args.output_dir / 'protocol.json')
    inputs = read(args.output_dir / 'inputs.json')
    assert sha(inputs) == protocol['input_sha256']
    cells, errors = {}, []
    audit = {'api_attempts': 0, 'response_ids': [], 'first_attempt_valid_cells': 0,
             'error_types': collections.Counter(), 'response_models': collections.Counter(),
             'response_fingerprints': collections.Counter()}
    for key, item in inputs['unique_items'].items():
        for rep in range(1, 4):
            path = Path(protocol['cache_directory']) / key / f'replicate_{rep:02d}.json'
            if not path.exists():
                errors.append({'item_key': key, 'replicate': rep, 'error': 'missing'}); continue
            record = read(path)
            assert record['profile_sha256'] == protocol['profile_sha256']
            assert record['item_key'] == key == sha(item)
            assert record['request_sha256'] == sha(make_request(protocol['profile'], item))
            audit['api_attempts'] += len(record['attempts'])
            audit['first_attempt_valid_cells'] += bool(record['attempts'][0]['valid'])
            for attempt in record['attempts']:
                if not attempt['valid']:
                    audit['error_types'][attempt['error_type'] + ':' + attempt['error'][:90]] += 1
                if 'response' in attempt:
                    response = attempt['response']
                    audit['response_ids'].append(response.get('id'))
                    audit['response_models'][response.get('model')] += 1
                    audit['response_fingerprints'][str(response.get('system_fingerprint'))] += 1
            if record['status'] != 'complete':
                errors.append({'item_key': key, 'replicate': rep, 'error': record['attempts'][-1]['error']}); continue
            accepted = record['attempts'][record['accepted_attempt'] - 1]
            assert accepted['valid']
            metrics = parse_completion(accepted['response'], item['gold_facts'])
            assert metrics == record['metrics']
            cells[key, rep] = metrics
    write(args.output_dir / 'errors.json', errors)
    response_ids = audit.pop('response_ids')
    audit.update(saved_responses=len(response_ids), unique_response_ids=len(set(response_ids)),
                 complete_cells=len(cells), planned_cells=protocol['unique_scoring_cells'])
    write(args.output_dir / 'audit.json', audit)
    if errors:
        write(args.output_dir / 'status.json', {'complete': False, 'failed_cells': len(errors)})
        raise RuntimeError(f'{len(errors)} scoring cells incomplete; no final scores published')
    summaries, per_run = {}, {}
    for run_source in inputs['runs']:
        rows = []
        for row in run_source['records']:
            scores = [cells[row['item_key'], rep] for rep in (1, 2, 3)]
            result = {**row, **{metric: statistics.fmean(s[metric] for s in scores)
                                     for metric in ('precision', 'recall', 'f1')}}
            for rep, score in enumerate(scores, 1):
                for metric in ('precision', 'recall', 'f1'):
                    result[f'{metric}_round_{rep}'] = score[metric]
            result['f1_sample_sd'] = statistics.stdev(s['f1'] for s in scores)
            rows.append(result)
        rounds = [{metric: statistics.fmean(row[f'{metric}_round_{rep}'] for row in rows)
                   for metric in ('precision', 'recall', 'f1')} for rep in (1, 2, 3)]
        summary = {'complete': True, 'label': run_source['label'], 'n': len(rows), 'replicates': 3,
                   'aggregation': protocol['aggregation'],
                   'averages': {metric: statistics.fmean(row[metric] for row in rows)
                                for metric in ('precision', 'recall', 'f1')},
                   'rounds': rounds, 'round_f1_sample_sd': statistics.stdev(r['f1'] for r in rounds),
                   'three_way_f1_identical_samples': sum(max(row[f'f1_round_{r}'] for r in (1, 2, 3)) - min(row[f'f1_round_{r}'] for r in (1, 2, 3)) < 1e-12 for row in rows),
                   'profile_sha256': protocol['profile_sha256'], 'cache_directory': protocol['cache_directory'],
                   'predictions_sha256': run_source['predictions_sha256'], 'evaluated_at_utc': now()}
        out = Path(run_source['output_dir']); out.mkdir(parents=True, exist_ok=True)
        write(out / 'summary.json', summary)
        write(out / 'run_meta.json', {'protocol_path': str(args.output_dir / 'protocol.json'),
                                    'inputs_path': str(args.output_dir / 'inputs.json'),
                                    'profile': protocol['profile'], 'source': {k:v for k,v in run_source.items() if k!='records'}})
        write(out / 'errors.json', [])
        with (out / 'results.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        (out / 'summary.txt').write_text(
            f"BiFact complete: {run_source['label']}\nSamples: {len(rows)}; independent replicates: 3\n"
            f"Model: gpt-4o-2024-11-20; temperature: 0; shared full-response cache\n"
            f"Precision: {summary['averages']['precision']:.9f}\nRecall: {summary['averages']['recall']:.9f}\n"
            f"F1: {summary['averages']['f1']:.9f}\n"
            f"Round F1: {', '.join(format(r['f1'], '.9f') for r in rounds)}\n"
            f"Round F1 sample SD: {summary['round_f1_sample_sd']:.9f}\n")
        summaries[run_source['label']] = summary
        per_run[run_source['label']] = rows
    comparison = {'complete': True, 'runs': summaries, 'audit': audit,
                  'interpretation': 'Paired comparison conditional on the frozen gold facts and three cached judgments; macro mean per trajectory.'}
    if len(per_run) == 2:
        import numpy as np
        left, right = list(per_run)
        a = {row['sample_idx']: row for row in per_run[left]}
        b = {row['sample_idx']: row for row in per_run[right]}
        same = [idx for idx in a if a[idx]['item_key'] == b[idx]['item_key']]
        assert all(a[idx]['f1'] == b[idx]['f1'] for idx in same)
        delta = np.array([b[idx]['f1'] - a[idx]['f1'] for idx in a])
        rng = np.random.default_rng(20261116)
        boot = np.concatenate([delta[rng.integers(0, len(delta), size=(1000, len(delta)))].mean(axis=1) for _ in range(20)])
        comparison['paired_difference'] = {'direction': f'{right} minus {left}',
            'f1_difference': float(delta.mean()), 'identical_input_samples': len(same),
            'identical_inputs_have_exactly_equal_scores': True,
            'round_f1_differences': [summaries[right]['rounds'][r]['f1'] - summaries[left]['rounds'][r]['f1'] for r in range(3)],
            'trajectory_bootstrap_95_interval': np.quantile(boot, [.025,.975]).tolist(),
            'bootstrap_resamples': 20000,
            'bootstrap_limitation': 'Conditional on the fixed cached judgments; not an interval over fresh LLM calls.'}
        differences = [{'sample_idx': idx, 'episode': a[idx]['episode'], 'same_prediction': idx in same,
                        f'{left}_f1': a[idx]['f1'], f'{right}_f1': b[idx]['f1'],
                        'f1_difference': b[idx]['f1'] - a[idx]['f1']} for idx in a]
        with (args.output_dir / 'paired_differences.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(differences[0])); writer.writeheader(); writer.writerows(differences)
    write(args.output_dir / 'comparison.json', comparison)
    write(args.output_dir / 'status.json', {'complete': True, 'scoring_cells': len(cells), 'finished_at_utc': now()})
    print(json.dumps(comparison, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'preflight', 'run', 'summarize'])
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, default=ROOT / 'intentsum/cache/bifact_assessments')
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    assert args.workers > 0
    if args.command == 'prepare': prepare(args)
    elif args.command == 'preflight': run(args, preflight=True)
    elif args.command == 'run': run(args)
    else: summarize(args)


if __name__ == '__main__':
    main()
