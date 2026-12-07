"""Change decoding only: replay a v3 run's cached prompts and saved tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

import torch
from tqdm import tqdm
from transformers import T5Tokenizer

from evidence_cache import _read_cached
from source_tokenization import configure_tokenizer, tokenize_sources, PREFIX
from train_text_t5_only_ocr import (
    Text2IntentModel, generate_predictions, resolve_no_repeat_ngram_size,
)
from training_data import guard_inference_destination


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def find_cache(source_run):
    log = (Path(source_run) / 'pipeline.log').read_text(encoding='utf-8')
    matches = set(re.findall(r'Action delta v3 test: [^\n]*?cache=([^\s]+)', log))
    if len(matches) != 1:
        raise ValueError('Cannot identify one historical test cache; supply --cache-dir')
    return Path(matches.pop())


def load_cached_prompts(rows, cache_dir):
    """Require a checksum-valid cache whose full metadata matches the old prediction."""
    cache_dir = Path(cache_dir)
    index = {}
    for path in cache_dir.glob('*.json'):
        episode, separator, key = path.stem.rpartition('-')
        if separator:
            index.setdefault(episode, []).append((path, key))
    prompts = []
    for row in tqdm(rows, desc='Verify historical prompt caches'):
        matches = []
        for path, key in index.get(Path(row['traj_path']).name, []):
            cached = _read_cached(path, key)
            if cached is not None and {
                k: v for k, v in cached.items() if k != 'input_prompt'
            } == row['context_compression']:
                matches.append(cached['input_prompt'])
        if len(matches) != 1:
            raise ValueError(f"Expected one verified cache for {row['traj_path']}; found {len(matches)}. "
                             'Historical inputs must not be rebuilt with current preprocessing.')
        prompts.append(matches[0])
    return prompts


def audit_inputs(rows, prompts, tokenizer, limit, batch_size):
    """Check original token counts and fingerprint padded model inputs in batch order."""
    digest = hashlib.sha256()
    truncated = 0
    for offset in tqdm(range(0, len(rows), batch_size), desc='Verify source tokenization'):
        texts = prompts[offset:offset + batch_size]
        full = tokenizer(texts, truncation=False, padding=False, verbose=False)['input_ids']
        for row, ids in zip(rows[offset:offset + batch_size], full):
            if len(ids) != row['context_compression']['stats']['input_tokens']:
                raise ValueError(f"Saved tokenizer token count differs for sample {row['sample_idx']}")
            truncated += len(ids) > limit
        encoded = tokenize_sources(tokenizer, texts, limit, padding=True)
        digest.update(json.dumps(dict(encoded), separators=(',', ':')).encode('utf-8'))
    return dict(num_samples=len(rows), truncated_samples=truncated, batch_size=batch_size,
                max_source_length=limit, batched_model_inputs_sha256=digest.hexdigest())


def rerun(source_run, output_dir=None, no_repeat_ngram_size=0, cache_dir=None,
          batch_size=None, limit=0, check_only=False):
    source_run = Path(source_run).resolve()
    original = read_json(source_run / 'inference_config.json')
    if original.get('context_mode') != 'action_delta_v3':
        raise ValueError('This replay entry point requires an action_delta_v3 run')
    policy = original['context_options']
    if (policy.get('truncation_policy') != 'preserve_prefix_keep_tail'
            or policy.get('protected_prefix') != PREFIX or policy.get('newline_token') != '\n'):
        raise ValueError('Historical source tokenization policy is not supported')
    no_repeat_ngram_size = resolve_no_repeat_ngram_size(no_repeat_ngram_size, 'action_delta_v3')
    checkpoint = Path(original['checkpoint_path']).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    training = read_json(checkpoint.parent / 'training_config.json')
    for key in ('model', 'dataset', 'context_mode', 'context_options', 'max_source_length',
                'max_target_length', 'ocr_thresh', 'remove_debug_overlay'):
        if original.get(key) != training.get(key):
            raise ValueError(f'Original inference and checkpoint disagree on {key}')
    batch_size = batch_size if batch_size is not None else original.get('batch_size', training['batch_size'])
    if batch_size <= 0 or limit < 0:
        raise ValueError('batch_size must be positive and limit must be non-negative')
    rows = read_json(source_run / 'predictions.json')
    if not rows or len(rows) != original['num_predictions']:
        raise ValueError('Original predictions are empty or incomplete')
    if limit:
        rows = rows[:limit]
    suffix = f'_decode_nr{no_repeat_ngram_size}' + (f'_first{limit}' if limit else '')
    output = Path(output_dir).resolve() if output_dir else source_run.with_name(source_run.name + suffix)
    if output == source_run or (output / 'predictions.json').exists() or (output / 'bifact').exists():
        raise FileExistsError(f'Choose a fresh output directory; refusing to overwrite {output}')
    config = dict(original, checkpoint_path=str(checkpoint), batch_size=batch_size,
                  no_repeat_ngram_size=no_repeat_ngram_size, num_predictions=len(rows),
                  source_run=str(source_run), replay_limit=limit, replay_status='running')
    guard_inference_destination(output, **{k: v for k, v in config.items() if k != 'replay_status'})
    cache_dir = Path(cache_dir).resolve() if cache_dir else find_cache(source_run)
    prompts = load_cached_prompts(rows, cache_dir)
    tokenizer_path = checkpoint.parent / 'tokenizer'
    tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(
        str(tokenizer_path), local_files_only=True), 'action_delta_v3')
    audit = audit_inputs(rows, prompts, tokenizer, original['max_source_length'], batch_size)
    audit.update(source_run=str(source_run), cache_dir=str(cache_dir),
                 checkpoint_path=str(checkpoint), tokenizer_path=str(tokenizer_path),
                 previous_no_repeat_ngram_size=original['no_repeat_ngram_size'],
                 no_repeat_ngram_size=no_repeat_ngram_size, output_dir=str(output))
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if check_only:
        return audit

    output.mkdir(parents=True, exist_ok=True)
    config['replay_cache_dir'] = str(cache_dir)
    config['batched_model_inputs_sha256'] = audit['batched_model_inputs_sha256']
    write_json(output / 'input_replay_audit.json', audit)
    write_json(output / 'inference_config.json', config)
    random.seed(original['seed'])
    torch.manual_seed(original['seed'])
    # Match the original inference precision (FP32, even for a BF16-trained checkpoint).
    model = Text2IntentModel(
        model_name=original['model'], tokenizer_name=str(tokenizer_path),
        max_source_length=original['max_source_length'], max_target_length=original['max_target_length'],
        context_mode='action_delta_v3', no_repeat_ngram_size=no_repeat_ngram_size,
    )
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.to(model.device).eval()
    predictions = []
    with torch.no_grad():
        for offset in tqdm(range(0, len(rows), batch_size), desc='Replay inference'):
            generated = generate_predictions(
                model, prompts[offset:offset + batch_size], original['eval_decode'],
                original['eval_do_sample'], original['eval_num_beams'],
                original['eval_temperature'], original['eval_top_p'],
            )
            for row, pred in zip(rows[offset:offset + batch_size], generated):
                predictions.append(dict(row, pred=pred.strip()))
    write_json(output / 'predictions.json', predictions)
    config['replay_status'] = 'complete'
    write_json(output / 'inference_config.json', config)
    print(f"Saved {len(predictions)} predictions to {output / 'predictions.json'}")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--output-dir', help='Default: SOURCE_RUN_decode_nrN (must be fresh)')
    parser.add_argument('--no-repeat-ngram-size', '--no_repeat_ngram_size', type=int, default=0,
                        help='0 disables the ban; 2 reproduces the previous setting')
    parser.add_argument('--cache-dir', help='Default: historical test cache from pipeline.log')
    parser.add_argument('--batch-size', type=int, help='Default: historical inference/training batch size')
    parser.add_argument('--limit', type=int, default=0, help='Smoke test first N samples; 0 = all')
    parser.add_argument('--check-only', action='store_true', help='Audit all cached inputs; no model or evaluator run')
    rerun(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
