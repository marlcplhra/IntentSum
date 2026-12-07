"""Report model prompt lengths before truncation, reusing cached token counts."""
import json
from pathlib import Path
from statistics import fmean


def collect_prompt_length_stats(dataset, tokenizer, max_source_length):
    """Count the selected rows, including special tokens and excluding padding."""
    if max_source_length is None or max_source_length <= 0:
        raise ValueError('max_source_length must be positive')
    lengths, exceeded = [], []
    cached = 0
    for index in range(len(dataset)):
        row = dataset[index]
        metadata = row.get('context_compression') or {}
        length = metadata.get('stats', {}).get('input_tokens')
        if isinstance(length, int) and not isinstance(length, bool) and length >= 0:
            cached += 1
        else:
            length = len(tokenizer.encode(row['input_prompt'], add_special_tokens=True, verbose=False))
        lengths.append(length)
        if length > max_source_length:
            exceeded.append(dict(traj_path=str(row['traj_path']), prompt_tokens=length,
                                 discarded_tokens=length-max_source_length))
    ordered = sorted(lengths)

    def percentile(percent):
        if not ordered:
            return 0.
        point = (len(ordered)-1)*percent/100
        low = int(point)
        high = min(low+1, len(ordered)-1)
        return ordered[low] + (ordered[high]-ordered[low])*(point-low)

    total = sum(lengths)
    retained = sum(min(length, max_source_length) for length in lengths)
    result = dict(
        sample_count=len(lengths), max_source_length=max_source_length,
        truncation_side=tokenizer.truncation_side,
        over_limit_count=len(exceeded),
        over_limit_percent=100*len(exceeded)/len(lengths) if lengths else 0.,
        min_prompt_tokens=min(lengths) if lengths else 0,
        mean_prompt_tokens=fmean(lengths) if lengths else 0.,
        max_prompt_tokens=max(lengths) if lengths else 0,
        percentiles={f'p{p}': percentile(p) for p in (50, 90, 95, 99)},
        total_prompt_tokens=total, total_model_input_tokens=retained,
        discarded_tokens=total-retained, cached_length_count=cached,
        encoded_length_count=len(lengths)-cached, over_limit_samples=exceeded,
    )
    if getattr(tokenizer, 'action_delta_v3', False):
        result.update(truncation_policy='preserve_prefix_keep_tail',
                      protected_prefix_tokens=len(tokenizer.protected_prefix_ids),
                      newline_token_id=tokenizer.convert_tokens_to_ids('\n'))
    return result


def print_prompt_length_stats(split, stats):
    print(f'Prompt lengths [{split}] before truncation: samples={stats["sample_count"]}; '
          f'min/mean/max={stats["min_prompt_tokens"]}/{stats["mean_prompt_tokens"]:.1f}/'
          f'{stats["max_prompt_tokens"]} tokens; limit={stats["max_source_length"]}; '
          f'over limit={stats["over_limit_count"]}/{stats["sample_count"]} '
          f'({stats["over_limit_percent"]:.3f}%); '
          f'{stats.get("truncation_policy", "truncate " + stats["truncation_side"])}', flush=True)


def save_prompt_length_stats(directory, splits):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory/'prompt_length_stats.json'
    payload = dict(schema_version=1, length_unit='tokens', includes_special_tokens=True,
                   includes_padding=False, measured_before_truncation=True, splits=splits)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f'Prompt length statistics: {path}', flush=True)


def load_prompt_length_stats(directory):
    path = Path(directory)/'prompt_length_stats.json'
    return json.loads(path.read_text(encoding='utf-8'))['splits'] if path.is_file() else {}
