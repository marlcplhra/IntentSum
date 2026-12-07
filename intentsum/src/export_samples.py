"""Export exact model prompts with their native TYPE additions and model tokens."""
import argparse
import json
from pathlib import Path

from transformers import T5Tokenizer
from context_modes import CONTEXT_MODES, context_module
from context_cache import build_records
from dataset_adapters import discover_episodes
from tokenization import configure_tokenizer, tokenize_sources, decode_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, choices=['android_control','aitz','memgui3k'])
    parser.add_argument('--data_root', required=True, type=Path)
    parser.add_argument('--ocr_root', required=True, type=Path)
    parser.add_argument('--split', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--ocr_thresh', type=float, default=.8)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--max_source_length', type=int, default=4096)
    parser.add_argument('--token_budget', type=int)
    parser.add_argument('--episodes', nargs='+')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--context_mode', choices=CONTEXT_MODES, default='intentsum')
    args = parser.parse_args()
    module = context_module(args.context_mode)
    VERSION, configuration = module.VERSION, module.configuration
    if args.count < 1 or (args.token_budget is not None and args.token_budget != args.max_source_length):
        parser.error('count must be positive and token_budget must match max_source_length')
    available = discover_episodes(args.data_root/args.split, args.dataset)
    if args.episodes:
        lookup = {episode.name:episode for episode in available}
        missing = set(args.episodes)-lookup.keys()
        if missing:
            parser.error(f'Episodes not found: {sorted(missing)}')
        episodes = [lookup[name] for name in args.episodes]
    else:
        episodes = available[:args.count]
    tokenizer = configure_tokenizer(T5Tokenizer.from_pretrained(args.model, local_files_only=True), VERSION)
    ocr = args.ocr_root if args.dataset == 'memgui3k' else args.ocr_root/args.split
    rows, stats = build_records(episodes, ocr, tokenizer, args.max_source_length,
        args.ocr_thresh, True, args.split, args.dataset, args.context_mode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    examples = []
    for episode, row in zip(episodes, rows):
        folder = args.output_dir/episode.name
        folder.mkdir(exist_ok=True)
        ids = tokenize_sources(tokenizer, [row['input_prompt']], args.max_source_length)['input_ids'][0]
        (folder/'full_prompt.txt').write_text(row['input_prompt']+'\n')
        (folder/'model_input.txt').write_text(decode_source(tokenizer, ids)+'\n')
        (folder/'metadata.json').write_text(json.dumps(row['context_compression'],ensure_ascii=False,indent=2)+'\n')
        (folder/'input_ids.json').write_text(json.dumps(ids)+'\n')
        examples.append(dict(episode=str(episode), input_tokens=len(ids),
                             native_type_additions=row['context_compression']['native_type_additions']))
    (args.output_dir/'manifest.json').write_text(json.dumps(dict(
        method=configuration(), dataset=args.dataset, split=args.split, examples=examples, stats=stats),
        ensure_ascii=False,indent=2)+'\n')
    print('Samples:', args.output_dir)


if __name__ == '__main__':
    main()
