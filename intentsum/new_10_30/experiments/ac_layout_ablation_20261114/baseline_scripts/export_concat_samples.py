"""Export full concatenation and the exact token IDs passed to T5 for review."""

import argparse
import json
from pathlib import Path

from transformers import T5Tokenizer

from concat_context import build_evidence_records
from evidence_data import discover_evidence_episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['android_control', 'aitz', 'memgui3k'], required=True)
    parser.add_argument('--data_root', type=Path, required=True)
    parser.add_argument('--ocr_root', type=Path, required=True)
    parser.add_argument('--split', default='test')
    parser.add_argument('--model', required=True)
    parser.add_argument('--token_budget', type=int, default=2048)
    parser.add_argument('--ocr_thresh', type=float, default=0.0)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--output_dir', type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count must be positive')
    tokenizer = T5Tokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.truncation_side = 'left'
    episodes = discover_evidence_episodes(args.data_root / args.split, args.dataset)[:args.count]
    ocr = args.ocr_root if args.dataset == 'memgui3k' else args.ocr_root / args.split
    rows, _ = build_evidence_records(episodes, ocr, tokenizer, args.token_budget,
                                     args.ocr_thresh, False, args.split, args.dataset)
    manifest = []
    for row in rows:
        name = Path(row['traj_path']).name
        output = args.output_dir / name
        output.mkdir(parents=True, exist_ok=True)
        ids = tokenizer.encode(row['input_prompt'], truncation=True, max_length=args.token_budget)
        (output / 'model_input.txt').write_text(row['input_prompt'], encoding='utf-8')
        (output / 'model_input_truncated.txt').write_text(tokenizer.decode(ids, skip_special_tokens=True), encoding='utf-8')
        (output / 'input_ids.json').write_text(json.dumps(ids) + '\n', encoding='utf-8')
        (output / 'case.json').write_text(json.dumps(row, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        manifest.append(dict(episode=name, tokens=len(ids), **row['context_compression']['stats']))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
