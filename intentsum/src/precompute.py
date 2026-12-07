"""Precompute resumable evidence prompts on CPU before starting GPU training."""
from context_modes import CONTEXT_MODES
from context_cache import build_records

import argparse
import json
import os
from pathlib import Path

from transformers import T5Tokenizer

from dataset_adapters import discover_episodes
from tokenization import configure_tokenizer


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['memgui3k', 'aitz', 'android_control'],
                        default='memgui3k')
    parser.add_argument('--context_mode', choices=CONTEXT_MODES, default='intentsum')
    parser.add_argument('--data_root', type=Path, default=project / 'datasets/memgui3k')
    parser.add_argument('--ocr_root', type=Path, default=None,
                        help='OCR root containing split directories; MemGUI defaults to data_root/ocr')
    parser.add_argument('--model', default=str(project.parent / 'models/flan-t5-base'))
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'validation', 'test'],
                        default=['train', 'val', 'test'])
    parser.add_argument('--token_budget', type=int, default=4096,
                        help='Token budget for font filtering; cached prompts remain untruncated.')
    parser.add_argument('--ocr_thresh', type=float, default=0.8)
    parser.add_argument('--keep_debug_overlay', action='store_true')
    parser.add_argument('--workers', '--num-workers', '--num_workers', dest='workers',
                        type=int, default=None, help='CPU prompt preprocessing processes')
    parser.add_argument('--output_json', type=Path)
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error('--workers / --num-workers must be positive')
    args.data_root = args.data_root.resolve()
    if args.ocr_root is None:
        args.ocr_root = args.data_root / 'ocr'
    args.ocr_root = args.ocr_root.resolve()
    if args.workers is not None:
        os.environ['CONTEXT_WORKERS'] = str(args.workers)
    tokenizer = configure_tokenizer(
        T5Tokenizer.from_pretrained(args.model, local_files_only=True), args.context_mode)
    stats = {}
    for split in args.splits:
        split_ocr = args.ocr_root if args.dataset == 'memgui3k' else args.ocr_root / split
        _, stats[split] = build_records(
            discover_episodes(args.data_root / split, args.dataset), split_ocr,
            tokenizer, args.token_budget, args.ocr_thresh, not args.keep_debug_overlay,
            split, args.dataset, args.context_mode,
        )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(stats, indent=2) + '\n')


if __name__ == '__main__':
    main()
