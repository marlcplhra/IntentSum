"""Precompute resumable evidence prompts on CPU before starting GPU training."""
from ablation_modes import ABLATION_MODES, context_module, cache_builder

import argparse
import json
import os
from pathlib import Path

from transformers import T5Tokenizer

from evidence_data import discover_evidence_episodes
from source_tokenization import configure_tokenizer


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['memgui3k', 'aitz', 'android_control'],
                        default='memgui3k')
    parser.add_argument('--context_mode', choices=['evidence', 'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5', 'concat'],
                        default='evidence_v2')
    parser.add_argument('--data_root', type=Path, default=project / 'datasets/memgui3k')
    parser.add_argument('--ocr_root', type=Path, default=None,
                        help='OCR root containing split directories; MemGUI defaults to data_root/ocr')
    parser.add_argument('--model', default=str(project / '../../LLM/flan-t5-base'))
    parser.add_argument('--splits', nargs='+', choices=['train', 'val', 'validation', 'test'],
                        default=['train', 'val', 'test'])
    parser.add_argument('--token_budget', type=int, default=1024,
                        help='Prompt selection budget; v3/v4 use it to trigger font filtering, v2 ignores it. Caches are untruncated.')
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
        os.environ['EVIDENCE_WORKERS'] = str(args.workers)
    tokenizer = configure_tokenizer(
        T5Tokenizer.from_pretrained(args.model, local_files_only=True), args.context_mode)
    if args.context_mode in ABLATION_MODES:
        build_evidence_records = cache_builder(args.context_mode)
    elif args.context_mode == 'action_delta_v3_grid2_type':
        from action_delta_v3_grid2_type_cache import build_evidence_records
    elif args.context_mode == 'action_delta_v4_grid2_final':
        from action_delta_v4_grid2_final_cache import build_evidence_records
    elif args.context_mode == 'action_delta_v5':
        from action_delta_v5_cache import build_evidence_records
    elif args.context_mode == 'action_delta_v4':
        from action_delta_v4_cache import build_evidence_records
    elif args.context_mode == 'action_delta_v3':
        from action_delta_v3_cache import build_evidence_records
    elif args.context_mode == 'action_delta_v2':
        from action_delta_v2_cache import build_evidence_records
    elif args.context_mode == 'concat':
        from concat_context import build_evidence_records
    elif args.context_mode == 'action_delta':
        from action_delta_cache import build_evidence_records
    elif args.context_mode == 'evidence_v3':
        from evidence_cache_v3 import build_evidence_records
    elif args.context_mode == 'evidence_v2':
        from evidence_cache_v2 import build_evidence_records
    else:
        from evidence_cache import build_evidence_records
    stats = {}
    for split in args.splits:
        split_ocr = args.ocr_root if args.dataset == 'memgui3k' else args.ocr_root / split
        _, stats[split] = build_evidence_records(
            discover_evidence_episodes(args.data_root / split, args.dataset), split_ocr,
            tokenizer, None if args.context_mode == 'action_delta_v2' else args.token_budget, args.ocr_thresh,
            args.context_mode != 'concat'
            and (args.context_mode in {'evidence_v2', 'evidence_v3', 'action_delta', 'action_delta_v2', 'action_delta_v3', 'action_delta_v4', 'action_delta_v4_grid2_final', 'action_delta_v3_grid2_type', *ABLATION_MODES, 'action_delta_v5'} or args.dataset == 'memgui3k')
            and not args.keep_debug_overlay,
            split, args.dataset,
        )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(stats, indent=2) + '\n')


if __name__ == '__main__':
    main()
