# Code map

The maintained implementation is in `intentsum/scripts/`. Start with these files:

| Responsibility | File |
| --- | --- |
| Final context representation and native TYPE insertion | `action_delta_v3_grid2_type_context.py` |
| v3 page differencing and font-filter integration | `action_delta_v3_context.py` |
| Shared OCR matching, line grouping, and page logic | `action_delta_v2_context.py` |
| Font filtering | `action_delta_v3_font.py` |
| Action and native TYPE adapters | `action_delta_data.py`, `action_delta_v4_data.py` |
| Final context cache | `action_delta_v3_grid2_type_cache.py` |
| Dataset integration | `OCRTextGUITrajectoryDataset.py` |
| Instruction-preserving tail truncation | `source_tokenization.py` |
| Training and inference | `train_text_t5_only_ocr.py`, `t5_training.py` |
| OCR extraction | `ocr_process.py`, `ocr_parallel.py` |
| MemGUI-3K conversion and fixed splits | `prepare_memgui3k.py`, `memgui3k_data.py` |
| AndroidControl nested training subsets | `prepare_ac_data_scale.py` |
| Maintained BiFact evaluation | `evaluate_text_bifact_ocr_only.py`, `bifact_evaluator.py`, `bifact_cache.py` |

The `v2`/`v3`/`v4` names include shared components, so deleting a file based only on its version suffix can break the final method. The runtime dependency closure is retained. The main command still accepts historical context modes, but the release defaults and primary validation target the final method.

`intentsum/new_10_30/experiments/` contains three frozen ablation implementations. Their `baseline_scripts/` and `runtime/` deliberately contain duplicate files: every original hash is checked before launch. They are kept intact to preserve experiment provenance. The historical `layout_grid_fulltrain_20261110/layout.py` is retained as the renderer reference used by the main regression tests.
