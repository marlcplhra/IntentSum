# Code map

The maintained implementation is in `intentsum/scripts/`. Start with these files:

| Responsibility | File |
| --- | --- |
| Context representation and native TYPE insertion | `action_delta_v3_grid2_type_context.py` |
| Page differencing and font-filter integration | `action_delta_v3_context.py` |
| Shared OCR matching, line grouping, and page logic | `action_delta_v2_context.py` |
| Font filtering | `action_delta_v3_font.py` |
| Action and native TYPE adapters | `action_delta_data.py`, `action_delta_v4_data.py` |
| Context cache | `action_delta_v3_grid2_type_cache.py` |
| Dataset integration | `OCRTextGUITrajectoryDataset.py` |
| Instruction-preserving tail truncation | `source_tokenization.py` |
| Training and inference | `train_text_t5_only_ocr.py`, `t5_training.py` |
| OCR extraction | `ocr_process.py`, `ocr_parallel.py` |
| MemGUI-3K conversion and fixed splits | `prepare_memgui3k.py`, `memgui3k_data.py` |
| AndroidControl nested training subsets | `prepare_ac_data_scale.py` |
| Maintained BiFact evaluation | `evaluate_text_bifact_ocr_only.py`, `bifact_evaluator.py`, `bifact_cache.py` |

`intentsum/new_10_30/experiments/` contains the layout, module, and coordinate ablation implementations. Each experiment verifies the hashes of its `baseline_scripts/` and `runtime/` files before launch.
