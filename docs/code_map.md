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

The root `run.sh` launches `intentsum/src/run.sh` with the main method settings.
Ablations share the same data loader,
training loop, tokenization, and cached evaluator. Their specific code is:

| Experiment | Implementation in `intentsum/scripts/` | Entry point in `intentsum/src/` |
| --- | --- | --- |
| Data scale | `prepare_ac_data_scale.py` | `run_ac_data_scale.sh` |
| Layout | `action_delta_v3_layout_type_context.py` | `run_ac_layout_ablation.sh` |
| Modules | `action_delta_v3_modules_context.py` | `run_ac_module_ablation.sh` |
| Coordinates | `action_delta_v3_xy_type_context.py` | `run_ac_coordinate_ablation.sh` |

`ablation_modes.py` registers these context implementations with the shared
pipeline. Each renderer has a corresponding cache module and sample exporter.
The root `ablate.sh` selects the appropriate entry point. Fixed subset membership
is stored under `data/splits/`; `tools/prepare_release_data.py` restores it for use.
