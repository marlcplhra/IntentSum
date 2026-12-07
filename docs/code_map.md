# Code map

All implementation files are in `intentsum/src/`. The root `run.sh` starts the main workflow; `ablate.sh` selects a paper ablation.

| Responsibility | Files in `intentsum/src/` |
| --- | --- |
| Six-region OCR/action serialization and native TYPE text | `context.py` |
| OCR matching, action targets, line grouping, page differencing | `page_diff.py` |
| Budget-triggered whole-row font filtering | `font_filter.py` |
| Observable screen/action records and OCR geometry | `trajectory_types.py`, `trajectory_data.py` |
| Benchmark adapters and dataset integration | `dataset_adapters.py`, `memgui3k_data.py`, `dataset.py` |
| Keyboard filtering | `keyboard_filter.py` |
| Shared prompt cache and mode selection | `context_cache.py`, `context_modes.py` |
| Instruction-preserving tail truncation | `tokenization.py` |
| T5/FLAN-T5 training and inference | `train.py`, `t5_training.py`, `distributed_training.py` |
| Splits, checkpoint compatibility, timing, input lengths | `training_data.py`, `inference_compatibility.py`, `training_timing.py`, `prompt_length_stats.py` |
| OCR extraction | `ocr_process.py`, `ocr_parallel.py` |
| MemGUI-3K conversion and fixed splits | `prepare_memgui3k.py`, `memgui3k_data.py` |
| AndroidControl nested training subsets | `prepare_ac_data_scale.py` |
| BiFact evaluation and persistent judge cache | `evaluate.py`, `bifact_evaluator.py`, `bifact_cache.py` |
| Optional prompt precomputation and inspection | `precompute.py`, `export_samples.py` |

The main context mode is `intentsum`. Ablations share the same data loader, prompt cache, training loop, tokenization, and evaluator.

| Ablation | Implementation | Root command |
| --- | --- | --- |
| Training data size | `prepare_ac_data_scale.py` | `bash ablate.sh data-scale 10 train` |
| Layout labels and grid size | `ablation_layout.py` | `bash ablate.sh layout none train` |
| Page differencing, action text, font filtering | `ablation_modules.py` | `bash ablate.sh modules no_diff train` |
| Numerical positions | `ablation_coordinates.py` | `bash ablate.sh coordinates train` |

Fixed subset membership is stored under `data/splits/`. `tools/prepare_release_data.py` restores annotations and subsets; `tools/defaults.sh` supplies launch defaults. Generated checkpoints, caches, predictions, logs, and evaluation results are ignored by Git.
