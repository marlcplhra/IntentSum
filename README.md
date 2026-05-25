# IntentSum: Lightweight On-Device User Intent Summarization from GUI Trajectories

## Abstract

Summarizing user intent from historical GUI interactions is key to personalized recommendation and proactive assistance. Running this task on mobile devices, however, is challenging: models must fit within tight latency and energy budgets, and sending screen captures to the cloud raises privacy concerns. We propose **IntentSum**, a lightweight framework that converts GUI trajectories into text via OCR. It then applies hierarchical temporal and spatial filtering to compress long trajectories while preserving action-relevant screen semantics. The filtered elements are reorganized into structured sequences, and a small encoder-decoder model (<300M) is fine-tuned to generate intent summaries. On the Android in the Zoo benchmark, IntentSum with Flan-T5-base (247M) achieves 0.674 BiFact F1, outperforming a 7B multimodal baseline. It also cuts inference latency by 46× and energy use by 169×, with similar efficiency gains on AndroidControl.

## Environment Setup

```bash
conda env create -f environment.yml
conda activate intentsum
```

The environment includes all core dependencies: PyTorch, transformers, PaddleOCR, vLLM, einops, scikit-learn.

The training scripts automatically set `LD_LIBRARY_PATH` and `LD_PRELOAD` for CXXABI compatibility within the conda environment.

## Datasets

Download the datasets and place them under `datasets/`:

| Dataset | Source | Expected Path |
|---------|--------|---------------|
| Android in the Zoo (AitW) | [CoAT](https://github.com/IMNearth/CoAT) | `datasets/android_in_the_zoo/` |
| AndroidControl | [HuggingFace](https://huggingface.co/datasets/leosltl/Android-Control) | `datasets/Android-Control/` |

OCR results should be pre-computed using `scripts/ocr_process.py` and placed under `datasets/<dataset>_ocr_results/`.

## Quick Start: T5 SFT Training + Evaluation

The main entry point is `scripts/run_and_eval_t5_sft_ocr.sh`, which runs a complete two-phase pipeline:

- **Phase 1**: Train Flan-T5-base with SFT, then run inference on the test set
- **Phase 2**: Evaluate predictions with the BiFact metric

```bash
cd scripts
bash run_and_eval_t5_sft_ocr.sh
```

### Key Parameters

Edit the parameter block at the top of the script:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DATASET` | `android_control` | Dataset choice: `aitz` (AitW) or `android_control` |
| `MODEL_NAME` | `/data/zhanyirui/LLM/flan-t5-base` | HuggingFace model path or name (e.g. `google/flan-t5-base`, `t5-small`) |
| `OCR_THRESH` | `0.8` | Minimum OCR confidence score for filtering text elements |
| `MAX_HISTORY_STEPS` | `7` | Number of previous screens to include as context |
| `TOP_K` | `1000` | Max UI elements retained near the action point (spatial filter) |
| `EPOCHS` | `30` | Training epochs with early stopping |
| `BATCH_SIZE` | `8` | Training batch size |
| `PATIENCE` | `5` | Early stopping patience (epochs without improvement) |
| `COMPRESS_HISTORY` | `0` | Set to `1` to drop SCROLL steps from history |
| `SEED` | `42` | Random seed |
| `GPU_ID` | `1` | Which GPU to use (via `CUDA_VISIBLE_DEVICES`) |
| `TRAIN_SAMPLE` | `-1` | Training sample limit; `-1` = full dataset. |
| `TEST_SAMPLE` | `-1` | Test sample limit; `-1` = full. |
| `NOTE` | `"fix_baap2_5.3final"` | Suffix appended to checkpoint directory name |

**OCR Filter Strategy** (`OCR_FILTER_STRATEGY`):

| Value | Description |
|-------|-------------|
| `anchor` | Keep elements spatially closest to the action point |
| `random` | Randomly sample elements (baseline) |
| `top_down` | Keep elements from top to bottom in reading order |
| `weighted` | Blend of `top_down` and `anchor`, controlled by `ALPHA` (0~1, higher = more top_down) |
| `none` | No filtering, keep all OCR elements |

**Inference Parameters**:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EVAL_DECODE` | `beam` | Decoding strategy: `beam` or `sample` |
| `EVAL_NUM_BEAMS` | `4` | Number of beams for beam search |
| `EVAL_TEMPERATURE` | `0.7` | Sampling temperature |
| `EVAL_TOP_P` | `0.9` | Nucleus sampling threshold |
| `EVAL_DO_SAMPLE` | `1` | Enable sampling (1) or greedy (0) |

## Other Training Scripts

### GPT-2

```bash
bash run_and_eval_gpt_sft_ocr.sh
```

Fine-tunes GPT-2 Medium for intent summarization. Shares the same parameter structure as the T5 script. Key differences: `TOP_K=10`, `COMPRESS_HISTORY=1` by default.

### Qwen2.5

```bash
bash run_and_eval_qwen_sft_ocr.sh
```

Fine-tunes Qwen2.5-0.5B-Instruct. Same parameter structure; uses `TOP_K=10`, `COMPRESS_HISTORY=1` by default.

### Ablation: Top-K Sweep

```bash
bash run_ablation.sh
```

Runs a grid search over `TOP_K_LIST` values (e.g. `5 10 15 20`) to study the effect of spatial filtering on intent prediction. Edit `TOP_K_LIST` and `HISTORY_STEPS_LIST` in the script to configure the sweep.

### Ablation: OCR Filter Strategy

```bash
bash run_ocr_filter_ablation.sh
```

Compares different `OCR_FILTER_STRATEGY` values (`anchor`, `random`, `top_down`, `none`) under identical settings. Edit `OCR_FILTER_STRATEGY_LIST` to choose strategies.

### Latency Benchmark

```bash
bash run_latency_benchmark.sh
```

Measures inference latency and throughput of the trained model. Configurable via `NUM_SAMPLES` and `WARMUP` iterations.

## Directory Structure

```
intentsum/
├── datasets/                  # Raw datasets + OCR results (contents git-ignored)
├── scripts/                   # All training/eval scripts and source code
│   ├── run_and_eval_t5_sft_ocr.sh     # Main T5 pipeline
│   ├── run_and_eval_gpt_sft_ocr.sh    # GPT-2 pipeline
│   ├── run_and_eval_qwen_sft_ocr.sh   # Qwen2.5 pipeline
│   ├── run_ablation.sh                # Top-K / history steps ablation
│   ├── run_ocr_filter_ablation.sh     # OCR filter strategy ablation
│   ├── run_latency_benchmark.sh       # Latency measurement
│   ├── train_text_t5_only_ocr.py      # T5 training script
│   ├── train_text_gpt_only_ocr.py     # GPT-2 training script
│   ├── train_text_qwen25_only_ocr.py  # Qwen2.5 training script
│   ├── evaluate_text_bifact_ocr_only.py  # BiFact evaluation
│   ├── bifact_evaluator.py            # BiFact metric implementation
│   └── OCRTextGUITrajectoryDataset.py # Dataset loading
├── baselines/                 # Baseline implementations
│   ├── EMNLP25_small/         # EMNLP25 CoAT-based baseline
│   ├── SummAct/               # SummAct baseline
│   └── WWW25_IUFUT/           # IUFUT baseline
└── checkpoints/               # Model checkpoints (git-ignored)
```

