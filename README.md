# IntentSum

**User intent summarization from GUI trajectories with lightweight text models.**

IntentSum converts screenshots and actions into a compact text history through **action-guided OCR differencing, a 3×2 layout, and native TYPE text**, then fine-tunes a small text model to summarize the user's intent.

[中文说明](README_zh.md) · [Code map](docs/code_map.md)

IntentSum supports **AndroidControl, Android in the Zoo (AitZ), and MemGUI-3K**.

## Method

1. Extract OCR text and its screen coordinates.
2. Describe the initial screen, then record text changes after same-page interactions and the visible screen after scrolling or page transitions.
3. Associate actions with nearby OCR targets, encode positions using six regions, and include native typed strings when available. Missing TYPE text is not inferred from task labels.
4. Apply the budget-triggered font filter, then tokenize while preserving the complete instruction and the trajectory tail within 4,096 source tokens.
5. Fine-tune T5/FLAN-T5 using the validation set for checkpoint selection and generate an intent summary.

## Layout

```text
run.sh                       Main OCR / training / inference entry point
ablate.sh                    Data scale, layout, modules, coordinates
intentsum/src/               Method, data adapters, training, evaluation, ablations
data/annotations/           Compressed annotations for all three benchmarks
data/splits/                Frozen AndroidControl subset definitions
tools/                      Data restoration and shared launch defaults
docs/code_map.md            Source code navigation
```

Use `run.sh` for the main workflow and `ablate.sh` for ablations. Download model weights and screenshots separately; generated checkpoints, caches, and results are ignored by Git.

## Setup

The main workflow uses Python 3.10 and Linux/Bash. Dependencies are listed in `requirements.txt`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/prepare_release_data.py
python -c 'from huggingface_hub import snapshot_download; snapshot_download("google/flan-t5-base", local_dir="models/flan-t5-base")'
```

The model is subsequently loaded from local files. Set `MODEL=/path/to/flan-t5-base` to use an existing download.

For OCR, install a compatible PaddlePaddle CPU/GPU build in a separate environment and install `requirements-ocr.txt`. The OCR configuration uses PaddlePaddle GPU 3.2.2, PaddleOCR 3.4.0, and PaddleX 3.4.2. Select its interpreter with `OCR_PYTHON`.

## Data

The annotation archives and frozen splits are included; screenshots must be obtained separately. Data restoration verifies SHA-256 checksums and refuses to overwrite differing annotations. See [data/README.md](data/README.md) for upstream sources and the required screenshot layout.

| Benchmark argument | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `android_control` | 13,594 | 137 | 1,543 |
| `aitz` | 1,799 | 199 | 506 |
| `memgui3k` | 1,769 | 197 | 210 |

These are this project's usable trajectory counts, not the sizes of the full upstream datasets. AitZ validation is drawn from its training partition with seed 42. MemGUI-3K uses the prepared successful trajectories and its fixed split manifest.

## Run

Run from the repository root after restoring annotations and providing screenshots:

```bash
OCR_PYTHON=/path/to/ocr/env/bin/python bash run.sh android_control ocr
bash run.sh android_control train
```

Replace `android_control` with `aitz` or `memgui3k`. The `train` stage includes generation from the best checkpoint. `SKIP_INFERENCE=1` disables this step. For the bundled MemGUI-3K annotations use `ocr`, then `train`; the optional `prepare`/`all` stages additionally require the upstream raw JSONL files.

Defaults: seed 42, 4,096/500 source/target tokens, GPU 0, BF16, per-GPU batch 4, accumulation 2, up to 30 epochs, validation every 100 optimizer updates, LR patience 5 and early stopping patience 15 validation checks.

```bash
DRY_RUN=1 bash run.sh android_control train
GPU_IDS=0,1 BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 bash run.sh android_control train
bash run.sh android_control train --resume
```

The two-GPU example preserves effective batch size 8. Keep the original settings when resuming. Use `PRECISION=fp32` on hardware without BF16 support. See [tools/defaults.sh](tools/defaults.sh) for defaults and `bash run.sh --help` for modes. Outputs are written under `intentsum/src/{checkpoints,runs}/` and are ignored by Git.

## Evaluate

BiFact uses an API judge and is disabled in the main launcher's automatic post-training stage by default (`SKIP_BIFACT=1`). Configure it locally:

```bash
cp intentsum/bifact.local.sh.example intentsum/bifact.local.sh
# Edit the local file to configure your endpoint, model, and API key.
source intentsum/bifact.local.sh
python intentsum/src/evaluate.py \
  --benchmark android_control \
  --predictions_path /path/to/predictions.json \
  --output_dir output/bifact/android_control \
  --require_complete
```

Change `--benchmark` with the dataset. The evaluator uses a two-stage BiFact protocol and a persistent per-benchmark cache at `intentsum/cache/bifact/`. Local credentials and caches are ignored by Git. For ablations, evaluate saved predictions with the same evaluator; see [evaluation rules](intentsum/AGENTS.md).

## Ablations

The paper's input ablations share the main data adapters, training loop, tokenizer, and evaluator. Restore the provided splits first, then run:

```bash
bash ablate.sh data-scale 10 train            # 10%, 25%, 50%, or 100% training data
bash ablate.sh layout none train         # none, 3x1, 3x2, or 3x3
bash ablate.sh modules no_diff train     # no_diff, no_action, or no_font
bash ablate.sh coordinates train         # normalized numerical positions
```

These runs use AndroidControl's fixed validation and test sets. Evaluate their saved predictions with `intentsum/src/evaluate.py`. Generated results are excluded from the repository.
