#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "${HERE}/../.." && pwd)"
EXPERIMENT="${HERE}/experiments/ac_coordinate_ablation_20261115"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash intentsum/new_10_30/run_ac_coordinate_ablation.sh [train|precompute|samples|inference|evaluate] [run.sh options]'
  echo 'Replace OCR/action region words with normalized (x, y), 3 decimal places; keep v3+3x2 grouping/order and native TYPE.'
  echo 'TRAIN_PERCENT=100 by default; reuse a frozen 10/25/50 percent subset by changing this variable.'
  echo 'Defaults: GPU 1, bs4/ga2, bf16, seed42, src4096, tgt500, ep30, eval100, lrpat5, earlystop15.'
  echo 'train includes best-checkpoint inference and BiFact. DRY_RUN=1 prints commands. --resume continues the matching run.'
  exit 0
fi
MODE=train
if (( $# )) && [[ "$1" != -* ]]; then MODE="$1"; shift; fi
case "$MODE" in train|precompute|samples|inference|evaluate) ;; *) echo "Unsupported mode: $MODE" >&2; exit 2;; esac
for arg in "$@"; do
  case "$arg" in --context-mode*|--context_mode*) echo 'This experiment fixes context mode to action_delta_v3_xy_type.' >&2; exit 2;; esac
done
PYTHON="${PYTHON:-python}"
"$PYTHON" "$EXPERIMENT/prepare_runtime.py" --verify
PERCENT="${TRAIN_PERCENT:-100}"
if [[ ! "$PERCENT" =~ ^([1-9]|[1-9][0-9]|100)$ ]]; then echo 'TRAIN_PERCENT must be an integer from 1 to 100.' >&2; exit 2; fi
SCALE_ROOT="${AC_SCALE_ROOT:-${HERE}/data/ac_scale_s42}"
SCALE_ROOT="$(cd "$SCALE_ROOT" && pwd)"
PART="$(printf 'p%03d' "$PERCENT")"
"$PYTHON" "$EXPERIMENT/baseline_scripts/prepare_ac_data_scale.py" --output-root "$SCALE_ROOT" --verify --percentages "$PERCENT"
COLLECTION_ID="$("$PYTHON" -c 'import hashlib,sys; from pathlib import Path; print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()[:10])' "$SCALE_ROOT/collection.json")"
GROUP="ac_xy_${COLLECTION_ID}"
for limit in TRAIN_SAMPLE VAL_SAMPLE TEST_SAMPLE; do
  if [[ "${!limit:--1}" != -1 ]]; then echo "$limit must remain -1 for frozen subsets." >&2; exit 2; fi
done
export TRAIN_SAMPLE=-1 VAL_SAMPLE=-1 TEST_SAMPLE=-1 CONTEXT_MODE=action_delta_v3_xy_type
export DATA_ROOT="$SCALE_ROOT/$PART"
export OCR_ROOT="${OCR_ROOT:-${PROJECT}/Android-Control-ocr-results-action-delta-960max}"
export RUNS_BASE="${AC_COORD_RUNS_BASE:-${HERE}/runs/android_control}/${GROUP}/${PART}"
export CKPT_BASE="${AC_COORD_CKPT_BASE:-${HERE}/checkpoints/android_control}/${GROUP}/${PART}"
export SEED="${SEED:-42}" GPU_IDS="${GPU_IDS:-1}" PRECISION="${PRECISION:-bf16}"
export MAX_SOURCE_LENGTH="${MAX_SOURCE_LENGTH:-4096}" MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-500}"
export BATCH_SIZE="${BATCH_SIZE:-4}" GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export EPOCHS="${EPOCHS:-30}" EVIDENCE_WORKERS="${EVIDENCE_WORKERS:-64}" OPENCV_FOR_THREADS_NUM="${OPENCV_FOR_THREADS_NUM:-8}"
export EVAL_STEPS="${EVAL_STEPS:-100}" LR_PATIENCE="${LR_PATIENCE:-5}" EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-15}"
export ACTION_DELTA_V3_FONT_MODE="${ACTION_DELTA_V3_FONT_MODE:-over_budget}" ACTION_DELTA_V3_FONT_ALPHA="${ACTION_DELTA_V3_FONT_ALPHA:-0.7}"
export NO_REPEAT_NGRAM_SIZE="${NO_REPEAT_NGRAM_SIZE:-0}" SKIP_INFERENCE="${SKIP_INFERENCE:-0}" SKIP_BIFACT="${SKIP_BIFACT:-0}"
export NOTE="${NOTE:-android_control_seed${SEED}_${PART}_${COLLECTION_ID}_xy}"
echo "Position=normalized xy (3 decimals); fixed training subset=${PART}; collection=${COLLECTION_ID}; complete native validation/test"
exec bash "$EXPERIMENT/runtime/run_action_delta.sh" android_control "$MODE" "$@"
