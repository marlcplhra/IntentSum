#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT="$(cd "${HERE}/../.." && pwd)"
if [[ "${1:-}" == -h || "${1:-}" == --help || $# == 0 ]]; then
  echo 'Usage: bash intentsum/new_10_30/run_ac_data_scale.sh <10|25|50|100|all> [train|precompute|samples|inference|evaluate] [run.sh options]'
  echo 'all runs 10%, 25%, 50%, 100% sequentially; stops at the first failure.'
  echo 'Defaults: final v3+grid2+TYPE, GPU 1, bf16, bs4/ga2, seed42, src4096, eval100, lrpat5, earlystop15.'
  echo 'DRY_RUN=1 prints commands. --resume resumes matching checkpoints. No resampling is performed.'
  exit 0
fi
PERCENT="$1"; shift
MODE=train
if (( $# )) && [[ "$1" != -* ]]; then MODE="$1"; shift; fi
case "${MODE}" in train|precompute|samples|inference|evaluate) ;; *) echo "Unsupported mode: ${MODE}" >&2; exit 2;; esac
if [[ "${PERCENT}" == all ]]; then
  if [[ -n "${OUTPUT_DIR:-}" || -n "${CHECKPOINT_PATH:-}" ]]; then
    echo 'Use one percentage when setting OUTPUT_DIR or CHECKPOINT_PATH.' >&2; exit 2
  fi
  for part in 10 25 50 100; do bash "${BASH_SOURCE[0]}" "${part}" "${MODE}" "$@"; done
  exit 0
fi
if [[ ! "${PERCENT}" =~ ^([1-9]|[1-9][0-9]|100)$ ]]; then
  echo 'Percentage must be an integer from 1 to 100.' >&2; exit 2
fi
PYTHON="${PYTHON:-python}"
SCALE_ROOT="${AC_SCALE_ROOT:-${HERE}/data/ac_scale_s42}"
SCALE_ROOT="$(cd "${SCALE_ROOT}" && pwd)"
PART="$(printf 'p%03d' "${PERCENT}")"
"${PYTHON}" "${HERE}/../scripts/prepare_ac_data_scale.py" --output-root "${SCALE_ROOT}" --verify --percentages "${PERCENT}"
COLLECTION_ID="$("${PYTHON}" -c 'import hashlib,sys; from pathlib import Path; print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()[:10])' "${SCALE_ROOT}/collection.json")"
GROUP="ac_scale_${COLLECTION_ID}"
for limit in TRAIN_SAMPLE VAL_SAMPLE TEST_SAMPLE; do
  if [[ "${!limit:--1}" != -1 ]]; then echo "${limit} must stay -1 for frozen data-scale experiments." >&2; exit 2; fi
done
export TRAIN_SAMPLE=-1 VAL_SAMPLE=-1 TEST_SAMPLE=-1
export DATA_ROOT="${SCALE_ROOT}/${PART}"
export OCR_ROOT="${OCR_ROOT:-${PROJECT}/Android-Control-ocr-results-action-delta-960max}"
export RUNS_BASE="${AC_SCALE_RUNS_BASE:-${HERE}/runs/android_control}/${GROUP}/${PART}"
export CKPT_BASE="${AC_SCALE_CKPT_BASE:-${HERE}/checkpoints/android_control}/${GROUP}/${PART}"
export SEED="${SEED:-42}" GPU_IDS="${GPU_IDS:-1}" PRECISION="${PRECISION:-bf16}"
export MAX_SOURCE_LENGTH="${MAX_SOURCE_LENGTH:-4096}" MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-500}"
export BATCH_SIZE="${BATCH_SIZE:-4}" GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export EPOCHS="${EPOCHS:-30}" EVIDENCE_WORKERS="${EVIDENCE_WORKERS:-64}" OPENCV_FOR_THREADS_NUM="${OPENCV_FOR_THREADS_NUM:-8}"
export EVAL_STEPS="${EVAL_STEPS:-100}" LR_PATIENCE="${LR_PATIENCE:-5}" EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-15}"
export CONTEXT_MODE="${CONTEXT_MODE:-action_delta_v3_grid2_type}"
export ACTION_DELTA_V3_FONT_MODE="${ACTION_DELTA_V3_FONT_MODE:-over_budget}" ACTION_DELTA_V3_FONT_ALPHA="${ACTION_DELTA_V3_FONT_ALPHA:-0.7}"
export NO_REPEAT_NGRAM_SIZE="${NO_REPEAT_NGRAM_SIZE:-0}" SKIP_INFERENCE="${SKIP_INFERENCE:-0}" SKIP_BIFACT="${SKIP_BIFACT:-0}"
export NOTE="${NOTE:-android_control_seed${SEED}_${PART}_${COLLECTION_ID}}"
echo "Frozen training data: ${DATA_ROOT}; collection=${COLLECTION_ID}; native validation/test unchanged"
exec bash "${HERE}/run.sh" android_control "${MODE}" "$@"
