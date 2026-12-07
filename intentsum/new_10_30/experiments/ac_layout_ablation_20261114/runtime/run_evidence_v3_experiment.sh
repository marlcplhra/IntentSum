#!/usr/bin/env bash
set -euo pipefail

# Transition-centric evidence_v3 with factored intent targets.  The defaults
# reproduce the requested AndroidControl optimizer batch: micro-batch 4,
# gradient accumulation 2, effective batch 8.  v1/v2 outputs are untouched.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INTENTSUM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET="${1:-}"
MODE="${2:-run}"
if [[ "${DATASET}" != memgui3k && "${DATASET}" != aitz && "${DATASET}" != android_control ]]; then
  echo "Usage: $0 memgui3k|aitz|android_control [run|evaluate]" >&2
  exit 2
fi
if [[ "${MODE}" != run && "${MODE}" != evaluate ]]; then
  echo "Usage: $0 memgui3k|aitz|android_control [run|evaluate]" >&2
  exit 2
fi

PYTHON="${PYTHON:-python}"
GPU_ID="${GPU_ID:-0}"
MODEL="${MODEL:-${PROJECT_DIR}/../LLM/flan-t5-base}"
SEED="${SEED:-42}"
MAX_SOURCE_LENGTH="${MAX_SOURCE_LENGTH:-2048}"
MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-500}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-5}"
OCR_THRESH="${OCR_THRESH:-0.8}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-1}"

case "${DATASET}" in
  memgui3k)
    DATA_ROOT="${DATA_ROOT:-${SCRIPT_DIR}/../datasets/memgui3k}"
    TRAIN_ROOT="${TRAIN_ROOT:-${DATA_ROOT}/train}"
    VAL_ROOT="${VAL_ROOT:-${DATA_ROOT}/val}"
    OCR_ROOT="${OCR_ROOT:-${DATA_ROOT}/ocr}"
    VAL_OCR_ROOT="${VAL_OCR_ROOT:-${OCR_ROOT}}"
    TEST_ROOT="${TEST_ROOT:-${DATA_ROOT}/test}"
    TEST_OCR_ROOT="${TEST_OCR_ROOT:-${OCR_ROOT}}"
    ;;
  aitz)
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/android_in_the_zoo}"
    TRAIN_ROOT="${TRAIN_ROOT:-${DATA_ROOT}/train}"
    VAL_ROOT="${VAL_ROOT:-}"
    OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/android_in_the_zoo_ocr_results/train}"
    VAL_OCR_ROOT="${VAL_OCR_ROOT:-}"
    TEST_ROOT="${TEST_ROOT:-${DATA_ROOT}/test}"
    TEST_OCR_ROOT="${TEST_OCR_ROOT:-${PROJECT_DIR}/android_in_the_zoo_ocr_results/test}"
    ;;
  android_control)
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/Android-Control}"
    TRAIN_ROOT="${TRAIN_ROOT:-${DATA_ROOT}/train}"
    # Keep v3 comparable to v1 by using the released validation split rather
    # than withholding 10% of the training trajectories as v2 did.
    VAL_ROOT="${VAL_ROOT:-${DATA_ROOT}/validation}"
    OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/Android-Control-ocr-results/train}"
    VAL_OCR_ROOT="${VAL_OCR_ROOT:-${PROJECT_DIR}/Android-Control-ocr-results/validation}"
    TEST_ROOT="${TEST_ROOT:-${DATA_ROOT}/test}"
    TEST_OCR_ROOT="${TEST_OCR_ROOT:-${PROJECT_DIR}/Android-Control-ocr-results/test}"
    ;;
esac

CKPT_BASE="${CKPT_BASE:-${SCRIPT_DIR}/checkpoints_${DATASET}}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/results_${DATASET}/t5_sft_seed${SEED}_evidence_v3_src${MAX_SOURCE_LENGTH}_tgt${MAX_TARGET_LENGTH}_ot${OCR_THRESH}_bs${MICRO_BATCH_SIZE}_ga${GRADIENT_ACCUMULATION_STEPS}}"
NOTE="${NOTE:-${DATASET}_seed${SEED}}"

run_bifact() {
  local predictions_path="${PREDICTIONS_PATH:-${OUTPUT_DIR}/predictions.json}"
  if [[ ! -f "${predictions_path}" ]]; then
    echo "BiFact evaluation requires predictions: ${predictions_path}" >&2
    return 1
  fi
  if [[ "${SKIP_BIFACT:-0}" == 1 ]]; then
    echo "Skipping BiFact evaluation (SKIP_BIFACT=1)."
    return 0
  fi

  local configured_api_key="${BIFACT_API_KEY:-}"
  local configured_base_url="${BIFACT_BASE_URL:-}"
  local configured_model="${BIFACT_MODEL:-}"
  local config_path="${BIFACT_CONFIG:-${INTENTSUM_DIR}/bifact.local.sh}"
  if [[ -f "${config_path}" ]]; then
    # shellcheck disable=SC1090
    source "${config_path}"
  fi
  export BIFACT_API_KEY="${configured_api_key:-${BIFACT_API_KEY:-}}"
  export BIFACT_BASE_URL="${configured_base_url:-${BIFACT_BASE_URL:-}}"
  export BIFACT_MODEL="${configured_model:-${BIFACT_MODEL:-}}"

  echo "Starting BiFact evaluation: ${predictions_path}"
  "${PYTHON}" "${SCRIPT_DIR}/evaluate_text_bifact_ocr_only.py" \
    --predictions_path "${predictions_path}" \
    --output_dir "${BIFACT_DIR:-${OUTPUT_DIR}/bifact}" \
    --max_workers "${BIFACT_MAX_WORKERS:-8}" \
    --retry_rounds "${BIFACT_RETRY_ROUNDS:-2}" \
    --retry_delay "${BIFACT_RETRY_DELAY:-5}" \
    --note "${BIFACT_NOTE:-${NOTE}}" \
    --flat_output_dir \
    --require_complete \
    --result_path "${OUTPUT_DIR}/result.json"
  echo "Final result: ${OUTPUT_DIR}/result.json"
}

ARGS=(
  --dataset "${DATASET}"
  --model "${MODEL}"
  --ocr_root "${OCR_ROOT}"
  --train_original_data_path "${TRAIN_ROOT}"
  --test_original_data_path "${TEST_ROOT}"
  --test_ocr_data_path "${TEST_OCR_ROOT}"
  --context_mode evidence_v3
  --max_source_length "${MAX_SOURCE_LENGTH}"
  --max_target_length "${MAX_TARGET_LENGTH}"
  --ocr_thresh "${OCR_THRESH}"
  --max_history_steps 7
  --top_k 10
  --ocr_filter_strategy weighted
  --alpha 0.5
  --epochs "${EPOCHS}"
  --patience "${PATIENCE}"
  --batch_size "${MICRO_BATCH_SIZE}"
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  --max_grad_norm 1.0
  --seed "${SEED}"
  --train_sample "${TRAIN_SAMPLE:--1}"
  --val_sample "${VAL_SAMPLE:--1}"
  --test_sample "${TEST_SAMPLE:--1}"
  --eval_decode beam
  --eval_num_beams 4
  --eval_do_sample 0
  --ckpt_base "${CKPT_BASE}"
  --output_dir "${OUTPUT_DIR}"
  --note "${NOTE}"
)
if [[ "${GRADIENT_CHECKPOINTING}" == 1 ]]; then
  ARGS+=(--gradient_checkpointing)
fi
if [[ -n "${VAL_ROOT}" ]]; then
  ARGS+=(--val_original_data_path "${VAL_ROOT}")
fi
if [[ -n "${VAL_OCR_ROOT}" ]]; then
  ARGS+=(--val_ocr_data_path "${VAL_OCR_ROOT}")
fi
if [[ "${SKIP_INFERENCE:-0}" == 1 ]]; then
  ARGS+=(--skip_inference)
fi

echo "Dataset: ${DATASET}"
echo "Context: evidence_v3 transition events (max source length ${MAX_SOURCE_LENGTH})"
echo "Target: factored operation/scope/details/intent"
echo "Micro batch: ${MICRO_BATCH_SIZE}"
echo "Gradient accumulation: ${GRADIENT_ACCUMULATION_STEPS}"
echo "Effective batch size: $((MICRO_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS))"
echo "Gradient checkpointing: ${GRADIENT_CHECKPOINTING}"
echo "Checkpoint root: ${CKPT_BASE}"
echo "Predictions: ${OUTPUT_DIR}/predictions.json"

if [[ "${MODE}" == evaluate ]]; then
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    echo "Would evaluate: ${PREDICTIONS_PATH:-${OUTPUT_DIR}/predictions.json}"
    echo "Would write: ${OUTPUT_DIR}/result.json"
    exit 0
  fi
  run_bifact
  exit 0
fi

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'CUDA_VISIBLE_DEVICES=%q %q %q' "${GPU_ID}" "${PYTHON}" "${SCRIPT_DIR}/train_text_t5_only_ocr.py"
  printf ' %q' "${ARGS[@]}"
  printf '\n'
  exit 0
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi
"${PYTHON}" "${SCRIPT_DIR}/train_text_t5_only_ocr.py" "${ARGS[@]}"

if [[ "${SKIP_INFERENCE:-0}" == 1 ]]; then
  echo "Skipping automatic BiFact evaluation because inference was disabled."
else
  run_bifact
fi
