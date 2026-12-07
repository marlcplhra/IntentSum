#!/usr/bin/env bash
set -euo pipefail

# Unified T5 launcher for AndroidControl and Android-in-the-Zoo (AitZ/AitW).
# All settings can be overridden as environment variables, matching
# scripts/run_memgui3k.sh.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE="${1:-help}"
DATASET="${DATASET:-android_control}"
CONTEXT_MODE="${CONTEXT_MODE:-evidence}"
OCR_ROOT_SUFFIX=""
if [[ "${CONTEXT_MODE}" == evidence ]]; then OCR_ROOT_SUFFIX="-960max"; fi
case "${DATASET}" in
  android_control|androidcontrol)
    DATASET=android_control
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../Android-Control}"
    OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/../Android-Control-ocr-results${OCR_ROOT_SUFFIX}}"
    SPLITS=(train validation test)
    ;;
  aitz|aitw)
    DATASET=aitz
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/../android_in_the_zoo}"
    OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/../android_in_the_zoo_ocr_results${OCR_ROOT_SUFFIX}}"
    SPLITS=(train test)
    ;;
  *)
    echo 'DATASET must be android_control or aitz' >&2
    exit 2
    ;;
esac

PYTHON="${PYTHON:-python}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-42}"
MAX_SOURCE_LENGTH_VALUE="${MAX_SOURCE_LENGTH:-2048}"
MAX_TARGET_LENGTH_VALUE="${MAX_TARGET_LENGTH:-500}"
OCR_THRESH_VALUE="${OCR_THRESH:-0.8}"
BATCH_SIZE_VALUE="${BATCH_SIZE:-8}"
GRADIENT_ACCUMULATION_STEPS_VALUE="${GRADIENT_ACCUMULATION_STEPS:-1}"
MAX_GRAD_NORM_VALUE="${MAX_GRAD_NORM:-1.0}"
case "${CONTEXT_MODE}" in
  legacy|evidence) ;;
  *) echo 'CONTEXT_MODE must be legacy or evidence' >&2; exit 2 ;;
esac

MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-${PROJECT_DIR}/../../LLM}"
MODEL_NAME="${MODEL_NAME:-${MODEL_CACHE_ROOT}/flan-t5-base}"
NOTE_VALUE="${NOTE:-${DATASET}_seed${SEED}}"
RESULT_TAG="t5_sft_seed${SEED}_${CONTEXT_MODE}"
if [[ "${CONTEXT_MODE}" == evidence ]]; then
  RESULT_TAG+="_v1_ocr960_space_nokbd_src${MAX_SOURCE_LENGTH_VALUE}_tgt${MAX_TARGET_LENGTH_VALUE}_ot${OCR_THRESH_VALUE}"
fi
RESULT_TAG+="_bs${BATCH_SIZE_VALUE}_ga${GRADIENT_ACCUMULATION_STEPS_VALUE}"
if [[ "${PRECISION:-fp32}" != fp32 ]]; then RESULT_TAG+="_${PRECISION}"; fi
OUTPUT_DIR_EXPLICIT="${OUTPUT_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/results_${DATASET}/${RESULT_TAG}}"
CKPT_BASE="${CKPT_BASE:-${SCRIPT_DIR}/checkpoints_${DATASET}}"

usage() {
  echo 'Usage: DATASET=android_control|aitz bash scripts/run_aitz_androidcontrol.sh MODE'
  echo 'MODE: ocr | precompute | train | inference | evaluate | all'
  echo 'train: train T5, predict the official test split, then run BiFact.'
  echo 'inference: set CHECKPOINT_PATH to a trained directory or best_model.pth.'
  echo 'precompute: build the resumable evidence cache without using a GPU model.'
  echo 'all: fill/resume OCR caches, then train, infer, and evaluate.'
  echo 'Set SKIP_BIFACT=1 to keep predictions without calling the evaluator API.'
}

run_bifact() {
  local predictions_path="${PREDICTIONS_PATH:-${OUTPUT_DIR}/predictions.json}"
  if [[ "${MODE}" != evaluate ]]; then predictions_path="${OUTPUT_DIR}/predictions.json"; fi
  if [[ ! -f "${predictions_path}" ]]; then
    echo "Predictions not found: ${predictions_path}" >&2
    return 1
  fi
  if [[ "${SKIP_BIFACT:-0}" == 1 ]]; then
    echo "BiFact skipped (SKIP_BIFACT=1). Predictions: ${predictions_path}"
    return 0
  fi
  local configured_api_key="${BIFACT_API_KEY:-}"
  local configured_base_url="${BIFACT_BASE_URL:-}"
  local configured_model="${BIFACT_MODEL:-}"
  local config_path="${BIFACT_CONFIG:-${PROJECT_DIR}/bifact.local.sh}"
  if [[ -f "${config_path}" ]]; then source "${config_path}"; fi
  export BIFACT_API_KEY="${configured_api_key:-${BIFACT_API_KEY:-}}"
  export BIFACT_BASE_URL="${configured_base_url:-${BIFACT_BASE_URL:-}}"
  export BIFACT_MODEL="${configured_model:-${BIFACT_MODEL:-}}"
  "${PYTHON}" "${SCRIPT_DIR}/evaluate_text_bifact_ocr_only.py" \
    --predictions_path "${predictions_path}" \
    --output_dir "${BIFACT_DIR:-${OUTPUT_DIR}/bifact}" \
    --max_workers "${MAX_WORKERS:-8}" --note "${BIFACT_NOTE:-${NOTE_VALUE}}" \
    --flat_output_dir --require_complete --result_path "${OUTPUT_DIR}/result.json"
  echo "Final result: ${OUTPUT_DIR}/result.json"
}

case "${MODE}" in
  help|-h|--help)
    usage
    exit 0
    ;;
  ocr)
    for split in "${SPLITS[@]}"; do
      OCR_ARGS=(--dataset "$([[ "${DATASET}" == aitz ]] && echo aitw || echo android_control)"
        --dataset_root "${DATA_ROOT}/${split}" --output_dir "${OCR_ROOT}"
        --ocr_thresh 0.0 --gpu "${GPU_ID}" --batch_size "${OCR_BATCH_SIZE:-1}"
        --device "${OCR_DEVICE:-gpu}"
        --det_limit_side_len "${OCR_DET_LIMIT_SIDE_LEN:-960}" --det_limit_type "${OCR_DET_LIMIT_TYPE:-max}"
        --rec_batch_size "${OCR_REC_BATCH_SIZE:-6}" --cpu_threads "${OCR_CPU_THREADS:-1}")
      if [[ -n "${OCR_GPU_IDS:-}" ]]; then OCR_ARGS+=(--gpu_ids "${OCR_GPU_IDS}"); fi
      if [[ -n "${OCR_WORKERS:-}" ]]; then OCR_ARGS+=(--workers "${OCR_WORKERS}"); fi
      if [[ -n "${OCR_SUBSET:-}" ]]; then OCR_ARGS+=(--subset "${OCR_SUBSET}"); fi
      "${OCR_PYTHON:-${PYTHON}}" "${SCRIPT_DIR}/ocr_process.py" "${OCR_ARGS[@]}"
    done
    exit 0
    ;;
  precompute)
    if [[ "${CONTEXT_MODE}" != evidence ]]; then
      echo 'precompute requires CONTEXT_MODE=evidence' >&2
      exit 2
    fi
    "${PYTHON}" "${SCRIPT_DIR}/precompute_evidence.py" \
      --dataset "${DATASET}" --data_root "${DATA_ROOT}" --ocr_root "${OCR_ROOT}" \
      --splits "${SPLITS[@]}" --model "${MODEL_NAME}" \
      --token_budget "${MAX_SOURCE_LENGTH_VALUE}" --ocr_thresh "${OCR_THRESH_VALUE}" \
      --workers "${EVIDENCE_WORKERS:-4}"
    exit 0
    ;;
  all)
    DATASET="${DATASET}" DATA_ROOT="${DATA_ROOT}" OCR_ROOT="${OCR_ROOT}" \
      bash "${SCRIPT_DIR}/run_aitz_androidcontrol.sh" ocr
    exec bash "${SCRIPT_DIR}/run_aitz_androidcontrol.sh" train
    ;;
  evaluate)
    if [[ -n "${PREDICTIONS_PATH:-}" && -z "${OUTPUT_DIR_EXPLICIT}" ]]; then
      OUTPUT_DIR="$(dirname "${PREDICTIONS_PATH}")"
    fi
    run_bifact
    exit 0
    ;;
  train|inference) ;;
  *) usage >&2; exit 2 ;;
esac

for required in "${DATA_ROOT}/train" "${DATA_ROOT}/test" "${OCR_ROOT}/train" "${OCR_ROOT}/test"; do
  if [[ ! -d "${required}" ]]; then
    echo "Required directory not found: ${required}" >&2
    exit 1
  fi
done

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

COMMON_ARGS=(--dataset "${DATASET}" --model "${MODEL_NAME}"
  --ocr_root "${OCR_ROOT}/train" --test_ocr_data_path "${OCR_ROOT}/test"
  --test_original_data_path "${DATA_ROOT}/test" --seed "${SEED}"
  --ocr_thresh "${OCR_THRESH_VALUE}" --max_history_steps "${MAX_HISTORY_STEPS:-7}"
  --top_k "${TOP_K:-10}" --ocr_filter_strategy "${OCR_FILTER_STRATEGY:-weighted}"
  --alpha "${ALPHA:-0.5}" --max_source_length "${MAX_SOURCE_LENGTH_VALUE}"
  --max_target_length "${MAX_TARGET_LENGTH_VALUE}" --batch_size "${BATCH_SIZE_VALUE}"
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS_VALUE}"
  --max_grad_norm "${MAX_GRAD_NORM_VALUE}"
  --precision "${PRECISION:-fp32}" --log_every "${LOG_EVERY:-20}"
  --eval_decode "${EVAL_DECODE:-beam}" --eval_num_beams "${EVAL_NUM_BEAMS:-4}"
  --eval_temperature "${EVAL_TEMPERATURE:-0.7}" --eval_top_p "${EVAL_TOP_P:-0.9}"
  --eval_do_sample "${EVAL_DO_SAMPLE:-1}" --test_sample "${TEST_SAMPLE:--1}"
  --output_dir "${OUTPUT_DIR}" --context_mode "${CONTEXT_MODE}")
if [[ "${GRADIENT_CHECKPOINTING:-0}" == 1 ]]; then COMMON_ARGS+=(--gradient_checkpointing); fi

if [[ "${MODE}" == inference ]]; then
  : "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to the trained directory or .pth file}"
  "${PYTHON}" "${SCRIPT_DIR}/train_text_t5_only_ocr.py" "${COMMON_ARGS[@]}" \
    --only_inference --skip_energy_tracking --checkpoint_path "${CHECKPOINT_PATH}"
else
  TRAIN_ARGS=(--train_original_data_path "${DATA_ROOT}/train"
    --train_sample "${TRAIN_SAMPLE:--1}" --val_sample "${VAL_SAMPLE:--1}"
    --epochs "${EPOCHS:-30}" --patience "${PATIENCE:-5}"
    --ckpt_base "${CKPT_BASE}" --note "${NOTE_VALUE}")
  if [[ "${DATASET}" == android_control ]]; then
    if [[ ! -d "${DATA_ROOT}/validation" || ! -d "${OCR_ROOT}/validation" ]]; then
      echo 'AndroidControl requires its official validation data and OCR directories.' >&2
      exit 1
    fi
    TRAIN_ARGS+=(--val_original_data_path "${DATA_ROOT}/validation"
      --val_ocr_data_path "${OCR_ROOT}/validation")
  fi
  "${PYTHON}" "${SCRIPT_DIR}/train_text_t5_only_ocr.py" "${COMMON_ARGS[@]}" \
    "${TRAIN_ARGS[@]}"
fi

echo "Predictions: ${OUTPUT_DIR}/predictions.json"
run_bifact
