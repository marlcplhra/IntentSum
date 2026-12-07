#!/usr/bin/env bash
set -euo pipefail

# MemGUI-3K official train/test splits, explicit successful terminations only.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE="${1:-help}"
MODEL_TYPE="${MODEL_TYPE:-t5}"
SOURCE_ROOT="${SOURCE_ROOT:-${PROJECT_DIR}/../MemGUI-Agent/data/MemGUI-3K}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/datasets/memgui3k}"
SEED="${SEED:-42}"
GPU_ID="${GPU_ID:-0}"
PYTHON="${PYTHON:-python}"
KEEP_DEBUG_OVERLAY="${KEEP_DEBUG_OVERLAY:-0}"
CONTEXT_MODE="${CONTEXT_MODE:-legacy}"
DEFAULT_OCR_DIR=ocr
if [[ "${CONTEXT_MODE}" == evidence ]]; then DEFAULT_OCR_DIR=ocr_960max; fi
OCR_ROOT="${OCR_ROOT:-${DATA_ROOT}/${DEFAULT_OCR_DIR}}"
MAX_SOURCE_LENGTH_VALUE="${MAX_SOURCE_LENGTH:-1024}"
MAX_TARGET_LENGTH_VALUE="${MAX_TARGET_LENGTH:-384}"
BATCH_SIZE_VALUE="${BATCH_SIZE:-8}"
GRADIENT_ACCUMULATION_STEPS_VALUE="${GRADIENT_ACCUMULATION_STEPS:-1}"
MAX_GRAD_NORM_VALUE="${MAX_GRAD_NORM:-1.0}"
case "${CONTEXT_MODE}" in
  legacy|evidence|evidence_v2|evidence_v3) ;;
  *) echo 'CONTEXT_MODE must be legacy, evidence, evidence_v2, or evidence_v3' >&2; exit 2 ;;
esac
if [[ "${CONTEXT_MODE}" != legacy && "${MODEL_TYPE}" != t5 ]]; then
  echo 'The first evidence-context trial supports MODEL_TYPE=t5.' >&2
  exit 2
fi
RESULT_TAG="${MODEL_TYPE}_sft_seed${SEED}"
if [[ "${KEEP_DEBUG_OVERLAY}" != 1 ]]; then RESULT_TAG+="_cleanocr"; fi
if [[ "${CONTEXT_MODE}" == evidence ]]; then
  # Evidence checkpoints with different context budgets are different models.
  # Keep their predictions and BiFact files in different result directories.
  RESULT_TAG+="_evidence_v1_ocr960_space_nokbd_src${MAX_SOURCE_LENGTH_VALUE}_tgt${MAX_TARGET_LENGTH_VALUE}"
elif [[ "${CONTEXT_MODE}" == evidence_v2 ]]; then
  RESULT_TAG+="_evidence_v2_src${MAX_SOURCE_LENGTH_VALUE}_tgt${MAX_TARGET_LENGTH_VALUE}"
elif [[ "${CONTEXT_MODE}" == evidence_v3 ]]; then
  RESULT_TAG+="_evidence_v3_src${MAX_SOURCE_LENGTH_VALUE}_tgt${MAX_TARGET_LENGTH_VALUE}"
fi
if [[ "${MODEL_TYPE}" == t5 ]]; then
  RESULT_TAG+="_bs${BATCH_SIZE_VALUE}_ga${GRADIENT_ACCUMULATION_STEPS_VALUE}"
  if [[ "${PRECISION:-fp32}" != fp32 ]]; then RESULT_TAG+="_${PRECISION}"; fi
fi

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
    --max_workers "${MAX_WORKERS:-8}" --note "${BIFACT_NOTE:-${NOTE:-memgui3k}}" \
    --flat_output_dir --require_complete --result_path "${OUTPUT_DIR}/result.json"
  echo "Final result: ${OUTPUT_DIR}/result.json"
}

case "${MODE}" in
  prepare)
    "${PYTHON}" "${SCRIPT_DIR}/prepare_memgui3k.py" \
      --source_root "${SOURCE_ROOT}" --output_root "${DATA_ROOT}" \
      --seed "${SEED}" --val_ratio "${VAL_RATIO:-0.1}" \
      --max_train_trajectories "${PREPARE_TRAIN_SAMPLE:--1}" \
      --max_test_trajectories "${PREPARE_TEST_SAMPLE:--1}"
    exit 0 ;;
  ocr)
    OCR_ARGS=(--dataset memgui3k --dataset_root "${DATA_ROOT}/all"
      --output_dir "${OCR_ROOT}" --ocr_thresh 0.0 --gpu "${GPU_ID}"
      --device "${OCR_DEVICE:-gpu}"
      --batch_size "${OCR_BATCH_SIZE:-1}" --rec_batch_size "${OCR_REC_BATCH_SIZE:-6}"
      --det_limit_side_len "${OCR_DET_LIMIT_SIDE_LEN:-960}" --det_limit_type "${OCR_DET_LIMIT_TYPE:-max}"
      --cpu_threads "${OCR_CPU_THREADS:-1}")
    if [[ -n "${OCR_GPU_IDS:-}" ]]; then OCR_ARGS+=(--gpu_ids "${OCR_GPU_IDS}"); fi
    if [[ -n "${OCR_WORKERS:-}" ]]; then OCR_ARGS+=(--workers "${OCR_WORKERS}"); fi
    if [[ -n "${OCR_SUBSET:-}" ]]; then OCR_ARGS+=(--subset "${OCR_SUBSET}"); fi
    if [[ -n "${OCR_MAX_HISTORY_STEPS:-}" ]]; then
      OCR_ARGS+=(--max_history_steps "${OCR_MAX_HISTORY_STEPS}")
    fi
    "${OCR_PYTHON:-${PYTHON}}" "${SCRIPT_DIR}/ocr_process.py" "${OCR_ARGS[@]}"
    exit 0 ;;
  all)
    bash "${SCRIPT_DIR}/run_memgui3k.sh" prepare
    bash "${SCRIPT_DIR}/run_memgui3k.sh" ocr
    exec bash "${SCRIPT_DIR}/run_memgui3k.sh" train ;;
  train|inference) ;;
  evaluate)
    if [[ -n "${PREDICTIONS_PATH:-}" ]]; then
      OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "${PREDICTIONS_PATH}")}"
    else
      OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/results_memgui3k/${RESULT_TAG}}"
    fi
    run_bifact
    exit 0 ;;
  *)
    echo 'Usage: bash scripts/run_memgui3k.sh prepare|ocr|train|inference|evaluate|all'
    echo 'prepare: filter official train/test; make validation from train only.'
    echo 'ocr: run in the PaddleOCR environment, or set OCR_PYTHON.'
    echo 'OCR_BATCH_SIZE=1; OCR_REC_BATCH_SIZE=6; OCR_GPU_IDS=0,1; OCR_WORKERS defaults to one per GPU.'
    echo 'train: train, predict official test, then run BiFact.'
    echo 'inference: set CHECKPOINT_PATH and its matching MODEL_NAME.'
    echo 'Use DATA_ROOT for an isolated dataset; TRAIN_SAMPLE/VAL_SAMPLE/TEST_SAMPLE for smoke runs.'
    echo 'Use SKIP_BIFACT=1 to skip API evaluation.'
    echo 'CONTEXT_MODE=evidence keeps v1; evidence_v2 denoises blocks; evidence_v3 models transitions.'
    exit 0 ;;
esac

MODEL_CACHE_ROOT="${MODEL_CACHE_ROOT:-${PROJECT_DIR}/../../LLM}"
case "${MODEL_TYPE}" in
  t5) TRAIN_SCRIPT=train_text_t5_only_ocr.py; DEFAULT_MODEL="${MODEL_CACHE_ROOT}/flan-t5-base" ;;
  gpt) TRAIN_SCRIPT=train_text_gpt_only_ocr.py; DEFAULT_MODEL="${MODEL_CACHE_ROOT}/gpt2-medium" ;;
  qwen) TRAIN_SCRIPT=train_text_qwen25_only_ocr.py; DEFAULT_MODEL="${MODEL_CACHE_ROOT}/Qwen2.5-0.5B-Instruct" ;;
  *) echo "Unknown MODEL_TYPE: ${MODEL_TYPE}" >&2; exit 2 ;;
esac
MODEL_NAME="${MODEL_NAME:-${DEFAULT_MODEL}}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/results_memgui3k/${RESULT_TAG}}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

COMMON_ARGS=(--dataset memgui3k --model "${MODEL_NAME}"
  --ocr_root "${OCR_ROOT}" --test_ocr_data_path "${OCR_ROOT}"
  --test_original_data_path "${DATA_ROOT}/test" --seed "${SEED}"
  --ocr_thresh "${OCR_THRESH:-0.8}" --max_history_steps "${MAX_HISTORY_STEPS:-7}"
  --top_k "${TOP_K:-10}" --ocr_filter_strategy "${OCR_FILTER_STRATEGY:-weighted}"
  --alpha "${ALPHA:-0.5}" --max_source_length "${MAX_SOURCE_LENGTH_VALUE}"
  --max_target_length "${MAX_TARGET_LENGTH_VALUE}" --batch_size "${BATCH_SIZE_VALUE}"
  --eval_decode "${EVAL_DECODE:-beam}" --eval_num_beams "${EVAL_NUM_BEAMS:-4}"
  --test_sample "${TEST_SAMPLE:--1}" --output_dir "${OUTPUT_DIR}")
if [[ "${COMPRESS_HISTORY:-0}" == 1 ]]; then COMMON_ARGS+=(--compress_history); fi
if [[ "${KEEP_DEBUG_OVERLAY}" == 1 ]]; then COMMON_ARGS+=(--keep_debug_overlay); fi
if [[ "${MODEL_TYPE}" == t5 ]]; then
  COMMON_ARGS+=(--context_mode "${CONTEXT_MODE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS_VALUE}"
    --precision "${PRECISION:-fp32}" --log_every "${LOG_EVERY:-20}"
    --max_grad_norm "${MAX_GRAD_NORM_VALUE}")
  if [[ "${GRADIENT_CHECKPOINTING:-0}" == 1 ]]; then COMMON_ARGS+=(--gradient_checkpointing); fi
fi
if [[ "${ABLATION_NO_ORDER_NO_ACTION:-0}" == 1 ]]; then
  if [[ "${MODEL_TYPE}" != t5 ]]; then
    echo "ABLATION_NO_ORDER_NO_ACTION is supported by the T5 entrypoint only." >&2
    exit 2
  fi
  COMMON_ARGS+=(--ablation_no_order_no_action)
fi

if [[ "${MODE}" == inference ]]; then
  : "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to the trained directory or .pth file}"
  if [[ "${MODEL_TYPE}" == t5 ]]; then COMMON_ARGS+=(--skip_energy_tracking); fi
  "${PYTHON}" "${SCRIPT_DIR}/${TRAIN_SCRIPT}" "${COMMON_ARGS[@]}" \
    --only_inference --checkpoint_path "${CHECKPOINT_PATH}"
else
  "${PYTHON}" "${SCRIPT_DIR}/${TRAIN_SCRIPT}" "${COMMON_ARGS[@]}" \
    --train_original_data_path "${DATA_ROOT}/train" \
    --val_original_data_path "${DATA_ROOT}/val" --val_ocr_data_path "${OCR_ROOT}" \
    --train_sample "${TRAIN_SAMPLE:--1}" --val_sample "${VAL_SAMPLE:--1}" \
    --epochs "${EPOCHS:-30}" --patience "${PATIENCE:-5}" \
    --ckpt_base "${CKPT_BASE:-${SCRIPT_DIR}/checkpoints_memgui3k}" \
    --note "${NOTE:-memgui3k_success_seed${SEED}}"
fi
echo "Predictions: ${OUTPUT_DIR}/predictions.json"
run_bifact
