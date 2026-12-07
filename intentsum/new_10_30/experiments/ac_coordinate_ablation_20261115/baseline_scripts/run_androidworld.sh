#!/usr/bin/env bash
set -euo pipefail

# Run from any directory with the IntentSum environment activated.
# MODEL_TYPE=t5|gpt|qwen; SPLIT_MODE=iid|template_ood; TEST_SPLIT=all|test|val
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE="${1:-help}"
MODEL_TYPE="${MODEL_TYPE:-t5}"
SPLIT_MODE="${SPLIT_MODE:-iid}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/datasets/androidworld}"
OCR_ROOT="${OCR_ROOT:-${DATA_ROOT}/ocr}"
SEED="${SEED:-42}"
GPU_ID="${GPU_ID:-0}"
PYTHON="${PYTHON:-python}"

run_bifact() {
  local predictions_path="${OUTPUT_DIR}/predictions.json"
  if [[ "${MODE}" == evaluate ]]; then
    predictions_path="${PREDICTIONS_PATH:-${predictions_path}}"
  fi
  local bifact_dir="${BIFACT_DIR:-${OUTPUT_DIR}/bifact}"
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
  if [[ -f "${config_path}" ]]; then
    source "${config_path}"
  fi
  export BIFACT_API_KEY="${configured_api_key:-${BIFACT_API_KEY:-}}"
  export BIFACT_BASE_URL="${configured_base_url:-${BIFACT_BASE_URL:-}}"
  export BIFACT_MODEL="${configured_model:-${BIFACT_MODEL:-}}"
  echo "Starting BiFact evaluation: ${predictions_path}"
  "${PYTHON}" "${SCRIPT_DIR}/evaluate_text_bifact_ocr_only.py" \
    --predictions_path "${predictions_path}" --output_dir "${bifact_dir}" \
    --max_workers "${MAX_WORKERS:-8}" --note "${BIFACT_NOTE:-${NOTE:-}}" \
    --flat_output_dir --require_complete --result_path "${OUTPUT_DIR}/result.json"
  echo "Final result: ${OUTPUT_DIR}/result.json"
  echo "Per-sample scores: ${bifact_dir}/results.csv"
}

case "${MODE}" in
  prepare)
    "${PYTHON}" "${SCRIPT_DIR}/prepare_androidworld.py" \
      --source_root "${SOURCE_ROOT:-${PROJECT_DIR}/../AndroidWorld/runs/gpt_seed32/successful}" \
      --output_root "${DATA_ROOT}" --split_mode "${SPLIT_MODE}" --seed "${SEED}"
    exit 0 ;;
  ocr)
    "${PYTHON}" "${SCRIPT_DIR}/ocr_process.py" --dataset androidworld \
      --dataset_root "${DATA_ROOT}/all" --output_dir "${OCR_ROOT}" \
      --ocr_thresh 0.0 --gpu "${GPU_ID}"
    exit 0 ;;
  inference|train) ;;
  evaluate)
    if [[ -n "${PREDICTIONS_PATH:-}" ]]; then
      OUTPUT_DIR="${OUTPUT_DIR:-$(dirname "${PREDICTIONS_PATH}")}"
    else
      OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/scripts/results_androidworld/${MODEL_TYPE}_sft_${SPLIT_MODE}_seed${SEED}}"
    fi
    run_bifact
    exit 0 ;;
  *)
    echo 'Usage: bash scripts/run_androidworld.sh prepare|ocr|inference|train|evaluate'
    echo 'Inference requires CHECKPOINT_PATH; MODEL_NAME must match its base model.'
    echo 'train/inference automatically run BiFact and write OUTPUT_DIR/result.json.'
    echo 'evaluate reuses existing predictions. Set MAX_WORKERS or SKIP_BIFACT=1 as needed.'
    echo 'Fill bifact.local.sh with your evaluator API key, base URL, and model ID.'
    exit 0 ;;
esac

case "${MODEL_TYPE}" in
  t5) TRAIN_SCRIPT="train_text_t5_only_ocr.py"; DEFAULT_MODEL="/data/zhanyirui/LLM/flan-t5-base" ;;
  gpt) TRAIN_SCRIPT="train_text_gpt_only_ocr.py"; DEFAULT_MODEL="/data/zhanyirui/LLM/gpt2-medium" ;;
  qwen) TRAIN_SCRIPT="train_text_qwen25_only_ocr.py"; DEFAULT_MODEL="/data/zhanyirui/LLM/Qwen2.5-0.5B-Instruct" ;;
  *) echo "Unknown MODEL_TYPE: ${MODEL_TYPE}" >&2; exit 2 ;;
esac
MODEL_NAME="${MODEL_NAME:-${DEFAULT_MODEL}}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

COMMON_ARGS=(--dataset androidworld --model "${MODEL_NAME}"
  --ocr_root "${OCR_ROOT}" --test_ocr_data_path "${OCR_ROOT}"
  --seed "${SEED}" --ocr_thresh "${OCR_THRESH:-0.8}"
  --max_history_steps "${MAX_HISTORY_STEPS:-7}" --top_k "${TOP_K:-1000}"
  --max_source_length "${MAX_SOURCE_LENGTH:-1024}" --max_target_length "${MAX_TARGET_LENGTH:-384}"
  --ocr_filter_strategy "${OCR_FILTER_STRATEGY:-weighted}" --alpha "${ALPHA:-0.5}"
  --batch_size "${BATCH_SIZE:-8}" --eval_decode "${EVAL_DECODE:-beam}"
  --eval_num_beams "${EVAL_NUM_BEAMS:-4}" --test_sample "${TEST_SAMPLE:--1}")
if [[ "${COMPRESS_HISTORY:-0}" == 1 ]]; then COMMON_ARGS+=(--compress_history); fi

if [[ "${MODE}" == inference ]]; then
  : "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to an existing checkpoint directory or .pth file}"
  TEST_SPLIT="${TEST_SPLIT:-all}"
  if [[ "${TEST_SPLIT}" == all ]]; then TEST_DATA="${DATA_ROOT}/all";
  else TEST_DATA="${DATA_ROOT}/${SPLIT_MODE}/${TEST_SPLIT}"; fi
  OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/scripts/results_androidworld/${MODEL_TYPE}_transfer_${SPLIT_MODE}_${TEST_SPLIT}}"
  if [[ "${MODEL_TYPE}" == t5 ]]; then COMMON_ARGS+=(--skip_energy_tracking); fi
  "${PYTHON}" "${SCRIPT_DIR}/${TRAIN_SCRIPT}" "${COMMON_ARGS[@]}" \
    --only_inference --checkpoint_path "${CHECKPOINT_PATH}" \
    --test_original_data_path "${TEST_DATA}" --output_dir "${OUTPUT_DIR}"
else
  OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/scripts/results_androidworld/${MODEL_TYPE}_sft_${SPLIT_MODE}_seed${SEED}}"
  "${PYTHON}" "${SCRIPT_DIR}/${TRAIN_SCRIPT}" "${COMMON_ARGS[@]}" \
    --train_original_data_path "${DATA_ROOT}/${SPLIT_MODE}/train" \
    --val_original_data_path "${DATA_ROOT}/${SPLIT_MODE}/val" \
    --val_ocr_data_path "${OCR_ROOT}" \
    --test_original_data_path "${DATA_ROOT}/${SPLIT_MODE}/test" \
    --train_sample "${TRAIN_SAMPLE:--1}" --val_sample "${VAL_SAMPLE:--1}" \
    --epochs "${EPOCHS:-30}" --patience "${PATIENCE:-5}" \
    --ckpt_base "${CKPT_BASE:-${PROJECT_DIR}/scripts/checkpoints_androidworld}" \
    --note "${NOTE:-androidworld_${SPLIT_MODE}_seed${SEED}}" --output_dir "${OUTPUT_DIR}"
fi
echo "Predictions: ${OUTPUT_DIR}/predictions.json"
run_bifact
