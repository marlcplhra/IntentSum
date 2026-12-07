#!/usr/bin/env bash
set -euo pipefail

# Existing OCR -> plain concatenation -> shared T5 trainer -> inference -> BiFact.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
usage() {
  echo 'Usage: bash intentsum/concat_baseline/run.sh [DATASET] [MODE] [--num-workers N] [--eval-steps N] [--resume]'
  echo 'DATASET: android_control (default) | memgui3k | aitz | all'
  echo 'MODE: all (default) | precompute | samples | train | inference | evaluate'
  echo 'Uses existing OCR only. Defaults match new_10_30 training; all OCR text is retained (OCR_THRESH=0.0).'
}
POSITIONAL=()
while (( $# )); do
  case "$1" in
    --num-workers|--num_workers)
      if (( $# < 2 )); then echo "$1 requires a positive integer" >&2; exit 2; fi
      export EVIDENCE_WORKERS="$2"; shift 2 ;;
    --num-workers=*|--num_workers=*) export EVIDENCE_WORKERS="${1#*=}"; shift ;;
    --eval-steps|--eval_steps)
      if (( $# < 2 )); then echo "$1 requires a non-negative integer" >&2; exit 2; fi
      export EVAL_STEPS="$2"; shift 2 ;;
    --eval-steps=*|--eval_steps=*) export EVAL_STEPS="${1#*=}"; shift ;;
    --resume) export RESUME_FROM_CHECKPOINT=auto; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
if (( ${#POSITIONAL[@]} > 2 )); then usage >&2; exit 2; fi
DATASET="${POSITIONAL[0]:-android_control}"
MODE="${POSITIONAL[1]:-all}"
export EVIDENCE_WORKERS="${EVIDENCE_WORKERS:-16}"
export EVAL_STEPS="${EVAL_STEPS:-200}"
if [[ ! "${EVIDENCE_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
  echo '--num-workers / EVIDENCE_WORKERS must be a positive integer' >&2; exit 2
fi
if [[ ! "${EVAL_STEPS}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo '--eval-steps / EVAL_STEPS must be a non-negative integer' >&2; exit 2
fi
case "${DATASET}" in all|memgui3k|aitz|android_control) ;; *) usage >&2; exit 2 ;; esac
case "${MODE}" in all|precompute|samples|train|inference|evaluate) ;; *) usage >&2; exit 2 ;; esac
if [[ "${DATASET}" == all ]]; then
  for dataset in memgui3k aitz android_control; do
    if [[ -n "${OUTPUT_DIR:-}" ]]; then
      OUTPUT_DIR="${OUTPUT_DIR}/${dataset}" bash "${BASH_SOURCE[0]}" "${dataset}" "${MODE}"
    else
      bash "${BASH_SOURCE[0]}" "${dataset}" "${MODE}"
    fi
  done
  exit 0
fi

PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-${MODEL_NAME:-${PROJECT_DIR}/../LLM/flan-t5-base}}"
GPU_ID="${GPU_ID:-0}"
SEED="${SEED:-42}"
SRC="${MAX_SOURCE_LENGTH:-2048}"
TGT="${MAX_TARGET_LENGTH:-500}"
BATCH="${MICRO_BATCH_SIZE:-${BATCH_SIZE:-4}}"
GA="${GRADIENT_ACCUMULATION_STEPS:-2}"
# Zero keeps every nonempty OCR detection. Use 0.8 for the same confidence
# threshold as new_10_30, while still disabling all spatial/temporal filtering.
OCR_THRESH="${OCR_THRESH:-0.0}"
case "${DATASET}" in
  memgui3k)
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/intentsum/datasets/memgui3k}"
    OCR_ROOT="${OCR_ROOT:-${DATA_ROOT}/ocr_action_delta_960max}"
    SPLITS=(train val test)
    TRAIN_OCR="${OCR_ROOT}"; TEST_OCR="${OCR_ROOT}"
    VAL_ARGS=(--val_original_data_path "${DATA_ROOT}/val" --val_ocr_data_path "${OCR_ROOT}")
    ;;
  aitz)
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/android_in_the_zoo}"
    OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/android_in_the_zoo_ocr_results}"
    SPLITS=(train test)
    TRAIN_OCR="${OCR_ROOT}/train"; TEST_OCR="${OCR_ROOT}/test"
    VAL_ARGS=()
    ;;
  android_control)
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/Android-Control}"
    OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/Android-Control-ocr-results-action-delta-960max}"
    SPLITS=(train validation test)
    TRAIN_OCR="${OCR_ROOT}/train"; TEST_OCR="${OCR_ROOT}/test"
    VAL_ARGS=(--val_original_data_path "${DATA_ROOT}/validation" --val_ocr_data_path "${OCR_ROOT}/validation")
    ;;
esac
TAG="concat_v1_seed${SEED}_src${SRC}_tgt${TGT}_ot${OCR_THRESH}_bs${BATCH}_ga${GA}_ep${EPOCHS:-30}_${PRECISION:-fp32}"
if [[ "${EVAL_STEPS}" != 0 ]]; then TAG="${TAG}_ev${EVAL_STEPS}"; fi
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/intentsum/concat_baseline/runs/${DATASET}/${TAG}}"
CKPT_BASE="${CKPT_BASE:-${PROJECT_DIR}/intentsum/concat_baseline/checkpoints/${DATASET}}"
run() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "$@"; printf '\n'; else "$@"; fi
}
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  mkdir -p "${OUTPUT_DIR}"
  exec > >(tee -a "${OUTPUT_DIR}/pipeline.log") 2>&1
fi
echo "Dataset=${DATASET}; mode=${MODE}; output=${OUTPUT_DIR}"
echo "Existing OCR=${OCR_ROOT}; threshold=${OCR_THRESH}; CPU workers=${EVIDENCE_WORKERS}"
echo "Validation/checkpoint interval=${EVAL_STEPS} optimizer updates (0=epoch end only)"

precompute() {
  run "${PYTHON}" "${SCRIPT_DIR}/precompute_evidence.py" --dataset "${DATASET}" \
    --context_mode concat --data_root "${DATA_ROOT}" --ocr_root "${OCR_ROOT}" \
    --splits "${SPLITS[@]}" --model "${MODEL}" --token_budget "${SRC}" \
    --ocr_thresh "${OCR_THRESH}" --workers "${EVIDENCE_WORKERS}" \
    --output_json "${OUTPUT_DIR}/precompute_stats.json"
}
samples() {
  run "${PYTHON}" "${SCRIPT_DIR}/export_concat_samples.py" --dataset "${DATASET}" \
    --data_root "${DATA_ROOT}" --ocr_root "${OCR_ROOT}" --split test \
    --model "${MODEL}" --token_budget "${SRC}" --ocr_thresh "${OCR_THRESH}" \
    --count "${SAMPLE_COUNT:-3}" --output_dir "${SAMPLES_DIR:-${OUTPUT_DIR}/samples}"
}
COMMON=(--dataset "${DATASET}" --model "${MODEL}" --context_mode concat
  --ocr_root "${TRAIN_OCR}" --test_original_data_path "${DATA_ROOT}/test" --test_ocr_data_path "${TEST_OCR}"
  --max_source_length "${SRC}" --max_target_length "${TGT}" --ocr_thresh "${OCR_THRESH}"
  --seed "${SEED}" --batch_size "${BATCH}" --gradient_accumulation_steps "${GA}"
  --max_grad_norm 1.0 --precision "${PRECISION:-fp32}" --log_every "${LOG_EVERY:-20}"
  --eval_decode beam --eval_num_beams 4 --eval_do_sample 0 --test_sample "${TEST_SAMPLE:--1}"
  --output_dir "${OUTPUT_DIR}" --skip_energy_tracking)
if [[ "${GRADIENT_CHECKPOINTING:-1}" == 1 ]]; then COMMON+=(--gradient_checkpointing); fi
configure_device() {
  if [[ "${CPU_TRAIN:-0}" == 1 ]]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES="${GPU_ID}"; fi
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
}
train() {
  configure_device
  local -a resume_args=()
  if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then resume_args+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}"); fi
  run "${PYTHON}" "${SCRIPT_DIR}/train_text_t5_only_ocr.py" "${COMMON[@]}" \
    --train_original_data_path "${DATA_ROOT}/train" "${VAL_ARGS[@]}" \
    --train_sample "${TRAIN_SAMPLE:--1}" --val_sample "${VAL_SAMPLE:--1}" \
    --epochs "${EPOCHS:-30}" --patience "${PATIENCE:-5}" \
    --eval_steps "${EVAL_STEPS}" "${resume_args[@]}" \
    --ckpt_base "${CKPT_BASE}" --note "${NOTE:-${DATASET}_seed${SEED}}"
}
inference() {
  : "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to a trained directory or best_model.pth}"
  configure_device
  run "${PYTHON}" "${SCRIPT_DIR}/train_text_t5_only_ocr.py" "${COMMON[@]}" \
    --only_inference --checkpoint_path "${CHECKPOINT_PATH}"
}
evaluate() {
  if [[ "${SKIP_BIFACT:-0}" == 1 ]]; then echo 'BiFact skipped (SKIP_BIFACT=1).'; return; fi
  local explicit_key="${BIFACT_API_KEY:-}" explicit_url="${BIFACT_BASE_URL:-}" explicit_model="${BIFACT_MODEL:-}"
  if [[ "${DRY_RUN:-0}" != 1 && -f "${BIFACT_CONFIG:-${PROJECT_DIR}/intentsum/bifact.local.sh}" ]]; then
    source "${BIFACT_CONFIG:-${PROJECT_DIR}/intentsum/bifact.local.sh}"
  fi
  export BIFACT_API_KEY="${explicit_key:-${BIFACT_API_KEY:-}}"
  export BIFACT_BASE_URL="${explicit_url:-${BIFACT_BASE_URL:-}}"
  export BIFACT_MODEL="${explicit_model:-${BIFACT_MODEL:-}}"
  run "${PYTHON}" "${SCRIPT_DIR}/evaluate_text_bifact_ocr_only.py" \
    --predictions_path "${PREDICTIONS_PATH:-${OUTPUT_DIR}/predictions.json}" \
    --output_dir "${OUTPUT_DIR}/bifact" --flat_output_dir --require_complete \
    --max_workers "${BIFACT_MAX_WORKERS:-8}" --retry_rounds "${BIFACT_RETRY_ROUNDS:-2}" \
    --retry_delay "${BIFACT_RETRY_DELAY:-5}" --note "${NOTE:-${TAG}}" --result_path "${OUTPUT_DIR}/result.json"
}
case "${MODE}" in
  all) precompute; samples; train; evaluate ;;
  train) train; evaluate ;;
  inference) inference; evaluate ;;
  *) "${MODE}" ;;
esac
