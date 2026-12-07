#!/usr/bin/env bash
set -euo pipefail

# Revised evidence_v1: 960/max OCR, keyboard filtering, and row-cell spaces.
# Keep the positional dataset and micro-batch spelling used by the v3 launcher.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export DATASET="${1:-}"
MODE="${2:-run}"

case "${DATASET}" in
  android_control)
    LAUNCHER="${SCRIPT_DIR}/run_aitz_androidcontrol.sh"
    export OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/Android-Control-ocr-results-960max}"
    ;;
  aitz)
    LAUNCHER="${SCRIPT_DIR}/run_aitz_androidcontrol.sh"
    export OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/android_in_the_zoo_ocr_results-960max}"
    ;;
  memgui3k)
    LAUNCHER="${SCRIPT_DIR}/run_memgui3k.sh"
    export MODEL_TYPE=t5
    export OCR_ROOT="${OCR_ROOT:-${DATA_ROOT:-${SCRIPT_DIR}/../datasets/memgui3k}/ocr_960max}"
    ;;
  *)
    echo "Usage: $0 android_control|aitz|memgui3k [run|ocr|evaluate]" >&2
    exit 2
    ;;
esac
case "${MODE}" in
  run) DELEGATE_MODE=train ;;
  ocr|evaluate) DELEGATE_MODE="${MODE}" ;;
  *) echo 'MODE must be run, ocr, or evaluate' >&2; exit 2 ;;
esac

if [[ "${MODE}" == ocr ]]; then
  # Use the isolated Paddle environment for OCR; training keeps its own Python.
  OCR_ENV_PYTHON="${PROJECT_DIR}/.venvs/paddleocr-gpu/bin/python"
  if [[ -z "${OCR_PYTHON:-}" && -x "${OCR_ENV_PYTHON}" ]]; then
    export OCR_PYTHON="${OCR_ENV_PYTHON}"
  fi
  export PADDLE_PDX_CACHE_HOME="${PADDLE_PDX_CACHE_HOME:-${PROJECT_DIR}/.cache/paddlex}"
  export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"
  export PADDLE_PDX_MODEL_SOURCE="${PADDLE_PDX_MODEL_SOURCE:-BOS}"
fi

export CONTEXT_MODE=evidence
export GPU_ID="${GPU_ID:-0}"
export BATCH_SIZE="${MICRO_BATCH_SIZE:-${BATCH_SIZE:-4}}"
export GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"
export MAX_SOURCE_LENGTH="${MAX_SOURCE_LENGTH:-2048}"
export MAX_TARGET_LENGTH="${MAX_TARGET_LENGTH:-500}"
export PRECISION="${PRECISION:-fp32}"
for value in "${BATCH_SIZE}" "${GRADIENT_ACCUMULATION_STEPS}"; do
  if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
    echo 'Micro batch size and gradient accumulation steps must be positive integers.' >&2
    exit 2
  fi
done

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  if [[ "${MODE}" == ocr ]]; then
    printf 'OCR_PYTHON=%q PADDLE_PDX_CACHE_HOME=%q PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=%q PADDLE_PDX_MODEL_SOURCE=%q ' \
      "${OCR_PYTHON:-${PYTHON:-python}}" "${PADDLE_PDX_CACHE_HOME}" \
      "${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK}" "${PADDLE_PDX_MODEL_SOURCE}"
  fi
  printf 'DATASET=%q CONTEXT_MODE=evidence GPU_ID=%q BATCH_SIZE=%q GRADIENT_ACCUMULATION_STEPS=%q MAX_SOURCE_LENGTH=%q MAX_TARGET_LENGTH=%q PRECISION=%q OCR_ROOT=%q ' \
    "${DATASET}" "${GPU_ID}" "${BATCH_SIZE}" "${GRADIENT_ACCUMULATION_STEPS}" \
    "${MAX_SOURCE_LENGTH}" "${MAX_TARGET_LENGTH}" "${PRECISION}" "${OCR_ROOT}"
  printf 'bash %q %q\n' "${LAUNCHER}" "${DELEGATE_MODE}"
  exit 0
fi
exec bash "${LAUNCHER}" "${DELEGATE_MODE}"
