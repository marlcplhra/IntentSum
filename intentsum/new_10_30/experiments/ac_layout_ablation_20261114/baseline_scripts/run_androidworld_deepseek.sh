#!/usr/bin/env bash
set -euo pipefail

# Same pipeline as run_androidworld.sh, isolated for the DeepSeek seed42 n15 dataset.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE="${1:-help}"
MODEL_TYPE="${MODEL_TYPE:-t5}"
SPLIT_MODE="${SPLIT_MODE:-iid}"
SEED="${SEED:-42}"

export SOURCE_ROOT="${SOURCE_ROOT:-${PROJECT_DIR}/../AndroidWorld/runs/deepseek_all_seed42_n15/successful}"
export DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/datasets/androidworld_deepseek_seed42_n15}"
export OCR_ROOT="${OCR_ROOT:-${DATA_ROOT}/ocr}"
export CKPT_BASE="${CKPT_BASE:-${SCRIPT_DIR}/checkpoints_androidworld_deepseek_seed42_n15}"
export NOTE="${NOTE:-deepseek_seed42_n15_${SPLIT_MODE}_seed${SEED}}"

if [[ "${MODE}" == inference ]]; then
  export OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/results_androidworld_deepseek_seed42_n15/${MODEL_TYPE}_transfer_${SPLIT_MODE}_${TEST_SPLIT:-all}}"
elif [[ -z "${PREDICTIONS_PATH:-}" || -n "${OUTPUT_DIR:-}" ]]; then
  export OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/results_androidworld_deepseek_seed42_n15/${MODEL_TYPE}_sft_${SPLIT_MODE}_seed${SEED}}"
fi

exec bash "${SCRIPT_DIR}/run_androidworld.sh" "$@"
