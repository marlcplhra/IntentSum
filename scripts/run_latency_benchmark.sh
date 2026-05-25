#!/usr/bin/env bash
set -euo pipefail

# =========================
# 参数设定（优先改这里）
# =========================
DATASET="aitz"   # aitz 或 android_control
# MODEL_NAME="/data/zhanyirui/LLM/flan-t5-small"
MODEL_NAME="t5-small"
OCR_THRESH=0.8
MAX_HISTORY_STEPS=7
TOP_K=10
COMPRESS_HISTORY=1
# NUM_SAMPLES=500        # 测量样本数
# WARMUP=10              # 预热迭代数
NUM_SAMPLES=50        # 测量样本数
WARMUP=2              # 预热迭代数

# 推理参数
EVAL_DECODE="beam"
EVAL_NUM_BEAMS=4
EVAL_TEMPERATURE=0.7
EVAL_TOP_P=0.9
OCR_FILTER_STRATEGY="weighted"
ALPHA=0.5
ABLATION_NO_ORDER_NO_ACTION=0
SEED=42
GPU_ID=3
NOTE="fix_baap2_5.3final"
# NOTE="ablation_filter_weighted_k10_a0.5"

# 测试数据路径（会根据 DATASET 自动切换）
TEST_ORIGINAL_DATA_PATH="/data/zhanyirui/gui/android_in_the_zoo/test"
TEST_OCR_DATA_PATH="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test"
# =========================
# 根据 dataset 自动调整路径
# =========================
CKPT_BASE="./checkpoints"

if [[ "${DATASET}" == "android_control" ]]; then
  TEST_ORIGINAL_DATA_PATH="/data/zhanyirui/gui/Android-Control/test"
  TEST_OCR_DATA_PATH="/data/zhanyirui/gui/Android-Control_ocr_results/test"
  CKPT_BASE="./checkpoints_android_control"
fi
# =========================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# conda 环境 C/C++ 运行库
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  if [[ -f "${CONDA_PREFIX}/lib/libstdc++.so" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6:${CONDA_PREFIX}/lib/libgcc_s.so.1:${LD_PRELOAD:-}"
  fi
fi

# 拼接 checkpoint 路径
MODEL_BASENAME=$(basename "${MODEL_NAME}")
COMPRESS_SUFFIX=""
if [[ "${COMPRESS_HISTORY}" == "1" ]]; then
  COMPRESS_SUFFIX="_compHist"
fi
FILTER_SUFFIX="_f_${OCR_FILTER_STRATEGY}"
if [[ "${OCR_FILTER_STRATEGY}" == "weighted" ]]; then
  FILTER_SUFFIX="${FILTER_SUFFIX}_a${ALPHA}"
fi
ABLATION_SUFFIX=""
if [[ "${ABLATION_NO_ORDER_NO_ACTION}" == "1" ]]; then
  ABLATION_SUFFIX="_abl_no_reorder_no_action"
fi
NOTE_SUFFIX="_${NOTE}"
CKPT_DIR="${CKPT_BASE}/${MODEL_BASENAME}_hist${MAX_HISTORY_STEPS}_topk${TOP_K}_ot${OCR_THRESH}_bs8_ep30${COMPRESS_SUFFIX}${FILTER_SUFFIX}${NOTE_SUFFIX}${ABLATION_SUFFIX}"

echo "========================================"
echo "Latency Benchmark"
echo "========================================"
echo "Dataset        : ${DATASET}"
echo "Checkpoint     : ${CKPT_DIR}"
echo "Model          : ${MODEL_NAME}"
echo "GPU            : ${GPU_ID}"
echo "Decode mode    : ${EVAL_DECODE} (beams=${EVAL_NUM_BEAMS})"
echo "Num samples    : ${NUM_SAMPLES}"
echo "Warmup         : ${WARMUP}"
echo "OCR Thresh     : ${OCR_THRESH}"
echo "Max History    : ${MAX_HISTORY_STEPS}"
echo "Top K          : ${TOP_K}"
echo "OCR Filter     : ${OCR_FILTER_STRATEGY}"
echo "========================================"

if [[ ! -d "${CKPT_DIR}" ]]; then
  echo "❌ Checkpoint 目录不存在: ${CKPT_DIR}"
  exit 1
fi

echo ""
echo "测量推理延迟..."
echo ""

CUDA_VISIBLE_DEVICES="${GPU_ID}" python measure_latency.py \
  --checkpoint "${CKPT_DIR}" \
  --model "${MODEL_NAME}" \
  --test_original_path "${TEST_ORIGINAL_DATA_PATH}" \
  --test_ocr_path "${TEST_OCR_DATA_PATH}" \
  --ocr_thresh "${OCR_THRESH}" \
  --max_history_steps "${MAX_HISTORY_STEPS}" \
  --top_k "${TOP_K}" \
  $( [[ "${COMPRESS_HISTORY}" == "1" ]] && echo "--compress_history" ) \
  $( [[ "${ABLATION_NO_ORDER_NO_ACTION}" == "1" ]] && echo "--ablation_no_order_no_action" ) \
  --num_samples "${NUM_SAMPLES}" \
  --warmup "${WARMUP}" \
  --decode_mode "${EVAL_DECODE}" \
  --eval_num_beams "${EVAL_NUM_BEAMS}" \
  --eval_temperature "${EVAL_TEMPERATURE}" \
  --eval_top_p "${EVAL_TOP_P}" \
  --ocr_filter_strategy "${OCR_FILTER_STRATEGY}" \
  --alpha "${ALPHA}" \
  --seed "${SEED}"

echo ""
echo "延时测量完成"
