#!/usr/bin/env bash
set -euo pipefail

# =========================
# 参数设定（优先改这里）
# =========================
DATASET="aitz"   # aitz 或 android_control
# MODEL_NAME="/data/zhanyirui/LLM/flan-t5-small"
MODEL_NAME="t5-small"
OCR_THRESH=0.8
MAX_HISTORY_STEPS=5
TOP_K=10
BATCH_SIZE=8
COMPRESS_HISTORY=1   # 设为 1 则删除历史中的 SCROLL 步骤
GPU_ID=2
NOTE="baap2_5.3final"   # 备注，用于定位 checkpoint 目录
TRAIN_SAMPLE=10000
TEST_SAMPLE=-1       # -1 = 全量测试

# 推理参数
TEST_ORIGINAL_DATA_PATH="/data/zhanyirui/gui/android_in_the_zoo/test"
TEST_OCR_DATA_PATH="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test"
EVAL_DECODE="beam"
EVAL_NUM_BEAMS=4
EVAL_TEMPERATURE=0.7
EVAL_TOP_P=0.9
EVAL_DO_SAMPLE=1

# 评测参数
MAX_WORKERS=8
# =========================
# 根据 dataset 自动调整路径与采样数量
# =========================
CKPT_BASE="./checkpoints"

if [[ "${DATASET}" == "android_control" ]]; then
  TEST_ORIGINAL_DATA_PATH="/data/zhanyirui/gui/Android-Control/test"
  TEST_OCR_DATA_PATH="/data/zhanyirui/gui/Android-Control_ocr_results/test"
  TEST_SAMPLE=500

  CKPT_BASE="./checkpoints_android_control"
fi
# =========================
# 固定路径（一般不用改）
# =========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 优先使用当前 conda 环境的 C/C++ 运行库
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  if [[ -f "${CONDA_PREFIX}/lib/libstdc++.so" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6:${CONDA_PREFIX}/lib/libgcc_s.so.1:${LD_PRELOAD:-}"
  fi
fi

# 根据参数拼接 checkpoint 路径（与 train 函数中 save_dir 的命名规则一致）
MODEL_BASENAME=$(basename "${MODEL_NAME}")
COMPRESS_SUFFIX=""
if [[ "${COMPRESS_HISTORY}" == "1" ]]; then
  COMPRESS_SUFFIX="_compHist"
fi
NOTE_SUFFIX="_${NOTE}"
EPOCHS=30  # checkpoint 目录名里 epoch 字段固定为训练时的值

CKPT_DIR="${CKPT_BASE}/${MODEL_BASENAME}_hist${MAX_HISTORY_STEPS}_topk${TOP_K}_ot${OCR_THRESH}_bs${BATCH_SIZE}_ep${EPOCHS}${COMPRESS_SUFFIX}${NOTE_SUFFIX}"

echo "========================================"
echo "⚡ 仅推理 + 能耗测量模式"
echo "Dataset        : ${DATASET}"
echo "GPU            : ${GPU_ID}"
echo "Model          : ${MODEL_NAME}"
echo "Checkpoint     : ${CKPT_DIR}"
echo "OCR Thresh     : ${OCR_THRESH}"
echo "Max History    : ${MAX_HISTORY_STEPS}"
echo "Top K          : ${TOP_K}"
echo "Compress Hist  : ${COMPRESS_HISTORY}"
echo "Test Sample    : ${TEST_SAMPLE}"
echo "Eval Decode    : ${EVAL_DECODE}"
echo "Max Workers    : ${MAX_WORKERS}"
echo "========================================"

# =========================
# Phase 1: 仅推理 + 能耗测量
# =========================
echo ""
echo "⚡ [Phase 1] 开始推理 + 能耗测量..."
echo ""

CUDA_VISIBLE_DEVICES="${GPU_ID}" python train_text_t5_only_ocr.py \
  --only_inference \
  --checkpoint_path "${CKPT_DIR}" \
  --dataset "${DATASET}" \
  --model "${MODEL_NAME}" \
  --ocr_thresh "${OCR_THRESH}" \
  --max_history_steps "${MAX_HISTORY_STEPS}" \
  --top_k "${TOP_K}" \
  --batch_size "${BATCH_SIZE}" \
  --note "${NOTE}" \
  --test_sample "${TEST_SAMPLE}" \
  --test_original_data_path "${TEST_ORIGINAL_DATA_PATH}" \
  --test_ocr_data_path "${TEST_OCR_DATA_PATH}" \
  --eval_decode "${EVAL_DECODE}" \
  --eval_num_beams "${EVAL_NUM_BEAMS}" \
  --eval_temperature "${EVAL_TEMPERATURE}" \
  --eval_top_p "${EVAL_TOP_P}" \
  --eval_do_sample "${EVAL_DO_SAMPLE}" \
  $( [[ "${COMPRESS_HISTORY}" == "1" ]] && echo "--compress_history" )

echo ""
echo "✅ 推理 + 能耗测量完成"
echo ""
echo "📁 能耗摘要: ${CKPT_DIR}/emissions_summary.json"
echo "📁 排放详情: ${CKPT_DIR}/emissions.csv"
