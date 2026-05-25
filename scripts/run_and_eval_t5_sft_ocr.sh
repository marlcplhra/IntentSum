#!/usr/bin/env bash
set -euo pipefail

# =========================
# 参数设定（优先改这里）
# =========================
DATASET="android_control"   # aitz 或 android_control
MODEL_NAME="/data/zhanyirui/LLM/flan-t5-base" # t5-small, google/flan-t5-small
# MODEL_NAME="t5-base" # t5-small, google/flan-t5-small
OCR_ROOT="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/train"
OCR_THRESH=0.8
MAX_HISTORY_STEPS=7
TOP_K=1000
EPOCHS=30
BATCH_SIZE=8
PATIENCE=5
SUBSET=-1
COMPRESS_HISTORY=0   # 设为 1 则删除历史中的 SCROLL 步骤
SEED=42
GPU_ID=1
NOTE="fix_baap2_5.3final"   # 可选备注，附加在 checkpoint 目录名末尾，方便区分
TRAIN_SAMPLE=-1    # -1 = 全量训练；Android-Control 建议设为 5000
TEST_SAMPLE=-1     # -1 = 全量测试；Android-Control 建议设为 500
OCR_FILTER_STRATEGY="weighted"  # OCR 筛选策略: anchor / random / top_down / weighted / none
ALPHA=0.5         # 仅在 weighted 策略下生效，控制 top_down 的比例 (0~1)
ABLATION_NO_ORDER_NO_ACTION=0 # 设为 1 则消融实验：不进行空间重排序，不加动作说明

# 推理参数
TEST_ORIGINAL_DATA_PATH="/data/zhanyirui/gui/android_in_the_zoo/test"
TEST_OCR_DATA_PATH="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test"
EVAL_DECODE="beam"
EVAL_NUM_BEAMS=4
EVAL_TEMPERATURE=0.7
EVAL_TOP_P=0.9
EVAL_DO_SAMPLE=1

# 评测参数
MAX_WORKERS=8       # API 并发评测线程数
# =========================
# 根据 dataset 自动调整路径与采样数量
# =========================
CKPT_BASE="./checkpoints"
RESULT_BASE="./bifact_results"

if [[ "${DATASET}" == "android_control" ]]; then
  OCR_ROOT="/data/zhanyirui/gui/Android-Control_ocr_results/train"
  TEST_ORIGINAL_DATA_PATH="/data/zhanyirui/gui/Android-Control/test"
  TEST_OCR_DATA_PATH="/data/zhanyirui/gui/Android-Control_ocr_results/test"

  [ "$TRAIN_SAMPLE" -eq -1 ] && TRAIN_SAMPLE=10000
  TEST_SAMPLE=500

  CKPT_BASE="./checkpoints_android_control"
  RESULT_BASE="./bifact_results_android_control"
fi
# =========================
# 固定路径（一般不用改）
# =========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# 优先使用当前 conda 环境的 C/C++ 运行库，避免 CXXABI 版本冲突
if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  if [[ -f "${CONDA_PREFIX}/lib/libstdc++.so" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6:${CONDA_PREFIX}/lib/libgcc_s.so.1:${LD_PRELOAD:-}"
  fi
fi

echo "========================================"
echo "Dataset        : ${DATASET}"
echo "GPU             : ${GPU_ID}"
echo "Model           : ${MODEL_NAME}"
echo "OCR Root        : ${OCR_ROOT}"
echo "OCR Thresh      : ${OCR_THRESH}"
echo "Max History     : ${MAX_HISTORY_STEPS}"
echo "Top K           : ${TOP_K}"
echo "Compress History: ${COMPRESS_HISTORY}"
echo "Seed            : ${SEED}"
echo "Epochs          : ${EPOCHS}"
echo "Batch Size      : ${BATCH_SIZE}"
echo "Patience        : ${PATIENCE}"
echo "Subset          : ${SUBSET}"
echo "Train Sample    : ${TRAIN_SAMPLE}"
echo "Test Sample     : ${TEST_SAMPLE}"
echo "Note            : ${NOTE:-无}"
echo "OCR Filter      : ${OCR_FILTER_STRATEGY}"
echo "Alpha           : ${ALPHA}"
echo "Ablation        : ${ABLATION_NO_ORDER_NO_ACTION}"
echo "Eval Decode     : ${EVAL_DECODE}"
echo "Max Workers     : ${MAX_WORKERS}"
echo "========================================"

# =========================
# Phase 1: 训练 + 推理
# =========================
echo ""
echo "🚀 [Phase 1] 开始 T5 SFT 训练 + 推理..."
echo ""

CUDA_VISIBLE_DEVICES="${GPU_ID}" python train_text_t5_only_ocr.py \
  --dataset "${DATASET}" \
  --model "${MODEL_NAME}" \
  --ocr_root "${OCR_ROOT}" \
  --ocr_thresh "${OCR_THRESH}" \
  --max_history_steps "${MAX_HISTORY_STEPS}" \
  --top_k "${TOP_K}" \
  --ocr_filter_strategy "${OCR_FILTER_STRATEGY}" \
  --alpha "${ALPHA}" \
  --epochs "${EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --patience "${PATIENCE}" \
  --subset "${SUBSET}" \
  $( [[ "${COMPRESS_HISTORY}" == "1" ]] && echo "--compress_history" ) \
  $( [[ "${ABLATION_NO_ORDER_NO_ACTION}" == "1" ]] && echo "--ablation_no_order_no_action" ) \
  --seed "${SEED}" \
  --note "${NOTE}" \
  --train_sample "${TRAIN_SAMPLE}" \
  --test_sample "${TEST_SAMPLE}" \
  --test_original_data_path "${TEST_ORIGINAL_DATA_PATH}" \
  --test_ocr_data_path "${TEST_OCR_DATA_PATH}" \
  --eval_decode "${EVAL_DECODE}" \
  --eval_num_beams "${EVAL_NUM_BEAMS}" \
  --ckpt_base "${CKPT_BASE}" \
  --eval_temperature "${EVAL_TEMPERATURE}" \
  --eval_top_p "${EVAL_TOP_P}" \
  --eval_do_sample "${EVAL_DO_SAMPLE}"

echo ""
echo "✅ T5 SFT 训练 + 推理完成"
echo ""

# =========================
# Phase 2: 评测
# =========================
MODEL_BASENAME=$(basename "${MODEL_NAME}")
COMPRESS_SUFFIX=""
if [[ "${COMPRESS_HISTORY}" == "1" ]]; then
  COMPRESS_SUFFIX="_compHist"
fi
NOTE_SUFFIX="_${NOTE}"
FILTER_SUFFIX="_f_${OCR_FILTER_STRATEGY}"
if [[ "${OCR_FILTER_STRATEGY}" == "weighted" ]]; then
  FILTER_SUFFIX="${FILTER_SUFFIX}_a${ALPHA}"
fi
ABLATION_SUFFIX=""
if [[ "${ABLATION_NO_ORDER_NO_ACTION}" == "1" ]]; then
  ABLATION_SUFFIX="_abl_no_reorder_no_action"
fi
CKPT_DIR="${CKPT_BASE}/${MODEL_BASENAME}_hist${MAX_HISTORY_STEPS}_topk${TOP_K}_ot${OCR_THRESH}_bs${BATCH_SIZE}_ep${EPOCHS}${COMPRESS_SUFFIX}${FILTER_SUFFIX}${NOTE_SUFFIX}${ABLATION_SUFFIX}"
PREDICTIONS_PATH="${CKPT_DIR}/predictions.json"

if [[ ! -f "${PREDICTIONS_PATH}" ]]; then
  echo "❌ 找不到预测结果: ${PREDICTIONS_PATH}"
  exit 1
fi

echo "🚀 [Phase 2] 开始 BiFact 评测..."
echo "预测结果: ${PREDICTIONS_PATH}"
echo ""

python evaluate_text_bifact_ocr_only.py \
  --predictions_path "${PREDICTIONS_PATH}" \
  --output_dir "${RESULT_BASE}" \
  --max_workers "${MAX_WORKERS}" \
  --note "${NOTE}"

echo ""
echo "✅ 全部完成（训练 + 推理 + 评测）"
