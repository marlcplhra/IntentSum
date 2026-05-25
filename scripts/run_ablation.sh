#!/usr/bin/env bash
set -euo pipefail

# =========================
# 消融/超参实验配置
# =========================
# 选择数据集：aitz 或 android_control
DATASET="android_control"

# 在这里定义要尝试的参数组合，每个值用空格分隔
# HISTORY_STEPS_LIST="3 5 7"
HISTORY_STEPS_LIST="7"
TOP_K_LIST="5 10 15 20"

# OCR 筛选策略
OCR_FILTER_STRATEGY="random"  # anchor / random / top_down / weighted / none
ALPHA=0.5                     # 仅在 weighted 策略下生效

# 固定参数
MODEL_NAME="/data/zhanyirui/LLM/flan-t5-base"
OCR_ROOT="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/train"
OCR_THRESH=0.8
EPOCHS=30
BATCH_SIZE=8
PATIENCE=5
SUBSET=-1
COMPRESS_HISTORY=1
SEED=42
GPU_ID=1

# 采样参数（Android-Control 数据集较大，建议采样；-1 = 全量）
TRAIN_SAMPLE=-1
TEST_SAMPLE=-1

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
RESULT_BASE="./bifact_results"

if [[ "${DATASET}" == "android_control" ]]; then
  OCR_ROOT="/data/zhanyirui/gui/Android-Control_ocr_results/train"
  TEST_ORIGINAL_DATA_PATH="/data/zhanyirui/gui/Android-Control/test"
  TEST_OCR_DATA_PATH="/data/zhanyirui/gui/Android-Control_ocr_results/test"

  # [ "${TRAIN_SAMPLE}" -eq -1 ] && TRAIN_SAMPLE=5000
  [ "${TEST_SAMPLE}" -eq -1 ] && TEST_SAMPLE=500

  CKPT_BASE="./checkpoints_android_control"
  RESULT_BASE="./bifact_results_android_control"
fi

# =========================
# 以下一般不用改
# =========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ -n "${CONDA_PREFIX:-}" && -d "${CONDA_PREFIX}/lib" ]]; then
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
  if [[ -f "${CONDA_PREFIX}/lib/libstdc++.so" ]]; then
    export LD_PRELOAD="${CONDA_PREFIX}/lib/libstdc++.so.6:${CONDA_PREFIX}/lib/libgcc_s.so.1:${LD_PRELOAD:-}"
  fi
fi

TOTAL=$(echo ${HISTORY_STEPS_LIST} | wc -w)
TOTAL=$((TOTAL * $(echo ${TOP_K_LIST} | wc -w)))
CURRENT=0

echo "========================================"
echo "消融实验: 共 ${TOTAL} 组参数组合"
echo "Dataset:        ${DATASET}"
echo "HISTORY_STEPS:  ${HISTORY_STEPS_LIST}"
echo "TOP_K:          ${TOP_K_LIST}"
echo "OCR Filter:     ${OCR_FILTER_STRATEGY}"
echo "Alpha:          ${ALPHA}"
echo "Train Sample:   ${TRAIN_SAMPLE}"
echo "Test Sample:    ${TEST_SAMPLE}"
echo "OCR Root:       ${OCR_ROOT}"
echo "GPU:            ${GPU_ID}"
echo "========================================"

for HIST in ${HISTORY_STEPS_LIST}; do
  for K in ${TOP_K_LIST}; do
    CURRENT=$((CURRENT + 1))
    NOTE="ablation_h${HIST}_k${K}_f${OCR_FILTER_STRATEGY}_ac_full"
    if [[ "${OCR_FILTER_STRATEGY}" == "weighted" ]]; then
      NOTE="${NOTE}_a${ALPHA}"
    fi

    echo ""
    echo "========================================"
    echo "[${CURRENT}/${TOTAL}] MAX_HISTORY_STEPS=${HIST}, TOP_K=${K}"
    echo "========================================"

    # --- Phase 1: 训练 + 推理 ---
    echo "🚀 开始训练 + 推理..."
    CUDA_VISIBLE_DEVICES="${GPU_ID}" python train_text_t5_only_ocr.py \
      --dataset "${DATASET}" \
      --model "${MODEL_NAME}" \
      --ocr_root "${OCR_ROOT}" \
      --ocr_thresh "${OCR_THRESH}" \
      --max_history_steps "${HIST}" \
      --top_k "${K}" \
      --ocr_filter_strategy "${OCR_FILTER_STRATEGY}" \
      --alpha "${ALPHA}" \
      --epochs "${EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --patience "${PATIENCE}" \
      --subset "${SUBSET}" \
      $( [[ "${COMPRESS_HISTORY}" == "1" ]] && echo "--compress_history" ) \
      --seed "${SEED}" \
      --note "${NOTE}" \
      --train_sample "${TRAIN_SAMPLE}" \
      --test_sample "${TEST_SAMPLE}" \
      --test_original_data_path "${TEST_ORIGINAL_DATA_PATH}" \
      --test_ocr_data_path "${TEST_OCR_DATA_PATH}" \
      --eval_decode "${EVAL_DECODE}" \
      --eval_num_beams "${EVAL_NUM_BEAMS}" \
      --eval_temperature "${EVAL_TEMPERATURE}" \
      --eval_top_p "${EVAL_TOP_P}" \
      --eval_do_sample "${EVAL_DO_SAMPLE}"

    # --- Phase 2: 评测 ---
    MODEL_BASENAME=$(basename "${MODEL_NAME}")
    COMPRESS_SUFFIX=""
    [[ "${COMPRESS_HISTORY}" == "1" ]] && COMPRESS_SUFFIX="_compHist"
    FILTER_SUFFIX="_f_${OCR_FILTER_STRATEGY}"
    if [[ "${OCR_FILTER_STRATEGY}" == "weighted" ]]; then
      FILTER_SUFFIX="${FILTER_SUFFIX}_a${ALPHA}"
    fi
    CKPT_DIR="${CKPT_BASE}/${MODEL_BASENAME}_hist${HIST}_topk${K}_ot${OCR_THRESH}_bs${BATCH_SIZE}_ep${EPOCHS}${COMPRESS_SUFFIX}${FILTER_SUFFIX}_${NOTE}"
    PREDICTIONS_PATH="${CKPT_DIR}/predictions.json"

    if [[ -f "${PREDICTIONS_PATH}" ]]; then
      echo "🚀 开始评测... predictions: ${PREDICTIONS_PATH}"
      python evaluate_text_bifact_ocr_only.py \
        --predictions_path "${PREDICTIONS_PATH}" \
        --output_dir "${RESULT_BASE}" \
        --max_workers "${MAX_WORKERS}" \
        --note "${NOTE}"
    else
      echo "⚠️ 预测结果不存在: ${PREDICTIONS_PATH}，跳过评测"
    fi

    echo "✅ [${CURRENT}/${TOTAL}] 完成 (hist=${HIST}, topk=${K})"
  done
done

echo ""
echo "========================================"
echo "🎉 全部 ${TOTAL} 组实验完成！"
echo "结果保存在 ./bifact_results/ 和 ./checkpoints/"
echo "========================================"
