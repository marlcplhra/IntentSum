#!/bin/bash
set -euo pipefail

# ============================================================
# SummAct baseline — strict reproduction
# Zhang et al., CHI 2025
# "SummAct: Uncovering User Intentions Through Interactive
#  Behaviour Summarisation"
#
# Original model: Mistral-7B-v0.1 (base, not instruct)
# We use Mistral-7B-Instruct-v0.3 as the closest available model.
# To use the exact original, download:
#   huggingface.co/mistralai/Mistral-7B-v0.1
#
# Two-stage pipeline:
#   Stage 1: Generate sub-intentions (steps) from actions
#   Stage 2: Fine-tune with weighted NTP loss
#
# Dataset modes:
#   DATASET=aitz            android_in_the_zoo (AitW)
#   DATASET=android_control Android-Control
#
# Usage:
#   bash run_summact.sh                          # AitW
#   DATASET=android_control bash run_summact.sh  # Android-Control
#   SKIP_STEP_GEN=1 bash run_summact.sh          # skip Stage 1
#   GPU=0,1 bash run_summact.sh                  # run on GPU 0 and 1
# ============================================================

PROJECT_PATH="$(cd "$(dirname "$0")" && pwd)"

# ---------- dataset ----------
# Supported: "aitz" (android_in_the_zoo) or "android_control"
DATASET="${DATASET:-aitz}"

# ---------- model ----------
# Original SummAct: Mistral-7B-v0.1 (base model, not instruct-tuned)
# Available locally: Mistral-7B-Instruct-v0.3 (close substitute)
MODEL="${MODEL:-/data/zhanyirui/LLM/Mistral-7B-Instruct-v0.3}"
# Stage 1 step generation can use a lighter model for speed
STEPS_MODEL="${STEPS_MODEL:-${MODEL}}"

# Sequence lengths (original: max_seq_length=1024)
MAX_SEQ_LENGTH=1024
MAX_TARGET_LENGTH=128

# ---------- SummAct weighted loss ----------
# Original: action_weight=2.0 (loss multiplier for action-related tokens)
ACTION_WEIGHT=2.0

# ---------- training (matching original train.sh) ----------
EPOCHS=15                              # original: 15
BATCH_SIZE=4                           # original: 16 (scaled down for 1 GPU)
LR=1e-6                                # original: 1e-6
WEIGHT_DECAY=0.0                       # original: 0.0
CLIP_GRAD=1.0                          # original: 1.0
PATIENCE=5
SEED=0                                 # original: 0

# ---------- data processing ----------
MAX_HISTORY_STEPS=5
TOP_K=10
OCR_THRESH=0.8
COMPRESS_HISTORY=""                    # set to "--compress_history" to enable
OCR_FILTER_STRATEGY="anchor"
ALPHA=0.5

# ---------- inference ----------
EVAL_DECODE="greedy"
EVAL_NUM_BEAMS=4
EVAL_TEMPERATURE=0.7
EVAL_TOP_P=0.9

# ---------- gpu ----------
GPU="${GPU:-0}"                        # which GPUs, e.g. "0" or "0,1,2"

# ---------- pipeline control ----------
SKIP_STEP_GEN=""                       # set to "--skip_step_gen" to skip Stage 1

# ---------- data paths ----------
if [ "$DATASET" = "android_control" ]; then
    OCR_ROOT="/data/zhanyirui/gui/Android-Control_ocr_results/train"
    TEST_DATA="/data/zhanyirui/gui/Android-Control/test"
    TEST_OCR="/data/zhanyirui/gui/Android-Control_ocr_results/test"
else
    OCR_ROOT="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/train"
    TEST_DATA="/data/zhanyirui/gui/android_in_the_zoo/test"
    TEST_OCR="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test"
fi

# ---------- save ----------
SAVE_DIR="${PROJECT_PATH}/checkpoints"
NOTE="SummAct"

# ---------- extra ----------
TRAIN_SAMPLE=-1
TEST_SAMPLE=-1
SUBSET=-1

OPTS=""
OPTS+=" --dataset ${DATASET}"
OPTS+=" --model ${MODEL}"
OPTS+=" --steps_model ${STEPS_MODEL}"
OPTS+=" --max_seq_length ${MAX_SEQ_LENGTH}"
OPTS+=" --max_target_length ${MAX_TARGET_LENGTH}"
OPTS+=" --action_weight ${ACTION_WEIGHT}"
OPTS+=" --epochs ${EPOCHS}"
OPTS+=" --batch_size ${BATCH_SIZE}"
OPTS+=" --lr ${LR}"
OPTS+=" --weight_decay ${WEIGHT_DECAY}"
OPTS+=" --clip_grad ${CLIP_GRAD}"
OPTS+=" --patience ${PATIENCE}"
OPTS+=" --seed ${SEED}"
OPTS+=" --max_history_steps ${MAX_HISTORY_STEPS}"
OPTS+=" --top_k ${TOP_K}"
OPTS+=" --ocr_thresh ${OCR_THRESH}"
OPTS+=" --ocr_filter_strategy ${OCR_FILTER_STRATEGY}"
OPTS+=" --alpha ${ALPHA}"
OPTS+=" --eval_decode ${EVAL_DECODE}"
OPTS+=" --eval_num_beams ${EVAL_NUM_BEAMS}"
OPTS+=" --eval_temperature ${EVAL_TEMPERATURE}"
OPTS+=" --eval_top_p ${EVAL_TOP_P}"
OPTS+=" --ocr_root ${OCR_ROOT}"
OPTS+=" --test_data ${TEST_DATA}"
OPTS+=" --test_ocr ${TEST_OCR}"
OPTS+=" --save_dir ${SAVE_DIR}"
OPTS+=" --note ${NOTE}"
OPTS+=" --train_sample ${TRAIN_SAMPLE}"
OPTS+=" --test_sample ${TEST_SAMPLE}"
OPTS+=" --subset ${SUBSET}"

if [ -n "${COMPRESS_HISTORY}" ]; then
    OPTS+=" --compress_history"
fi
if [ -n "${SKIP_STEP_GEN}" ]; then
    OPTS+=" --skip_step_gen"
fi


echo "============================================"
echo "  SummAct — Strict Reproduction"
echo "  Zhang et al., CHI 2025"
echo "============================================"
echo "  Dataset:     ${DATASET}"
echo "  GPU:         ${GPU}"
echo "  Model:       ${MODEL}"
echo "  Steps model: ${STEPS_MODEL}"
echo "  Action wt:   ${ACTION_WEIGHT}"
echo "  Epochs:      ${EPOCHS}  Batch: ${BATCH_SIZE}"
echo "  LR:          ${LR}  Seed: ${SEED}"
echo "  Max seq len: ${MAX_SEQ_LENGTH}"
echo "  Max hist:    ${MAX_HISTORY_STEPS}  Top-K: ${TOP_K}"
echo "============================================"
echo "nvidia-smi:"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
echo "============================================"

export CUDA_VISIBLE_DEVICES=${GPU}

# Count GPUs: number of comma-separated items
NUM_GPUS=$(echo "${GPU}" | tr ',' '\n' | wc -l)

if [ "${NUM_GPUS}" -gt 1 ] && command -v accelerate &>/dev/null; then
    echo "[Launch] accelerate + FSDP, ${NUM_GPUS} GPUs"
    accelerate launch \
        --mixed_precision bf16 \
        --num_processes ${NUM_GPUS} \
        --num_machines 1 \
        --use_fsdp \
        --fsdp_sharding_strategy 1 \
        --fsdp_state_dict_type FULL_STATE_DICT \
        ${PROJECT_PATH}/run.py ${OPTS}
else
    if [ "${NUM_GPUS}" -gt 1 ]; then
        echo "[WARN] accelerate not found, falling back to single-GPU python3"
        echo "[WARN] Install: pip install accelerate"
    fi
    echo "[Launch] single-GPU python3"
    python3 ${PROJECT_PATH}/run.py ${OPTS}
fi
