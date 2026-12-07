#!/usr/bin/env bash
set -euo pipefail

# One-command OCR -> T5 (load/build context cache once) -> inference -> BiFact.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
usage() {
  echo 'Usage: bash intentsum/src/run.sh [DATASET] [MODE] [--num-workers N] [--eval-steps N] [--lr-patience N] [--early-stopping-patience N] [--context-mode MODE] [--resume]'
  echo 'DATASET: android_control (default) | memgui3k | aitz | all'
  echo 'MODE: all (default) | prepare | ocr | precompute | samples | train | inference | evaluate'
  echo 'all: prepare -> OCR -> train (load/build prompts once) -> inference -> evaluate.'
  echo 'precompute and samples are standalone tools; EXPORT_SAMPLES=1 adds previews before training.'
  echo '--num-workers N / --num_workers N: positive CPU prompt worker count.'
  echo 'Priority: command-line option > EVIDENCE_WORKERS environment variable > 16.'
  echo 'OCR process count is configured separately with OCR_WORKERS.'
  echo '--eval-steps N / --eval_steps N: validate/save every N optimizer updates, plus epoch end.'
  echo 'Priority: command-line option > EVAL_STEPS environment variable > 200; 0 = epoch end only.'
  echo '--lr-patience N / --lr_patience N: halve LR after N consecutive validation checks without improvement.'
  echo 'Priority: command-line option > LR_PATIENCE environment variable > 5.'
  echo '--early-stopping-patience N / --early_stopping_patience N / --patience N: stop after N validation checks without improvement.'
  echo 'Priority: command-line option > EARLY_STOPPING_PATIENCE > PATIENCE > 15; all count validation checks.'
  echo '--resume: continue from last_checkpoint.pt in the matching run directory.'
  echo '--context-mode action_delta_v3 (default) | action_delta_v3_grid2_type | action_delta_v3_layout_type | action_delta_v3_modules | action_delta_v3_xy_type | action_delta_v4_grid2_final | action_delta_v5 | action_delta_v4 | action_delta_v2 | action_delta (original v1).'
  echo 'CONTEXT_MODE is the environment equivalent; MAX_SOURCE_LENGTH defaults to 2048 tokens.'
  echo 'RUNS_BASE optionally changes the parent of auto-named run directories; OUTPUT_DIR selects an exact run directory.'
  echo 'NO_REPEAT_NGRAM_SIZE: generation-only repeat ban; 0 disables it (v3/v4 default), 2 restores the old policy.'
  echo 'v5: OCR_AUG_PROBABILITY=0.2 targets 20% actually augmented trajectories per epoch; OCR_AUG_MAX_PAGE_FRACTION=0.1; add/delete/modify weights default to 1/0/0.'
  echo 'v5: TEST_LOSS_EVERY=500; clean official test IDD/non_IDD loss, never used for selection.'
  echo 'SKIP_INFERENCE=1 skips post-training generation; SKIP_BIFACT=1 skips API scoring.'
  echo 'GPU_IDS=0,1 enables one DDP process per GPU; BATCH_SIZE is per GPU.'
  echo 'Effective batch = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * GPU count (e.g. 2 * 2 * 2 = 8).'
}
POSITIONAL=()
CLI_WORKERS=""
CLI_WORKERS_SET=0
CLI_EVAL_STEPS=""
CLI_EVAL_STEPS_SET=0
CLI_LR_PATIENCE=""
CLI_LR_PATIENCE_SET=0
CLI_EARLY_STOPPING_PATIENCE=""
CLI_EARLY_STOPPING_PATIENCE_SET=0
CLI_RESUME=0
CLI_CONTEXT_MODE=""
CLI_CONTEXT_MODE_SET=0
while (( $# )); do
  case "$1" in
    --num-workers|--num_workers)
      if (( $# < 2 )); then echo "$1 requires a positive integer" >&2; exit 2; fi
      CLI_WORKERS="$2"; CLI_WORKERS_SET=1; shift 2 ;;
    --num-workers=*|--num_workers=*)
      CLI_WORKERS="${1#*=}"; CLI_WORKERS_SET=1; shift ;;
    --eval-steps|--eval_steps)
      if (( $# < 2 )); then echo "$1 requires a non-negative integer" >&2; exit 2; fi
      CLI_EVAL_STEPS="$2"; CLI_EVAL_STEPS_SET=1; shift 2 ;;
    --eval-steps=*|--eval_steps=*)
      CLI_EVAL_STEPS="${1#*=}"; CLI_EVAL_STEPS_SET=1; shift ;;
    --lr-patience|--lr_patience)
      if (( $# < 2 )); then echo "$1 requires a positive integer" >&2; exit 2; fi
      CLI_LR_PATIENCE="$2"; CLI_LR_PATIENCE_SET=1; shift 2 ;;
    --lr-patience=*|--lr_patience=*)
      CLI_LR_PATIENCE="${1#*=}"; CLI_LR_PATIENCE_SET=1; shift ;;
    --early-stopping-patience|--early_stopping_patience|--patience)
      if (( $# < 2 )); then echo "$1 requires a positive integer" >&2; exit 2; fi
      CLI_EARLY_STOPPING_PATIENCE="$2"; CLI_EARLY_STOPPING_PATIENCE_SET=1; shift 2 ;;
    --early-stopping-patience=*|--early_stopping_patience=*|--patience=*)
      CLI_EARLY_STOPPING_PATIENCE="${1#*=}"; CLI_EARLY_STOPPING_PATIENCE_SET=1; shift ;;
    --resume) CLI_RESUME=1; shift ;;
    --context-mode|--context_mode)
      if (( $# < 2 )); then echo "$1 requires action_delta_v3_grid2_type, action_delta_v4_grid2_final, action_delta_v5, action_delta_v4, action_delta_v3, action_delta_v2, or action_delta" >&2; exit 2; fi
      CLI_CONTEXT_MODE="$2"; CLI_CONTEXT_MODE_SET=1; shift 2 ;;
    --context-mode=*|--context_mode=*)
      CLI_CONTEXT_MODE="${1#*=}"; CLI_CONTEXT_MODE_SET=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; POSITIONAL+=("$@"); break ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done
if (( ${#POSITIONAL[@]} > 2 )); then usage >&2; exit 2; fi
DATASET="${POSITIONAL[0]:-android_control}"
MODE="${POSITIONAL[1]:-all}"
if [[ "${CLI_WORKERS_SET}" == 1 ]]; then
  CPU_WORKERS="${CLI_WORKERS}"
else
  CPU_WORKERS="${EVIDENCE_WORKERS:-16}"
fi
if [[ ! "${CPU_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
  echo '--num-workers / EVIDENCE_WORKERS must be a positive integer' >&2; exit 2
fi
export EVIDENCE_WORKERS="${CPU_WORKERS}"
if [[ "${CLI_EVAL_STEPS_SET}" == 1 ]]; then
  EVAL_STEPS="${CLI_EVAL_STEPS}"
else
  EVAL_STEPS="${EVAL_STEPS:-200}"
fi
if [[ ! "${EVAL_STEPS}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo '--eval-steps / EVAL_STEPS must be a non-negative integer' >&2; exit 2
fi
export EVAL_STEPS
if [[ "${CLI_LR_PATIENCE_SET}" == 1 ]]; then
  LR_PATIENCE="${CLI_LR_PATIENCE}"
else
  LR_PATIENCE="${LR_PATIENCE:-5}"
fi
if [[ ! "${LR_PATIENCE}" =~ ^[1-9][0-9]*$ ]]; then
  echo '--lr-patience / LR_PATIENCE must be a positive integer' >&2; exit 2
fi
export LR_PATIENCE
if [[ "${CLI_EARLY_STOPPING_PATIENCE_SET}" == 1 ]]; then
  EARLY_STOPPING_PATIENCE="${CLI_EARLY_STOPPING_PATIENCE}"
else
  EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-${PATIENCE:-15}}"
fi
if [[ ! "${EARLY_STOPPING_PATIENCE}" =~ ^[1-9][0-9]*$ ]]; then
  echo '--early-stopping-patience / EARLY_STOPPING_PATIENCE must be a positive integer' >&2; exit 2
fi
export EARLY_STOPPING_PATIENCE
if [[ "${CLI_RESUME}" == 1 ]]; then export RESUME_FROM_CHECKPOINT=auto; fi
if [[ "${CLI_CONTEXT_MODE_SET}" == 1 ]]; then
  CONTEXT_MODE="${CLI_CONTEXT_MODE}"
else
  CONTEXT_MODE="${CONTEXT_MODE:-action_delta_v3}"
fi
case "${CONTEXT_MODE}" in
  action_delta_v3_grid2_type) CONTEXT_MODULE=action_delta_v3_grid2_type_context; CONTEXT_VERSION=action_delta_v3_grid2_type ;;
  action_delta_v3_layout_type|action_delta_v3_modules|action_delta_v3_xy_type) CONTEXT_MODULE="${CONTEXT_MODE}_context"; CONTEXT_VERSION="${CONTEXT_MODE}" ;;
  action_delta_v4_grid2_final) CONTEXT_MODULE=action_delta_v4_grid2_final_context; CONTEXT_VERSION=action_delta_v4_grid2_final ;;
  action_delta_v5) CONTEXT_MODULE=action_delta_v5_context; CONTEXT_VERSION=action_delta_v5 ;;
  action_delta_v4) CONTEXT_MODULE=action_delta_v4_context; CONTEXT_VERSION=action_delta_v4 ;;
  action_delta_v3) CONTEXT_MODULE=action_delta_v3_context; CONTEXT_VERSION=action_delta_v3 ;;
  action_delta_v2) CONTEXT_MODULE=action_delta_v2_context; CONTEXT_VERSION=action_delta_v2 ;;
  action_delta) CONTEXT_MODULE=action_delta_context; CONTEXT_VERSION=action_delta_v1 ;;
  *) echo '--context-mode / CONTEXT_MODE must be action_delta_v3_grid2_type, action_delta_v4_grid2_final, action_delta_v5, action_delta_v4, action_delta_v3, action_delta_v2, or action_delta' >&2; exit 2 ;;
esac
export CONTEXT_MODE
if [[ "${CONTEXT_MODE}" == action_delta_v3 || "${CONTEXT_MODE}" == action_delta_v3_grid2_type || "${CONTEXT_MODE}" == action_delta_v3_layout_type || "${CONTEXT_MODE}" == action_delta_v3_modules || "${CONTEXT_MODE}" == action_delta_v3_xy_type || "${CONTEXT_MODE}" == action_delta_v4_grid2_final || "${CONTEXT_MODE}" == action_delta_v4 || "${CONTEXT_MODE}" == action_delta_v5 ]]; then DEFAULT_NO_REPEAT=0; else DEFAULT_NO_REPEAT=2; fi
export NO_REPEAT_NGRAM_SIZE="${NO_REPEAT_NGRAM_SIZE:-${DEFAULT_NO_REPEAT}}"
if [[ ! "${NO_REPEAT_NGRAM_SIZE}" =~ ^(0|[1-9][0-9]*)$ ]]; then
  echo 'NO_REPEAT_NGRAM_SIZE must be a non-negative integer' >&2; exit 2
fi
case "${DATASET}" in all|memgui3k|aitz|android_control) ;; *) echo 'Dataset: all|memgui3k|aitz|android_control' >&2; exit 2;; esac
case "${MODE}" in all|prepare|ocr|precompute|samples|train|inference|evaluate) ;; *) echo 'Mode: all|prepare|ocr|precompute|samples|train|inference|evaluate' >&2; exit 2;; esac
if [[ "${DATASET}" == all ]]; then
  for dataset in memgui3k aitz android_control; do
    if [[ -n "${OUTPUT_DIR:-}" ]]; then
      OUTPUT_DIR="${OUTPUT_DIR}/${dataset}" bash "${SCRIPT_DIR}/run_action_delta.sh" "${dataset}" "${MODE}"
    else
      bash "${SCRIPT_DIR}/run_action_delta.sh" "${dataset}" "${MODE}"
    fi
  done
  exit 0
fi

PYTHON="${PYTHON:-python}"
OCR_PYTHON="${OCR_PYTHON:-${PROJECT_DIR}/.venvs/paddleocr-gpu/bin/python}"
MODEL="${MODEL:-${MODEL_NAME:-${PROJECT_DIR}/../LLM/flan-t5-base}}"
GPU_ID="${GPU_ID:-0}"
GPU_IDS="${GPU_IDS:-${GPU_ID}}"
if [[ ! "${GPU_IDS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo 'GPU_IDS must be comma-separated GPU indices, e.g. 0,1' >&2; exit 2
fi
IFS=',' read -r -a TRAIN_GPUS <<< "${GPU_IDS}"
declare -A SEEN_GPUS=()
for gpu in "${TRAIN_GPUS[@]}"; do
  if [[ -v "SEEN_GPUS[${gpu}]" ]]; then echo 'GPU_IDS must not contain duplicates' >&2; exit 2; fi
  SEEN_GPUS[${gpu}]=1
done
NPROC="${#TRAIN_GPUS[@]}"
if [[ "${CPU_TRAIN:-0}" == 1 ]]; then NPROC=1; fi
GPU_ID="${TRAIN_GPUS[0]}"
export ACTION_DELTA_LAYOUT="${ACTION_DELTA_LAYOUT:-reading}"
export ACTION_DELTA_FONT_ALPHA="${ACTION_DELTA_FONT_ALPHA:-0.7}"
if [[ "${CONTEXT_MODE}" == action_delta_v4_grid2_final || "${CONTEXT_MODE}" == action_delta_v4 || "${CONTEXT_MODE}" == action_delta_v5 ]]; then
  export ACTION_DELTA_V3_FONT_MODE=off
else
  export ACTION_DELTA_V3_FONT_MODE="${ACTION_DELTA_V3_FONT_MODE:-over_budget}"
fi
export ACTION_DELTA_V3_FONT_ALPHA="${ACTION_DELTA_V3_FONT_ALPHA:-0.7}"
export ACTION_DELTA_SCROLL_TOLERANCE="${ACTION_DELTA_SCROLL_TOLERANCE:-0.015}"
export ACTION_DELTA_TARGET_RADIUS="${ACTION_DELTA_TARGET_RADIUS:-0.04}"
export ACTION_DELTA_CHANGE_RADIUS="${ACTION_DELTA_CHANGE_RADIUS:-0.025}"
export PADDLE_PDX_CACHE_HOME="${PADDLE_PDX_CACHE_HOME:-${PROJECT_DIR}/.cache/paddlex}"
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="${PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK:-True}"
SEED="${SEED:-42}"
SRC="${MAX_SOURCE_LENGTH:-2048}"
if [[ ! "${SRC}" =~ ^[1-9][0-9]*$ ]]; then
  echo 'MAX_SOURCE_LENGTH must be a positive integer' >&2; exit 2
fi
SOURCE_LENGTH_ARGS=(--max_source_length "${SRC}")
CONTEXT_BUDGET_ARGS=()
if [[ "${CONTEXT_MODE}" != action_delta_v2 ]]; then
  CONTEXT_BUDGET_ARGS=(--token_budget "${SRC}")
fi
TGT="${MAX_TARGET_LENGTH:-500}"
BATCH="${MICRO_BATCH_SIZE:-${BATCH_SIZE:-4}}"
GA="${GRADIENT_ACCUMULATION_STEPS:-2}"
OCR_THRESH="${OCR_THRESH:-0.8}"
case "${DATASET}" in
  memgui3k)
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/intentsum/datasets/memgui3k}"
    OCR_ROOT="${OCR_ROOT:-${DATA_ROOT}/ocr_action_delta_960max}"
    SPLITS=(train val test)
    TRAIN_OCR="${OCR_ROOT}"; VAL_OCR="${OCR_ROOT}"; TEST_OCR="${OCR_ROOT}"
    VAL_ARGS=(--val_original_data_path "${DATA_ROOT}/val" --val_ocr_data_path "${VAL_OCR}")
    SAMPLE_SPLIT=val
    ;;
  aitz)
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/android_in_the_zoo}"
    OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/android_in_the_zoo_ocr_results-action-delta-960max}"
    SPLITS=(train test)
    TRAIN_OCR="${OCR_ROOT}/train"; TEST_OCR="${OCR_ROOT}/test"
    VAL_ARGS=()
    SAMPLE_SPLIT=train
    ;;
  android_control)
    DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/Android-Control}"
    OCR_ROOT="${OCR_ROOT:-${PROJECT_DIR}/Android-Control-ocr-results-action-delta-960max}"
    SPLITS=(train validation test)
    TRAIN_OCR="${OCR_ROOT}/train"; TEST_OCR="${OCR_ROOT}/test"
    VAL_ARGS=(--val_original_data_path "${DATA_ROOT}/validation" --val_ocr_data_path "${OCR_ROOT}/validation")
    SAMPLE_SPLIT=validation
    ;;
esac

CONFIG_HASH="$(PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" "${PYTHON}" -c 'import hashlib,importlib,json,sys; config=importlib.import_module(sys.argv[1]).configuration(); print(hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:10])' "${CONTEXT_MODULE}")"
TAG="${CONTEXT_VERSION}_seed${SEED}_src${SRC}_tgt${TGT}_ot${OCR_THRESH}_bs${BATCH}_ga${GA}_ep${EPOCHS:-30}_${PRECISION:-fp32}_cfg${CONFIG_HASH}_lrpat${LR_PATIENCE}_earlystop${EARLY_STOPPING_PATIENCE}_tokenmean"
if [[ "${EVAL_STEPS}" != 0 ]]; then TAG="${TAG}_ev${EVAL_STEPS}"; fi
TAG="${TAG}_nr${NO_REPEAT_NGRAM_SIZE}"
if (( NPROC > 1 )); then TAG="${TAG}_ddp${NPROC}"; fi
OUTPUT_DIR="${OUTPUT_DIR:-${RUNS_BASE:-${PROJECT_DIR}/intentsum/src/runs/${DATASET}}/${TAG}}"
CKPT_BASE="${CKPT_BASE:-${PROJECT_DIR}/intentsum/src/checkpoints/${DATASET}}"
SAMPLES_DIR="${SAMPLES_DIR:-${OUTPUT_DIR}/samples}"

run() {
  if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "$@"; printf '\n'; else "$@"; fi
}
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  mkdir -p "${OUTPUT_DIR}"
  exec > >(tee -a "${OUTPUT_DIR}/pipeline.log") 2>&1
fi
echo "Dataset=${DATASET}; mode=${MODE}; output=${OUTPUT_DIR}"
if [[ "${CONTEXT_MODE}" == action_delta_v3 || "${CONTEXT_MODE}" == action_delta_v3_grid2_type || "${CONTEXT_MODE}" == action_delta_v3_layout_type || "${CONTEXT_MODE}" == action_delta_v3_modules || "${CONTEXT_MODE}" == action_delta_v3_xy_type || "${CONTEXT_MODE}" == action_delta_v4_grid2_final || "${CONTEXT_MODE}" == action_delta_v4 || "${CONTEXT_MODE}" == action_delta_v5 ]]; then
  echo "OCR=${OCR_ROOT}; context=${CONTEXT_MODE}; model source limit=${SRC} tokens; preserve instruction prefix and newlines; retain trajectory tail"
  echo "Whole-row font filter=${ACTION_DELTA_V3_FONT_MODE}; alpha=${ACTION_DELTA_V3_FONT_ALPHA}; applied after screen diff"
elif [[ "${CONTEXT_MODE}" == action_delta_v2 ]]; then
  echo "OCR=${OCR_ROOT}; context=action_delta_v2; TOP/MIDDLE/BOTTOM; same-line merge only; model source limit=${SRC} tokens; truncate left"
else
  echo "OCR=${OCR_ROOT}; layout=${ACTION_DELTA_LAYOUT}; font_alpha=${ACTION_DELTA_FONT_ALPHA}"
fi
if [[ "${CONTEXT_MODE}" == action_delta_v4_grid2_final || "${CONTEXT_MODE}" == action_delta_v4 || "${CONTEXT_MODE}" == action_delta_v5 ]]; then
  echo "Action targets=inside -> nearby (${ACTION_DELTA_V4_NEAR_RADIUS:-0.02}) -> same row (no horizontal limit) -> nearest (${ACTION_DELTA_V4_TARGET_RADIUS:-0.06}); top1; native TYPE text; native action regions"
  echo 'Final screen=per-action OCR delta only, no extra snapshot; font filtering=off'
fi
if [[ "${CONTEXT_MODE}" == action_delta_v4_grid2_final ]]; then
  echo "Final method=action_delta_v4_grid2_final; base=v4 nearby_first_no_final_screen_no_font; OCR/actions=3 rows x 2 columns; OCR augmentation=off"
fi
if [[ "${CONTEXT_MODE}" == action_delta_v3_grid2_type ]]; then
  echo "Method=v3 + grid2 + native TYPE only; action-guided OCR differences with six-region layout"
fi
echo "CPU prompt workers=${EVIDENCE_WORKERS}"
echo "Training GPUs=${GPU_IDS}; processes=${NPROC}; per-GPU batch=${BATCH}; accumulation=${GA}; effective batch=$((BATCH * GA * NPROC))"
echo "Validation/checkpoint interval=${EVAL_STEPS} optimizer updates (0=epoch end only)"
echo "LR decay: halve after ${LR_PATIENCE} consecutive validation checks without a new best; validation loss=target-token mean"
echo "Early stopping: ${EARLY_STOPPING_PATIENCE} consecutive validation checks without a new best"
if [[ "${CONTEXT_MODE}" == action_delta_v5 ]]; then
  echo "OCR augmentation: training only; target effective fraction per epoch=${OCR_AUG_PROBABILITY:-0.2}; page token fraction <= ${OCR_AUG_MAX_PAGE_FRACTION:-0.1}; add/delete/modify weights=${OCR_AUG_ADD_PROBABILITY:-1}/${OCR_AUG_DELETE_PROBABILITY:-0}/${OCR_AUG_MODIFY_PROBABILITY:-0}"
  echo "Clean test IDD/non_IDD loss every ${TEST_LOSS_EVERY:-500} optimizer steps (also initial/final); diagnostic only"
fi

prepare() {
  if [[ "${DATASET}" == memgui3k ]]; then
    run "${PYTHON}" "${SCRIPT_DIR}/prepare_memgui3k.py" \
      --source_root "${SOURCE_ROOT:-${PROJECT_DIR}/MemGUI-Agent/data/MemGUI-3K}" \
      --output_root "${DATA_ROOT}" --seed "${SEED}" --val_ratio "${VAL_RATIO:-0.1}"
  fi
}
ocr() {
  local split root target dataset
  local -a extra=()
  if [[ -n "${OCR_GPU_IDS:-}" ]]; then extra+=(--gpu_ids "${OCR_GPU_IDS}"); fi
  if [[ -n "${OCR_WORKERS:-}" ]]; then extra+=(--workers "${OCR_WORKERS}"); fi
  if [[ -n "${OCR_SUBSET:-}" ]]; then extra+=(--subset "${OCR_SUBSET}"); fi
  if [[ "${DATASET}" == memgui3k ]]; then
    root="${DATA_ROOT}/all"; dataset=memgui3k; target="${OCR_ROOT}"
    run "${OCR_PYTHON}" "${SCRIPT_DIR}/ocr_process.py" --dataset "${dataset}" \
      --dataset_root "${root}" --output_dir "${target}" --ocr_thresh 0.0 \
      --device "${OCR_DEVICE:-gpu}" --gpu "${GPU_ID}" --batch_size "${OCR_BATCH_SIZE:-1}" \
      --rec_batch_size "${OCR_REC_BATCH_SIZE:-6}" --cpu_threads "${OCR_CPU_THREADS:-1}" \
      --det_limit_side_len 960 --det_limit_type max "${extra[@]}"
  else
    dataset="${DATASET}"; if [[ "${DATASET}" == aitz ]]; then dataset=aitw; fi
    for split in "${SPLITS[@]}"; do
      run "${OCR_PYTHON}" "${SCRIPT_DIR}/ocr_process.py" --dataset "${dataset}" \
        --dataset_root "${DATA_ROOT}/${split}" --output_dir "${OCR_ROOT}" --ocr_thresh 0.0 \
        --device "${OCR_DEVICE:-gpu}" --gpu "${GPU_ID}" --batch_size "${OCR_BATCH_SIZE:-1}" \
        --rec_batch_size "${OCR_REC_BATCH_SIZE:-6}" --cpu_threads "${OCR_CPU_THREADS:-1}" \
        --det_limit_side_len 960 --det_limit_type max "${extra[@]}"
    done
  fi
}
precompute() {
  echo 'Stage: CPU prompt preprocessing for each split; reuse existing prompt caches.'
  run "${PYTHON}" "${SCRIPT_DIR}/precompute_evidence.py" --dataset "${DATASET}" \
    --context_mode "${CONTEXT_MODE}" --data_root "${DATA_ROOT}" --ocr_root "${OCR_ROOT}" \
    --splits "${SPLITS[@]}" --model "${MODEL}" "${CONTEXT_BUDGET_ARGS[@]}" \
    --ocr_thresh "${OCR_THRESH}" --workers "${EVIDENCE_WORKERS}" \
    --output_json "${OUTPUT_DIR}/precompute_stats.json"
}
samples() {
  local exporter="${SCRIPT_DIR}/export_action_delta_samples.py"
  if [[ "${CONTEXT_MODE}" == action_delta_v3 ]]; then exporter="${SCRIPT_DIR}/export_action_delta_v3_samples.py"; fi
  if [[ "${CONTEXT_MODE}" == action_delta_v2 ]]; then exporter="${SCRIPT_DIR}/export_action_delta_v2_samples.py"; fi
  if [[ "${CONTEXT_MODE}" == action_delta_v4_grid2_final || "${CONTEXT_MODE}" == action_delta_v4 || "${CONTEXT_MODE}" == action_delta_v5 ]]; then exporter="${SCRIPT_DIR}/export_action_delta_v4_samples.py"; fi
  if [[ "${CONTEXT_MODE}" == action_delta_v3_grid2_type ]]; then exporter="${SCRIPT_DIR}/export_action_delta_v3_grid2_type_samples.py"; fi
  case "${CONTEXT_MODE}" in
    action_delta_v3_layout_type|action_delta_v3_modules|action_delta_v3_xy_type) exporter="${SCRIPT_DIR}/export_${CONTEXT_MODE}_samples.py" ;;
  esac
  local -a selected=() names=()
  if [[ "${CONTEXT_MODE}" == action_delta_v4_grid2_final ]]; then selected+=(--context_mode "${CONTEXT_MODE}"); fi
  if [[ "${CONTEXT_MODE}" == action_delta_v3 || "${CONTEXT_MODE}" == action_delta_v3_grid2_type || "${CONTEXT_MODE}" == action_delta_v3_layout_type || "${CONTEXT_MODE}" == action_delta_v3_modules || "${CONTEXT_MODE}" == action_delta_v3_xy_type || "${CONTEXT_MODE}" == action_delta_v4_grid2_final || "${CONTEXT_MODE}" == action_delta_v4 || "${CONTEXT_MODE}" == action_delta_v5 ]]; then selected+=(--max_source_length "${SRC}"); fi
  if [[ -n "${SAMPLE_EPISODES:-}" ]]; then
    read -r -a names <<< "${SAMPLE_EPISODES}"
    selected+=(--episodes "${names[@]}")
  fi
  run "${PYTHON}" "${exporter}" --dataset "${DATASET}" \
    --data_root "${DATA_ROOT}" --ocr_root "${OCR_ROOT}" --split "${SAMPLE_SPLIT}" \
    --model "${MODEL}" "${CONTEXT_BUDGET_ARGS[@]}" --ocr_thresh "${OCR_THRESH}" \
    --count "${SAMPLE_COUNT:-3}" --output_dir "${SAMPLES_DIR}" "${selected[@]}"
}
COMMON=(--dataset "${DATASET}" --model "${MODEL}" --context_mode "${CONTEXT_MODE}"
  --ocr_root "${TRAIN_OCR}" --test_original_data_path "${DATA_ROOT}/test" --test_ocr_data_path "${TEST_OCR}"
  "${SOURCE_LENGTH_ARGS[@]}" --max_target_length "${TGT}" --ocr_thresh "${OCR_THRESH}"
  --seed "${SEED}" --batch_size "${BATCH}" --gradient_accumulation_steps "${GA}"
  --max_grad_norm 1.0 --precision "${PRECISION:-fp32}" --log_every "${LOG_EVERY:-20}"
  --eval_decode beam --eval_num_beams 4 --eval_do_sample 0 --test_sample "${TEST_SAMPLE:--1}"
  --no_repeat_ngram_size "${NO_REPEAT_NGRAM_SIZE}"
  --output_dir "${OUTPUT_DIR}" --skip_energy_tracking)
if [[ "${CONTEXT_MODE}" == action_delta_v5 ]]; then COMMON+=(--test_loss_every "${TEST_LOSS_EVERY:-500}"); fi
if [[ "${SKIP_INFERENCE:-0}" == 1 ]]; then COMMON+=(--skip_inference); fi
if [[ "${GRADIENT_CHECKPOINTING:-1}" == 1 ]]; then COMMON+=(--gradient_checkpointing); fi
if [[ "${ALLOW_CONTEXT_IMPLEMENTATION_MISMATCH:-0}" == 1 ]]; then
  COMMON+=(--allow_context_implementation_mismatch)
fi
train() {
  echo 'Stage: load/build train/validation prompts once, tokenize once, then start model epochs.'
  if [[ "${CPU_TRAIN:-0}" == 1 ]]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES="${GPU_IDS}"; fi
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  local -a resume_args=()
  local -a launcher=("${PYTHON}")
  if (( NPROC > 1 )); then
    launcher+=(-m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NPROC}")
  fi
  if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
    resume_args+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
  fi
  run "${launcher[@]}" "${SCRIPT_DIR}/train_text_t5_only_ocr.py" "${COMMON[@]}" \
    --train_original_data_path "${DATA_ROOT}/train" "${VAL_ARGS[@]}" \
    --train_sample "${TRAIN_SAMPLE:--1}" --val_sample "${VAL_SAMPLE:--1}" \
    --epochs "${EPOCHS:-30}" --patience "${EARLY_STOPPING_PATIENCE}" \
    --eval_steps "${EVAL_STEPS}" --lr_patience "${LR_PATIENCE}" "${resume_args[@]}" \
    --ckpt_base "${CKPT_BASE}" --note "${NOTE:-${DATASET}_seed${SEED}}"
}
inference() {
  : "${CHECKPOINT_PATH:?Set CHECKPOINT_PATH to a trained directory or best_model.pth}"
  if [[ "${CPU_TRAIN:-0}" == 1 ]]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES="${GPU_ID}"; fi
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
  all)
    prepare
    ocr
    if [[ "${EXPORT_SAMPLES:-0}" == 1 ]]; then samples; fi
    train
    evaluate
    ;;
  train) train; evaluate ;;
  inference) inference; evaluate ;;
  *) "${MODE}" ;;
esac
