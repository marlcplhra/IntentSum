#!/bin/bash
# ============================================================
# 延迟基准测试脚本
# 对 EMNLP25 两阶段方法进行推理延迟测量
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ==========================================
# 可配置参数
# ==========================================
MODEL_ID="/data/zhanyirui/LLM/Qwen2-VL-7B-Instruct"
ADAPTER_PATH="./qwen2-stage2-intent-final"
DATASET_ROOT="/data/zhanyirui/gui/android_in_the_zoo/train"
RESULTS_DIR="./latency_benchmark_results"

# GPU 选择 (修改这里指定用哪张卡)
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export CUDA_VISIBLE_DEVICES

# 子集大小 (设为小值用于快速测试，设为空跑全部数据)
SUBSET="${SUBSET:-20}"          # 轨迹数
STAGE1_BS="${STAGE1_BS:-4}"     # Stage1 batch size (图像batch)
STAGE2_BS="${STAGE2_BS:-8}"     # Stage2 batch size (文本batch)
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"

# ==========================================
# 环境准备
# ==========================================
echo "================================================"
echo "  EMNLP25 两阶段方法 - 推理延迟基准测试"
echo "================================================"
echo "测试时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "模型: $MODEL_ID"
echo "测试集: $DATASET_ROOT"
echo "轨迹子集: ${SUBSET:-ALL}"
echo "================================================"

mkdir -p "$RESULTS_DIR"

# stage1_smmarize.py 会自动在文件名后追加 _{dataset_name} (如 _train)
DATASET_NAME=$(basename "$DATASET_ROOT")
STAGE1_OUTPUT="$RESULTS_DIR/stage1_results_benchmark_${DATASET_NAME}.json"
STAGE2_OUTPUT="$RESULTS_DIR/stage2_predictions_benchmark.json"
TIMING_OUTPUT="$RESULTS_DIR/timing_report.txt"

# ==========================================
# Stage 1: 交互摘要 (视觉编码)
# ==========================================
echo ""
echo "════════════════════════════════════════════════"
echo "  Stage 1: 交互摘要生成 (视觉编码 + 文本生成)"
echo "════════════════════════════════════════════════"
echo ""

STAGE1_START=$(date +%s.%N)

python stage1_smmarize.py \
    --model_id "$MODEL_ID" \
    --dataset_root "$DATASET_ROOT" \
    --output_file "$STAGE1_OUTPUT" \
    --batch_size "$STAGE1_BS" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    ${SUBSET:+--subset "$SUBSET"}

STAGE1_END=$(date +%s.%N)
STAGE1_ELAPSED=$(echo "$STAGE1_END - $STAGE1_START" | bc)

echo "Stage 1 总耗时: ${STAGE1_ELAPSED}s"

# ==========================================
# Stage 2: 意图推理 (纯文本)
# ==========================================
echo ""
echo "════════════════════════════════════════════════"
echo "  Stage 2: 意图推理 (纯文本)"
echo "════════════════════════════════════════════════"
echo ""

STAGE2_START=$(date +%s.%N)

python inference_stage2.py \
    --input_file "$STAGE1_OUTPUT" \
    --output_file "$STAGE2_OUTPUT" \
    --base_model "$MODEL_ID" \
    --adapter_path "$ADAPTER_PATH" \
    --batch_size "$STAGE2_BS" \
    --max_new_tokens 128

STAGE2_END=$(date +%s.%N)
STAGE2_ELAPSED=$(echo "$STAGE2_END - $STAGE2_START" | bc)

echo "Stage 2 总耗时: ${STAGE2_ELAPSED}s"

# ==========================================
# 汇总延迟报告
# ==========================================
TOTAL_ELAPSED=$(echo "$STAGE1_END - $STAGE1_START" | bc)

STAGE1_LATENCY_FILE="$RESULTS_DIR/stage1_latency.json"
STAGE2_LATENCY_FILE="$RESULTS_DIR/stage2_latency.json"

echo ""
echo "════════════════════════════════════════════════"
echo "  延迟汇总报告"
echo "════════════════════════════════════════════════"

cat > "$TIMING_OUTPUT" << EOF
========================================
EMNLP25 两阶段方法 - 推理延迟报告
========================================
测试时间: $(date '+%Y-%m-%d %H:%M:%S')
测试轨迹数: ${SUBSET:-ALL}

========================================
端到端延迟
========================================
EOF

echo "========================================" >> "$TIMING_OUTPUT"
echo "端到端延迟" >> "$TIMING_OUTPUT"
echo "========================================" >> "$TIMING_OUTPUT"
echo "Stage 1 总耗时: ${STAGE1_ELAPSED}s" | tee -a "$TIMING_OUTPUT"
echo "Stage 2 总耗时: ${STAGE2_ELAPSED}s" | tee -a "$TIMING_OUTPUT"
echo "两阶段总耗时: ${TOTAL_ELAPSED}s" | tee -a "$TIMING_OUTPUT"

# 从 JSON 文件中提取延迟统计
if [ -f "$STAGE1_LATENCY_FILE" ]; then
    echo "" | tee -a "$TIMING_OUTPUT"
    echo "========================================" | tee -a "$TIMING_OUTPUT"
    echo "Stage 1 单步延迟" | tee -a "$TIMING_OUTPUT"
    echo "========================================" | tee -a "$TIMING_OUTPUT"
    python3 -c "
import json
with open('$STAGE1_LATENCY_FILE') as f:
    data = json.load(f)
s = data['summary']
print(f\"测量步数: {s['num_steps_measured']}\")
print(f\"预处理 (均值/中位数): {s['prep_time_mean_s']}s / {s['prep_time_median_s']}s\")
print(f\"模型推理 (均值/中位数): {s['forward_time_mean_s']}s / {s['forward_time_median_s']}s\")
print(f\"单步总耗时 (均值/中位数): {s['total_step_time_mean_s']}s / {s['total_step_time_median_s']}s\")
print(f\"单步总耗时 (标准差): {s['total_step_time_std_s']}s\")
" | tee -a "$TIMING_OUTPUT"
fi

if [ -f "$STAGE2_LATENCY_FILE" ]; then
    echo "" | tee -a "$TIMING_OUTPUT"
    echo "========================================" | tee -a "$TIMING_OUTPUT"
    echo "Stage 2 单轨迹延迟" | tee -a "$TIMING_OUTPUT"
    echo "========================================" | tee -a "$TIMING_OUTPUT"
    python3 -c "
import json
with open('$STAGE2_LATENCY_FILE') as f:
    data = json.load(f)
s = data['summary']
print(f\"测量轨迹数: {s['num_trajectories_measured']}\")
print(f\"预处理 (均值/中位数): {s['prep_time_mean_s']}s / {s['prep_time_median_s']}s\")
print(f\"模型推理 (均值/中位数): {s['forward_time_mean_s']}s / {s['forward_time_median_s']}s\")
print(f\"单轨迹总耗时 (均值/中位数): {s['total_time_mean_s']}s / {s['total_time_median_s']}s\")
print(f\"单轨迹总耗时 (标准差): {s['total_time_std_s']}s\")
" | tee -a "$TIMING_OUTPUT"
fi

# 计算并统计轨迹级别的端到端延迟
echo "" | tee -a "$TIMING_OUTPUT"
echo "========================================" | tee -a "$TIMING_OUTPUT"
echo "端到端延迟 (按轨迹聚合)" | tee -a "$TIMING_OUTPUT"
echo "========================================" | tee -a "$TIMING_OUTPUT"

python3 -c "
import json, statistics, sys

# 加载两个阶段的延迟记录
with open('$STAGE1_LATENCY_FILE') as f:
    s1 = json.load(f)
with open('$STAGE2_LATENCY_FILE') as f:
    s2 = json.load(f)

# 按 trajectory_id 聚合 Stage 1 延迟
s1_by_traj = {}
for r in s1['records']:
    tid = r['trajectory_id']
    if tid not in s1_by_traj:
        s1_by_traj[tid] = 0
    s1_by_traj[tid] += r['total_step_time_s']

# 按 trajectory_id 聚合 Stage 2 延迟
s2_by_traj = {r['trajectory_id']: r['total_time_s'] for r in s2['records']}

# 计算每个轨迹的总延迟
e2e_times = []
common_ids = set(s1_by_traj.keys()) & set(s2_by_traj.keys())
for tid in common_ids:
    total = s1_by_traj[tid] + s2_by_traj[tid]
    e2e_times.append(total)

if e2e_times:
    print(f'匹配轨迹数: {len(e2e_times)}')
    print(f'端到端延迟 (均值): {statistics.mean(e2e_times):.4f}s')
    print(f'端到端延迟 (中位数): {statistics.median(e2e_times):.4f}s')
    print(f'端到端延迟 (标准差): {statistics.stdev(e2e_times) if len(e2e_times) > 1 else 0:.4f}s')
    print(f'端到端延迟 (最小): {min(e2e_times):.4f}s')
    print(f'端到端延迟 (最大): {max(e2e_times):.4f}s')

    # 轨迹平均步数
    avg_steps = sum(s1_by_traj[t] / len(s1['records']) * len(s1['records']) for t in common_ids) / len(common_ids)
    print(f'Stage1 平均每轨迹步数: {statistics.mean([len([r for r in s1[\"records\"] if r[\"trajectory_id\"]==t]) for t in common_ids]):.1f}')
" | tee -a "$TIMING_OUTPUT"

echo ""
echo "════════════════════════════════════════════════"
echo "  基准测试完成！"
echo "  详细报告: $TIMING_OUTPUT"
echo "  Stage1 延迟: $STAGE1_LATENCY_FILE"
echo "  Stage2 延迟: $STAGE2_LATENCY_FILE"
echo "════════════════════════════════════════════════"
