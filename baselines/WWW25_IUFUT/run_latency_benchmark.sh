#!/bin/bash
# ============================================================
# 延迟基准测试脚本 - WWW25 IUFUT (GPT-4 多模态基线)
# 对 GPT-4 Vision API 方法进行推理延迟测量
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ==========================================
# 可配置参数
# ==========================================

# 数据集: aitw 或 androidcontrol
DATASET="${DATASET:-aitw}"

# 采样数 (轨迹数，设为小值用于快速测试)
NUM_SAMPLES="${NUM_SAMPLES:-20}"

# 随机种子
SEED="${SEED:-42}"

# 结果输出目录
RESULTS_DIR="./latency_benchmark_results"

# ==========================================
# 环境准备
# ==========================================
echo "================================================"
echo "  WWW25 IUFUT GPT-4 多模态基线 - 推理延迟测试"
echo "================================================"
echo "测试时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "数据集: $DATASET"
echo "采样数: $NUM_SAMPLES"
echo "================================================"

mkdir -p "$RESULTS_DIR"

if [ "$DATASET" = "aitw" ]; then
    OUTPUT_FILE="$RESULTS_DIR/gpt4_predictions_aitw.json"
elif [ "$DATASET" = "androidcontrol" ]; then
    OUTPUT_FILE="$RESULTS_DIR/gpt4_predictions_androidcontrol.json"
else
    echo "未知数据集: $DATASET, 可选: aitw, androidcontrol"
    exit 1
fi

TIMING_OUTPUT="$RESULTS_DIR/timing_report.txt"

# ==========================================
# 运行推理 + 延迟测量
# ==========================================
echo ""
echo "════════════════════════════════════════════════"
echo "  GPT-4 多模态基线推理"
echo "════════════════════════════════════════════════"
echo ""

START_TIME=$(date +%s.%N)

python run.py \
    --dataset "$DATASET" \
    --output "$OUTPUT_FILE" \
    --num_samples "$NUM_SAMPLES" \
    --seed "$SEED"

END_TIME=$(date +%s.%N)
TOTAL_ELAPSED=$(echo "$END_TIME - $START_TIME" | bc)

echo ""
echo "总耗时: ${TOTAL_ELAPSED}s"

# ==========================================
# 汇总延迟报告
# ==========================================
LATENCY_FILE="$(dirname "$OUTPUT_FILE")/latency.json"

echo ""
echo "════════════════════════════════════════════════"
echo "  延迟汇总报告"
echo "════════════════════════════════════════════════"

cat > "$TIMING_OUTPUT" << EOF
========================================
WWW25 IUFUT GPT-4 多模态基线 - 推理延迟报告
========================================
测试时间: $(date '+%Y-%m-%d %H:%M:%S')
数据集: $DATASET
采样数: $NUM_SAMPLES
模型: gpt-4-turbo (API)
========================================
端到端总耗时: ${TOTAL_ELAPSED}s
========================================
EOF

echo "========================================" | tee -a "$TIMING_OUTPUT"
echo "端到端总耗时: ${TOTAL_ELAPSED}s" | tee -a "$TIMING_OUTPUT"

if [ -f "$LATENCY_FILE" ]; then
    echo "" | tee -a "$TIMING_OUTPUT"
    echo "========================================" | tee -a "$TIMING_OUTPUT"
    echo "单轨迹延迟详情" | tee -a "$TIMING_OUTPUT"
    echo "========================================" | tee -a "$TIMING_OUTPUT"

    python3 -c "
import json, statistics
with open('$LATENCY_FILE') as f:
    data = json.load(f)
s = data['summary']
print(f\"测量轨迹数: {s['num_trajectories_measured']}\")
print(f\"平均每轨迹步数: {s['avg_steps_per_traj']}\")
print()
print(f\"--- 预处理 (图像标注+Base64编码) ---\")
print(f\"均值: {s['prep_time_mean_s']}s, 中位数: {s['prep_time_median_s']}s, 标准差: {s['prep_time_std_s']}s\")
print()
print(f\"--- API 调用延迟 (含网络往返) ---\")
print(f\"均值: {s['api_time_mean_s']}s, 中位数: {s['api_time_median_s']}s, 标准差: {s['api_time_std_s']}s\")
print()
print(f\"--- 单轨迹总耗时 ---\")
print(f\"均值: {s['total_time_mean_s']}s, 中位数: {s['total_time_median_s']}s, 标准差: {s['total_time_std_s']}s\")

# 计算吞吐量 (轨迹/秒)
if s['total_time_mean_s'] > 0:
    throughput = 1.0 / s['total_time_mean_s']
    print(f\"\\n吞吐量: {throughput:.4f} 轨迹/秒\")

# 分析 API 占比
if len(data['records']) > 0:
    api_ratios = [r['api_time_s'] / r['total_time_s'] for r in data['records'] if r['total_time_s'] > 0]
    print(f\"API 调用占比 (均值): {statistics.mean(api_ratios)*100:.1f}%\")
    print(f\"预处理占比 (均值): {(1-statistics.mean(api_ratios))*100:.1f}%\")
" | tee -a "$TIMING_OUTPUT"

    echo ""
fi

echo ""
echo "════════════════════════════════════════════════"
echo "  基准测试完成！"
echo "  详细报告: $TIMING_OUTPUT"
echo "  延迟详情: $LATENCY_FILE"
echo "════════════════════════════════════════════════"
