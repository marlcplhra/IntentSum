import os
import json
import argparse
import time
import statistics
import torch
from tqdm import tqdm
from pathlib import Path
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from codecarbon import EmissionsTracker

# ==========================================
# 1. 论文 Stage 2 的 System Prompt
# ==========================================
STAGE_2_SYSTEM_PROMPT = """You are given a summarized user journey, consisting of screen summaries that describe what the user saw on each screen and what they did. Your task is to analyze this journey and infer the user's intent.

Your output should be a concise description of the user's intent that includes:
1. **The user's primary goal:** What were they ultimately trying to achieve?
2. **All apps involved:** List every app used in the journey.
3. **Key actions:** Highlight specific actions within the summaries that reveal the intent (e.g., search queries, filter selections, options chosen). Avoid reporting purely navigational actions.

**Important Considerations:**
* **Complex Intents:** Longer journeys may involve evolving or multiple intents. Strive to identify the most plausible explanation for the user's actions, even if their initial goal shifted.
* **Conciseness:** Aim for 2-3 sentences that capture the essence of the intent.
* **Output Format:** "AppName; Intent description"

Your response should contain nothing but the output in the specified format. Do not add any additional text or explanations.

**Important: ALL information should be extracted from the summaries. Do NOT introduce any new information.**"""


# ==========================================
# 2. 推理核心逻辑
# ==========================================
def predict_intent_batch(model, processor, batch_summaries, max_new_tokens):
    """
    批量执行推理
    """
    messages_batch = []
    for summary in batch_summaries:
        messages_batch.append([
            {"role": "system", "content": STAGE_2_SYSTEM_PROMPT},
            {"role": "user", "content": summary}
        ])
    
    # 格式化所有 prompt
    texts = [
        processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) 
        for msg in messages_batch
    ]
    
    # ⚠️ 批量生成必须左侧填充 (Left Padding)
    processor.tokenizer.padding_side = 'left'
    
    # 只需要文本输入
    inputs = processor(
        text=texts,
        padding=True,
        return_tensors="pt"
    ).to(model.device)
    
    t0 = time.time()
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,    # 低温解码，保证格式一致性
            do_sample=False     # 贪婪搜索，保证确定性
        )
    forward_time = time.time() - t0

    # 截断输入，只保留生成的答案
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    output_texts = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    return [text.strip() for text in output_texts], forward_time


# ==========================================
# 3. 主干流程 (带断点续传与实时保存)
# ==========================================
def main(args):
    # --- 1. 初始化保存路径 ---
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    results = []
    processed_ids = set()
    
    # 断点续传逻辑
    if output_path.exists():
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                results = json.load(f)
                processed_ids = {item["trajectory_id"] for item in results}
                print(f"📦 断点续传: 已加载 {len(processed_ids)} 条历史推理记录。")
        except json.JSONDecodeError:
            print("⚠️ 警告：输出文件格式损坏，将覆盖原文件重新开始。")
            results = []

    # --- 2. 加载数据 ---
    print(f"📂 正在读取第一阶段结果: {args.input_file}")
    with open(args.input_file, "r", encoding="utf-8") as f:
        all_data = json.load(f)
        
    # 过滤出还没处理的数据
    pending_data = [item for item in all_data if item["trajectory_id"] not in processed_ids]
    
    if args.subset:
        pending_data = pending_data[:args.subset]
        
    print(f"🎯 待推理数据总数: {len(pending_data)}")
    if len(pending_data) == 0:
        print("🎉 所有数据已推理完成！")
        return

    # --- 3. 加载模型 ---
    print(f"⏳ 正在加载底座模型: {args.base_model}")
    # 这里从 adapter 路径加载 processor 以防包含你刚才对齐好的 special tokens
    processor = AutoProcessor.from_pretrained(args.adapter_path) 
    
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    
    print(f"🔌 正在挂载微调权重 (LoRA): {args.adapter_path}")
    model = PeftModel.from_pretrained(base_model, args.adapter_path)
    model.eval()
    print("✅ 模型加载完毕，准备起飞！")

    # --- 4. 批量推理 + 能耗测量 ---
    output_dir = os.path.dirname(output_path) or "."
    tracker = EmissionsTracker(
        project_name="Qwen2VL_7B_Inference",
        output_dir=output_dir,
        output_file="emissions_qwen2vl_7b.csv",
    )
    tracker.start()

    # 延迟统计
    latency_records = []
    latency_output_path = os.path.join(output_dir, "stage2_latency.json")

    batch_payloads = []

    pbar = tqdm(total=len(pending_data), desc="推理进度", unit="traj")

    for item in pending_data:
        prep_start = time.time()
        traj_id = item["trajectory_id"]
        gold_intent = item.get("gold_intent", "")

        # 将属于这一条轨迹的所有 step_summaries 拼起来
        step_summaries = item.get("step_summaries", [])
        step_summaries.sort(key=lambda x: x["step_id"])

        combined_summaries = ""
        for s in step_summaries:
            combined_summaries += f"Step {s['step_id']}:\n{s['summary']}\n\n"

        combined_summaries = combined_summaries.strip()
        prep_time = time.time() - prep_start

        # 送入队列
        batch_payloads.append({
            "trajectory_id": traj_id,
            "gold_intent": gold_intent,
            "summary_text": combined_summaries,
            "prep_time": prep_time
        })

        # --- 触发 Batch 推理 ---
        if len(batch_payloads) >= args.batch_size:
            batch_texts = [p["summary_text"] for p in batch_payloads]
            predictions, forward_time = predict_intent_batch(model, processor, batch_texts, args.max_new_tokens)

            per_item_forward = forward_time / len(batch_payloads)
            # 组装结果并存入大列表
            for p, pred in zip(batch_payloads, predictions):
                latency_records.append({
                    "trajectory_id": p["trajectory_id"],
                    "prep_time_s": p["prep_time"],
                    "forward_time_s": per_item_forward,
                    "total_time_s": p["prep_time"] + per_item_forward
                })
                results.append({
                    "trajectory_id": p["trajectory_id"],
                    "gold_intent": p["gold_intent"],
                    "predicted_intent": pred
                })

            # 实时落盘
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=4, ensure_ascii=False)

            pbar.update(len(batch_payloads))
            batch_payloads.clear()

    # --- 5. 处理结尾不满一个 Batch 的数据 ---
    if len(batch_payloads) > 0:
        batch_texts = [p["summary_text"] for p in batch_payloads]
        predictions, forward_time = predict_intent_batch(model, processor, batch_texts, args.max_new_tokens)

        per_item_forward = forward_time / len(batch_payloads)
        for p, pred in zip(batch_payloads, predictions):
            latency_records.append({
                "trajectory_id": p["trajectory_id"],
                "prep_time_s": p["prep_time"],
                "forward_time_s": per_item_forward,
                "total_time_s": p["prep_time"] + per_item_forward
            })
            results.append({
                "trajectory_id": p["trajectory_id"],
                "gold_intent": p["gold_intent"],
                "predicted_intent": pred
            })

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)

        pbar.update(len(batch_payloads))
        batch_payloads.clear()

    pbar.close()

    tracker.stop()

    # 延迟统计
    if latency_records:
        prep_times = [r["prep_time_s"] for r in latency_records]
        forward_times = [r["forward_time_s"] for r in latency_records]
        total_times = [r["total_time_s"] for r in latency_records]
        latency_summary = {
            "num_trajectories_measured": len(latency_records),
            "prep_time_mean_s": round(statistics.mean(prep_times), 4),
            "prep_time_median_s": round(statistics.median(prep_times), 4),
            "prep_time_std_s": round(statistics.stdev(prep_times) if len(prep_times) > 1 else 0, 4),
            "forward_time_mean_s": round(statistics.mean(forward_times), 4),
            "forward_time_median_s": round(statistics.median(forward_times), 4),
            "forward_time_std_s": round(statistics.stdev(forward_times) if len(forward_times) > 1 else 0, 4),
            "total_time_mean_s": round(statistics.mean(total_times), 4),
            "total_time_median_s": round(statistics.median(total_times), 4),
            "total_time_std_s": round(statistics.stdev(total_times) if len(total_times) > 1 else 0, 4),
        }
        with open(latency_output_path, "w", encoding="utf-8") as f:
            json.dump({"summary": latency_summary, "records": latency_records}, f, ensure_ascii=False, indent=2)

        print(f"\n⏱️ ===== Stage 2 延迟统计 =====")
        print(f"📊 测量轨迹数: {latency_summary['num_trajectories_measured']}")
        print(f"📝 预处理平均耗时: {latency_summary['prep_time_mean_s']} s/traj")
        print(f"🚀 模型推理平均耗时: {latency_summary['forward_time_mean_s']} s/traj")
        print(f"⏱️  单轨迹总耗时 (均值): {latency_summary['total_time_mean_s']} s/traj")
        print(f"⏱️  单轨迹总耗时 (中位数): {latency_summary['total_time_median_s']} s/traj")
        print(f"📁 延迟详情已保存: {latency_output_path}")
    emissions_csv = os.path.join(output_dir, "emissions_qwen2vl_7b.csv")

    import csv as _csv
    CHINA_CARBON_INTENSITY = 474
    kwh = 0.0
    with open(emissions_csv, 'r') as f:
        rows = list(_csv.DictReader(f))
        if rows:
            kwh = float(rows[-1].get("energy_consumed", 0))
    emissions_corrected = kwh * CHINA_CARBON_INTENSITY / 1000

    print(f"\n⚡ 实测总用电: {kwh:.6f} kWh")
    print(f"⚡ 碳排放 (中国电网 {CHINA_CARBON_INTENSITY} gCO₂/kWh): {emissions_corrected*1000:.4f} g CO₂eq")

    num_inferences = len(results)
    co2_per_1k = emissions_corrected * 1000 / num_inferences * 1000 if num_inferences > 0 else None
    if co2_per_1k is not None:
        print(f"📊 推理样本数: {num_inferences}")
        print(f"📊 归一化能耗: {co2_per_1k:.2f} g CO₂eq / 1000 inferences")

    summary = {
        "total_energy_kwh": round(kwh, 8),
        "corrected_emissions_kg_co2eq": round(emissions_corrected, 10),
        "corrected_emissions_g_co2eq": round(emissions_corrected * 1000, 4),
        "carbon_intensity_used_g_per_kwh": CHINA_CARBON_INTENSITY,
        "num_inferences": num_inferences,
        "per_1k_inferences_g_co2eq": round(co2_per_1k, 2) if co2_per_1k is not None else None,
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "input_file": args.input_file,
        "output_file": args.output_file,
    }
    if latency_records:
        summary["latency"] = latency_summary
    summary_path = os.path.join(output_dir, "emissions_summary_qwen2vl_7b.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"📁 能耗摘要已保存: {summary_path}")

    print(f"🎉 全部推理结束！结果保存在: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2: Inference Finetuned Model")
    
    # 路径参数
    parser.add_argument("--input_file", type=str, default="./results/stage1_results.json", help="第一阶段提取出的包含 summary 的 JSON 文件")
    parser.add_argument("--output_file", type=str, default="./results/stage2_predictions.json", help="最终预测结果保存路径")
    parser.add_argument("--base_model", type=str, default="/data/zhanyirui/LLM/Qwen2-VL-7B-Instruct", help="底座模型 ID")
    parser.add_argument("--adapter_path", type=str, default="./qwen2-stage2-intent-final", help="微调保存的 LoRA 权重路径")
    
    # 推理参数
    parser.add_argument("--batch_size", type=int, default=8, help="Batch Size (根据显存调整，纯文本通常可以设大)")
    parser.add_argument("--max_new_tokens", type=int, default=128, help="意图生成的最大长度")
    parser.add_argument("--subset", type=int, default=None, help="仅抽取前 N 条进行测试")
    
    args = parser.parse_args()
    main(args)