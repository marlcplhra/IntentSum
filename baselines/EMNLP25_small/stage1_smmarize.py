import os
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'
import json
import ast
import argparse
import math
import time
import torch
from pathlib import Path
from PIL import Image, ImageDraw
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from codecarbon import EmissionsTracker

# ==========================================
# 1. 常量与 Prompt 定义
# ==========================================
STAGE_1_PROMPT = """You are evaluating user behavior within a mobile app. Given a screenshot of the app interface and a description of the user's action, your task is to provide a comprehensive summary of the user's intent and the specifics of their interaction.

**Instructions:**

1. **Analyze the Input:**
- Carefully examine the provided screenshot.
- Interpret the user's action, including any additional information provided.

2. **Extract Key Information:**
- Identify all relevant elements on the screen (e.g., buttons, text fields, images).
- Pinpoint the user's specific action (e.g., tap, scroll, input text).
- Note important details like dates, times, locations, quantities, or text content.

3. **Format the Output:**
- **Output a newline-delimited list where each item represents a distinct piece of information.
- **Do not include any explanatory text or labels.** Just the newline-delimited list.
- Example:
User viewed product details for iPhone 14 Pro Max.
User added the product to their shopping cart.
User selected the '256GB' storage option.

**Input:**
-**Screenshot:** <image>
-**Action:** {action_text}

**Note:**
- The action description may include contextual information like text content, direction (e.g., 'swiped left'), app name, or UI element name.
- The screenshot may contain a red bounding box highlighting the interacted element."""

# ==========================================
# 2. 辅助与预处理函数
# ==========================================
def parse_field(value):
    if isinstance(value, str):
        try: 
            return json.loads(value)
        except json.JSONDecodeError:
            try: 
                return ast.literal_eval(value)
            except (ValueError, SyntaxError): 
                return value
    return value

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for single_step in data:
        for x in list(single_step.keys()):
            single_step[x] = parse_field(single_step[x])
    return data

def draw_element_bounding_box(image_path, step_data):
    """
    根据相对坐标，在原图上绘制红色边界框（Rectangle），符合论文红框设定。
    """
    try:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        
        touch_yx = step_data.get("result_touch_yx", [])
        if not touch_yx or len(touch_yx) < 2:
            return image
            
        t_y, t_x = float(touch_yx[0]), float(touch_yx[1])
        abs_y, abs_x = int(t_y * height), int(t_x * width)
        
        ui_positions = step_data.get("ui_positions", [])
        best_box = None
        
        for pos_str in ui_positions:
            if isinstance(pos_str, list) and len(pos_str) == 4:
                ymin, xmin, ymax, xmax = [float(v) for v in pos_str]
                if ymin <= t_y <= ymax and xmin <= t_x <= xmax:
                    best_box = [
                        int(xmin * width), 
                        int(ymin * height), 
                        int(xmax * width), 
                        int(ymax * height)
                    ]
                    break
        
        line_width = max(3, int(min(width, height) * 0.008))
        
        if best_box:
            draw.rectangle(best_box, outline="red", width=line_width)
        else:
            box_size = int(min(width, height) * 0.04)
            draw.rectangle(
                [abs_x - box_size, abs_y - box_size, abs_x + box_size, abs_y + box_size],
                outline="red", width=line_width
            )
        return image
    except Exception as e:
        return None

# ==========================================
# 3. 模型推理核心逻辑
# ==========================================
def generate_summary_batch(batch_messages, model, processor, max_new_tokens=256):
    texts = [processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) for msg in batch_messages]
    image_inputs, video_inputs = process_vision_info(batch_messages)

    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    t0 = time.time()
    with torch.no_grad():
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    forward_time = time.time() - t0

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_texts = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_texts, forward_time

# ==========================================
# 4. 主干流程 (支持实时落盘 & 断点续传)
# ==========================================
def main(args):
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"🚀 初始化模型: {args.model_id}")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_id, 
        torch_dtype=torch.bfloat16, 
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(args.model_id)
    print("✅ 模型加载完毕，开始推理 + 能耗测量")

    # CodeCarbon 追踪 Stage 1 推理能耗（7B 视觉编码器处理截图）
    output_dir = os.path.dirname(output_path) or "."
    tracker = EmissionsTracker(
        project_name="Qwen2VL_7B_Stage1",
        output_dir=output_dir,
        output_file="emissions_qwen2vl_7b_stage1.csv",
    )
    tracker.start()

    # 延迟统计
    latency_records = []
    latency_output_path = os.path.join(output_dir, "stage1_latency.json")

    root_path = Path(args.dataset_root)
    sub_dirs = ['general', 'google_apps', 'install', 'single', 'web_shopping']

    results = []
    processed_traj_ids = set()

    # --- 1. 断点续传逻辑 ---
    if output_path.exists():
        try:
            with open(output_path, "r", encoding="utf-8") as f:
                results = json.load(f)
                processed_traj_ids = {item["trajectory_id"] for item in results}
                print(f"📦 断点续传: 已加载 {len(processed_traj_ids)} 条历史记录。")
        except json.JSONDecodeError:
            print("⚠️ 警告：输出文件格式损坏，将覆盖原文件重新开始。")
            results = []

    # --- 2. 扫描待处理轨迹 ---
    print("🔍 正在扫描数据集目录...")
    all_traj_dirs = []
    for sub in sub_dirs:
        sub_dir_path = root_path / sub
        if not sub_dir_path.exists(): continue
        for traj_dir in sub_dir_path.iterdir():
            if traj_dir.is_dir() and traj_dir.name not in processed_traj_ids:
                all_traj_dirs.append(traj_dir)
                
    if args.subset:
        all_traj_dirs = all_traj_dirs[:args.subset]
        
    print(f"🎯 待处理新轨迹总数: {len(all_traj_dirs)}")

    # --- 3. 逐条轨迹处理 (带进度条) ---
    pbar = tqdm(all_traj_dirs, desc="处理进度", unit="traj")
    for traj_dir in pbar:
        traj_id = traj_dir.name
        
        json_files = list(traj_dir.glob("*.json"))
        if not json_files: continue
        
        try:
            steps_data = load_json(json_files[0])
        except Exception:
            continue
            
        if not steps_data: continue
        gold_intent = steps_data[0].get("instruction", "")
        
        # 用于暂存当前轨迹生成的所有 summary
        trajectory_summaries = []
        batch_payloads = [] 
        
        # --- 遍历当前轨迹内的每个步骤 ---
        for step_idx, step in enumerate(steps_data):
            step_start = time.time()
            img_path = traj_dir / f"{traj_id}_{step_idx}.png"
            if not img_path.exists(): continue
            
            action_text = step.get("result_action_text", "Unknown action")
            current_img = draw_element_bounding_box(img_path, step)
            if current_img is None: continue
            
            content_list = []
            
            # 加入 I_{i-1}
            if step_idx > 0:
                prev_img_path = traj_dir / f"{traj_id}_{step_idx-1}.png"
                if prev_img_path.exists():
                    prev_img = draw_element_bounding_box(prev_img_path, steps_data[step_idx-1])
                    if prev_img:
                        prev_action = steps_data[step_idx-1].get("result_action_text", "")
                        content_list.append({"type": "text", "text": f"Previous Action: {prev_action}"})
                        content_list.append({"type": "image", "image": prev_img})
            
            # 加入 I_i (当前步)
            prompt_text = STAGE_1_PROMPT.format(action_text=action_text)
            content_list.append({"type": "text", "text": "Current Step:"})
            content_list.append({"type": "image", "image": current_img})
            content_list.append({"type": "text", "text": prompt_text})
            
            # 加入 I_{i+1}
            if step_idx < len(steps_data) - 1:
                next_img_path = traj_dir / f"{traj_id}_{step_idx+1}.png"
                if next_img_path.exists():
                    next_img = draw_element_bounding_box(next_img_path, steps_data[step_idx+1])
                    if next_img:
                        next_action = steps_data[step_idx+1].get("result_action_text", "")
                        content_list.append({"type": "text", "text": f"Next Action: {next_action}"})
                        content_list.append({"type": "image", "image": next_img})

            messages = [{"role": "user", "content": content_list}]

            prep_time = time.time() - step_start

            batch_payloads.append({
                "step_idx": step_idx,
                "messages": messages,
                "prep_time": prep_time
            })
            
            # 当 Batch 满时，触发推理
            if len(batch_payloads) >= args.batch_size:
                batch_messages = [p["messages"] for p in batch_payloads]
                output_texts, forward_time = generate_summary_batch(batch_messages, model, processor, args.max_new_tokens)

                per_item_time = forward_time / len(batch_payloads)
                for p, out_text in zip(batch_payloads, output_texts):
                    latency_records.append({
                        "trajectory_id": traj_id,
                        "step_id": p["step_idx"],
                        "prep_time_s": p["prep_time"],
                        "forward_time_s": per_item_time,
                        "total_step_time_s": p["prep_time"] + per_item_time
                    })
                    trajectory_summaries.append({
                        "step_id": p["step_idx"],
                        "summary": out_text
                    })
                batch_payloads.clear() 

        # --- 轨迹结束，处理凑不满一个 Batch 的残余步骤 ---
        if len(batch_payloads) > 0:
            batch_messages = [p["messages"] for p in batch_payloads]
            output_texts, forward_time = generate_summary_batch(batch_messages, model, processor, args.max_new_tokens)
            per_item_time = forward_time / len(batch_payloads)
            for p, out_text in zip(batch_payloads, output_texts):
                latency_records.append({
                    "trajectory_id": traj_id,
                    "step_id": p["step_idx"],
                    "prep_time_s": p["prep_time"],
                    "forward_time_s": per_item_time,
                    "total_step_time_s": p["prep_time"] + per_item_time
                })
                trajectory_summaries.append({
                    "step_id": p["step_idx"],
                    "summary": out_text
                })
            batch_payloads.clear()

        # --- 4. 实时保存逻辑 ---
        # 按 step_id 排序，保证顺序正确
        trajectory_summaries.sort(key=lambda x: x["step_id"])
        
        # 将当前轨迹拼装好，加到大结果集里
        results.append({
            "trajectory_id": traj_id,
            "gold_intent": gold_intent,
            "step_summaries": trajectory_summaries
        })
        
        # 【关键】马上写入文件！即便程序下一秒被 kill，这条数据也保住了。
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
            
    tracker.stop()
    emissions_csv = os.path.join(output_dir, "emissions_qwen2vl_7b_stage1.csv")

    import csv as _csv
    CHINA_CARBON_INTENSITY = 474
    kwh = 0.0
    with open(emissions_csv, 'r') as f:
        rows = list(_csv.DictReader(f))
        if rows:
            kwh = float(rows[-1].get("energy_consumed", 0))
    emissions_corrected = kwh * CHINA_CARBON_INTENSITY / 1000

    total_steps = sum(len(item["step_summaries"]) for item in results)
    co2_per_1k = emissions_corrected * 1000 / total_steps * 1000 if total_steps > 0 else None

    # 延迟统计
    if latency_records:
        prep_times = [r["prep_time_s"] for r in latency_records]
        forward_times = [r["forward_time_s"] for r in latency_records]
        total_times = [r["total_step_time_s"] for r in latency_records]
        import statistics
        latency_summary = {
            "num_steps_measured": len(latency_records),
            "prep_time_mean_s": round(statistics.mean(prep_times), 4),
            "prep_time_median_s": round(statistics.median(prep_times), 4),
            "prep_time_std_s": round(statistics.stdev(prep_times) if len(prep_times) > 1 else 0, 4),
            "forward_time_mean_s": round(statistics.mean(forward_times), 4),
            "forward_time_median_s": round(statistics.median(forward_times), 4),
            "forward_time_std_s": round(statistics.stdev(forward_times) if len(forward_times) > 1 else 0, 4),
            "total_step_time_mean_s": round(statistics.mean(total_times), 4),
            "total_step_time_median_s": round(statistics.median(total_times), 4),
            "total_step_time_std_s": round(statistics.stdev(total_times) if len(total_times) > 1 else 0, 4),
        }
        with open(latency_output_path, "w", encoding="utf-8") as f:
            json.dump({"summary": latency_summary, "records": latency_records}, f, ensure_ascii=False, indent=2)

        print(f"\n⏱️ ===== Stage 1 延迟统计 =====")
        print(f"📊 测量步数: {latency_summary['num_steps_measured']}")
        print(f"🖼️  预处理平均耗时: {latency_summary['prep_time_mean_s']} s/step")
        print(f"🚀 模型推理平均耗时: {latency_summary['forward_time_mean_s']} s/step")
        print(f"⏱️  单步总耗时 (均值): {latency_summary['total_step_time_mean_s']} s/step")
        print(f"⏱️  单步总耗时 (中位数): {latency_summary['total_step_time_median_s']} s/step")
        print(f"📁 延迟详情已保存: {latency_output_path}")

    print(f"\n⚡ Stage 1 实测总用电: {kwh:.6f} kWh")
    print(f"⚡ 碳排放 (中国电网 {CHINA_CARBON_INTENSITY} gCO₂/kWh): {emissions_corrected*1000:.4f} g CO₂eq")
    print(f"📊 总 step 数: {total_steps}")
    if co2_per_1k is not None:
        print(f"📊 归一化能耗: {co2_per_1k:.2f} g CO₂eq / 1000 steps")

    summary = {
        "stage": 1,
        "description": "7B 视觉编码器处理截图，每个 step 推理 3 张图像",
        "total_energy_kwh": round(kwh, 8),
        "corrected_emissions_kg_co2eq": round(emissions_corrected, 10),
        "corrected_emissions_g_co2eq": round(emissions_corrected * 1000, 4),
        "carbon_intensity_used_g_per_kwh": CHINA_CARBON_INTENSITY,
        "num_trajectories": len(results),
        "num_steps": total_steps,
        "per_1k_steps_g_co2eq": round(co2_per_1k, 2) if co2_per_1k is not None else None,
        "model_id": args.model_id,
        "dataset_root": args.dataset_root,
        "output_file": args.output_file,
    }
    if latency_records:
        summary["latency"] = latency_summary
    summary_path = os.path.join(output_dir, "emissions_summary_qwen2vl_7b_stage1.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"📁 能耗摘要已保存: {summary_path}")

    print(f"🎉 全部运行结束！结果保存在: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1: Interaction Summarization")
    parser.add_argument("--dataset_root", type=str, default="/data/zhanyirui/gui/android_in_the_zoo/train")
    parser.add_argument("--output_file", type=str, default="./results/stage1_results.json")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4, help="并发推理的图片数量")
    parser.add_argument("--subset", type=int, default=None, help="仅抽取前 N 条轨迹做测试")
    
    args = parser.parse_args()

    # 1. 提取 dataset_root 的最后一部分文件夹名 (例如 "train")
    dataset_name = os.path.basename(os.path.normpath(args.dataset_root))
    # 2. 将 output_file 拆分为“无后缀路径”和“后缀名”
    # 例如 "./results/stage1_results.json" 变成 ("./results/stage1_results", ".json")
    base_name, ext = os.path.splitext(args.output_file)
    # 3. 重新拼装：基础路径 + "_" + 数据集名 + 后缀
    args.output_file = f"{base_name}_{dataset_name}{ext}"

    main(args)