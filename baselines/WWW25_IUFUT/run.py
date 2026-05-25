import os
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'
import json
import ast
import math
import random
import argparse
import time
import statistics
import base64
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw
from openai import OpenAI
from tqdm import tqdm
from codecarbon import EmissionsTracker

# ==========================================
# 1. 基础配置
# ==========================================
API_KEY = "sk-2w7rgyhWBmzeFR5y9bB3Ba707a1344BeA894359c4f3f0414"
BASE_URL = "https://api.gpt.ge/v1"
# MODEL_NAME = "gpt-4-turbo-2024-04-09"
MODEL_NAME = "gpt-4-turbo"
TEMPERATURE = 0.6

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

SYSTEM_PROMPT = """Input Structure:
You will receive a series of screenshots and actions representing a user's interactions on an application. Each item contains an action performed by the user and a screenshot depicting the state of the website before action execution.

AitW Section
User actions are indicated by blue symbols within the screenshot, marked by a plus sign (+) for tapping and an arrow for scrolling.

Your Task:
Analyze the input sequence to deduce the user's underlying objective that prompted these actions. Utilize the screenshots to gain insights into the user's intentions, focusing on elements highlighted or implicated by the actions.

General Guidelines:
1. Imperative Format: Sentences must be structured in the imperative form, directly issuing commands without stating the subject performing the action.
2. Action-Oriented: Begin the sentence with the verb that denotes the action to be taken, ensuring that it directly addresses the desired outcome.
3. Specificity and Detailed: Include all pertinent details necessary to complete the action without overloading the sentence with unnecessary information.
4. Clarity and Conciseness: Aim for straightforwardness and brevity, avoiding any ambiguity. The instruction should be easily understandable at a glance, making it actionable without requiring further clarification.
5. Ignore advertisements, pop-ups, and default dialogs (e.g., "Accept cookies," "Take me to Gmail").
6. Do not specify the app/website or platform.

Output Format:
Please output a JSON object containing EXACTLY these two keys:
"step-by-step description": "Provide a numbered list where each entry corresponds directly to a specific screenshot, detailing the user's actions and the visual context provided by the screenshots.",
"concise task": "Summarize the user's overall goal that motivated the sequence of actions based on the step by step description."
"""

# ==========================================
# 2. JSON 解析逻辑
# ==========================================
def parse_field(value):
    if isinstance(value, str):
        try: return json.loads(value)
        except json.JSONDecodeError:
            try: return ast.literal_eval(value)
            except (ValueError, SyntaxError): return value
    return value

def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for single_step in data:
        for x in list(single_step.keys()):
            single_step[x] = parse_field(single_step[x])
    return data

ACTION_MAP = {
    1: "TAP", 2: "SCROLL/SWIPE", 3: "TAP", 4: "TYPE",
    5: "PRESS_BACK", 6: "PRESS_HOME", 7: "PRESS_ENTER", 10: "TASK_COMPLETE"
}

# ==========================================
# 3. 图像绘制与 Base64 处理
# ==========================================

# AndroidControl action types: click, scroll, open_app, wait, input_text
ANDROID_CONTROL_ACTION_NAMES = {"click", "scroll", "open_app", "wait", "input_text"}


def draw_action_and_encode_aitw(image_path, step_data):
    """AitW dataset: integer action type + normalized coordinates."""
    try:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size

        action_int = int(step_data.get("result_action_type", 0))
        action_name = ACTION_MAP.get(action_int, "UNKNOWN")
        touch_yx = step_data.get("result_touch_yx", [])
        lift_yx = step_data.get("result_lift_yx", [])

        color = "blue"

        base_scale = min(width, height)
        line_width = max(3, int(base_scale * 0.008))

        if action_name in ["TAP", "TYPE"] and len(touch_yx) >= 2:
            if float(touch_yx[0]) >= 0 and float(touch_yx[1]) >= 0:
                y, x = float(touch_yx[0]), float(touch_yx[1])
                abs_x, abs_y = int(x * width), int(y * height)
                size = int(base_scale * 0.025)

                draw.line([(abs_x - size, abs_y), (abs_x + size, abs_y)], fill=color, width=line_width)
                draw.line([(abs_x, abs_y - size), (abs_x, abs_y + size)], fill=color, width=line_width)

        elif action_name == "SCROLL/SWIPE" and len(touch_yx) >= 2 and len(lift_yx) >= 2:
            if float(touch_yx[0]) >= 0 and float(touch_yx[1]) >= 0:
                start_y, start_x = float(touch_yx[0]), float(touch_yx[1])
                end_y, end_x = float(lift_yx[0]), float(lift_yx[1])

                sx, sy = int(start_x * width), int(start_y * height)
                ex, ey = int(end_x * width), int(end_y * height)

                draw.line([(sx, sy), (ex, ey)], fill=color, width=line_width)

                angle = math.atan2(ey - sy, ex - sx)
                arrow_angle = math.pi / 6
                arrow_size = int(base_scale * 0.04)

                lw_x = ex - arrow_size * math.cos(angle - arrow_angle)
                lw_y = ey - arrow_size * math.sin(angle - arrow_angle)
                rw_x = ex - arrow_size * math.cos(angle + arrow_angle)
                rw_y = ey - arrow_size * math.sin(angle + arrow_angle)

                draw.line([(ex, ey), (lw_x, lw_y)], fill=color, width=line_width)
                draw.line([(ex, ey), (rw_x, rw_y)], fill=color, width=line_width)

        buffered = BytesIO()
        image.save(buffered, format="JPEG", quality=85)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

    except Exception as e:
        print(f"图像处理出错 {image_path}: {e}")
        return None


def draw_action_and_encode_android_control(image_path, step_data):
    """AndroidControl dataset: string action type + pixel coordinates."""
    try:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size

        action_type = step_data.get("action_type", "")
        action_x = step_data.get("action_x")
        action_y = step_data.get("action_y")

        color = "blue"
        base_scale = min(width, height)
        line_width = max(3, int(base_scale * 0.008))

        if action_type == "click" and action_x is not None and action_y is not None:
            size = int(base_scale * 0.025)
            draw.line([(action_x - size, action_y), (action_x + size, action_y)], fill=color, width=line_width)
            draw.line([(action_x, action_y - size), (action_x, action_y + size)], fill=color, width=line_width)

        elif action_type == "scroll":
            # AndroidControl: only has start point (action_x, action_y), draw a downward/upward arrow
            if action_x is not None and action_y is not None:
                scroll_offset = int(base_scale * 0.15)
                sx, sy = action_x, action_y
                ex, ey = sx, sy + scroll_offset

                draw.line([(sx, sy), (ex, ey)], fill=color, width=line_width)

                angle = math.atan2(ey - sy, ex - sx)
                arrow_angle = math.pi / 6
                arrow_size = int(base_scale * 0.04)

                lw_x = ex - arrow_size * math.cos(angle - arrow_angle)
                lw_y = ey - arrow_size * math.sin(angle - arrow_angle)
                rw_x = ex - arrow_size * math.cos(angle + arrow_angle)
                rw_y = ey - arrow_size * math.sin(angle + arrow_angle)

                draw.line([(ex, ey), (lw_x, lw_y)], fill=color, width=line_width)
                draw.line([(ex, ey), (rw_x, rw_y)], fill=color, width=line_width)

        # open_app, wait, input_text: no position to draw

        buffered = BytesIO()
        image.save(buffered, format="JPEG", quality=85)
        return base64.b64encode(buffered.getvalue()).decode('utf-8')

    except Exception as e:
        print(f"图像处理出错 {image_path}: {e}")
        return None

# ==========================================
# 4. 主流程: 遍历数据集并调用 GPT-4
# ==========================================
def run_baseline_eval_aitw(dataset_root, output_file, num_samples=500, seed=42):
    """AitW dataset: test/{category}/{traj_id}/  structure."""
    root_path = Path(dataset_root)
    sub_dirs = ['general', 'google_apps', 'install', 'single', 'web_shopping']

    results = []
    processed_traj_ids = set()
    latency_records = []

    # --- 收集所有轨迹并随机采样 ---
    all_trajs = []
    for sub in sub_dirs:
        sub_dir_path = root_path / sub
        if not sub_dir_path.exists():
            continue
        for traj_dir in sub_dir_path.iterdir():
            if traj_dir.is_dir():
                all_trajs.append(traj_dir)

    # 随机采样
    random.seed(seed)
    sampled_trajs = random.sample(all_trajs, min(num_samples, len(all_trajs)))
    sampled_ids = {t.name for t in sampled_trajs}
    print(f"从 {len(all_trajs)} 条轨迹中随机采样 {len(sampled_trajs)} 条 (seed={seed})")

    # --- 断点续传逻辑 ---
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                results = json.load(f)
                processed_traj_ids = {item["trajectory_id"] for item in results}
                print(f"已检测到已有输出文件，已加载 {len(processed_traj_ids)} 条历史记录，开始断点续传...")
        except json.JSONDecodeError:
            print("警告：已存在的输出文件格式损坏，将从头开始运行，并覆盖原文件。")
            results = []

    pending_trajs = [t for t in sampled_trajs if t.name not in processed_traj_ids]
    print(f"采样 {len(sampled_trajs)} 条，已完成 {len(processed_traj_ids)}，待处理 {len(pending_trajs)}")

    for traj_dir in tqdm(pending_trajs, desc="AitW"):
        traj_id = traj_dir.name

        json_files = list(traj_dir.glob("*.json"))
        if not json_files:
            continue

        try:
            steps_data = load_json(json_files[0])
        except Exception:
            continue

        if not steps_data:
            continue
        gold_intent = steps_data[0].get("instruction", "")

        content_list = [{"type": "text", "text": "Please analyze the following trajectory of screenshots:"}]

        prep_start = time.time()
        valid_steps = 0
        for step_idx, step in enumerate(steps_data):
            # AitW uses step's step_id as image suffix
            step_id = step.get("step_id", step_idx)
            img_path = traj_dir / f"{traj_id}_{step_id}.png"
            if not img_path.exists():
                continue

            base64_img = draw_action_and_encode_aitw(img_path, step)
            if base64_img:
                content_list.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_img}",
                        "detail": "high"
                    }
                })
                valid_steps += 1

        prep_time = time.time() - prep_start

        if valid_steps == 0:
            continue

        try:
            api_start = time.time()
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": content_list}
                ],
                temperature=TEMPERATURE,
                response_format={"type": "json_object"},
                max_tokens=1000
            )
            api_time = time.time() - api_start

            result_json = response.choices[0].message.content
            result_data = json.loads(result_json)

            predicted_intent = result_data.get("concise task", "")

            results.append({
                "trajectory_id": traj_id,
                "gold_intent": gold_intent,
                "predicted_intent": predicted_intent,
                "reasoning": result_data.get("step-by-step description", "")
            })
            latency_records.append({
                "trajectory_id": traj_id,
                "num_steps": valid_steps,
                "prep_time_s": round(prep_time, 4),
                "api_time_s": round(api_time, 4),
                "total_time_s": round(prep_time + api_time, 4)
            })

            # --- 实时保存逻辑：每个轨迹完成后立即写入 ---
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            processed_traj_ids.add(traj_id)

        except Exception as e:
            tqdm.write(f"调用 API 失败 {traj_id}: {e}")

    print(f"\n全部 {len(results)} 条轨迹分析完成！最终结果保存在 {output_file}")
    return latency_records


def run_baseline_eval_android_control(dataset_root, output_file, num_samples=500, seed=42):
    """AndroidControl dataset: test/{episode_id}/  flat structure, 0-indexed steps."""
    root_path = Path(dataset_root)

    results = []
    processed_episode_ids = set()
    latency_records = []

    # --- 收集所有 episode 并随机采样 ---
    all_episode_dirs = sorted([d for d in root_path.iterdir() if d.is_dir()])

    # 随机采样
    random.seed(seed)
    sampled_dirs = random.sample(all_episode_dirs, min(num_samples, len(all_episode_dirs)))
    sampled_ids = {d.name for d in sampled_dirs}
    print(f"从 {len(all_episode_dirs)} 条轨迹中随机采样 {len(sampled_dirs)} 条 (seed={seed})")

    # --- 断点续传逻辑 ---
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                results = json.load(f)
                processed_episode_ids = {item["trajectory_id"] for item in results}
                print(f"已检测到已有输出文件，已加载 {len(processed_episode_ids)} 条历史记录，开始断点续传...")
        except json.JSONDecodeError:
            print("警告：已存在的输出文件格式损坏，将从头开始运行，并覆盖原文件。")
            results = []

    # 过滤掉已处理的
    pending_dirs = [d for d in sampled_dirs if d.name not in processed_episode_ids]
    print(f"采样 {len(sampled_dirs)} 条，已完成 {len(processed_episode_ids)}，待处理 {len(pending_dirs)}")

    for episode_dir in tqdm(pending_dirs, desc="AndroidControl"):
        episode_id = episode_dir.name

        json_files = list(episode_dir.glob("*.json"))
        if not json_files:
            continue

        try:
            steps_data = load_json(json_files[0])
        except Exception:
            continue

        if not steps_data:
            continue
        # AndroidControl: use cleaned_intent as gold intent
        gold_intent = steps_data[0].get("cleaned_intent", "")
        gold_intent = gold_intent.split(";", 1)[1].strip()

        content_list = [{"type": "text", "text": "Please analyze the following trajectory of screenshots:"}]

        prep_start = time.time()
        valid_steps = 0
        for step_idx, step in enumerate(steps_data):
            # AndroidControl: images named episode_id_0.png, episode_id_1.png, ...
            img_path = episode_dir / f"{episode_id}_{step_idx}.png"
            if not img_path.exists():
                continue

            base64_img = draw_action_and_encode_android_control(img_path, step)
            if base64_img:
                content_list.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_img}",
                        "detail": "high"
                    }
                })
                valid_steps += 1

        # AndroidControl has a final screenshot after the last action (no step data for it)
        final_img_path = episode_dir / f"{episode_id}_{len(steps_data)}.png"
        if final_img_path.exists():
            try:
                image = Image.open(final_img_path).convert("RGB")
                buffered = BytesIO()
                image.save(buffered, format="JPEG", quality=85)
                final_b64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
                content_list.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{final_b64}",
                        "detail": "high"
                    }
                })
                valid_steps += 1
            except Exception:
                pass

        prep_time = time.time() - prep_start

        if valid_steps == 0:
            continue

        try:
            api_start = time.time()
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": content_list}
                ],
                temperature=TEMPERATURE,
                response_format={"type": "json_object"},
                max_tokens=1000
            )
            api_time = time.time() - api_start

            result_json = response.choices[0].message.content
            result_data = json.loads(result_json)

            predicted_intent = result_data.get("concise task", "")

            results.append({
                "trajectory_id": episode_id,
                "gold_intent": gold_intent,
                "predicted_intent": predicted_intent,
                "reasoning": result_data.get("step-by-step description", "")
            })
            latency_records.append({
                "trajectory_id": episode_id,
                "num_steps": valid_steps,
                "prep_time_s": round(prep_time, 4),
                "api_time_s": round(api_time, 4),
                "total_time_s": round(prep_time + api_time, 4)
            })

            # --- 实时保存逻辑：每个 episode 完成后立即写入 ---
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            processed_episode_ids.add(episode_id)

        except Exception as e:
            tqdm.write(f"调用 API 失败 {episode_id}: {e}")

    print(f"\n全部 {len(results)} 条轨迹分析完成！最终结果保存在 {output_file}")
    return latency_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal GPT-4 baseline for intent prediction")
    parser.add_argument(
        "--dataset", type=str, default="aitw",
        choices=["aitw", "androidcontrol"],
        help="Dataset to run: aitw (Android in the Zoo) or androidcontrol (AndroidControl)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output file path (default: {dataset}_gpt4_predictions.json)"
    )
    parser.add_argument(
        "--num_samples", type=int, default=500,
        help="Number of samples to randomly select from the test set (default: 500)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for sampling (default: 42)"
    )
    args = parser.parse_args()

    if args.dataset == "aitw":
        dataset_root = "/data/zhanyirui/gui/android_in_the_zoo/test"
        output_file = args.output or "multimodal_gpt4_predictions_aitw.json"
    elif args.dataset == "androidcontrol":
        dataset_root = "/data/zhanyirui/gui/Android-Control/test"
        output_file = args.output or "multimodal_gpt4_predictions_androidcontrol.json"

    # CodeCarbon 追踪本地客户端能耗（云端 API 侧的能耗无法直接测量，仅测量本地等待期间的 CPU/RAM）
    output_dir = os.path.dirname(output_file) or "."
    tracker = EmissionsTracker(
        project_name="GPT4_Baseline_Inference",
        output_dir=output_dir,
        output_file="emissions_gpt4.csv",
    )
    tracker.start()

    if args.dataset == "aitw":
        latency_records = run_baseline_eval_aitw(dataset_root, output_file, num_samples=args.num_samples, seed=args.seed)
    elif args.dataset == "androidcontrol":
        latency_records = run_baseline_eval_android_control(dataset_root, output_file, num_samples=args.num_samples, seed=args.seed)
    else:
        latency_records = []

    tracker.stop()

    # 延迟统计
    if latency_records:
        prep_times = [r["prep_time_s"] for r in latency_records]
        api_times = [r["api_time_s"] for r in latency_records]
        total_times = [r["total_time_s"] for r in latency_records]
        step_counts = [r["num_steps"] for r in latency_records]
        latency_summary = {
            "num_trajectories_measured": len(latency_records),
            "avg_steps_per_traj": round(statistics.mean(step_counts), 1),
            "prep_time_mean_s": round(statistics.mean(prep_times), 4),
            "prep_time_median_s": round(statistics.median(prep_times), 4),
            "prep_time_std_s": round(statistics.stdev(prep_times) if len(prep_times) > 1 else 0, 4),
            "api_time_mean_s": round(statistics.mean(api_times), 4),
            "api_time_median_s": round(statistics.median(api_times), 4),
            "api_time_std_s": round(statistics.stdev(api_times) if len(api_times) > 1 else 0, 4),
            "total_time_mean_s": round(statistics.mean(total_times), 4),
            "total_time_median_s": round(statistics.median(total_times), 4),
            "total_time_std_s": round(statistics.stdev(total_times) if len(total_times) > 1 else 0, 4),
        }
        latency_output_path = os.path.join(output_dir, "latency.json")
        with open(latency_output_path, "w", encoding="utf-8") as f:
            json.dump({"summary": latency_summary, "records": latency_records}, f, ensure_ascii=False, indent=2)

        print(f"\n⏱️ ===== GPT-4 多模态基线 延迟统计 =====")
        print(f"📊 测量轨迹数: {latency_summary['num_trajectories_measured']}")
        print(f"📊 平均每轨迹步数: {latency_summary['avg_steps_per_traj']}")
        print(f"🖼️  预处理 (均值/中位数): {latency_summary['prep_time_mean_s']}s / {latency_summary['prep_time_median_s']}s")
        print(f"🌐 API 调用 (均值/中位数): {latency_summary['api_time_mean_s']}s / {latency_summary['api_time_median_s']}s")
        print(f"⏱️  单轨迹总耗时 (均值): {latency_summary['total_time_mean_s']}s")
        print(f"⏱️  单轨迹总耗时 (中位数): {latency_summary['total_time_median_s']}s")
        print(f"📁 延迟详情已保存: {latency_output_path}")
    emissions_csv = os.path.join(output_dir, "emissions_gpt4.csv")

    import csv as _csv
    CHINA_CARBON_INTENSITY = 474
    kwh = 0.0
    with open(emissions_csv, 'r') as f:
        rows = list(_csv.DictReader(f))
        if rows:
            kwh = float(rows[-1].get("energy_consumed", 0))
    emissions_corrected = kwh * CHINA_CARBON_INTENSITY / 1000

    num_inferences = 0
    if os.path.exists(output_file):
        with open(output_file, 'r') as f:
            results = json.load(f)
        num_inferences = len(results)

    co2_per_1k = emissions_corrected * 1000 / num_inferences * 1000 if num_inferences > 0 else None
    print(f"\n⚡ 本地客户端实测用电: {kwh:.6f} kWh (云端 API 侧未计入)")
    print(f"⚡ 本地客户端碳排 (中国电网): {emissions_corrected*1000:.4f} g CO₂eq")
    if co2_per_1k is not None:
        print(f"📊 归一化本地能耗: {co2_per_1k:.2f} g CO₂eq / 1000 inferences (仅客户端)")

    summary = {
        "total_energy_kwh": round(kwh, 8),
        "corrected_emissions_kg_co2eq": round(emissions_corrected, 10),
        "corrected_emissions_g_co2eq": round(emissions_corrected * 1000, 4),
        "carbon_intensity_used_g_per_kwh": CHINA_CARBON_INTENSITY,
        "num_inferences": num_inferences,
        "per_1k_inferences_g_co2eq": round(co2_per_1k, 2) if co2_per_1k is not None else None,
        "note": "仅测量本地客户端能耗（CPU/RAM），未包含云端 GPT-4 API 推理能耗",
        "model_name": MODEL_NAME,
        "dataset": args.dataset,
        "output_file": output_file,
    }
    if latency_records:
        summary["latency"] = latency_summary
    summary_path = os.path.join(output_dir, "emissions_summary_gpt4.json")
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"📁 能耗摘要已保存: {summary_path}")