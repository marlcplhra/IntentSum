"""
估算 GPT-4 Turbo 多模态调用的能耗。

方法：遍历测试集，统计每个轨迹的截图数量，用 tiktoken 估算文本 token 数，
然后基于文献中的能耗系数（kWh / 1000 tokens）给出 CO₂ 排放估算。

注意：这是间接推算，而非硬件实测。测算的是云端 GPT-4 推理的完整能耗。
"""
import os
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'

import json
import math
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# OpenAI 官方的 tokenizer，如果没装：pip install tiktoken
try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False
    print("⚠️ 未安装 tiktoken，文本 token 数将用词数估算。建议: pip install tiktoken")

# ==========================================
# 1. 配置：与 run.py 保持一致
# ==========================================
SYSTEM_PROMPT_LINES = [
    "Input Structure:",
    "You will receive a series of screenshots and actions representing a user's interactions on an application. Each item contains an action performed by the user and a screenshot depicting the state of the website before action execution.",
    "",
    "AitW Section",
    "User actions are indicated by blue symbols within the screenshot, marked by a plus sign (+) for tapping and an arrow for scrolling.",
    "",
    "Your Task:",
    "Analyze the input sequence to deduce the user's underlying objective that prompted these actions. Utilize the screenshots to gain insights into the user's intentions, focusing on elements highlighted or implicated by the actions.",
    "",
    "General Guidelines:",
    "1. Imperative Format: Sentences must be structured in the imperative form, directly issuing commands without stating the subject performing the action.",
    "2. Action-Oriented: Begin the sentence with the verb that denotes the action to be taken, ensuring that it directly addresses the desired outcome.",
    "3. Specificity and Detailed: Include all pertinent details necessary to complete the action without overloading the sentence with unnecessary information.",
    "4. Clarity and Conciseness: Aim for straightforwardness and brevity, avoiding any ambiguity. The instruction should be easily understandable at a glance, making it actionable without requiring further clarification.",
    "5. Ignore advertisements, pop-ups, and default dialogs (e.g., \"Accept cookies,\" \"Take me to Gmail\").",
    "6. Do not specify the app/website or platform.",
    "",
    "Output Format:",
    'Please output a JSON object containing EXACTLY these two keys:',
    '"step-by-step description": "Provide a numbered list where each entry corresponds directly to a specific screenshot, detailing the user\'s actions and the visual context provided by the screenshots."',
    '"concise task": "Summarize the user\'s overall goal that motivated the sequence of actions based on the step by step description."',
]
SYSTEM_PROMPT = "\n".join(SYSTEM_PROMPT_LINES)
USER_PREFIX = "Please analyze the following trajectory of screenshots:"
OUTPUT_TOKENS_ESTIMATE = 500  # 预估平均输出 token 数（实际 ~300-800）


# ==========================================
# 2. 图像 token 估算（GPT-4 Turbo 规则）
# ==========================================
def estimate_image_tokens(width: int, height: int, detail: str = "high") -> int:
    """
    GPT-4 Turbo 图像 token 计算规则（OpenAI 官方文档）：
    - low detail: 85 tokens
    - high detail: 先缩放到 2048px 短边以内，再切成 512x512 tiles，
      每个 tile = 170 tokens，外加 85 base tokens
    """
    if detail == "low":
        return 85

    # Step 1: 缩放到短边 ≤ 768 或长边 ≤ 2048（OpenAI 实际做法）
    max_dim = 2048
    min_dim_target = 768
    if max(width, height) > max_dim or min(width, height) > min_dim_target:
        scale = min(max_dim / max(width, height), min_dim_target / min(width, height), 1.0)
        width, height = int(width * scale), int(height * scale)

    # Step 2: 切成 512x512 tiles
    tiles_w = math.ceil(width / 512)
    tiles_h = math.ceil(height / 512)
    return tiles_w * tiles_h * 170 + 85


def count_text_tokens(text: str, enc) -> int:
    if HAS_TIKTOKEN and enc is not None:
        return len(enc.encode(text))
    # 粗略估算：英文 1 token ≈ 0.75 词
    return int(len(text.split()) / 0.75)


# ==========================================
# 3. 文献中的 GPT-4 能耗系数
# ==========================================
# 来源：
#   (a) Luccioni et al. 2024, "Power Hungry Processing" — GPT-4 推理约 0.3–0.5 Wh / 1k tokens
#   (b) Patterson et al. 2021 / AWS 碳计算器 — 数据中心 PUE ≈ 1.1–1.2
#   (c) HuggingFace LLM-Perf Leaderboard — GPT-4 级模型约 0.001–0.01 kWh / 1k tokens (含 overhead)
#
# 综合取三个档位：
ENERGY_PER_1K_TOKENS = {
    "low":    0.0003,   # 0.3 Wh = 0.0003 kWh / 1K tokens (乐观)
    "mid":    0.0010,   # 1.0 Wh = 0.0010 kWh / 1K tokens (中位)
    "high":   0.0050,   # 5.0 Wh = 0.0050 kWh / 1K tokens (保守)
}

# 电网碳强度：中国约 474 gCO₂/kWh（全球均值 ~436）
# 如果用特定区域的清洁电网（如法国 ~50 gCO₂），可调整
CARBON_INTENSITY_CHINA = 474    # gCO₂eq / kWh
CARBON_INTENSITY_GLOBAL = 436   # gCO₂eq / kWh（全球均值）
CARBON_INTENSITY_US = 369       # gCO₂eq / kWh（美国均值）


def compute_emissions(total_tokens, energy_kwh_per_1k, carbon_intensity_g_per_kwh):
    """返回 kg CO₂eq"""
    kwh = total_tokens / 1000 * energy_kwh_per_1k
    return kwh * carbon_intensity_g_per_kwh / 1000


# ==========================================
# 4. 主分析
# ==========================================
def analyze(dataset, num_trajs, seed=42):
    import random
    random.seed(seed)

    if dataset == "aitz":
        root = Path("/data/zhanyirui/gui/android_in_the_zoo/test")
        subs = ['general', 'google_apps', 'install', 'single', 'web_shopping']
        all_dirs = [d for sub in subs if (root/sub).exists()
                     for d in (root/sub).iterdir() if d.is_dir()]
    else:
        root = Path("/data/zhanyirui/gui/Android-Control/test")
        all_dirs = [d for d in root.iterdir() if d.is_dir()]

    sampled = random.sample(all_dirs, min(num_trajs, len(all_dirs)))
    print(f"分析 {len(sampled)} 个轨迹...")

    enc = tiktoken.get_encoding("cl100k_base") if HAS_TIKTOKEN else None

    per_traj_image_tokens = []
    per_traj_text_tokens = []
    per_traj_image_counts = []

    for traj_dir in tqdm(sampled):
        json_files = list(traj_dir.glob("*.json"))
        if not json_files:
            continue
        try:
            with open(json_files[0]) as f:
                steps = json.load(f)
        except Exception:
            continue

        # 统计截图数量与分辨率
        total_img_tokens = 0
        img_count = 0
        for step_idx in range(len(steps)):
            if dataset == "aitz":
                step_id = steps[step_idx].get("step_id", step_idx)
                img_path = traj_dir / f"{traj_dir.name}_{step_id}.png"
            else:
                img_path = traj_dir / f"{traj_dir.name}_{step_idx}.png"

            if img_path.exists():
                try:
                    with Image.open(img_path) as img:
                        w, h = img.size
                    total_img_tokens += estimate_image_tokens(w, h, "high")
                    img_count += 1
                except Exception:
                    pass

        # AndroidControl 最后还有一张结束截图
        if dataset == "androidcontrol":
            final_img = traj_dir / f"{traj_dir.name}_{len(steps)}.png"
            if final_img.exists():
                try:
                    with Image.open(final_img) as img:
                        w, h = img.size
                    total_img_tokens += estimate_image_tokens(w, h, "high")
                    img_count += 1
                except Exception:
                    pass

        # 文本 token
        text = SYSTEM_PROMPT + "\n" + USER_PREFIX
        text_tokens = count_text_tokens(text, enc)

        per_traj_image_tokens.append(total_img_tokens)
        per_traj_text_tokens.append(text_tokens)
        per_traj_image_counts.append(img_count)

    # ==========================================
    # 汇总
    # ==========================================
    N = len(per_traj_image_tokens)
    avg_img_tokens = sum(per_traj_image_tokens) / N if N else 0
    avg_text_tokens = sum(per_traj_text_tokens) / N if N else 0
    avg_img_count = sum(per_traj_image_counts) / N if N else 0
    avg_total_input_tokens = avg_img_tokens + avg_text_tokens
    avg_total_tokens_per_inference = avg_total_input_tokens + OUTPUT_TOKENS_ESTIMATE

    print(f"\n{'='*55}")
    print(f"📊 轨迹数: {N}")
    print(f"📊 平均截图数/轨迹: {avg_img_count:.1f}")
    print(f"📊 平均图像 token/轨迹: {avg_img_tokens:,.0f}")
    print(f"📊 平均文本 token/轨迹 (system+user): {avg_text_tokens:,.0f}")
    print(f"📊 预估输出 token/轨迹: {OUTPUT_TOKENS_ESTIMATE}")
    print(f"📊 平均总 token/轨迹 (input+output): {avg_total_tokens_per_inference:,.0f}")
    print(f"\n{'='*55}")
    print("⚡ 能耗/碳排放估算（仅云端 GPT-4 API 推理侧）：")
    print(f"{'估计档位':<22} {'单次能耗 Wh':>10} {'单次 gCO₂':>10} {'每1000次 kgCO₂':>14} {'vs T5 倍数':>10}")
    print("-" * 72)

    mid_energy = ENERGY_PER_1K_TOKENS["mid"]
    for label, energy_kwh in ENERGY_PER_1K_TOKENS.items():
        # 单次推理
        per_inf_kwh = avg_total_tokens_per_inference / 1000 * energy_kwh
        per_inf_g = per_inf_kwh * CARBON_INTENSITY_CHINA  # g
        # 每 1000 次推理
        per_1k_kg = per_inf_kwh * CARBON_INTENSITY_CHINA * 1000 / 1000  # kg
        ratio = per_1k_kg * 1000 / 6.24  # T5 = 6.24 g/1K
        print(f"{'  (' + label + ' ' + str(energy_kwh*1000) + ' Wh/1K token)':<22} {per_inf_kwh*1000:>9.4f} {per_inf_g:>9.4f} {per_1k_kg:>13.2f} {ratio:>9.0f}x")

    # 中位估计汇总
    per_inf_kwh_mid = avg_total_tokens_per_inference / 1000 * mid_energy
    per_inf_g_mid = per_inf_kwh_mid * CARBON_INTENSITY_CHINA
    per_1k_kg_mid = per_inf_g_mid * 1000 / 1000  # kg

    print(f"\n{'='*55}")
    print("📋 总结 — 推荐引用值 (中位估计 + 中国电网):")
    print(f"  单次推理: {per_inf_g_mid:.2f} g CO₂eq")
    print(f"  每1000次: {per_1k_kg_mid:.2f} kg CO₂eq = {per_1k_kg_mid*1000:.0f} g CO₂eq")
    print(f"  (基于: 总token={avg_total_tokens_per_inference:.0f}, {mid_energy*1000} Wh/1K token, {CARBON_INTENSITY_CHINA} gCO₂/kWh)")
    print()

    # 跟 T5 的对比
    print(f"{'='*55}")
    print("📋 与本地 T5-base 实测对比:")
    print(f"  T5-base 实测:    6.24 g CO₂eq / 1K inferences (全栈: CPU+GPU+RAM)")
    low_1k_g = avg_total_tokens_per_inference / 1000 * ENERGY_PER_1K_TOKENS['low'] * CARBON_INTENSITY_CHINA * 1000
    mid_1k_g = avg_total_tokens_per_inference / 1000 * mid_energy * CARBON_INTENSITY_CHINA * 1000
    high_1k_g = avg_total_tokens_per_inference / 1000 * ENERGY_PER_1K_TOKENS['high'] * CARBON_INTENSITY_CHINA * 1000
    print(f"  GPT-4 云端估算(low):  {ENERGY_PER_1K_TOKENS['low']*1000} Wh/1K tok → {low_1k_g:.0f} g CO₂eq / 1K ≈ {low_1k_g/6.24:.0f}x T5")
    print(f"  GPT-4 云端估算(mid):  {mid_energy*1000} Wh/1K tok → {mid_1k_g:.0f} g CO₂eq / 1K ≈ {mid_1k_g/6.24:.0f}x T5")
    print(f"  GPT-4 云端估算(high): {ENERGY_PER_1K_TOKENS['high']*1000} Wh/1K tok → {high_1k_g:.0f} g CO₂eq / 1K ≈ {high_1k_g/6.24:.0f}x T5")
    print()

    # ==========================================
    # 保存结果
    # ==========================================
    low_per_inf_g = avg_total_tokens_per_inference / 1000 * ENERGY_PER_1K_TOKENS['low'] * CARBON_INTENSITY_CHINA
    high_per_inf_g = avg_total_tokens_per_inference / 1000 * ENERGY_PER_1K_TOKENS['high'] * CARBON_INTENSITY_CHINA
    summary = {
        "dataset": dataset,
        "num_trajectories_sampled": N,
        "avg_screenshots_per_trajectory": round(avg_img_count, 1),
        "avg_image_tokens": round(avg_img_tokens, 0),
        "avg_text_tokens": round(avg_text_tokens, 0),
        "estimated_output_tokens": OUTPUT_TOKENS_ESTIMATE,
        "avg_total_tokens_per_inference": round(avg_total_tokens_per_inference, 0),
        "carbon_intensity_g_per_kwh": CARBON_INTENSITY_CHINA,
        "estimates": {
            "low": {
                "energy_wh_per_1k_tokens": ENERGY_PER_1K_TOKENS["low"] * 1000,
                "g_co2eq_per_inference": round(low_per_inf_g, 4),
                "g_co2eq_per_1k_inferences": round(low_1k_g, 0),
            },
            "mid": {
                "energy_wh_per_1k_tokens": ENERGY_PER_1K_TOKENS["mid"] * 1000,
                "g_co2eq_per_inference": round(per_inf_g_mid, 4),
                "g_co2eq_per_1k_inferences": round(mid_1k_g, 0),
            },
            "high": {
                "energy_wh_per_1k_tokens": ENERGY_PER_1K_TOKENS["high"] * 1000,
                "g_co2eq_per_inference": round(high_per_inf_g, 4),
                "g_co2eq_per_1k_inferences": round(high_1k_g, 0),
            },
        },
        "t5_baseline_g_co2eq_per_1k": 6.24,
        "note": "间接估算，基于 token 分析 + 文献能耗系数，仅计云端 GPU 推理能耗",
    }
    summary_path = f"emissions_summary_gpt4_{dataset}.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"📁 能耗估算结果已保存: {summary_path}")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="估算 GPT-4 多模态推理的 Token 与 CO₂ 排放")
    parser.add_argument("--dataset", default="androidcontrol", choices=["aitz", "androidcontrol"])
    parser.add_argument("--num_trajs", type=int, default=500, help="采样轨迹数")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    analyze(args.dataset, args.num_trajs, args.seed)
