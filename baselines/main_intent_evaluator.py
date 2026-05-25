import os
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'
import json
import csv
import time
import argparse
import threading
from datetime import datetime
from pathlib import Path
from tqdm import tqdm
import concurrent.futures
from openai import OpenAI

# ==========================================
# 1. 配置参数
# ==========================================
API_KEY = "sk-jx7RdM46bEIIGBlb40088871Ea2a40A2A85d91Dc76E3BbF2"
BASE_URL = "https://api.v3.cm/v1"
MODEL_NAME = "gpt-4o-2024-11-20"

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL
)

csv_write_lock = threading.Lock()

# ==========================================
# 2. Prompt 定义：主体意图匹配评测
# ==========================================

PROMPT_MAIN_INTENT = """Your task is to judge whether the predicted sentence captures the same MAIN INTENT as the gold reference. Focus only on the core purpose / primary action — ignore differences in details like dates, times, locations, brands, quantities, or specific attributes.

Step 1: Identify the main intent of the gold sentence. Strip away all details and keep only the core action. For example:
- "Search for flights from Tokyo to Seoul" → main intent: "search for flights"
- "How much does a 2 bedroom apartment rent for in Boston?" → main intent: "find apartment rental price"
- "Set an alarm for 6pm" → main intent: "set an alarm"
- "What's the weather like in Chicago?" → main intent: "check weather"
- "Open a new Chrome private tab" → main intent: "open a private tab in Chrome"
- "install app Spotify" → main intent: "install Spotify"
- "Clear all items from cart on ebay.com" → main intent: "clear shopping cart"
- "Play the latest video from the BBC" → main intent: "play a video from BBC"

Step 2: Extract the main intent of the predicted sentence in the same way.

Step 3: Compare the two main intents. Do they refer to the SAME core action / purpose?
- If YES (both describe the same kind of action, even if details differ) → label "match"
- If NO (the core actions are fundamentally different, e.g. "check weather" vs "set an alarm", or "install app" vs "uninstall app") → label "no_match"

Important guidelines:
- "open app X" and "install app X" are DIFFERENT intents (one opens, one installs)
- "install X" and "uninstall X" are DIFFERENT intents
- "search for flights from A to B" and "search for flights from C to D" have the SAME main intent (search flights)
- "What's the weather in X" and "What's the weather in Y" have the SAME main intent (check weather)
- "How much does X cost" and "Search for X" are DIFFERENT — one is price inquiry, one is search
- "Set an alarm for X" and "Set an alarm for Y" have the SAME main intent (set alarm)
- "Play the latest video from X" and "Play the new Y video on YouTube" have the SAME main intent if both are about playing a video from a specific source/channel

Output ONLY valid JSON:
{{
  "main_intent_gold": "brief description of the gold main intent",
  "main_intent_pred": "brief description of the predicted main intent",
  "label": "match",
  "reasoning": "one-sentence explanation of why they match or don't match"
}}

Gold: {gold_intent}
Predicted: {predicted_intent}
"""


# ==========================================
# 3. 核心功能函数
# ==========================================

def call_llm(prompt: str) -> str:
    """调用大模型接口"""
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a precise evaluator. Follow the instructions strictly. Output valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content
    except Exception as e:
        tqdm.write(f"API 调用错误: {e}")
        return ""


def evaluate_main_intent(gold_intent: str, predicted_intent: str, max_retries: int = 3) -> dict:
    """评测单条样本的主体意图是否匹配"""
    prompt = PROMPT_MAIN_INTENT.format(
        gold_intent=gold_intent,
        predicted_intent=predicted_intent
    )

    for attempt in range(max_retries):
        result_raw = call_llm(prompt)
        if not result_raw:
            continue

        try:
            clean_json = result_raw.strip("`").removeprefix("json").strip()
            eval_data = json.loads(clean_json)
            label = eval_data.get("label", "").lower()
            score = 1 if label == "match" else 0
            return {
                "score": score,
                "main_intent_gold": eval_data.get("main_intent_gold", ""),
                "main_intent_pred": eval_data.get("main_intent_pred", ""),
                "reasoning": eval_data.get("reasoning", ""),
                "error": ""
            }
        except json.JSONDecodeError:
            if attempt == max_retries - 1:
                return {"score": 0, "error": "JSON 解析失败", "raw_output": result_raw}
            time.sleep(1)

    return {"score": 0, "error": "API 调用失败"}


def evaluate_single_sample(sample_idx: int, gold: str, pred: str, output_csv: str) -> dict:
    """评测单条样本并将结果写入 CSV"""
    eval_result = evaluate_main_intent(gold, pred)

    if eval_result.get("error"):
        return {"sample_idx": sample_idx, "skipped": True}

    with csv_write_lock:
        with open(output_csv, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                sample_idx,
                gold,
                pred,
                eval_result["score"],
                eval_result.get("main_intent_gold", ""),
                eval_result.get("main_intent_pred", ""),
                eval_result.get("reasoning", ""),
                eval_result.get("error", "")
            ])

    return {
        "sample_idx": sample_idx,
        "score": eval_result["score"],
        "skipped": False
    }


def normalize_predictions(raw_data: list) -> list:
    """统一字段名：支持 sample_idx/gold/pred 和 trajectory_id/gold_intent/predicted_intent 两种格式"""
    normalized = []
    for i, item in enumerate(raw_data):
        norm = {}
        # 索引字段
        if "sample_idx" in item:
            norm["sample_idx"] = str(item["sample_idx"])
        elif "trajectory_id" in item:
            norm["sample_idx"] = str(item["trajectory_id"])
        else:
            norm["sample_idx"] = str(i)
        # 金标意图
        norm["gold"] = item.get("gold", item.get("gold_intent", ""))
        # 预测意图
        norm["pred"] = item.get("pred", item.get("predicted_intent", ""))
        normalized.append(norm)
    return normalized


def evaluate(args):
    # 推断输出目录
    pred_file = Path(args.predictions)
    sub_dir_name = pred_file.stem  # 用文件名（不含扩展名）作为子目录名
    if args.note:
        sub_dir_name += '_' + args.note
    target_dir = os.path.join(args.output_dir, sub_dir_name)
    os.makedirs(target_dir, exist_ok=True)

    output_csv = os.path.join(target_dir, "results.csv")
    summary_txt = os.path.join(target_dir, "summary.txt")
    detailed_json = os.path.join(target_dir, "detailed_results.json")
    run_meta_path = os.path.join(target_dir, "run_meta.json")

    print(f"保存目录: {target_dir}")

    # ==========================================
    # 加载预测结果 + 字段名归一化
    # ==========================================
    print(f"加载预测文件: {args.predictions}")
    with open(args.predictions, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    predictions = normalize_predictions(raw_data)
    total_samples = len(predictions)
    print(f"共加载 {total_samples} 条预测")

    if args.limit:
        predictions = predictions[:args.limit]
        print(f"  -> 限制评测前 {args.limit} 条")

    # ==========================================
    # 运行配置一致性校验
    # ==========================================
    current_meta = {
        "predictions_path": os.path.abspath(args.predictions),
        "eval_type": "main_intent_match",
        "eval_model": MODEL_NAME,
        "model_name": args.model_name,
        "model_ckpt_path": args.ckpt_path,
    }
    meta_mismatch = False
    old_meta = None
    if os.path.exists(run_meta_path):
        try:
            with open(run_meta_path, mode='r', encoding='utf-8') as f:
                old_meta = json.load(f)
            for k, v in current_meta.items():
                if old_meta.get(k) != v:
                    meta_mismatch = True
                    break
        except Exception:
            meta_mismatch = True

    if meta_mismatch and os.path.exists(output_csv):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_csv = os.path.join(target_dir, f"results_backup_{timestamp}.csv")
        os.replace(output_csv, backup_csv)
        print(f"检测到运行配置变化，已备份旧结果: {backup_csv}")
        if old_meta is not None:
            backup_meta = os.path.join(target_dir, f"run_meta_backup_{timestamp}.json")
            with open(backup_meta, mode='w', encoding='utf-8') as f:
                json.dump(old_meta, f, ensure_ascii=False, indent=2)
            print(f"已备份旧配置: {backup_meta}")

    with open(run_meta_path, mode='w', encoding='utf-8') as f:
        json.dump(current_meta, f, ensure_ascii=False, indent=2)

    # ==========================================
    # 断点续测逻辑
    # ==========================================
    completed_indices = set()
    valid_samples = 0
    sum_score = 0.0

    if os.path.exists(output_csv):
        print(f"发现历史评测记录，启动断点续测: {output_csv}")
        with open(output_csv, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                sid = row.get("Sample_Index", "")
                if sid:
                    completed_indices.add(str(sid))
                    try:
                        sum_score += int(row["Score"])
                        valid_samples += 1
                    except (ValueError, KeyError):
                        pass
        print(f"已加载 {len(completed_indices)} 条历史记录，其中有效评估 {valid_samples} 条。")
    else:
        print(f"创建新的评测记录文件...")
        with open(output_csv, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Sample_Index", "Gold_Label", "Predicted_Output", "Score",
                             "Main_Intent_Gold", "Main_Intent_Pred", "Reasoning", "Error_Msg"])

    # 过滤已完成的样本
    predictions_to_evaluate = [
        p for p in predictions if p["sample_idx"] not in completed_indices
    ]

    # ==========================================
    # 并发 API 评测
    # ==========================================
    if len(predictions_to_evaluate) > 0:
        print(f"\n开始并发调用 API 评测 (并发数: {args.max_workers})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_to_sample = {
                executor.submit(evaluate_single_sample, p["sample_idx"], p["gold"], p["pred"], output_csv): p
                for p in predictions_to_evaluate
            }

            for future in tqdm(concurrent.futures.as_completed(future_to_sample),
                               total=len(predictions_to_evaluate), desc="API Evaluation"):
                p = future_to_sample[future]
                try:
                    res = future.result()
                    if not res["skipped"]:
                        sum_score += res["score"]
                        valid_samples += 1
                except Exception as exc:
                    tqdm.write(f"样本 {p['sample_idx']} 异常: {exc}")

    # ==========================================
    # 最终汇总
    # ==========================================
    accuracy = sum_score / valid_samples if valid_samples > 0 else 0.0

    summary_content = (
        "========================================\n"
        "   Main Intent 评测全部结束！\n"
        "========================================\n"
        f"实验备注 (Note) : {args.note if args.note else 'None'}\n"
        f"预测文件 (Pred) : {args.predictions}\n"
        f"保存目录 (Path) : {target_dir}\n"
        f"评测模型 (Eval) : {MODEL_NAME}\n"
        f"总样本数 (Total): {total_samples}\n"
        f"有效样本 (Valid): {valid_samples}\n"
        "----------------------------------------\n"
        f"  Accuracy (Main Intent Match): {accuracy:.4f}\n"
        "========================================\n"
    )

    print("\n" + summary_content)
    with open(summary_txt, mode='w', encoding='utf-8') as f:
        f.write(summary_content)
    print(f"汇总成绩已保存至: {summary_txt}")

    # 保存详细结果 JSON（仅本次新评测的样本）
    if len(predictions_to_evaluate) > 0:
        with open(detailed_json, "w", encoding="utf-8") as f:
            json.dump([p for p in predictions_to_evaluate], f, ensure_ascii=False, indent=2)


# ==========================================
# 4. 主入口
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Main Intent Evaluation (LLM-as-Judge)")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to predictions.json")
    parser.add_argument("--output_dir", type=str, default="./main_intent_results",
                        help="Output root directory")
    parser.add_argument("--max_workers", type=int, default=8,
                        help="Number of parallel API workers")
    parser.add_argument("--model_name", type=str, default="",
                        help="Model name for metadata")
    parser.add_argument("--ckpt_path", type=str, default="",
                        help="Checkpoint path for metadata")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of samples to evaluate (for quick testing)")
    parser.add_argument("--note", type=str, default="",
                        help="实验备注，将追加到子文件夹名称")

    args = parser.parse_args()
    evaluate(args)
