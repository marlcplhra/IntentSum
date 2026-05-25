import os
# 继承原来的代理设置
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'

import csv
import json
import argparse
import threading
from datetime import datetime
from tqdm import tqdm
import concurrent.futures

from bifact_evaluator import evaluate_bifact

csv_write_lock = threading.Lock()


def evaluate_single_sample(sample_idx, gold, pred, output_csv):
    precision, recall, f1 = 0.0, 0.0, 0.0

    eval_result = evaluate_bifact(gold_intent=gold, predicted_intent=pred)

    if "error" in eval_result:
        return {"sample_idx": sample_idx, "skipped": True}

    precision = eval_result["metrics"]["precision"]
    recall = eval_result["metrics"]["recall"]
    f1 = eval_result["metrics"]["f1_score"]

    with csv_write_lock:
        with open(output_csv, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([sample_idx, gold, pred, precision, recall, f1])

    return {
        "sample_idx": sample_idx,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "skipped": False
    }


def evaluate(args):
    # 推断输出目录：使用 predictions.json 所在的 checkpoint 目录名
    pred_dir = os.path.dirname(os.path.abspath(args.predictions_path))
    sub_dir_name = os.path.basename(pred_dir)
    if args.note:
        sub_dir_name += '_' + args.note
    target_dir = os.path.join(args.output_dir, sub_dir_name)
    os.makedirs(target_dir, exist_ok=True)

    output_csv = os.path.join(target_dir, "results.csv")
    summary_txt = os.path.join(target_dir, "summary.txt")
    run_meta_path = os.path.join(target_dir, "run_meta.json")

    print(f"📁 本次评测结果将保存至: {target_dir}")

    # ==========================================
    # 加载预测结果
    # ==========================================
    print(f"📂 正在加载预测结果: {args.predictions_path}")
    with open(args.predictions_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
    total_samples = len(predictions)
    print(f"✅ 共加载 {total_samples} 条预测")

    # ==========================================
    # 运行配置一致性校验（避免断点续测误复用旧实验结果）
    # ==========================================
    current_meta = {
        "predictions_path": os.path.abspath(args.predictions_path),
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
        print(f"⚠️ 检测到运行配置变化，已备份旧结果: {backup_csv}")
        if old_meta is not None:
            backup_meta = os.path.join(target_dir, f"run_meta_backup_{timestamp}.json")
            with open(backup_meta, mode='w', encoding='utf-8') as f:
                json.dump(old_meta, f, ensure_ascii=False, indent=2)
            print(f"⚠️ 已备份旧配置: {backup_meta}")

    with open(run_meta_path, mode='w', encoding='utf-8') as f:
        json.dump(current_meta, f, ensure_ascii=False, indent=2)

    # ==========================================
    # 断点续测逻辑 (针对 results.csv)
    # ==========================================
    completed_indices = set()
    valid_samples = 0
    sum_precision, sum_recall, sum_f1 = 0.0, 0.0, 0.0

    if os.path.exists(output_csv):
        print(f"📄 发现历史评测记录，启动断点续测: {output_csv}")
        with open(output_csv, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "Sample_Index" in row and row["Sample_Index"].isdigit():
                    idx = int(row["Sample_Index"])
                    completed_indices.add(idx)

                    try:
                        sum_precision += float(row["Precision"])
                        sum_recall += float(row["Recall"])
                        sum_f1 += float(row["F1_Score"])
                        valid_samples += 1
                    except ValueError:
                        pass
        print(f"✅ 已加载 {len(completed_indices)} 条历史记录，其中有效评估 {valid_samples} 条。")
    else:
        print(f"📝 创建新的评测记录文件...")
        with open(output_csv, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(["Sample_Index", "Gold_Label", "Predicted_Output", "Precision", "Recall", "F1_Score"])

    # 过滤已完成的样本
    predictions_to_evaluate = [
        p for p in predictions if p["sample_idx"] not in completed_indices
    ]

    # ==========================================
    # BiFact API 评测
    # ==========================================
    if len(predictions_to_evaluate) > 0:
        print(f"\n🚀 开始并发调用 API 评测 (并发数: {args.max_workers})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_to_sample = {
                executor.submit(evaluate_single_sample, p["sample_idx"], p["gold"], p["pred"], output_csv): p
                for p in predictions_to_evaluate
            }

            for future in tqdm(concurrent.futures.as_completed(future_to_sample), total=len(predictions_to_evaluate), desc="API Evaluation"):
                p = future_to_sample[future]
                try:
                    res = future.result()
                    if not res["skipped"]:
                        sum_precision += res["precision"]
                        sum_recall += res["recall"]
                        sum_f1 += res["f1"]
                        valid_samples += 1
                except Exception as exc:
                    tqdm.write(f"❌ 样本 {p['sample_idx']} 异常: {exc}")

    # ==========================================
    # 最终汇总
    # ==========================================
    avg_precision = sum_precision / valid_samples if valid_samples > 0 else 0.0
    avg_recall = sum_recall / valid_samples if valid_samples > 0 else 0.0
    avg_f1 = sum_f1 / valid_samples if valid_samples > 0 else 0.0

    summary_content = (
        "========================================\n"
        "🎉 BiFact 评测全部结束！\n"
        "========================================\n"
        f"实验备注 (Note) : {args.note if args.note else 'None'}\n"
        f"预测文件 (Pred) : {args.predictions_path}\n"
        f"保存目录 (Path) : {target_dir}\n"
        f"总样本数 (Total): {total_samples}\n"
        f"有效样本 (Valid): {valid_samples}\n"
        "----------------------------------------\n"
        f"🔥 Avg Precision: {avg_precision:.4f}\n"
        f"🔥 Avg Recall   : {avg_recall:.4f}\n"
        f"🔥 Avg F1 Score : {avg_f1:.4f}\n"
        "========================================\n"
    )

    print("\n" + summary_content)
    with open(summary_txt, mode='w', encoding='utf-8') as f:
        f.write(summary_content)
    print(f"📊 汇总成绩已保存至: {summary_txt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BiFact 评测（从推理结果 JSON 读取）")
    parser.add_argument("--predictions_path", type=str, required=True, help="推理结果 JSON 文件路径")
    parser.add_argument("--output_dir", type=str, default="./bifact_results")
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--note", type=str, default="", help="实验备注，将作为子文件夹名称")

    args = parser.parse_args()
    evaluate(args)
