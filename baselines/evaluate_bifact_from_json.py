import os
# 继承原来的代理设置
os.environ['http_proxy'] = 'http://127.0.0.1:1239'
os.environ['https_proxy'] = 'http://127.0.0.1:1239'

import csv
import json
import argparse
import threading
from tqdm import tqdm
import concurrent.futures 

# 仅保留评测函数的导入
from bifact_evaluator import evaluate_bifact     

csv_write_lock = threading.Lock()

def evaluate_single_sample(sample_idx, gold, pred, output_csv):
    error_msg = ""
    precision, recall, f1 = 0.0, 0.0, 0.0
    
    eval_result = evaluate_bifact(gold_intent=gold, predicted_intent=pred)
    
    if "error" in eval_result:
        error_msg = eval_result["error"]
    else:
        precision = eval_result["metrics"]["precision"]
        recall = eval_result["metrics"]["recall"]
        f1 = eval_result["metrics"]["f1_score"]
        
    with csv_write_lock:
        with open(output_csv, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([sample_idx, gold, pred, precision, recall, f1, error_msg])
            
    return {
        "sample_idx": sample_idx,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "error_msg": error_msg
    }

def evaluate(args):
    # ==========================================
    # 1. 自动构建输出路径
    # ==========================================
    json_basename = os.path.splitext(os.path.basename(args.input_json))[0]
    
    sub_dir_name = json_basename
    if args.note:
        sub_dir_name += '_' + args.note
    target_dir = os.path.join(args.output_dir, sub_dir_name)
    os.makedirs(target_dir, exist_ok=True)
    
    output_csv = os.path.join(target_dir, "results.csv")
    summary_txt = os.path.join(target_dir, "summary.txt")
    
    print(f"📁 本次实验结果将保存至: {target_dir}")
    
    # ==========================================
    # 2. 断点续测逻辑 (针对 results.csv)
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
                    
                    if not row.get("Error_Msg"): 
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
            writer.writerow(["Sample_Index", "Gold_Label", "Predicted_Output", "Precision", "Recall", "F1_Score", "Error_Msg"])

    # ==========================================
    # 3. 读取 JSON 数据
    # ==========================================
    print(f"📂 正在加载预测结果文件: {args.input_json}")
    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    predictions_to_evaluate = []
    total_samples_in_dataset = len(data)
    
    # 解析 JSON (兼容了常见的几种键名，你可以根据自己的 JSON 结构调整)
    for i, item in enumerate(data):
        # 尝试获取真实标签和预测结果，如果你的键名不同，请在这里修改
        gold = item.get("gold", item.get("target", item.get("gold_intent", "")))
        pred = item.get("pred", item.get("prediction", item.get("predicted_intent", "")))
        idx = item.get("id", item.get("sample_idx", i + 1)) # 如果没有 ID，就用循环序号
        
        if idx not in completed_indices:
            predictions_to_evaluate.append((idx, gold.strip(), pred.strip()))

    print(f"✅ JSON 加载完成！总样本: {total_samples_in_dataset}，待 API 评测样本: {len(predictions_to_evaluate)}")

    # ==========================================
    # 4. 多线程并发 API 评测阶段
    # ==========================================
    if len(predictions_to_evaluate) > 0:
        print(f"\n🚀 开始并发调用 API 评测 (并发数: {args.max_workers})...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_to_sample = {
                executor.submit(evaluate_single_sample, idx, gold, pred, output_csv): (idx, gold, pred)
                for (idx, gold, pred) in predictions_to_evaluate
            }
            
            for future in tqdm(concurrent.futures.as_completed(future_to_sample), total=len(predictions_to_evaluate), desc="API Evaluation"):
                idx, gold, pred = future_to_sample[future]
                try:
                    res = future.result()
                    if not res["error_msg"]:
                        sum_precision += res["precision"]
                        sum_recall += res["recall"]
                        sum_f1 += res["f1"]
                        valid_samples += 1
                except Exception as exc:
                    tqdm.write(f"❌ 样本 {idx} 异常: {exc}")

    # ==========================================
    # 5. 最终汇总
    # ==========================================
    avg_precision = sum_precision / valid_samples if valid_samples > 0 else 0.0
    avg_recall = sum_recall / valid_samples if valid_samples > 0 else 0.0
    avg_f1 = sum_f1 / valid_samples if valid_samples > 0 else 0.0

    summary_content = (
        "========================================\n"
        "🎉 Bi-Fact JSON 评测全部结束！\n"
        "========================================\n"
        f"数据来源 (File) : {json_basename}.json\n"
        f"实验方案 (Note) : {args.note if args.note else 'None'}\n"
        f"保存目录 (Path) : {target_dir}\n"
        f"总样本数 (Total): {total_samples_in_dataset}\n"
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
    parser = argparse.ArgumentParser(description="Evaluate static JSON predictions with Bi-Fact LLM metric")
    
    # 🌟 修改参数：只需传入 json 路径即可
    parser.add_argument("--input_json", type=str, required=True, help="包含预测结果的 JSON 文件路径")
    parser.add_argument("--note", type=str, default="", help="实验备注，将作为子文件夹名称")
    parser.add_argument("--output_dir", type=str, default="./bifact_results", help="结果保存的根目录")
    parser.add_argument("--max_workers", type=int, default=10, help="调用大模型 API 的最大并发线程数")
    
    args = parser.parse_args()
    evaluate(args)