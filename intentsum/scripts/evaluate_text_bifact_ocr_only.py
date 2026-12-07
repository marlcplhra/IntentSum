import os
# 继承原来的代理设置

import csv
import hashlib
import json
import math
import argparse
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from tqdm import tqdm
import concurrent.futures

csv_write_lock = threading.Lock()


def evaluate_bifact(gold_intent: str, predicted_intent: str) -> dict:
    """Load the existing API evaluator only when a sample needs evaluation."""
    from bifact_evaluator import evaluate_bifact as backend

    return backend(gold_intent=gold_intent, predicted_intent=predicted_intent)


def checked_metrics(precision, recall, f1) -> tuple[float, float, float]:
    """Reject invalid scores before counting or caching a completed sample."""
    scores = tuple(float(value) for value in (precision, recall, f1))
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in scores):
        raise ValueError("BiFact metrics must be finite values between 0 and 1")
    return scores


def evaluator_metadata() -> dict:
    """Track scoring settings without recording API keys or endpoint credentials."""
    from bifact_evaluator import (
        BASE_URL, MODEL_NAME, PROMPT_PART_1, PROMPT_PART_2,
        gold_fact_cache_metadata, request_parameters,
    )

    from bifact_cache import profile
    benchmark = os.environ.get("BIFACT_BENCHMARK")
    return {
        "evaluator_global_cache_profile": profile(benchmark) if benchmark else None,
        "evaluator_model": MODEL_NAME,
        "evaluator_request_parameters": request_parameters(),
        "evaluator_gold_fact_cache": gold_fact_cache_metadata(),
        "evaluator_endpoint_sha256": hashlib.sha256(BASE_URL.encode("utf-8")).hexdigest(),
        "evaluator_prompt_sha256": hashlib.sha256((PROMPT_PART_1 + PROMPT_PART_2).encode("utf-8")).hexdigest(),
    }


def evaluate_single_sample(sample_idx, gold, pred, output_csv):
    precision, recall, f1 = 0.0, 0.0, 0.0

    eval_result = evaluate_bifact(gold_intent=gold, predicted_intent=pred)

    if "error" in eval_result:
        return {"sample_idx": sample_idx, "skipped": True, "error": eval_result["error"]}

    precision = eval_result["metrics"]["precision"]
    recall = eval_result["metrics"]["recall"]
    f1 = eval_result["metrics"]["f1_score"]
    precision, recall, f1 = checked_metrics(precision, recall, f1)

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
    from bifact_cache import benchmark_name, infer_benchmark
    explicit = getattr(args, "benchmark", None)
    try:
        benchmark = benchmark_name(explicit or infer_benchmark(args.predictions_path))
    except ValueError:
        benchmark = benchmark_name(explicit)
    os.environ["BIFACT_BENCHMARK"] = benchmark
    # 推断输出目录：使用 predictions.json 所在的 checkpoint 目录名
    pred_dir = os.path.dirname(os.path.abspath(args.predictions_path))
    sub_dir_name = os.path.basename(pred_dir)
    if args.note:
        sub_dir_name += '_' + args.note
    target_dir = args.output_dir if getattr(args, "flat_output_dir", False) else os.path.join(args.output_dir, sub_dir_name)
    os.makedirs(target_dir, exist_ok=True)

    output_csv = os.path.join(target_dir, "results.csv")
    summary_txt = os.path.join(target_dir, "summary.txt")
    run_meta_path = os.path.join(target_dir, "run_meta.json")
    summary_json_path = os.path.join(target_dir, "summary.json")

    print(f"📁 本次评测结果将保存至: {target_dir}")

    # ==========================================
    # 加载预测结果
    # ==========================================
    print(f"📂 正在加载预测结果: {args.predictions_path}")
    with open(args.predictions_path, 'r', encoding='utf-8') as f:
        predictions = json.load(f)
    total_samples = len(predictions)
    if not isinstance(predictions, list) or not total_samples:
        raise ValueError("Predictions must be a nonempty JSON list")
    if args.max_workers < 1:
        raise ValueError("max_workers must be positive")
    retry_rounds = getattr(args, "retry_rounds", 2)
    retry_delay = getattr(args, "retry_delay", 5.0)
    if retry_rounds < 0 or not math.isfinite(retry_delay) or retry_delay < 0:
        raise ValueError("retry_rounds and retry_delay must be nonnegative and finite")
    by_index = {}
    for prediction in predictions:
        index = prediction.get("sample_idx")
        if not isinstance(index, int) or isinstance(index, bool) or index < 1 or index in by_index:
            raise ValueError("Each prediction needs a unique positive integer sample_idx")
        if not all(isinstance(prediction.get(key), str) for key in ("gold", "pred")):
            raise ValueError(f"Prediction {index} needs string gold and pred fields")
        by_index[index] = prediction
    print(f"✅ 共加载 {total_samples} 条预测")

    # ==========================================
    # 运行配置一致性校验（避免断点续测误复用旧实验结果）
    # ==========================================
    current_meta = {
        "predictions_path": os.path.abspath(args.predictions_path),
        **evaluator_metadata(),
        "predictions_sha256": hashlib.sha256(json.dumps(
            [{key: prediction[key] for key in ("sample_idx", "gold", "pred")} for prediction in predictions],
            ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")).hexdigest(),
    }
    # Legacy CSVs must not mix earlier sampling / uncached Gold facts with this protocol.
    meta_mismatch = os.path.exists(output_csv) and not os.path.exists(run_meta_path)
    old_meta = None
    if os.path.exists(run_meta_path):
        try:
            with open(run_meta_path, mode='r', encoding='utf-8') as f:
                old_meta = json.load(f)
            for k, v in current_meta.items():
                # Older runs did not hash inputs; their CSV rows are checked below.
                if k not in {"predictions_path", "evaluator_request_parameters", "evaluator_gold_fact_cache",
                             "evaluator_global_cache_profile"} and k not in old_meta:
                    continue
                if old_meta.get(k) != v:
                    meta_mismatch = True
                    break
        except Exception:
            meta_mismatch = True

    if meta_mismatch and os.path.exists(output_csv):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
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
    sample_metrics = {}

    if os.path.exists(output_csv):
        print(f"📄 发现历史评测记录，启动断点续测: {output_csv}")
        with open(output_csv, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "Sample_Index" in row and row["Sample_Index"].isdigit():
                    idx = int(row["Sample_Index"])
                    prediction = by_index.get(idx)
                    if idx in completed_indices or prediction is None:
                        continue
                    if row.get("Gold_Label") != prediction["gold"] or row.get("Predicted_Output") != prediction["pred"]:
                        continue
                    try:
                        precision, recall, f1 = checked_metrics(row["Precision"], row["Recall"], row["F1_Score"])
                        sample_metrics[idx] = (precision, recall, f1)
                        valid_samples += 1
                        completed_indices.add(idx)
                    except (ValueError, KeyError, TypeError):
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
    errors = []
    pending = predictions_to_evaluate
    for attempt in range(retry_rounds + 1):
        if not pending:
            break
        workers = min(len(pending), max(1, args.max_workers // (2 ** attempt)))
        if attempt:
            delay = retry_delay * (2 ** (attempt - 1))
            print(f"⚠️ {len(pending)} 条失败样本将在 {delay:g} 秒后补评 "
                  f"(重试 {attempt}/{retry_rounds}，并发数: {workers})")
            time.sleep(delay)
        print(f"\n🚀 开始并发调用 API 评测 (并发数: {workers})...")
        errors = []
        failed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_sample = {
                executor.submit(evaluate_single_sample, p["sample_idx"], p["gold"], p["pred"], output_csv): p
                for p in pending
            }

            for future in tqdm(concurrent.futures.as_completed(future_to_sample), total=len(pending), desc="API Evaluation"):
                p = future_to_sample[future]
                try:
                    res = future.result()
                    if not res["skipped"]:
                        sample_metrics[p["sample_idx"]] = (res["precision"], res["recall"], res["f1"])
                        valid_samples += 1
                    else:
                        error = res.get("error", "Evaluation failed")
                        tqdm.write(f"⚠️ 样本 {p['sample_idx']} 评测失败: {error}")
                        failed.append(p)
                        errors.append({"sample_idx": p["sample_idx"], "error": error})
                except Exception as exc:
                    tqdm.write(f"❌ 样本 {p['sample_idx']} 异常: {exc}")
                    failed.append(p)
                    errors.append({"sample_idx": p["sample_idx"], "error": str(exc)})
        pending = failed

    # ==========================================
    # 最终汇总
    # ==========================================
    # Stable full-precision aggregation regardless of worker completion/resume order.
    values = [sample_metrics[index] for index in sorted(sample_metrics)]
    avg_precision, avg_recall, avg_f1 = [
        math.fsum(row[column] for row in values) / valid_samples if valid_samples else None
        for column in range(3)
    ]
    failed_samples = total_samples - valid_samples
    precision_text = f"{avg_precision:.4f}" if avg_precision is not None else "N/A"
    recall_text = f"{avg_recall:.4f}" if avg_recall is not None else "N/A"
    f1_text = f"{avg_f1:.4f}" if avg_f1 is not None else "N/A"
    status = "全部完成" if failed_samples == 0 else "尚未完成，可重跑以补评失败样本"

    summary_content = (
        "========================================\n"
        f"BiFact 评测：{status}\n"
        "========================================\n"
        f"实验备注 (Note) : {args.note if args.note else 'None'}\n"
        f"预测文件 (Pred) : {args.predictions_path}\n"
        f"保存目录 (Path) : {target_dir}\n"
        f"总样本数 (Total): {total_samples}\n"
        f"有效样本 (Valid): {valid_samples}\n"
        f"失败样本 (Failed): {failed_samples}\n"
        "----------------------------------------\n"
        f"🔥 Avg Precision: {precision_text}\n"
        f"🔥 Avg Recall   : {recall_text}\n"
        f"🔥 Avg F1 Score : {f1_text}\n"
        "========================================\n"
    )

    print("\n" + summary_content)
    with open(summary_txt, mode='w', encoding='utf-8') as f:
        f.write(summary_content)
    print(f"📊 汇总成绩已保存至: {summary_txt}")
    inference_config_path = Path(pred_dir) / "inference_config.json"
    inference_config = None
    if inference_config_path.exists():
        with inference_config_path.open(encoding="utf-8") as handle:
            inference_config = json.load(handle)
    summary = {
        "metric": "bifact", "aggregation": "macro_mean_per_trajectory",
        "precision": avg_precision, "recall": avg_recall, "f1": avg_f1,
        "total_samples": total_samples, "valid_samples": valid_samples,
        "failed_samples": failed_samples, "complete": failed_samples == 0,
        "note": args.note, **current_meta,
        "results_csv": str(Path(output_csv).resolve()),
        "summary_txt": str(Path(summary_txt).resolve()),
        "inference_config": inference_config,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(summary_json_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with open(os.path.join(target_dir, "errors.json"), "w", encoding="utf-8") as handle:
        json.dump(sorted(errors, key=lambda error: error["sample_idx"]), handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    if getattr(args, "result_path", None):
        result_path = Path(args.result_path)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"📊 最终结果: {result_path}")
    if getattr(args, "require_complete", False) and failed_samples:
        raise RuntimeError(
            f"BiFact incomplete: {valid_samples}/{total_samples} samples evaluated; "
            f"see {os.path.join(target_dir, 'errors.json')}; rerun evaluation to resume"
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BiFact 评测（从推理结果 JSON 读取）")
    parser.add_argument("--benchmark", default=None, help="Benchmark namespace for shared BiFact cache")
    parser.add_argument("--predictions_path", type=str, required=True, help="推理结果 JSON 文件路径")
    parser.add_argument("--output_dir", type=str, default="./bifact_results")
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--retry_rounds", type=int, default=2, help="Retry failed samples with decreasing concurrency")
    parser.add_argument("--retry_delay", type=float, default=5.0, help="Initial retry delay in seconds (doubles each round)")
    parser.add_argument("--note", type=str, default="", help="实验备注，将作为子文件夹名称")
    parser.add_argument("--flat_output_dir", action="store_true", help="Write directly to --output_dir")
    parser.add_argument("--result_path", default=None, help="Also write the final metrics JSON to this path")
    parser.add_argument("--require_complete", action="store_true", help="Exit with an error if any sample fails evaluation")

    args = parser.parse_args()
    evaluate(args)
