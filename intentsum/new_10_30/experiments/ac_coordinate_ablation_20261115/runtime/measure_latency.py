"""
Measure per-sample inference latency for the T5 text2intent model.
Loads a trained checkpoint, warms up GPU, then runs batch_size=1 inference,
reporting mean / median / std / p95 / p99 wall-clock time.

Usage:
  python measure_latency.py \
    --checkpoint ./checkpoints/flan-t5-base_hist7_topk10_ot0.8_bs8_ep30_fix_baap2_5.3final \
    --model /data/zhanyirui/LLM/flan-t5-base \
    --ocr_thresh 0.8 --max_history_steps 7 --top_k 10 \
    --num_samples 500 --warmup 10
"""

import os
import sys
import json
import time
import random
import argparse
import statistics

import torch
from torch.utils.data import DataLoader, Subset

# Ensure same directory so local imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset, text_collate_fn
from train_text_t5_only_ocr import Text2IntentModel, generate_predictions


def measure_latency(
    checkpoint_dir: str,
    model_name: str,
    test_original_path: str,
    test_ocr_path: str,
    ocr_thresh: float = 0.8,
    max_history_steps: int = 7,
    top_k: int = 10,
    compress_history: bool = False,
    num_samples: int = 500,
    warmup: int = 10,
    decode_mode: str = "beam",
    eval_num_beams: int = 4,
    eval_temperature: float = 0.7,
    eval_top_p: float = 0.9,
    eval_do_sample: bool = False,
    ocr_filter_strategy: str = "weighted",
    alpha: float = 0.5,
    ablation_no_order_no_action: bool = False,
    seed: int = 42,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---- resolve checkpoint ----
    if os.path.isfile(checkpoint_dir):
        ckpt_path = checkpoint_dir
    else:
        ckpt_path = os.path.join(checkpoint_dir, "best_model.pth")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)
    print(f"Checkpoint: {ckpt_path}")

    # ---- build dataset ----
    full_dataset = OCRTextGUITrajectoryDataset(
        original_root=test_original_path,
        ocr_root=test_ocr_path,
        ocr_thresh=ocr_thresh,
        max_history_steps=max_history_steps,
        top_k=top_k,
        compress_history=compress_history,
        dataset_mode="aitz",
        ocr_filter_strategy=ocr_filter_strategy,
        alpha=alpha,
        ablation_no_order_no_action=ablation_no_order_no_action,
    )
    total_available = len(full_dataset)
    actual_samples = min(num_samples, total_available)
    random.seed(seed)
    indices = random.sample(range(total_available), actual_samples)
    indices.sort()
    dataset = Subset(full_dataset, indices)
    print(f"Test samples: {actual_samples} / {total_available}")

    # ---- load model ----
    model = Text2IntentModel(model_name=model_name)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print("Model loaded.")

    # ---- warmup ----
    warmup_indices = indices[:warmup]
    warmup_dataset = Subset(full_dataset, warmup_indices)
    warmup_loader = DataLoader(warmup_dataset, batch_size=1, shuffle=False, collate_fn=text_collate_fn)
    print(f"Warming up ({warmup} iterations)...")
    with torch.no_grad():
        for batch in warmup_loader:
            inputs = batch["inputs"]
            if not inputs:
                continue
            _ = generate_predictions(
                model, inputs,
                decode_mode=decode_mode,
                eval_do_sample=eval_do_sample,
                eval_num_beams=eval_num_beams,
                eval_temperature=eval_temperature,
                eval_top_p=eval_top_p,
            )
    if device.type == "cuda":
        torch.cuda.synchronize()
    print("Warmup done.\n")

    # ---- latency measurement (batch_size=1) ----
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=text_collate_fn)
    latencies = []

    with torch.no_grad():
        for batch in loader:
            inputs = batch["inputs"]
            if not inputs:
                continue

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            _ = generate_predictions(
                model, inputs,
                decode_mode=decode_mode,
                eval_do_sample=eval_do_sample,
                eval_num_beams=eval_num_beams,
                eval_temperature=eval_temperature,
                eval_top_p=eval_top_p,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            latencies.append((t1 - t0) * 1000)  # ms

    # ---- statistics ----
    latencies.sort()
    n = len(latencies)
    mean_lat = statistics.mean(latencies)
    median_lat = statistics.median(latencies)
    std_lat = statistics.stdev(latencies) if n > 1 else 0.0
    p95_lat = latencies[int(n * 0.95)] if n > 1 else latencies[0]
    p99_lat = latencies[int(n * 0.99)] if n > 1 else latencies[0]
    min_lat = latencies[0]
    max_lat = latencies[-1]
    throughput = 1000.0 / mean_lat  # samples / second

    print("=" * 55)
    print(f"{'Inference Latency Report':^55}")
    print("=" * 55)
    print(f"  Samples measured : {n}")
    print(f"  Decode mode      : {decode_mode}" + (f" (beams={eval_num_beams})" if decode_mode == "beam" else ""))
    print(f"  Warmup iterations: {warmup}")
    print("-" * 55)
    print(f"  Mean    : {mean_lat:8.2f} ms")
    print(f"  Median  : {median_lat:8.2f} ms")
    print(f"  Std     : {std_lat:8.2f} ms")
    print(f"  Min     : {min_lat:8.2f} ms")
    print(f"  Max     : {max_lat:8.2f} ms")
    print(f"  P95     : {p95_lat:8.2f} ms")
    print(f"  P99     : {p99_lat:8.2f} ms")
    print("-" * 55)
    print(f"  Throughput: {throughput:.2f} samples/s")
    print("=" * 55)

    # Save report
    report = {
        "checkpoint": ckpt_path,
        "model": model_name,
        "decode_mode": decode_mode,
        "eval_num_beams": eval_num_beams,
        "num_samples": n,
        "warmup": warmup,
        "latency_mean_ms": round(mean_lat, 2),
        "latency_median_ms": round(median_lat, 2),
        "latency_std_ms": round(std_lat, 2),
        "latency_min_ms": round(min_lat, 2),
        "latency_max_ms": round(max_lat, 2),
        "latency_p95_ms": round(p95_lat, 2),
        "latency_p99_ms": round(p99_lat, 2),
        "throughput_samples_per_sec": round(throughput, 2),
    }
    report_path = os.path.join(
        os.path.dirname(ckpt_path) if not os.path.isfile(checkpoint_dir) else os.path.dirname(checkpoint_dir),
        "latency_report.json",
    )
    # If ckpt_path is a file and its dirname is the checkpoint dir, save there.
    # If checkpoint_dir is a dir, save there.
    if os.path.isfile(checkpoint_dir):
        report_path = os.path.join(os.path.dirname(checkpoint_dir), "latency_report.json")
    else:
        report_path = os.path.join(checkpoint_dir, "latency_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to: {report_path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure per-sample inference latency")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint directory or .pth file")
    parser.add_argument("--model", type=str, default="/data/zhanyirui/LLM/flan-t5-base")
    parser.add_argument("--test_original_path", type=str, default="/data/zhanyirui/gui/android_in_the_zoo/test")
    parser.add_argument("--test_ocr_path", type=str, default="/data/zhanyirui/gui/android_in_the_zoo_ocr_results/test")
    parser.add_argument("--ocr_thresh", type=float, default=0.8)
    parser.add_argument("--max_history_steps", type=int, default=7)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--compress_history", action="store_true")
    parser.add_argument("--num_samples", type=int, default=500, help="Max samples to measure")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--decode_mode", type=str, default="beam", choices=["beam", "greedy", "sample"])
    parser.add_argument("--eval_num_beams", type=int, default=4)
    parser.add_argument("--eval_temperature", type=float, default=0.7)
    parser.add_argument("--eval_top_p", type=float, default=0.9)
    parser.add_argument("--ocr_filter_strategy", type=str, default="weighted")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--ablation_no_order_no_action", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    measure_latency(
        checkpoint_dir=args.checkpoint,
        model_name=args.model,
        test_original_path=args.test_original_path,
        test_ocr_path=args.test_ocr_path,
        ocr_thresh=args.ocr_thresh,
        max_history_steps=args.max_history_steps,
        top_k=args.top_k,
        compress_history=args.compress_history,
        num_samples=args.num_samples,
        warmup=args.warmup,
        decode_mode=args.decode_mode,
        eval_num_beams=args.eval_num_beams,
        eval_temperature=args.eval_temperature,
        eval_top_p=args.eval_top_p,
        ocr_filter_strategy=args.ocr_filter_strategy,
        alpha=args.alpha,
        ablation_no_order_no_action=args.ablation_no_order_no_action,
        seed=args.seed,
    )
