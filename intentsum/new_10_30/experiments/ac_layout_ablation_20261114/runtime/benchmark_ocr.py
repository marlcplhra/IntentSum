"""Benchmark PaddleOCR latency and energy on GUI trajectory datasets."""

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path


def scan_trajectories(root: Path, dataset: str) -> list[Path]:
    """Return trajectory directories in a stable order."""
    if dataset == "android_control":
        return sorted(path for path in root.iterdir() if path.is_dir())

    categories = ("general", "google_apps", "install", "single", "web_shopping")
    trajectories = []
    for category in categories:
        category_root = root / category
        if category_root.exists():
            # Preserve the dataset loader's native directory order so seeded
            # latency subsets select the exact same trajectories.
            trajectories.extend(path for path in category_root.iterdir() if path.is_dir())
    return trajectories


def summarize(values: list[float]) -> dict[str, float]:
    """Compute descriptive latency statistics."""
    return {
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main(args: argparse.Namespace) -> None:
    # Set visibility before importing Paddle/PaddleOCR. Inside the process the
    # selected physical GPU is consequently CUDA device 0.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

    import paddle
    from codecarbon import EmissionsTracker
    from paddleocr import PaddleOCR

    root = Path(args.dataset_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    trajectories = scan_trajectories(root, args.dataset)
    if args.sample_size:
        random.seed(args.seed)
        trajectories = [
            trajectories[index]
            for index in sorted(random.sample(range(len(trajectories)), args.sample_size))
        ]
    if args.max_trajectories:
        trajectories = trajectories[: args.max_trajectories]
    if not trajectories:
        raise ValueError(f"No trajectories found under {root}")

    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_rec_score_thresh=args.ocr_thresh,
        text_det_box_thresh=0.3,
        text_det_limit_side_len=960,
        text_det_limit_type='max',
        lang="en",
        ocr_version="PP-OCRv5",
        device="gpu:0",
    )

    first_image = next(iter(sorted(trajectories[0].glob("*.png"))), None)
    if first_image is None:
        raise ValueError(f"First trajectory has no PNG files: {trajectories[0]}")
    for _ in range(args.warmup_images):
        ocr.predict(input=str(first_image))
    paddle.device.synchronize()

    tracker = EmissionsTracker(
        project_name=f"IntentSum_OCR_{args.dataset}",
        output_dir=str(output.parent),
        output_file=f"{output.stem}_codecarbon.csv",
        measure_power_secs=1,
        gpu_ids=[args.gpu],
        log_level="error",
    )
    records = []
    total_images = 0
    tracker.start()
    benchmark_start = time.perf_counter()
    try:
        for index, trajectory in enumerate(trajectories, 1):
            images = sorted(trajectory.glob("*.png"))
            paddle.device.synchronize()
            start = time.perf_counter()
            for image in images:
                ocr.predict(input=str(image))
            paddle.device.synchronize()
            elapsed = time.perf_counter() - start
            total_images += len(images)
            records.append(
                {
                    "trajectory_id": trajectory.name,
                    "num_images": len(images),
                    "latency_seconds": elapsed,
                }
            )
            if index % 25 == 0 or index == len(trajectories):
                print(f"[{index}/{len(trajectories)}] {total_images} images processed", flush=True)
    finally:
        paddle.device.synchronize()
        wall_time = time.perf_counter() - benchmark_start
        emissions_kg = tracker.stop()

    latencies = [record["latency_seconds"] for record in records]
    energy_kwh = float(tracker.final_emissions_data.energy_consumed)
    result = {
        "dataset": args.dataset,
        "dataset_root": str(root.resolve()),
        "gpu_physical_id": args.gpu,
        "ocr_version": "PP-OCRv5",
        "ocr_threshold": args.ocr_thresh,
        "text_det_limit_side_len": 960,
        "text_det_limit_type": "max",
        "warmup_images_excluded": args.warmup_images,
        "sample_size": args.sample_size,
        "sample_seed": args.seed if args.sample_size else None,
        "num_trajectories": len(records),
        "num_images": total_images,
        "wall_time_seconds": wall_time,
        "trajectory_latency_seconds": summarize(latencies),
        "mean_image_latency_seconds": wall_time / total_images,
        "energy_kwh": energy_kwh,
        "emissions_kg_co2eq_codecarbon": float(emissions_kg),
        "carbon_grams_at_474g_per_kwh": energy_kwh * 474,
        "carbon_grams_per_1000_trajectories_at_474g_per_kwh": (
            energy_kwh * 474 * 1000 / len(records)
        ),
        "records": records,
    }
    with output.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    print(json.dumps({key: value for key, value in result.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("aitw", "android_control"), required=True)
    parser.add_argument("--dataset_root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--ocr_thresh", type=float, default=0.9)
    parser.add_argument("--warmup_images", type=int, default=3)
    parser.add_argument("--max_trajectories", type=int)
    parser.add_argument("--sample_size", type=int)
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
