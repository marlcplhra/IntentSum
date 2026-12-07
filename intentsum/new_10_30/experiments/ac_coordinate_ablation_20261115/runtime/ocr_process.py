import os
import time
import argparse
from pathlib import Path
from tqdm import tqdm

from androidworld_data import episode_dirs, selected_screenshots
from memgui3k_data import selected_screenshots as memgui_screenshots
from ocr_parallel import OCRJob, parse_gpu_ids, run_jobs, valid_cache, write_cache


def scan_aitw(root_path, subset):
    """AitW (android_in_the_zoo) 目录结构: split/category/trajectory/"""
    sub_dirs = ['general', 'google_apps', 'install', 'single', 'web_shopping']
    all_traj_dirs = []
    for sub in sub_dirs:
        sub_dir_path = root_path / sub
        if not sub_dir_path.exists():
            continue
        for traj_dir in sub_dir_path.iterdir():
            if traj_dir.is_dir():
                all_traj_dirs.append(traj_dir)
    return all_traj_dirs[:subset] if subset else all_traj_dirs


def scan_android_control(root_path, subset):
    """Android-Control 目录结构: split/episode/ (无类别子目录)"""
    all_traj_dirs = []
    if not root_path.exists():
        return all_traj_dirs
    for traj_dir in root_path.iterdir():
        if traj_dir.is_dir():
            all_traj_dirs.append(traj_dir)
    return all_traj_dirs[:subset] if subset else all_traj_dirs


# ==========================================
# 1. 主干流程 (目录遍历 & OCR 处理)
# ==========================================
def main(args):
    started = time.perf_counter()
    gpu_ids = parse_gpu_ids(args.gpu_ids, args.gpu)
    root_path = Path(args.dataset_root)
    output_root = Path(args.output_dir)
    det_limit_side_len = getattr(args, 'det_limit_side_len', 960)
    det_limit_type = getattr(args, 'det_limit_type', 'max')
    expected_det_params = dict(limit_side_len=det_limit_side_len, limit_type=det_limit_type)

    # 根据数据集类型扫描轨迹
    if args.dataset in {'androidworld', 'memgui3k'}:
        all_traj_dirs = episode_dirs(root_path)
        if args.subset:
            all_traj_dirs = all_traj_dirs[:args.subset]
    elif args.dataset == 'android_control':
        # Android-Control: dataset_root 直接就是某个 split 目录 (train/validation/test)
        all_traj_dirs = scan_android_control(root_path, args.subset)
    else:
        # AitW (默认): dataset_root 是 split 目录，下有 category 子目录
        all_traj_dirs = scan_aitw(root_path, args.subset)

    print(f"🔍 数据集目录: {root_path}")
    print(f"🎯 待处理轨迹总数: {len(all_traj_dirs)}")

    # ==========================================
    # 2. 逐条轨迹处理 (带进度条 & 断点续传)
    # ==========================================
    jobs = []
    destinations = {}
    skipped = 0
    pbar = tqdm(all_traj_dirs, desc="扫描 OCR 缓存", unit="traj")
    for traj_dir in pbar:
        traj_id = traj_dir.name
        sub_dir_name = traj_dir.parent.name
        
        # android_control 的 episode 直接在 split 目录下，sub_dir_name 就是 split 名，
        # 已经通过 dataset_name 追加过了，不需要再加一层
        if args.dataset in {'android_control', 'androidworld', 'memgui3k'}:
            out_traj_dir = output_root / traj_id
        else:
            out_traj_dir = output_root / sub_dir_name / traj_id

        if args.dataset == 'memgui3k':
            png_files = memgui_screenshots(traj_dir, getattr(args, "max_history_steps", None))
        elif args.dataset == 'androidworld':
            png_files = selected_screenshots(traj_dir)
        else:
            png_files = sorted(traj_dir.glob("*.png"))
        if not png_files:
            continue

        for img_path in png_files:
            json_path = out_traj_dir / f"{img_path.stem}_res.json"
            source = img_path.resolve()
            destination = json_path.resolve()
            if destination in destinations:
                if destinations[destination] != source:
                    raise ValueError(f"Different images share one OCR cache path: {destination}")
                continue
            destinations[destination] = source
            if valid_cache(json_path, expected_det_params):
                skipped += 1
                continue
            jobs.append(OCRJob(
                image_path=source, cache_path=destination,
                save_visualization=args.dataset not in {"androidworld", "memgui3k"} or args.save_visualizations,
            ))
    options = {
        "batch_size": args.batch_size, "rec_batch_size": args.rec_batch_size,
        "workers": args.workers or len(gpu_ids), "gpu_ids": gpu_ids,
        "cpu_threads": args.cpu_threads, "ocr_thresh": args.ocr_thresh,
        "det_limit_side_len": det_limit_side_len, "det_limit_type": det_limit_type,
        "expected_det_params": expected_det_params,
        "device": getattr(args, 'device', 'gpu'),
    }
    print(f"OCR pending={len(jobs)}, cached={skipped}, workers={options['workers']}, "
          f"device={options['device']}, GPUs={gpu_ids}, image batch={args.batch_size}, recognition batch={args.rec_batch_size}")
    with tqdm(total=len(jobs), desc="OCR 图片进度", unit="img") as progress:
        def completed(report):
            progress.update(report["processed"] + report["cached"] + len(report["failures"]))
            for failure in report["failures"]:
                tqdm.write(f"OCR failed: {failure['image']}: {failure['error']}")

        summary = run_jobs(jobs, options, on_complete=completed)
    summary["cached"] += skipped
    summary.update(
        dataset=args.dataset, dataset_root=str(root_path.resolve()),
        options=options, max_history_steps=args.max_history_steps,
        total_wall_seconds=time.perf_counter() - started,
    )
    write_cache(output_root / "ocr_run_summary.json", summary)
    print(f"OCR processed={summary['processed']}, cached={summary['cached']}, "
          f"failed={len(summary['failures'])}; {summary['images_per_second']:.2f} img/s; output={output_root}")
    if summary["failures"]:
        raise RuntimeError(f"OCR incomplete for {len(summary['failures'])} images; rerun to resume")
    return summary


# ==========================================
# 3. 参数解析
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Trajectory Images and Run OCR")
    parser.add_argument("--dataset", type=str, default="aitw",
                        choices=["aitw", "android_control", "androidworld", "memgui3k"],
                        help="数据集类型: aitw, android_control, androidworld, memgui3k")
    parser.add_argument("--dataset_root", type=str,
                        default="/data/zhanyirui/gui/android_in_the_zoo/train",
                        help="原始数据集根目录")
    parser.add_argument("--output_dir", type=str,
                        default="/data/zhanyirui/gui/android_in_the_zoo_ocr_results",
                        help="OCR 结果保存的根目录")
    parser.add_argument("--subset", type=int, default=None,
                        help="仅抽取前 N 条轨迹做测试")
    parser.add_argument("--ocr_thresh", type=float, default=0.9,
                        help="OCR 文本识别的置信度过滤阈值")
    parser.add_argument('--det_limit_side_len', type=int, default=960,
                        help='Text detector side limit (default 960)')
    parser.add_argument('--det_limit_type', choices=['min', 'max'], default='max',
                        help='Text detector resizing rule (default max); mismatched caches are rebuilt')
    parser.add_argument("--gpu", type=int, default=0,
                        help="使用的 GPU 编号 (默认 0)")
    parser.add_argument('--device', choices=['gpu', 'cpu'], default='gpu',
                        help='Execution device; gpu requires a CUDA-enabled Paddle build')
    parser.add_argument("--gpu_ids", default=None,
                        help="Comma-separated physical GPU indices; overrides --gpu")
    parser.add_argument("--workers", type=int, default=None,
                        help="OCR processes; defaults to one per selected GPU")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Image/detection batch size per process")
    parser.add_argument("--rec_batch_size", type=int, default=6,
                        help="Text recognition crop batch size per process")
    parser.add_argument("--cpu_threads", type=int, default=1,
                        help="CPU inference threads per process")
    parser.add_argument("--save_visualizations", action="store_true",
                        help="Also save annotated OCR images (JSON is sufficient for training)")
    parser.add_argument("--max_history_steps", type=int, default=None,
                        help="MemGUI-3K only: OCR just the last N non-memory records; default all")

    args = parser.parse_args()
    try:
        parse_gpu_ids(args.gpu_ids, args.gpu)
    except ValueError as exc:
        parser.error(str(exc))
    if any(value is not None and value <= 0 for value in (
        args.workers, args.batch_size, args.rec_batch_size, args.cpu_threads, args.subset, args.det_limit_side_len,
    )):
        parser.error("Worker, batch, thread, and subset counts must be positive")
    if args.max_history_steps is not None:
        if args.dataset != "memgui3k" or args.max_history_steps <= 0:
            parser.error("--max_history_steps requires memgui3k and a positive value")

    # 动态追加数据集名到输出目录，避免不同数据集结果混淆
    if args.dataset not in {"androidworld", "memgui3k"}:
        dataset_name = os.path.basename(os.path.normpath(args.dataset_root))
        args.output_dir = os.path.join(args.output_dir, dataset_name)

    main(args)
