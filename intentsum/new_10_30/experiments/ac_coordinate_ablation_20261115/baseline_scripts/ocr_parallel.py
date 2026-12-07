"""Batch OCR jobs with isolated GPU workers and atomic, resumable caches."""

import json
import multiprocessing
import os
import tempfile
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from PIL import Image


@dataclass(frozen=True)
class OCRJob:
    """One source image and its unique destination in the existing cache layout."""

    image_path: Path
    cache_path: Path
    save_visualization: bool = False


def parse_gpu_ids(value: str | None, fallback: int = 0) -> list[int]:
    """Validate explicit physical device indices without consulting GPU state."""
    try:
        gpu_ids = [int(item.strip()) for item in value.split(",")] if value is not None else [fallback]
    except ValueError as exc:
        raise ValueError("gpu_ids must be comma-separated integers") from exc
    if any(item < 0 for item in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("gpu_ids must contain distinct nonnegative GPU indices")
    return gpu_ids


def valid_cache(path: Path, expected_det_params: dict | None = None) -> bool:
    """Accept completed OCR arrays, including valid screens with no recognized text."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        fields = ("rec_texts", "rec_scores", "rec_polys")
        return (
            isinstance(data, dict)
            and all(isinstance(data.get(key), list) for key in fields)
            and len({len(data[key]) for key in fields}) == 1
            and (expected_det_params is None or all(
                data.get('text_det_params', {}).get(key) == value
                for key, value in expected_det_params.items()
            ))
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def write_cache(path: Path, data: dict) -> None:
    """Publish JSON only after writing it completely, so interrupted runs can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.stem}_",
            suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def image_batches(jobs: list[OCRJob], batch_size: int) -> Iterator[list[OCRJob]]:
    """Batch equal-sized images so text detection can stack them without resizing changes."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    groups = defaultdict(list)
    for job in jobs:
        try:
            with Image.open(job.image_path) as image:
                shape = image.size
        except OSError:
            # Keep malformed images isolated; the worker reports their failure.
            yield [job]
            continue
        group = groups[shape]
        group.append(job)
        if len(group) == batch_size:
            yield group
            groups[shape] = []
    yield from (group for group in groups.values() if group)


def build_ocr(options: dict, gpu_id: int) -> Any:
    """Initialize the installed PaddleOCR pipeline with actual image/recognition batches."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["OMP_NUM_THREADS"] = str(options["cpu_threads"])
    from paddleocr import PaddleOCR
    from paddlex.inference.pipelines import load_pipeline_config

    config = load_pipeline_config("OCR")
    config["batch_size"] = options["batch_size"]
    config["SubModules"]["TextDetection"]["batch_size"] = options["batch_size"]
    return PaddleOCR(
        paddlex_config=config, device='cpu' if options.get('device') == 'cpu' else 'gpu:0',
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_rec_score_thresh=options["ocr_thresh"],
        text_det_box_thresh=0.3,
        text_det_limit_side_len=options.get('det_limit_side_len', 960),
        text_det_limit_type=options.get('det_limit_type', 'max'),
        text_recognition_batch_size=options["rec_batch_size"],
        cpu_threads=options["cpu_threads"],
        lang="en", ocr_version="PP-OCRv5",
    )


_WORKER_OCR = None
_WORKER_GPU = None
_WORKER_DET_PARAMS = None


def initialize_worker(options: dict, ranks, factory: Callable = build_ocr) -> None:
    """Load one predictor per process after assigning its physical GPU."""
    global _WORKER_OCR, _WORKER_GPU, _WORKER_DET_PARAMS
    rank = ranks.get()
    _WORKER_GPU = options["gpu_ids"][rank % len(options["gpu_ids"])]
    _WORKER_DET_PARAMS = options.get('expected_det_params')
    print(f"OCR worker {rank}: GPU {_WORKER_GPU}, image batch={options['batch_size']}, "
          f"recognition batch={options['rec_batch_size']}", flush=True)
    _WORKER_OCR = factory(options, _WORKER_GPU)


def process_batch(ocr: Any, jobs: list[OCRJob], gpu_id: int,
                  expected_det_params: dict | None = None) -> dict:
    """Match results by their source paths, never by a potentially reordered position."""
    started = time.perf_counter()
    report = {"processed": 0, "cached": 0, "failures": [], "started": started}
    pending = []
    for job in jobs:
        if valid_cache(job.cache_path, expected_det_params):
            report["cached"] += 1
        else:
            pending.append(job)
    if not pending:
        report["finished"] = time.perf_counter()
        return report
    by_source = defaultdict(list)
    for job in pending:
        by_source[str(job.image_path.resolve())].append(job)
    written = set()
    try:
        inference_start = time.perf_counter()
        results = list(ocr.predict(input=list(by_source)))
        elapsed = time.perf_counter() - inference_start
        result_sources = set()
        for result in results:
            source = result.get("input_path")
            if not isinstance(source, str):
                raise ValueError("OCR result is missing its source input_path")
            source = str(Path(source).resolve())
            if source not in by_source or source in result_sources:
                raise ValueError(f"Unexpected or duplicate OCR result: {source}")
            result_sources.add(source)
        for result in results:
            source = str(Path(result["input_path"]).resolve())
            for job in by_source[source]:
                if job.save_visualization:
                    job.cache_path.parent.mkdir(parents=True, exist_ok=True)
                    result.save_to_img(str(job.cache_path.parent))
                data = dict(result.json["res"])
                fields = ("rec_texts", "rec_scores", "rec_polys")
                if any(not isinstance(data.get(key), list) for key in fields) or len({len(data[key]) for key in fields}) != 1:
                    raise ValueError(f"Invalid OCR result arrays: {source}")
                if expected_det_params is not None and any(
                    data.get('text_det_params', {}).get(key) != value
                    for key, value in expected_det_params.items()
                ):
                    raise ValueError(f"OCR returned unexpected detection parameters: {source}")
                data.update(
                    ocr_time_seconds=round(elapsed / len(by_source), 6),
                    ocr_batch_time_seconds=round(elapsed, 6),
                    ocr_batch_size=len(by_source), ocr_gpu_id=gpu_id,
                )
                write_cache(job.cache_path, data)
                written.add(job.cache_path)
                report["processed"] += 1
        missing = set(by_source) - result_sources
        if missing:
            raise ValueError(f"OCR omitted {len(missing)} input image(s)")
    except Exception as exc:
        report["failures"] = [{"image": str(job.image_path), "error": str(exc)}
                              for job in pending if job.cache_path not in written]
        if not report["failures"]:
            raise
    report["finished"] = time.perf_counter()
    return report


def worker_batch(jobs: list[OCRJob]) -> dict:
    """Run a scheduled batch using the process-local predictor."""
    return process_batch(_WORKER_OCR, jobs, _WORKER_GPU, _WORKER_DET_PARAMS)


def run_jobs(
    jobs: list[OCRJob], options: dict, on_complete: Callable | None = None,
    factory: Callable = build_ocr,
) -> dict:
    """Schedule bounded batches across spawned workers; keep CUDA out of the parent."""
    totals = {"processed": 0, "cached": 0, "failures": [], "batches": 0}
    first_start = None
    last_finish = None

    def record(report):
        nonlocal first_start, last_finish
        totals["processed"] += report["processed"]
        totals["cached"] += report["cached"]
        totals["failures"].extend(report["failures"])
        totals["batches"] += 1
        first_start = report["started"] if first_start is None else min(first_start, report["started"])
        last_finish = report["finished"] if last_finish is None else max(last_finish, report["finished"])
        if on_complete:
            on_complete(report)

    if jobs:
        batches = image_batches(jobs, options["batch_size"])
        if options["workers"] == 1:
            gpu_id = options["gpu_ids"][0]
            ocr = factory(options, gpu_id)
            for batch in batches:
                record(process_batch(ocr, batch, gpu_id, options.get('expected_det_params')))
        else:
            context = multiprocessing.get_context("spawn")
            ranks = context.Queue()
            for index in range(options["workers"]):
                ranks.put(index)
            try:
                with ProcessPoolExecutor(
                    max_workers=options["workers"], mp_context=context,
                    initializer=initialize_worker, initargs=(options, ranks, factory),
                ) as executor:
                    active = set()

                    def refill():
                        while len(active) < options["workers"] * 2:
                            batch = next(batches, None)
                            if batch is None:
                                break
                            active.add(executor.submit(worker_batch, batch))

                    refill()
                    while active:
                        completed, active = wait(active, return_when=FIRST_COMPLETED)
                        for future in completed:
                            record(future.result())
                        refill()
            finally:
                ranks.close()
                ranks.join_thread()
    duration = last_finish - first_start if first_start is not None else 0.0
    totals["processing_wall_seconds"] = duration
    totals["images_per_second"] = totals["processed"] / duration if duration else 0.0
    return totals
