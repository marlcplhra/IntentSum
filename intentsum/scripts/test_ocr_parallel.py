"""CPU-only tests for batching, worker routing, and resumable OCR caches."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from ocr_parallel import OCRJob, image_batches, parse_gpu_ids, process_batch, run_jobs, valid_cache, write_cache
from ocr_process import main as process_ocr


class FakeResult(dict):
    @property
    def json(self):
        return {"res": {"input_path": self["input_path"],
                        "rec_texts": [Path(self["input_path"]).name],
                        "rec_scores": [1.0], "rec_polys": [[[0, 0], [5, 0], [5, 5], [0, 5]]]}}


class FakeOCR:
    def __init__(self, omit_last=False, duplicate=False):
        self.calls = []
        self.omit_last = omit_last
        self.duplicate = duplicate

    def predict(self, input):
        self.calls.append(input)
        paths = input[:-1] if self.omit_last else input
        results = [FakeResult(input_path=path) for path in reversed(paths)]
        if self.duplicate:
            results.append(results[0])
        return results


def fake_factory(options, gpu_id):
    """Top-level callable so spawn workers can import it without Paddle or CUDA."""
    return FakeOCR()


class OCRParallelTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.jobs = []
        for index in range(6):
            image = self.root / f"image_{index}.png"
            Image.new("RGB", (20, 40)).save(image)
            self.jobs.append(OCRJob(image, self.root / "cache" / f"image_{index}_res.json"))

    def tearDown(self):
        self.temporary.cleanup()

    def options(self, workers=1):
        return {"workers": workers, "batch_size": 2, "gpu_ids": [7, 9],
                "rec_batch_size": 32, "cpu_threads": 1, "ocr_thresh": 0.0}

    def test_gpu_selection_is_explicit_and_does_not_require_gpu_access(self):
        self.assertEqual(parse_gpu_ids("3, 1"), [3, 1])
        self.assertEqual(parse_gpu_ids(None, 2), [2])
        for value in ["", "1,", "1,1", "-1", "cpu"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_gpu_ids(value)

    def test_reordered_results_stay_with_the_correct_source_and_cache(self):
        report = process_batch(FakeOCR(), self.jobs[:3], 7)
        self.assertEqual(report["processed"], 3)
        self.assertFalse(report["failures"])
        for job in self.jobs[:3]:
            self.assertEqual(json.loads(job.cache_path.read_text())["rec_texts"], [job.image_path.name])

    def test_duplicate_source_is_predicted_once_and_saved_to_both_destinations(self):
        duplicate = OCRJob(self.jobs[0].image_path, self.root / "other" / "image_0_res.json")
        ocr = FakeOCR()
        report = process_batch(ocr, [self.jobs[0], duplicate], 7)
        self.assertEqual(report["processed"], 2)
        self.assertEqual(len(ocr.calls[0]), 1)
        self.assertTrue(valid_cache(duplicate.cache_path))

    def test_partial_valid_cache_is_skipped_before_inference(self):
        process_batch(FakeOCR(), self.jobs[:1], 7)
        ocr = FakeOCR()
        report = process_batch(ocr, self.jobs[:2], 7)
        self.assertEqual(report["cached"], 1)
        self.assertEqual(report["processed"], 1)
        self.assertEqual(ocr.calls[0], [str(self.jobs[1].image_path.resolve())])

    def test_missing_results_are_failures_without_fake_empty_outputs(self):
        report = process_batch(FakeOCR(omit_last=True), self.jobs[:2], 7)
        self.assertEqual(report["processed"], 1)
        self.assertEqual(len(report["failures"]), 1)
        self.assertFalse(self.jobs[1].cache_path.exists())

    def test_duplicate_results_are_rejected_before_writing(self):
        report = process_batch(FakeOCR(duplicate=True), self.jobs[:2], 7)
        self.assertEqual(report["processed"], 0)
        self.assertEqual(len(report["failures"]), 2)
        self.assertFalse(self.jobs[0].cache_path.exists())

    def test_invalid_existing_cache_is_repaired_and_empty_text_is_valid(self):
        job = self.jobs[0]
        job.cache_path.parent.mkdir(parents=True)
        job.cache_path.write_text('{"rec_texts":')
        self.assertFalse(valid_cache(job.cache_path))
        process_batch(FakeOCR(), [job], 7)
        self.assertTrue(valid_cache(job.cache_path))
        write_cache(job.cache_path, {"rec_texts": [], "rec_scores": [], "rec_polys": []})
        self.assertTrue(valid_cache(job.cache_path))

    def test_atomic_write_preserves_previous_cache_on_serialization_failure(self):
        job = self.jobs[0]
        original = {"rec_texts": [], "rec_scores": [], "rec_polys": []}
        write_cache(job.cache_path, original)
        with self.assertRaises(TypeError):
            write_cache(job.cache_path, {"not_json": object()})
        self.assertEqual(json.loads(job.cache_path.read_text()), original)
        self.assertFalse(list(job.cache_path.parent.glob("*.tmp")))

    def test_fully_cached_scan_finishes_without_loading_any_ocr_model(self):
        source = self.root / "source" / "episode_0"
        source.mkdir(parents=True)
        Image.new("RGB", (20, 40)).save(source / "screen.png")
        output = self.root / "scan_cache"
        write_cache(output / "episode_0/screen_res.json",
                    {"rec_texts": [], "rec_scores": [], "rec_polys": [],
                     "text_det_params": {"limit_side_len": 960, "limit_type": "max"}})
        args = argparse.Namespace(
            dataset="android_control", dataset_root=str(source.parent), output_dir=str(output),
            subset=None, max_history_steps=None, save_visualizations=False,
            gpu=0, gpu_ids="7,9", workers=2, batch_size=4, rec_batch_size=32,
            cpu_threads=1, ocr_thresh=0.0,
        )
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            summary = process_ocr(args)
        self.assertEqual(summary["cached"], 1)
        self.assertEqual(summary["processed"], 0)
        self.assertTrue((output / "ocr_run_summary.json").is_file())

    def test_mixed_image_dimensions_are_not_stacked_into_one_detection_batch(self):
        Image.new("RGB", (40, 20)).save(self.jobs[1].image_path)
        batches = list(image_batches(self.jobs, 4))
        self.assertEqual(sum(map(len, batches)), len(self.jobs))
        for batch in batches:
            sizes = []
            for job in batch:
                with Image.open(job.image_path) as image:
                    sizes.append(image.size)
            self.assertEqual(len(set(sizes)), 1)

    def test_changed_detector_settings_invalidate_a_structurally_valid_cache(self):
        path = self.jobs[0].cache_path
        data = {"rec_texts": [], "rec_scores": [], "rec_polys": [],
                "text_det_params": {"limit_side_len": 64, "limit_type": "min"}}
        write_cache(path, data)
        expected = {"limit_side_len": 960, "limit_type": "max"}
        self.assertTrue(valid_cache(path))
        self.assertFalse(valid_cache(path, expected))
        data['text_det_params'] = expected
        write_cache(path, data)
        self.assertTrue(valid_cache(path, expected))
        data['text_det_params'] = None
        write_cache(path, data)
        self.assertFalse(valid_cache(path, expected))

    def test_wrong_runtime_scale_is_reported_without_publishing_a_cache(self):
        report = process_batch(FakeOCR(), self.jobs[:1], 0,
                               {"limit_side_len": 960, "limit_type": "max"})
        self.assertEqual(report['processed'], 0)
        self.assertEqual(len(report['failures']), 1)
        self.assertFalse(self.jobs[0].cache_path.exists())

    def test_spawned_workers_write_disjoint_complete_outputs_and_can_resume(self):
        report = run_jobs(self.jobs, self.options(workers=2), factory=fake_factory)
        self.assertEqual(report["processed"], 6)
        self.assertFalse(report["failures"])
        for job in self.jobs:
            data = json.loads(job.cache_path.read_text())
            self.assertEqual(data["rec_texts"], [job.image_path.name])
            self.assertIn(data["ocr_gpu_id"], [7, 9])
        resumed = run_jobs(self.jobs, self.options(workers=2), factory=fake_factory)
        self.assertEqual(resumed["cached"], 6)
        self.assertEqual(resumed["processed"], 0)


if __name__ == "__main__":
    unittest.main()
