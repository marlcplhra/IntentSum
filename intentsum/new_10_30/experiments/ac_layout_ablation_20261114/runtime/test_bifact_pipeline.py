"""CPU checks for automatic BiFact results, safe resume, and failure reporting."""

import argparse
import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import evaluate_text_bifact_ocr_only as evaluator


class BiFactResultTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.predictions = self.root / "predictions.json"
        self.rows = [{"sample_idx": 1, "gold": "First goal", "pred": "First prediction"},
                     {"sample_idx": 2, "gold": "Second goal", "pred": "Second prediction"}]
        self.predictions.write_text(json.dumps(self.rows), encoding="utf-8")
        self.args = argparse.Namespace(
            predictions_path=str(self.predictions), output_dir=str(self.root / "bifact"),
            max_workers=1, note="test", flat_output_dir=True,
            result_path=str(self.root / "result.json"), require_complete=True,
            retry_rounds=0, retry_delay=0,
        )
        metadata = patch.object(evaluator, "evaluator_metadata", return_value={
            "evaluator_model": "test_model", "evaluator_endpoint_sha256": "test_endpoint",
            "evaluator_prompt_sha256": "test_prompt",
        })
        metadata.start()
        self.addCleanup(metadata.stop)
        self.addCleanup(self.temporary.cleanup)

    @staticmethod
    def score(gold_intent, predicted_intent):
        scores = (1.0, 1.0, 1.0) if gold_intent == "First goal" else (0.5, 0.0, 0.0)
        return {"metrics": dict(zip(("precision", "recall", "f1_score"), scores))}

    def evaluate(self):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return evaluator.evaluate(self.args)

    def test_final_result_uses_per_sample_mean_and_records_coverage(self):
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score):
            result = self.evaluate()
        self.assertEqual(result["precision"], 0.75)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1"], 0.5)  # Mean F1 differs from the F1 of mean P and R.
        self.assertEqual(result["valid_samples"], 2)
        self.assertTrue(result["complete"])
        self.assertEqual(json.loads((self.root / "result.json").read_text()), result)
        self.assertEqual(json.loads((self.root / "bifact/summary.json").read_text()), result)

    def test_resume_reuses_scores_but_changed_predictions_are_evaluated_again(self):
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score):
            self.evaluate()
        with patch.object(evaluator, "evaluate_bifact") as backend:
            self.evaluate()
            backend.assert_not_called()
        self.rows[0]["pred"] = "Updated prediction"
        self.predictions.write_text(json.dumps(self.rows), encoding="utf-8")
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score) as backend:
            result = self.evaluate()
            self.assertEqual(backend.call_count, 2)
        self.assertEqual(result["valid_samples"], 2)
        self.assertEqual(len(list((self.root / "bifact").glob("results_backup_*.csv"))), 1)

    def test_failures_save_partial_results_and_resume_only_failed_samples(self):
        def partial(gold_intent, predicted_intent):
            if gold_intent == "First goal":
                return {"error": "Temporary API failure"}
            return self.score(gold_intent, predicted_intent)

        with patch.object(evaluator, "evaluate_bifact", side_effect=partial):
            with self.assertRaisesRegex(RuntimeError, "1/2"):
                self.evaluate()
        result = json.loads((self.root / "result.json").read_text())
        self.assertFalse(result["complete"])
        self.assertEqual(result["failed_samples"], 1)
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score) as backend:
            result = self.evaluate()
            self.assertEqual(backend.call_count, 1)
        self.assertTrue(result["complete"])

    def test_all_failures_produce_null_metrics_instead_of_false_zero_scores(self):
        with patch.object(evaluator, "evaluate_bifact", return_value={"error": "No credentials"}):
            with self.assertRaisesRegex(RuntimeError, "0/2"):
                self.evaluate()
        result = json.loads((self.root / "result.json").read_text())
        self.assertIsNone(result["f1"])
        self.assertFalse(result["complete"])

    def test_retries_only_failures_and_caches_each_success_once(self):
        self.args.retry_rounds = 2
        self.args.retry_delay = 0.25
        self.args.max_workers = 8
        calls = {row["gold"]: 0 for row in self.rows}

        def intermittent(gold_intent, predicted_intent):
            calls[gold_intent] += 1
            if gold_intent == "First goal":
                if calls[gold_intent] == 1:
                    return {"error": "Temporary API failure"}
                if calls[gold_intent] == 2:
                    raise TimeoutError("API timed out")
            return self.score(gold_intent, predicted_intent)

        with patch.object(evaluator, "evaluate_bifact", side_effect=intermittent), \
                patch.object(evaluator.time, "sleep") as sleep:
            result = self.evaluate()
        self.assertTrue(result["complete"])
        self.assertEqual(calls, {"First goal": 3, "Second goal": 1})
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.25, 0.5])
        with (self.root / "bifact/results.csv").open(newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 2)
        self.assertEqual(json.loads((self.root / "bifact/errors.json").read_text()), [])
        with patch.object(evaluator, "evaluate_bifact") as backend:
            self.evaluate()
            backend.assert_not_called()

    def test_exhausted_retries_keep_errors_and_allow_later_resume(self):
        self.args.retry_rounds = 2

        def partial(gold_intent, predicted_intent):
            if gold_intent == "First goal":
                return {"error": "API unavailable (503)"}
            return self.score(gold_intent, predicted_intent)

        with patch.object(evaluator, "evaluate_bifact", side_effect=partial) as backend:
            with self.assertRaisesRegex(RuntimeError, "1/2.*errors.json"):
                self.evaluate()
            self.assertEqual(backend.call_count, 4)
        self.assertEqual(json.loads((self.root / "bifact/errors.json").read_text()), [
            {"sample_idx": 1, "error": "API unavailable (503)"},
        ])
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score) as backend:
            result = self.evaluate()
            self.assertEqual(backend.call_count, 1)
        self.assertTrue(result["complete"])

    def test_negative_retry_settings_fail_before_api_calls(self):
        for option in ("retry_rounds", "retry_delay"):
            with self.subTest(option=option):
                original = getattr(self.args, option)
                setattr(self.args, option, -1)
                with patch.object(evaluator, "evaluate_bifact") as backend:
                    with self.assertRaisesRegex(ValueError, "retry_rounds and retry_delay"):
                        self.evaluate()
                    backend.assert_not_called()
                setattr(self.args, option, original)

    def test_duplicate_cache_rows_do_not_inflate_sample_count(self):
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score):
            self.evaluate()
        path = self.root / "bifact/results.csv"
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle))
        with path.open("a", newline="") as handle:
            csv.writer(handle).writerow(rows[1])
        with patch.object(evaluator, "evaluate_bifact") as backend:
            result = self.evaluate()
            backend.assert_not_called()
        self.assertEqual(result["valid_samples"], 2)

    def test_changed_sampling_options_invalidate_cached_scores(self):
        metadata = {"evaluator_model": "test_model",
                    "evaluator_request_parameters": {"model": "test_model", "temperature": 0.1}}
        with patch.object(evaluator, "evaluator_metadata", return_value=metadata), \
                patch.object(evaluator, "evaluate_bifact", side_effect=self.score) as backend:
            self.evaluate()
            backend.reset_mock()
            metadata["evaluator_request_parameters"]["temperature"] = 0.0
            self.evaluate()
            self.assertEqual(backend.call_count, 2)
            backend.reset_mock()
            self.evaluate()
            backend.assert_not_called()
            metadata["evaluator_request_parameters"]["seed"] = 42
            self.evaluate()
            self.assertEqual(backend.call_count, 2)

    def test_legacy_sampling_metadata_is_not_reused_as_zero_temperature(self):
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score):
            self.evaluate()
        metadata = {"evaluator_model": "test_model",
                    "evaluator_request_parameters": {"model": "test_model", "temperature": 0.0}}
        with patch.object(evaluator, "evaluator_metadata", return_value=metadata), \
                patch.object(evaluator, "evaluate_bifact", side_effect=self.score) as backend:
            self.evaluate()
            self.assertEqual(backend.call_count, 2)
        self.assertEqual(len(list((self.root / "bifact").glob("results_backup_*.csv"))), 1)

    def test_missing_run_metadata_requires_fresh_evaluation(self):
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score):
            self.evaluate()
        (self.root / "bifact/run_meta.json").unlink()
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score) as backend:
            self.evaluate()
            self.assertEqual(backend.call_count, 2)

    def test_gold_cache_protocol_is_recorded_and_legacy_scores_are_not_mixed(self):
        with patch.object(evaluator, "evaluate_bifact", side_effect=self.score):
            self.evaluate()
        metadata = {"evaluator_model": "test_model",
                    "evaluator_gold_fact_cache": {"directory": "/test/cache/profile1"}}
        with patch.object(evaluator, "evaluator_metadata", return_value=metadata), \
                patch.object(evaluator, "evaluate_bifact", side_effect=self.score) as backend:
            result = self.evaluate()
            self.assertEqual(backend.call_count, 2)
            self.assertEqual(result["evaluator_gold_fact_cache"], metadata["evaluator_gold_fact_cache"])
            backend.reset_mock()
            self.evaluate()
            backend.assert_not_called()
            metadata["evaluator_gold_fact_cache"]["directory"] = "/test/cache/profile2"
            self.evaluate()
            self.assertEqual(backend.call_count, 2)


class BiFactAPIErrorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        environment = patch.dict(os.environ, {"BIFACT_GOLD_CACHE_DIR": temporary.name})
        environment.start()
        self.addCleanup(environment.stop)

    def test_api_errors_keep_original_cause_and_stage(self):
        import bifact_evaluator as backend

        for stage in (1, 2):
            with self.subTest(stage=stage):
                response = RuntimeError("API 调用失败 (TimeoutError): API timed out")
                outputs = [response] if stage == 1 else ["First fact", response]
                with patch.object(backend, "call_llm", side_effect=outputs):
                    result = backend.evaluate_bifact("Gold", "Prediction")
                self.assertIn(f"步骤 {stage}", result["error"])
                self.assertIn("TimeoutError", result["error"])
                self.assertIn("API timed out", result["error"])

    def test_call_llm_does_not_silently_discard_api_errors(self):
        import bifact_evaluator as backend

        with patch.object(backend, "get_client", side_effect=TimeoutError("API timed out")):
            with self.assertRaisesRegex(RuntimeError, "TimeoutError.*API timed out"):
                backend.call_llm("Test prompt")


class AndroidWorldPipelineTests(unittest.TestCase):
    def test_deepseek_launcher_isolates_data_checkpoints_and_results(self):
        scripts = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace = root / "arguments.json"
            runner = root / "python_standin"
            runner.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "Path(os.environ['TEST_PIPELINE_ARGS']).write_text(json.dumps(sys.argv[1:]))\n"
                "raise SystemExit(17)\n",
                encoding="utf-8",
            )
            runner.chmod(0o755)
            environment = dict(os.environ)
            for key in ("DATA_ROOT", "OCR_ROOT", "OUTPUT_DIR", "CKPT_BASE", "SOURCE_ROOT",
                        "MODEL_TYPE", "MODEL_NAME", "SPLIT_MODE", "SEED", "NOTE", "PREDICTIONS_PATH"):
                environment.pop(key, None)
            environment.update(PYTHON=str(runner), TEST_PIPELINE_ARGS=str(trace))
            completed = subprocess.run(
                ["bash", str(scripts / "run_androidworld_deepseek.sh"), "train"],
                env=environment, capture_output=True, text=True,
            )
            self.assertEqual(completed.returncode, 17)  # Stop before any model/API work.
            arguments = json.loads(trace.read_text())

            def argument(option):
                return arguments[arguments.index(option) + 1]

            self.assertTrue(argument("--train_original_data_path").endswith(
                "datasets/androidworld_deepseek_seed42_n15/iid/train"))
            self.assertTrue(argument("--ckpt_base").endswith("checkpoints_androidworld_deepseek_seed42_n15"))
            self.assertIn("results_androidworld_deepseek_seed42_n15", argument("--output_dir"))
            self.assertIn("deepseek_seed42_n15", argument("--note"))

    def test_train_and_inference_automatically_score_and_evaluate_reuses_predictions(self):
        scripts = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "bifact.local.sh"
            config.write_text('BIFACT_API_KEY="test-key"\nBIFACT_BASE_URL="https://bifact.invalid/v1"\nBIFACT_MODEL="test_model_from_config"\n')
            runner = root / "python_standin"
            runner.write_text(f"#!{sys.executable}\n" + textwrap.dedent('''\
                import argparse
                import importlib.util
                import json
                import os
                import sys
                from pathlib import Path

                script = Path(sys.argv[1])
                with open(os.environ["TEST_PIPELINE_TRACE"], "a") as handle:
                    handle.write(script.name + "\\n")
                if script.name.startswith("train_text_"):
                    output = Path(sys.argv[sys.argv.index("--output_dir") + 1])
                    output.mkdir(parents=True, exist_ok=True)
                    (output / "predictions.json").write_text(json.dumps([
                        {"sample_idx": 1, "gold": "Test goal", "pred": "Test prediction"}
                    ]))
                else:
                    assert os.environ["BIFACT_API_KEY"] == "test-key"
                    assert os.environ["BIFACT_BASE_URL"] == "https://bifact.invalid/v1"
                    assert os.environ["BIFACT_MODEL"] == "test_model_from_config"
                    spec = importlib.util.spec_from_file_location("test_evaluator", script)
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    module.evaluator_metadata = lambda: {"evaluator_model": "test"}
                    module.evaluate_bifact = lambda **kwargs: {"metrics": {
                        "precision": 0.5, "recall": 0.5, "f1_score": 0.5}}
                    parser = argparse.ArgumentParser()
                    for key in ("predictions_path", "output_dir", "note", "result_path"):
                        parser.add_argument("--" + key)
                    parser.add_argument("--max_workers", type=int)
                    parser.add_argument("--flat_output_dir", action="store_true")
                    parser.add_argument("--require_complete", action="store_true")
                    module.evaluate(parser.parse_args(sys.argv[2:]))
                '''), encoding="utf-8")
            runner.chmod(0o755)
            for mode in ("train", "inference", "evaluate"):
                with self.subTest(mode=mode):
                    output = root / "output"
                    trace = root / f"{mode}_trace.txt"
                    environment = dict(os.environ, PYTHON=str(runner), OUTPUT_DIR=str(output),
                                       CHECKPOINT_PATH=str(root / "checkpoint.pth"),
                                       TEST_PIPELINE_TRACE=str(trace), SKIP_BIFACT="0",
                                       BIFACT_CONFIG=str(config), BIFACT_API_KEY="",
                                       BIFACT_BASE_URL="", BIFACT_MODEL="")
                    environment.pop("PREDICTIONS_PATH", None)
                    completed = subprocess.run(
                        ["bash", str(scripts / "run_androidworld.sh"), mode],
                        env=environment, capture_output=True, text=True,
                    )
                    self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                    stages = trace.read_text().splitlines()
                    self.assertEqual(stages[-1], "evaluate_text_bifact_ocr_only.py")
                    self.assertEqual(len(stages), 1 if mode == "evaluate" else 2)
                    result = json.loads((output / "result.json").read_text())
                    self.assertEqual(result["f1"], 0.5)
                    self.assertTrue(result["complete"])


if __name__ == "__main__":
    unittest.main()
