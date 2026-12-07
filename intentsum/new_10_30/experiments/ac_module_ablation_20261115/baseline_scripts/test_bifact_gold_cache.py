"""Offline checks of persistent, concurrent Gold-fact reuse in BiFact."""
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import bifact_evaluator as backend


class GoldFactCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        environment = dict(os.environ)
        for key in ("BIFACT_REASONING_EFFORT", "BIFACT_SEED"):
            environment.pop(key, None)
        environment.update(BIFACT_GOLD_CACHE_DIR=str(self.root), BIFACT_TEMPERATURE="0")
        patches = [patch.dict(os.environ, environment, clear=True),
                   patch.object(backend, "MODEL_NAME", "gpt-4o-2024-11-20"),
                   patch.object(backend, "BASE_URL", "https://judge.invalid/v1")]
        for active_patch in patches:
            active_patch.start()
            self.addCleanup(active_patch.stop)

    def test_same_gold_different_predictions_reuse_facts_and_only_rescore(self):
        gold = 'Create a gallery named "旅行".'
        facts = ['Create a gallery', 'gallery named "旅行"']
        evaluation = json.dumps({
            "expert_fact_coverage": [{"label": "C"}, {"label": "M"}],
            "predicted_fact_accuracy": [{"label": "C"}],
        })
        with patch.object(backend, "call_llm", side_effect=[
                ' Create a gallery\n\n gallery named "旅行" \n', evaluation, evaluation]) as llm:
            first = backend.evaluate_bifact(gold, "Create a gallery")
            second = backend.evaluate_bifact(gold, "Make a new gallery")
        self.assertEqual(first["gold_facts"], facts)
        self.assertEqual(second["gold_facts"], facts)
        self.assertEqual(first["metrics"], {"precision": 1.0, "recall": 0.5, "f1_score": 0.667})
        self.assertEqual(llm.call_count, 3)
        for call, prediction in zip(llm.call_args_list[1:], ("Create a gallery", "Make a new gallery")):
            self.assertTrue(call.kwargs["expect_json"])
            self.assertEqual(call.args[0], backend.PROMPT_PART_2.format(
                gold_intent=gold, predicted_intent=prediction,
                expert_facts_list=json.dumps(facts, ensure_ascii=False)))
        paths = list(self.root.rglob("*.json"))
        self.assertEqual(len(paths), 1)
        record = json.loads(paths[0].read_text())
        self.assertEqual(record["gold_intent"], gold)
        self.assertEqual(record["gold_facts"], facts)
        self.assertNotIn("https://judge.invalid", paths[0].read_text())

    def test_second_stage_failure_preserves_gold_for_retry(self):
        with patch.object(backend, "call_llm", side_effect=["One fact", TimeoutError("Offline timeout")]):
            result = backend.evaluate_bifact("Gold", "Prediction")
        self.assertIn("步骤 2", result["error"])
        with patch.object(backend, "call_llm") as llm:
            self.assertEqual(backend.get_gold_facts("Gold"), ["One fact"])
            llm.assert_not_called()

    def test_empty_and_failed_decompositions_are_not_cached(self):
        for output in (None, "", " \n \t", TimeoutError("Offline timeout")):
            with self.subTest(output=output):
                with patch.object(backend, "call_llm", side_effect=[output]):
                    result = backend.evaluate_bifact("Gold", "Prediction")
                self.assertIn("步骤 1", result["error"])
                self.assertEqual(list(self.root.rglob("*.json")), [])
        with patch.object(backend, "call_llm", return_value="Recovered"):
            self.assertEqual(backend.get_gold_facts("Gold"), ["Recovered"])

    def test_threaded_duplicate_gold_is_decomposed_once(self):
        start = threading.Barrier(8)

        def request():
            start.wait(timeout=5)
            return backend.get_gold_facts("Shared goal")

        def slow_api(*args, **kwargs):
            time.sleep(0.05)
            return "Shared fact"

        with patch.object(backend, "call_llm", side_effect=slow_api) as llm, \
                concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(lambda _: request(), range(8)))
        self.assertEqual(results, [["Shared fact"]] * 8)
        self.assertEqual(llm.call_count, 1)

    def test_different_gold_decompositions_remain_concurrent(self):
        both_calls = threading.Barrier(2)

        def slow_api(prompt, **kwargs):
            both_calls.wait(timeout=5)
            return prompt.rsplit("Sentence: ", 1)[1].split("\n")[0]

        with patch.object(backend, "call_llm", side_effect=slow_api), \
                concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(backend.get_gold_facts, ("Goal A", "Goal B")))
        self.assertEqual(results, [["Goal A"], ["Goal B"]])
        self.assertEqual(len(list(self.root.rglob("*.json"))), 2)

    def test_processes_share_persistent_cache_and_lock(self):
        # Separate interpreters emulate independent experiment launches and restarts.
        script = '''
import json, os, time
from pathlib import Path
import bifact_evaluator as backend
backend.MODEL_NAME = "gpt-4o-2024-11-20"
backend.BASE_URL = "https://judge.invalid/v1"
def fake_call(*args, **kwargs):
    with (Path(os.environ["BIFACT_GOLD_CACHE_DIR"]) / "api_calls.txt").open("a") as handle:
        handle.write("call\\n")
    time.sleep(0.1)
    return "Persistent fact"
backend.call_llm = fake_call
print(json.dumps(backend.get_gold_facts("Shared across runs")))
'''
        scripts = Path(__file__).resolve().parent
        processes = [subprocess.Popen([sys.executable, "-c", script], cwd=scripts,
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                     for _ in range(4)]
        try:
            for process in processes:
                stdout, stderr = process.communicate(timeout=20)
                self.assertEqual(process.returncode, 0, stderr)
                self.assertEqual(json.loads(stdout), ["Persistent fact"])
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        # A later process still loads the disk entry without requesting decomposition.
        completed = subprocess.run([sys.executable, "-c", script], cwd=scripts,
                                   capture_output=True, text=True, timeout=20)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), ["Persistent fact"])
        self.assertEqual((self.root / "api_calls.txt").read_text().splitlines(), ["call"])

    def test_changed_decomposition_settings_use_separate_cache(self):
        with patch.object(backend, "call_llm", return_value="Original fact"):
            backend.get_gold_facts("Gold")
        changes = [patch.dict(os.environ, {"BIFACT_TEMPERATURE": "0.1"}),
                   patch.object(backend, "MODEL_NAME", "another-model"),
                   patch.object(backend, "BASE_URL", "https://another.invalid/v1"),
                   patch.object(backend, "PROMPT_PART_1", "Changed: {gold_intent}"),
                   patch.object(backend, "SYSTEM_PROMPT", "Different instructions")]
        for change in changes:
            with change, patch.object(backend, "call_llm", return_value="New fact") as llm:
                self.assertEqual(backend.get_gold_facts("Gold"), ["New fact"])
                self.assertEqual(llm.call_count, 1)
        with patch.object(backend, "PROMPT_PART_2", "Different scoring prompt"), \
                patch.object(backend, "call_llm") as llm:
            self.assertEqual(backend.get_gold_facts("Gold"), ["Original fact"])
            llm.assert_not_called()

    def test_invalid_cache_is_reported_without_silent_replacement(self):
        with patch.object(backend, "call_llm", return_value="Original fact"):
            backend.get_gold_facts("Gold")
        path, = self.root.rglob("*.json")
        original = json.loads(path.read_text())
        invalid = ["{broken", "[]", json.dumps(dict(original, gold_facts=[])),
                   json.dumps(dict(original, gold_facts=[None])),
                   json.dumps(dict(original, gold_intent="Other Gold")),
                   json.dumps(dict(original, decomposition={}))]
        for content in invalid:
            with self.subTest(content=content):
                path.write_text(content)
                with patch.object(backend, "call_llm") as llm:
                    result = backend.evaluate_bifact("Gold", "Prediction")
                self.assertIn("步骤 1", result["error"])
                llm.assert_not_called()
                self.assertEqual(path.read_text(), content)

    def test_interrupted_write_does_not_publish_partial_cache(self):
        with patch.object(backend, "call_llm", return_value="One fact"), \
                patch.object(backend.os, "replace", side_effect=OSError("Simulated write error")):
            result = backend.evaluate_bifact("Gold", "Prediction")
        self.assertIn("步骤 1", result["error"])
        self.assertEqual(list(self.root.rglob("*.json")), [])
        self.assertEqual(list(self.root.rglob("*.tmp")), [])
        with patch.object(backend, "call_llm", return_value="One fact"):
            self.assertEqual(backend.get_gold_facts("Gold"), ["One fact"])


if __name__ == "__main__":
    unittest.main()
