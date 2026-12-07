"""CPU checks for MemGUI-3K filtering, split membership, and observable inputs."""

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from memgui3k_data import (
    MEMORY_ACTIONS, image_path, read_episode, selected_screenshots, terminal_status,
)
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from prepare_memgui3k import prepare, split_training
from training_data import (
    add_data_arguments, configure_androidworld_defaults, guard_inference_destination,
)


def raw_trajectory(root: Path, task_id: str, status: str = "success") -> dict:
    """Make a rollout containing all memory types and deliberately private text."""
    actions = [
        ["click", {"detail_type": "coordinates", "detail": [40, 120]}],
        ["memory_add", {"detail_type": "string", "detail": "MEMORY_SENTINEL"}],
        ["memory_update", {"detail_type": "string", "detail": "MEMORY_SENTINEL"}],
        ["input_text", {"detail_type": "string", "detail": "TYPED_TEXT_SENTINEL"}],
        ["memory_delete", {"detail_type": "string", "detail": "MEMORY_SENTINEL"}],
        ["drag", {"detail_type": "string", "detail": "EXECUTION_TEXT_SENTINEL"}],
        ["status", {"detail_type": "string", "detail": f"The agent thinks the task has finished and answered with '{status}'."}],
    ]
    steps = []
    for number, action in enumerate(actions, 1):
        name = f"{task_id}_{number}.png"
        Image.new("RGB", (200, 400), color="white").save(root / "images" / name)
        steps.append({
            "step": number, "action": action, "screenshot": f"images/{name}",
            "is_reasonable": number != 4,
            "user_prompt": "USER_GOAL_SENTINEL",
            "assistant_response": "<folding>FOLDING_SENTINEL</folding><thinking>THINKING_SENTINEL</thinking>",
        })
    if status == "unknown":
        steps[-1]["action"] = ["wait", {"detail_type": "string", "detail": "No action has been taken."}]
    return {"task_id": task_id, "session": "session", "agent": "agent", "attempt": "attempt_1",
            "evaluation": {"decision": 1, "task_feasible": True},
            "eval_summary": {"task_description": f"LABEL_ONLY_SENTINEL {task_id}"},
            "steps": steps}


class MemGUI3KTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "raw"
        (self.source / "images").mkdir(parents=True)
        self.raw_train = [raw_trajectory(self.source, f"train_{number}") for number in range(8)]
        # The user's status policy does not additionally exclude infeasibility flags.
        self.raw_train[0]["evaluation"]["task_feasible"] = False
        self.raw_train.extend([raw_trajectory(self.source, "failed", "failure"),
                               raw_trajectory(self.source, "unknown", "unknown")])
        raw_test = [raw_trajectory(self.source, f"test_{number}") for number in range(3)]
        raw_test.append(raw_trajectory(self.source, "test_failed", "failure"))
        for split, rows in [("train", self.raw_train), ("test", raw_test)]:
            (self.source / f"{split}_trajectories.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
            )
        self.args = argparse.Namespace(
            source_root=self.source, output_root=self.root / "prepared", seed=42,
            val_ratio=0.25, max_train_trajectories=-1, max_test_trajectories=-1,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.manifest = prepare(self.args)
        self.episodes = sorted((self.args.output_root / "all").iterdir())
        self.ocr_root = self.root / "ocr"
        for episode in self.episodes:
            cache = self.ocr_root / episode.name
            cache.mkdir(parents=True)
            for screenshot in selected_screenshots(episode):
                value = {"rec_texts": [f"SCREEN_{screenshot.stem}"], "rec_scores": [1.0],
                         "rec_polys": [[[20, 100], [60, 100], [60, 140], [20, 140]]]}
                (cache / f"{screenshot.stem}_res.json").write_text(json.dumps(value))

    def tearDown(self):
        self.temporary.cleanup()

    def test_whole_trajectory_status_filter_and_only_memory_removal(self):
        counts = self.manifest["source_counts"]["train"]
        self.assertEqual(counts["kept_trajectories"], 8)
        self.assertEqual(counts["terminal_failure"], 1)
        self.assertEqual(counts["terminal_unknown"], 1)
        for episode in self.episodes:
            steps, label, _ = read_episode(episode)
            self.assertEqual([step["step"] for step in steps], [1, 4, 6, 7])
            self.assertFalse({s["action"]["action_type"] for s in steps} & MEMORY_ACTIONS)
            self.assertEqual(label["removed_memory_steps"], 3)
            self.assertEqual(label["terminal_status"], "success")
            self.assertIn("input_text", [s["action"]["action_type"] for s in steps])

    def test_original_test_is_preserved_and_validation_uses_train_only(self):
        self.assertEqual({name: value["episodes"] for name, value in self.manifest["summary"].items()},
                         {"train": 6, "val": 2, "test": 3})
        for split, rows in self.manifest["splits"].items():
            self.assertTrue(all(r["source_split"] == ("test" if split == "test" else "train") for r in rows))
        sets = [{r["trajectory_id"] for r in rows} for rows in self.manifest["splits"].values()]
        self.assertEqual(len(set.union(*sets)), sum(map(len, sets)))

    def test_duplicate_goals_stay_together_and_split_is_repeatable(self):
        records = [{"episode_id": str(i), "label": {"goal": f"Goal {i // 2}"}} for i in range(12)]
        first = split_training(records, 42, 0.25)
        second = split_training(list(reversed(records)), 42, 0.25)
        self.assertEqual(first, second)
        self.assertFalse({r["label"]["goal"] for r in first["train"]} &
                         {r["label"]["goal"] for r in first["val"]})

    def test_input_excludes_labels_memory_prompts_reasoning_and_typed_strings(self):
        with contextlib.redirect_stdout(io.StringIO()):
            dataset = OCRTextGUITrajectoryDataset(
                self.args.output_root / "test", self.ocr_root, dataset_mode="memgui3k",
                max_history_steps=3, top_k=10, ocr_thresh=0.8,
            )
        for row in dataset:
            prompt = row["input_prompt"]
            for private in ["LABEL_ONLY_SENTINEL", "MEMORY_SENTINEL", "USER_GOAL_SENTINEL",
                            "THINKING_SENTINEL", "FOLDING_SENTINEL", "TYPED_TEXT_SENTINEL",
                            "EXECUTION_TEXT_SENTINEL"]:
                self.assertNotIn(private, prompt)
            self.assertTrue(row["target_intent"].startswith("LABEL_ONLY_SENTINEL"))
            self.assertIn("Action: TYPE on [0]", prompt)
            self.assertIn("Action: SCROLL", prompt)
            self.assertIn("Action: TASK_COMPLETE", prompt)
            self.assertEqual(prompt.count("--- Step"), 3)
            self.assertNotIn("_1'", prompt)  # Initial tap is outside the history window.

    def test_missing_ocr_fails_and_terminal_screen_is_not_duplicated(self):
        episode = next((self.args.output_root / "test").iterdir())
        screens = selected_screenshots(episode)
        self.assertEqual(len(screens), 4)
        self.assertEqual(selected_screenshots(episode, max_history_steps=2), screens[-2:])
        (self.ocr_root / episode.name / f"{screens[-1].stem}_res.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing MemGUI-3K OCR"):
            OCRTextGUITrajectoryDataset(self.args.output_root / "test", self.ocr_root,
                                        dataset_mode="memgui3k")

    def test_pointer_filter_precedes_top_k_and_rebuilds_action_ids(self):
        episode = next((self.args.output_root / "test").iterdir())
        for screenshot in selected_screenshots(episode):
            cache = self.ocr_root / episode.name / f"{screenshot.stem}_res.json"
            cache.write_text(json.dumps({
                'rec_texts': ['P:0/1', 'dX:0.0', 'dY:0.0', 'VISIBLE_FIELD'],
                'rec_scores': [1.0] * 4,
                'rec_polys': [
                    [[0, 0], [50, 0], [50, 5], [0, 5]],
                    [[50, 0], [100, 0], [100, 5], [50, 5]],
                    [[100, 0], [150, 0], [150, 5], [100, 5]],
                    [[20, 100], [60, 100], [60, 140], [20, 140]],
                ],
            }))
        with contextlib.redirect_stdout(io.StringIO()):
            clean = OCRTextGUITrajectoryDataset(
                self.args.output_root / 'test', self.ocr_root,
                dataset_mode='memgui3k', max_history_steps=3, top_k=1,
                ocr_filter_strategy='top_down',
            )
            legacy = OCRTextGUITrajectoryDataset(
                self.args.output_root / 'test', self.ocr_root,
                dataset_mode='memgui3k', max_history_steps=3, top_k=1,
                ocr_filter_strategy='top_down', remove_debug_overlay=False,
            )
        clean_prompt = next(row['input_prompt'] for row in clean if Path(row['traj_path']).name == episode.name)
        legacy_prompt = next(row['input_prompt'] for row in legacy if Path(row['traj_path']).name == episode.name)
        self.assertNotIn('dX:', clean_prompt)
        self.assertIn('VISIBLE_FIELD', clean_prompt)
        self.assertIn('Action: TYPE on [0]', clean_prompt)
        self.assertIn('P:0/1', legacy_prompt)

    def test_prepare_is_idempotent_and_changed_protocol_is_rejected(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.manifest, prepare(self.args))
        self.args.seed = 43
        with self.assertRaises(FileExistsError):
            prepare(self.args)

    def test_success_fallback_and_executed_failure_precedence(self):
        trajectory = self.raw_train[-1]
        trajectory["steps"][-1]["assistant_response"] = (
            '<tool_call>{"arguments":{"action":"terminate","status":"success"}}</tool_call>'
        )
        self.assertEqual(terminal_status(trajectory), "success")
        trajectory["steps"][-1]["action"] = self.raw_train[-2]["steps"][-1]["action"]
        self.assertEqual(terminal_status(trajectory), "failure")

    def test_image_paths_cannot_escape_the_declared_root(self):
        with self.assertRaises(FileNotFoundError):
            image_path(self.source / "images", "../train_trajectories.jsonl")

    def test_memgui_defaults_keep_full_labels_and_official_test_directory(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--dataset", default="memgui3k")
        for option in ["ocr_root", "test_ocr_data_path", "test_original_data_path", "ckpt_base"]:
            parser.add_argument(f"--{option}", default="legacy")
        add_data_arguments(parser)
        args = parser.parse_args([])
        configure_androidworld_defaults(args, parser)
        self.assertEqual(args.max_target_length, 384)
        self.assertTrue(args.test_original_data_path.endswith("datasets/memgui3k/test"))
        self.assertTrue(args.val_original_data_path.endswith("datasets/memgui3k/val"))

    def test_inference_destination_rejects_a_different_checkpoint_or_budget(self):
        destination = self.root / "results"
        destination.mkdir()
        (destination / "inference_config.json").write_text(json.dumps({
            "checkpoint_path": "/checkpoints/src1024/best_model.pth",
            "max_source_length": 1024,
            "max_target_length": 500,
            "context_mode": "evidence",
        }))
        guard_inference_destination(
            destination, checkpoint_path="/checkpoints/src1024/best_model.pth",
            max_source_length=1024, max_target_length=500, context_mode="evidence",
        )
        with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
            guard_inference_destination(
                destination, checkpoint_path="/checkpoints/src1536/best_model.pth",
                max_source_length=1536, max_target_length=500, context_mode="evidence",
            )


if __name__ == "__main__":
    unittest.main()
