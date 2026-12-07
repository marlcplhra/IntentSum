"""CPU checks for screenshot alignment, split leakage, and checkpoint isolation."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from androidworld_data import action_anchor, normalize_goal, selected_screenshots
from OCRTextGUITrajectoryDataset import OCRTextGUITrajectoryDataset
from prepare_androidworld import split_episodes
from training_data import (
    add_data_arguments, build_training_datasets, configure_androidworld_defaults,
    inference_paths,
)


def write_episode(root: Path, name: str, goal: str = "LABEL_ONLY_SENTINEL") -> Path:
    """Create a native episode whose screenshot OCR distinguishes every state."""
    directory = root / name
    directory.mkdir(parents=True)
    steps = []
    actions = [{"action_type": "click", "index": 0},
               {"action_type": "input_text", "text": "ACTION_TEXT_SENTINEL"},
               {"action_type": "scroll", "direction": "down"}]
    for index, action in enumerate(actions):
        before, after = f"{index:04d}_before.png", f"{index:04d}_after.png"
        for filename in (before, after):
            Image.new("RGB", (200, 400), color="white").save(directory / filename)
        steps.append({
            "step": index + 10, "screenshot": before, "after_screenshot": after,
            "action": action, "reasoning": "REASONING_SENTINEL",
            "ui_elements": [{"text": "UI_TREE_SENTINEL", "bbox_pixels": {
                "x_min": 20, "x_max": 60, "y_min": 100, "y_max": 140}}],
        })
    (directory / "input.json").write_text(json.dumps({"trajectory": steps}), encoding="utf-8")
    (directory / "label.json").write_text(json.dumps({
        "goal": goal, "task_template": "TemplateSentinel", "is_successful": 1.0,
    }), encoding="utf-8")
    return directory


def write_ocr(root: Path, episode: Path) -> None:
    """Create OCR for all screens so incorrect AFTER selection is observable."""
    directory = root / episode.name
    directory.mkdir(parents=True)
    for image in episode.glob("*.png"):
        data = {"rec_texts": [image.stem], "rec_scores": [1.0],
                "rec_polys": [[[20, 100], [60, 100], [60, 140], [20, 140]]]}
        (directory / f"{image.stem}_res.json").write_text(json.dumps(data), encoding="utf-8")


class AndroidWorldDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.episode = write_episode(self.root / "all", "episode")
        write_ocr(self.root / "ocr", self.episode)

    def tearDown(self):
        self.temporary.cleanup()

    def load(self, **options):
        return OCRTextGUITrajectoryDataset(
            self.root / "all", self.root / "ocr", dataset_mode="androidworld", **options,
        )[0]

    def test_before_actions_and_final_after_without_private_fields(self):
        row = self.load(max_history_steps=3)
        prompt = row["input_prompt"]
        self.assertEqual(row["target_intent"], "LABEL_ONLY_SENTINEL")
        for text in ("0000_before", "0001_before", "0002_before", "0002_after"):
            self.assertIn(text, prompt)
        for text in ("0000_after", "0001_after", "LABEL_ONLY_SENTINEL",
                     "ACTION_TEXT_SENTINEL", "REASONING_SENTINEL", "UI_TREE_SENTINEL", "TemplateSentinel"):
            self.assertNotIn(text, prompt)
        self.assertIn("Action: TAP on [0]", prompt)
        self.assertIn("Action: TYPE on [0]", prompt)
        self.assertIn("Action: TASK_COMPLETE", prompt)
        self.assertEqual(prompt.count("--- Step"), 4)

    def test_compression_and_truncation_preserve_terminal_observation(self):
        prompt = self.load(max_history_steps=1, compress_history=True)["input_prompt"]
        self.assertIn("0001_before", prompt)
        self.assertIn("Action: TYPE on [0]", prompt)  # Previous tap was outside the retained window.
        self.assertIn("0002_after", prompt)
        self.assertNotIn("0000_before", prompt)
        self.assertNotIn("0002_before", prompt)
        self.assertEqual(prompt.count("--- Step"), 2)

    def test_ocr_scan_omits_intermediate_after_images(self):
        self.assertEqual([p.name for p in selected_screenshots(self.episode)], [
            "0000_before.png", "0001_before.png", "0002_before.png", "0002_after.png",
        ])

    def test_index_and_pixel_coordinates_have_same_anchor(self):
        step = {"action": {"index": 0}, "ui_elements": [{"bbox_pixels": {
            "x_min": 20, "x_max": 60, "y_min": 100, "y_max": 140}}]}
        self.assertEqual(action_anchor(step, 200, 400), (0.3, 0.2))
        self.assertEqual(action_anchor({"action": {"x": 40, "y": 120}}, 200, 400), (0.3, 0.2))
        self.assertIsNone(action_anchor({"action": {"index": 99}}, 200, 400))

    def test_missing_ocr_fails_instead_of_training_on_empty_text(self):
        (self.root / "ocr/episode/0002_after_res.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing AndroidWorld OCR"):
            self.load()

    def test_ablation_and_nonpositive_history(self):
        self.assertNotIn("Action:", self.load(ablation_no_order_no_action=True)["input_prompt"])
        with self.assertRaisesRegex(ValueError, "max_history_steps"):
            self.load(max_history_steps=0)

    def test_frozen_validation_is_used_and_overlapping_goals_rejected(self):
        val = write_episode(self.root / "val", "validation", goal="Different validation goal")
        write_ocr(self.root / "ocr", val)
        train, validation = build_training_datasets(
            train_original_data_path=str(self.root / "all"),
            val_original_data_path=str(self.root / "val"),
            ocr_root=str(self.root / "ocr"), dataset_mode="androidworld", seed=42,
        )
        self.assertEqual(len(train), 1)  # The explicit training split was not split again.
        self.assertEqual(len(validation), 1)
        label_path = val / "label.json"
        label = json.loads(label_path.read_text())
        label["goal"] = " label_only_sentinel "
        label_path.write_text(json.dumps(label))
        with self.assertRaisesRegex(ValueError, "overlap"):
            build_training_datasets(
                train_original_data_path=str(self.root / "all"),
                val_original_data_path=str(self.root / "val"),
                ocr_root=str(self.root / "ocr"), dataset_mode="androidworld", seed=42,
            )

    def test_legacy_datasets_still_load_their_existing_schema(self):
        for mode in ("aitz", "android_control"):
            with self.subTest(mode=mode):
                original = self.root / mode
                episode = original / "general/legacy" if mode == "aitz" else original / "legacy"
                episode.mkdir(parents=True)
                if mode == "aitz":
                    steps = [{"instruction": "Legacy goal", "result_action_type": 4,
                              "result_touch_yx": [0.3, 0.2], "result_lift_yx": [0.3, 0.2],
                              "step_id": 0}]
                else:
                    steps = [{"cleaned_intent": "prefix;Legacy goal", "action_type": "click",
                              "action_x": 40, "action_y": 120, "step_id": 0}]
                (episode / "steps.json").write_text(json.dumps(steps))
                Image.new("RGB", (200, 400)).save(episode / "legacy_0.png")
                ocr = self.root / f"{mode}_ocr"
                cache = ocr / "general/legacy" if mode == "aitz" else ocr / "legacy"
                cache.mkdir(parents=True)
                data = {"rec_texts": ["Legacy screen"], "rec_scores": [1.0],
                        "rec_polys": [[[20, 100], [60, 100], [60, 140], [20, 140]]]}
                (cache / "legacy_0_res.json").write_text(json.dumps(data))
                dataset = OCRTextGUITrajectoryDataset(original, ocr, dataset_mode=mode)
                self.assertEqual(len(dataset), 1)
                self.assertEqual(dataset[0]["target_intent"], "Legacy goal")
                self.assertIn("Legacy screen", dataset[0]["input_prompt"])


class AndroidWorldSplitTests(unittest.TestCase):
    def records(self):
        return [{"episode_id": f"{template}_{index}_{trial}",
                 "task_template": template, "goal": f"{template} goal {index}"}
                for template in ("A", "B", "C", "D", "E")
                for index in range(10) for trial in range(2)]

    def test_iid_is_repeatable_and_equal_goals_do_not_cross_splits(self):
        records = self.records()
        records.append({"episode_id": "duplicate", "task_template": "A", "goal": " A  GOAL 0 "})
        splits = split_episodes(records, seed=42)
        self.assertEqual(splits, split_episodes(list(reversed(records)), seed=42))
        self.assertNotEqual(splits, split_episodes(records, seed=43))
        self.assertEqual(sum(map(len, splits.values())), len(records))
        seen = set()
        for rows in splits.values():
            goals = {normalize_goal(row["goal"]) for row in rows}
            self.assertFalse(seen & goals)
            seen |= goals
        self.assertEqual({r["task_template"] for r in splits["train"]}, {"A", "B", "C", "D", "E"})

    def test_template_ood_unions_templates_with_equal_goals(self):
        records = self.records()
        records.append({"episode_id": "bridge", "task_template": "B", "goal": "A goal 0"})
        splits = split_episodes(records, seed=42, split_mode="template_ood")
        seen = set()
        for rows in splits.values():
            templates = {row["task_template"] for row in rows}
            self.assertFalse(seen & templates)
            self.assertEqual("A" in templates, "B" in templates)
            seen |= templates

    def test_exact_checkpoint_and_separate_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "epoch_003.pth"
            checkpoint.touch()
            original_predictions = root / "predictions.json"
            original_predictions.write_text("original")
            path, result_dir = inference_paths(str(root), str(checkpoint), dataset_mode="androidworld")
            self.assertEqual(path, checkpoint)
            self.assertEqual(result_dir, root / "androidworld")
            self.assertEqual(original_predictions.read_text(), "original")

    def test_dataset_token_defaults_and_explicit_legacy_limit(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--dataset", default="aitz")
        for option in ("ocr_root", "test_ocr_data_path", "test_original_data_path", "ckpt_base"):
            parser.add_argument(f"--{option}", default="legacy")
        add_data_arguments(parser)
        for arguments, expected in [([], 64), (["--dataset", "androidworld"], 384),
                                    (["--dataset", "androidworld", "--max_target_length", "64"], 64)]:
            args = parser.parse_args(arguments)
            configure_androidworld_defaults(args, parser)
            self.assertEqual(args.max_target_length, expected)


if __name__ == "__main__":
    unittest.main()
