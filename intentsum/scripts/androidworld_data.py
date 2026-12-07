"""Read AndroidWorld's native screenshot/action trajectories without label leakage."""

import json
import math
import unicodedata
from pathlib import Path
from typing import Any


SCREENSHOT_POLICY = "action_before_plus_final_after"


def normalize_goal(goal: str) -> str:
    """Group equal goals despite capitalization, Unicode, or whitespace differences."""
    return " ".join(unicodedata.normalize("NFKC", goal).casefold().split())


def screenshot_path(episode_dir: Path, name: str) -> Path:
    """Resolve a screenshot inside its episode and reject invalid references."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Missing screenshot name in {episode_dir}")
    path = (episode_dir / name).resolve()
    if not path.is_relative_to(episode_dir.resolve()) or not path.is_file():
        raise ValueError(f"Invalid screenshot reference: {episode_dir / name}")
    return path


def read_episode(episode_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate a successful native episode; labels are separate from observations."""
    with (episode_dir / "input.json").open(encoding="utf-8") as handle:
        trajectory = json.load(handle).get("trajectory")
    with (episode_dir / "label.json").open(encoding="utf-8") as handle:
        label = json.load(handle)
    if label.get("is_successful") != 1.0:
        raise ValueError(f"Episode is not successful: {episode_dir}")
    if not isinstance(label.get("goal"), str) or not label["goal"].strip():
        raise ValueError(f"Missing goal: {episode_dir}")
    if not isinstance(label.get("task_template"), str) or not label["task_template"]:
        raise ValueError(f"Missing task_template: {episode_dir}")
    if not isinstance(trajectory, list) or not trajectory:
        raise ValueError(f"Empty trajectory: {episode_dir}")
    for step in trajectory:
        action = step.get("action", {})
        if not action.get("action_type") or action["action_type"] in {"answer", "status"}:
            raise ValueError(f"Non-GUI action in {episode_dir}: {action}")
        screenshot_path(episode_dir, step.get("screenshot"))
    screenshot_path(episode_dir, trajectory[-1].get("after_screenshot"))
    return trajectory, label


def episode_dirs(root: Path) -> list[Path]:
    """Enumerate native episodes or split symlinks in a stable order."""
    if not root.is_dir():
        raise FileNotFoundError(f"AndroidWorld episode root does not exist: {root}")
    directories = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        has_input = (directory / "input.json").is_file()
        has_label = (directory / "label.json").is_file()
        if has_input != has_label:
            raise ValueError(f"Incomplete AndroidWorld episode: {directory}")
        if has_input:
            directories.append(directory)
    if not directories:
        raise ValueError(f"No AndroidWorld episodes found in {root}")
    return directories


def selected_screenshots(episode_dir: Path) -> list[Path]:
    """Use every pre-action screen and only the final post-action screen for OCR."""
    trajectory, _ = read_episode(episode_dir)
    names = [step["screenshot"] for step in trajectory]
    names.append(trajectory[-1]["after_screenshot"])
    return list(dict.fromkeys(screenshot_path(episode_dir, name) for name in names))


def action_anchor(
    step: dict[str, Any], width: int, height: int,
) -> tuple[float, float] | None:
    """Return normalized (y, x); UI indices refer to the BEFORE screen's geometry."""
    action = step["action"]
    x, y = action.get("x"), action.get("y")
    if x is None or y is None:
        index = action.get("index")
        elements = step.get("ui_elements", [])
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(elements):
            box = elements[index].get("bbox_pixels")
            if isinstance(box, dict):
                x = (float(box["x_min"]) + float(box["x_max"])) / 2
                y = (float(box["y_min"]) + float(box["y_max"])) / 2
            else:
                box = elements[index].get("bbox")
                if isinstance(box, dict):
                    x = (float(box["x_min"]) + float(box["x_max"])) * width / 2
                    y = (float(box["y_min"]) + float(box["y_max"])) * height / 2
    if x is None or y is None:
        return None
    anchor = float(y) / height, float(x) / width
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in anchor):
        return None
    return anchor
