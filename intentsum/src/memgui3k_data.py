"""Read MemGUI-3K rollouts and export observable inputs for intent prediction."""

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterator


MEMORY_ACTIONS = {"memory_add", "memory_update", "memory_delete"}
SCREENSHOT_POLICY = "released_pre_action_screens_including_success_terminal_screen"
SUCCESS_POLICY = "evaluation.decision == 1 and explicit terminal status == success"


def terminal_status(trajectory: dict[str, Any]) -> str:
    """Read the final executed status, falling back to the final terminate call."""
    steps = trajectory.get("steps") or []
    if not steps:
        return "unknown"
    last = steps[-1]
    action = last.get("action") or []
    if len(action) == 2 and action[0] == "status" and isinstance(action[1], dict):
        match = re.search(
            r"answered with ['\"](success|failure)['\"]",
            str(action[1].get("detail", "")), re.IGNORECASE,
        )
        if match:
            return match.group(1).lower()
    for content in reversed(re.findall(
        r"<tool_call>\s*(.*?)\s*</tool_call>",
        last.get("assistant_response") or "", re.DOTALL,
    )):
        try:
            call = json.loads(content)
        except json.JSONDecodeError:
            continue
        arguments = call.get("arguments", {}) if isinstance(call, dict) else {}
        if isinstance(arguments, dict) and arguments.get("action") == "terminate":
            status = arguments.get("status")
            if status in {"success", "failure"}:
                return status
    return "unknown"


def image_path(image_root: Path, name: str) -> Path:
    """Resolve a released screenshot within the declared image directory."""
    if not isinstance(name, str) or not name:
        raise ValueError("Missing MemGUI-3K screenshot name")
    path = (image_root / name).resolve()
    if not path.is_relative_to(image_root.resolve()) or not path.is_file():
        raise FileNotFoundError(f"Invalid or missing MemGUI-3K screenshot: {path}")
    return path


def observable_action(raw_action: list) -> dict[str, Any]:
    """Keep executed action types and pixel coordinates, excluding generated text."""
    if not isinstance(raw_action, list) or len(raw_action) != 2:
        raise ValueError(f"Invalid MemGUI-3K action: {raw_action}")
    name, details = raw_action
    if name in MEMORY_ACTIONS:
        raise ValueError("Memory actions must be removed before conversion")
    supported = {
        "click", "drag", "input_text", "keyboard_enter", "long_press",
        "navigate_back", "navigate_home", "status", "wait",
    }
    if name not in supported or not isinstance(details, dict):
        raise ValueError(f"Unsupported MemGUI-3K action: {raw_action}")
    action = {"action_type": "scroll" if name == "drag" else name}
    if name in {"click", "long_press"}:
        coordinates = details.get("detail")
        if details.get("detail_type") == "coordinates" and isinstance(coordinates, list) and len(coordinates) >= 2:
            x, y = (float(value) for value in coordinates[:2])
            if not all(math.isfinite(value) for value in (x, y)):
                raise ValueError(f"Invalid action coordinates: {raw_action}")
            action.update(x=x, y=y)
    # Strings in raw records can contain typed content or full agent answers.
    # OCR supplies observable text; none of those strings enter the model input.
    return action


def iter_successful_episodes(
    source_root: Path, split: str, counts: Counter,
) -> Iterator[dict[str, Any]]:
    """Filter whole rollouts, then remove only the three explicit memory actions."""
    path = source_root / f"{split}_trajectories.jsonl"
    images = (source_root / "images").resolve()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            trajectory = json.loads(line)
            counts["source_trajectories"] += 1
            status = terminal_status(trajectory)
            counts[f"terminal_{status}"] += 1
            if status != "success":
                continue
            if trajectory.get("evaluation", {}).get("decision") != 1:
                counts["rejected_by_evaluator"] += 1
                continue
            goal = trajectory.get("eval_summary", {}).get("task_description")
            if not isinstance(goal, str) or not goal.strip():
                raise ValueError(f"Missing task description: {path}:{line_no}")
            trajectory_id = "/".join(str(trajectory[key]) for key in (
                "session", "task_id", "agent", "attempt",
            ))
            identifier = hashlib.sha256(trajectory_id.encode("utf-8")).hexdigest()[:16]
            episode_id = f"{trajectory['task_id']}_{trajectory['attempt']}_{identifier}"
            if Path(episode_id).name != episode_id:
                raise ValueError(f"Invalid episode identifier: {episode_id}")
            steps = []
            removed = 0
            for step in trajectory["steps"]:
                if step["action"][0] in MEMORY_ACTIONS:
                    removed += 1
                    continue
                screenshot = image_path(source_root, step.get("screenshot"))
                if not screenshot.is_relative_to(images):
                    raise ValueError(f"Screenshot is not in the images directory: {screenshot}")
                steps.append({
                    "step": step["step"],
                    "screenshot": screenshot.relative_to(images).as_posix(),
                    "action": observable_action(step["action"]),
                })
            if not steps:
                raise ValueError(f"No non-memory steps: {trajectory_id}")
            counts["kept_trajectories"] += 1
            counts["kept_steps"] += len(steps)
            counts["removed_memory_steps"] += removed
            yield {
                "episode_id": episode_id,
                "input": {"image_root": str(images), "trajectory": steps},
                "label": {
                    "goal": goal.strip(), "is_successful": 1.0,
                    "terminal_status": status, "evaluation_decision": 1,
                    "task_feasible": trajectory.get("evaluation", {}).get("task_feasible"),
                    "trajectory_id": trajectory_id, "source_split": split,
                    "source_line": line_no,
                    "source_record_sha256": hashlib.sha256(line.encode("utf-8")).hexdigest(),
                    "released_steps": len(trajectory["steps"]),
                    "removed_memory_steps": removed,
                },
            }


def read_episode(episode_dir: Path) -> tuple[list[dict], dict, Path]:
    """Read the prepared schema; privileged rollout text is never included."""
    data = json.loads((episode_dir / "input.json").read_text(encoding="utf-8"))
    label = json.loads((episode_dir / "label.json").read_text(encoding="utf-8"))
    if label.get("terminal_status") != "success" or label.get("evaluation_decision") != 1:
        raise ValueError(f"MemGUI-3K episode is not explicitly successful: {episode_dir}")
    if not isinstance(label.get("goal"), str) or not label["goal"].strip():
        raise ValueError(f"Missing MemGUI-3K task description: {episode_dir}")
    steps = data.get("trajectory")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"Empty MemGUI-3K trajectory: {episode_dir}")
    image_root = Path(data["image_root"])
    for step in steps:
        if step.get("action", {}).get("action_type") in MEMORY_ACTIONS:
            raise ValueError(f"Memory action in prepared MemGUI-3K episode: {episode_dir}")
        if not step.get("action", {}).get("action_type"):
            raise ValueError(f"Missing MemGUI-3K action type: {episode_dir}")
        image_path(image_root, step.get("screenshot"))
    return steps, label, image_root


def selected_screenshots(episode_dir: Path, max_history_steps: int | None = None) -> list[Path]:
    """Return each remaining step's released screen, including terminal status."""
    steps, _, image_root = read_episode(episode_dir)
    if max_history_steps is not None:
        if max_history_steps <= 0:
            raise ValueError("max_history_steps must be positive")
        steps = steps[-max_history_steps:]
    return list(dict.fromkeys(image_path(image_root, step["screenshot"]) for step in steps))


def normalize_goal(goal: str) -> str:
    """Group equal goals despite capitalization, Unicode, or whitespace differences."""
    return " ".join(unicodedata.normalize("NFKC", goal).casefold().split())


def episode_dirs(root: Path) -> list[Path]:
    """Enumerate native episodes or split symlinks in a stable order."""
    if not root.is_dir():
        raise FileNotFoundError(f"MemGUI-3K episode root does not exist: {root}")
    directories = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue
        has_input = (directory / "input.json").is_file()
        has_label = (directory / "label.json").is_file()
        if has_input != has_label:
            raise ValueError(f"Incomplete MemGUI-3K episode: {directory}")
        if has_input:
            directories.append(directory)
    if not directories:
        raise ValueError(f"No MemGUI-3K episodes found in {root}")
    return directories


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


def link_episodes(destination: Path, records: list[dict]) -> None:
    """Make idempotent links without overwriting unrelated files or source data."""
    destination.mkdir(parents=True, exist_ok=True)
    expected = {record["episode_id"] for record in records}
    unexpected = {path.name for path in destination.iterdir()} - expected
    if unexpected:
        raise FileExistsError(f"Stale split entries in {destination}: {sorted(unexpected)}")
    for record in records:
        link = destination / record["episode_id"]
        source = Path(record["source_dir"])
        if link.is_symlink() and link.resolve() == source:
            continue
        if link.exists() or link.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {link}")
        link.symlink_to(source, target_is_directory=True)
