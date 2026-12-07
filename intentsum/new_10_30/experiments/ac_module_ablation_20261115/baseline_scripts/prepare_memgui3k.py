"""Prepare MemGUI-3K's official train/test rollouts for IntentSum."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from androidworld_data import normalize_goal
from memgui3k_data import SCREENSHOT_POLICY, SUCCESS_POLICY, iter_successful_episodes
from prepare_androidworld import link_episodes


def split_training(records: list[dict], seed: int, val_ratio: float) -> dict[str, list[dict]]:
    """Create validation exclusively from official training data, grouping goals."""
    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    groups = defaultdict(list)
    for record in records:
        groups[normalize_goal(record["label"]["goal"])].append(record)
    units = [groups[key] for key in sorted(groups)]
    if len(units) < 2:
        raise ValueError("At least two independent training goals are required")
    random.Random(seed).shuffle(units)
    val_size = min(len(units) - 1, max(1, round(len(units) * val_ratio)))
    return {
        "val": sorted([r for group in units[:val_size] for r in group], key=lambda r: r["episode_id"]),
        "train": sorted([r for group in units[val_size:] for r in group], key=lambda r: r["episode_id"]),
    }


def write_frozen_json(path: Path, value: dict) -> None:
    """Reuse identical exports and reject changes to an existing prepared dataset."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise FileExistsError(f"Prepared data changed; choose a new output_root: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(args: argparse.Namespace) -> dict:
    """Freeze filtered observations, provenance, and original test membership."""
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if output_root == source_root or output_root.is_relative_to(source_root):
        raise ValueError("output_root must be separate from the raw dataset")
    records = {}
    source_counts = {}
    for split in ["train", "test"]:
        counts = Counter()
        rows = list(iter_successful_episodes(source_root, split, counts))
        source_counts[split] = dict(counts)
        limit = getattr(args, f"max_{split}_trajectories")
        if limit != -1 and limit < 1:
            raise ValueError(f"max_{split}_trajectories must be -1 or positive")
        if 0 < limit < len(rows):
            rows = random.Random(args.seed).sample(sorted(rows, key=lambda r: r["episode_id"]), limit)
        records[split] = rows
    train_goals = {normalize_goal(r["label"]["goal"]) for r in records["train"]}
    test_goals = {normalize_goal(r["label"]["goal"]) for r in records["test"]}
    train_ids = {r["label"]["trajectory_id"] for r in records["train"]}
    test_ids = {r["label"]["trajectory_id"] for r in records["test"]}
    if train_goals & test_goals or train_ids & test_ids:
        raise ValueError("Official MemGUI-3K train and test overlap in goals or trajectories")
    splits = split_training(records["train"], args.seed, args.val_ratio)
    splits["test"] = sorted(records["test"], key=lambda r: r["episode_id"])
    if not splits["test"]:
        raise ValueError("No explicitly successful test trajectories")
    all_records = sorted(records["train"] + records["test"], key=lambda r: r["episode_id"])
    if len({r["episode_id"] for r in all_records}) != len(all_records):
        raise ValueError("Duplicate MemGUI-3K trajectory IDs")
    manifest = {
        "schema_version": 1, "dataset": "memgui3k",
        "source_root": str(source_root), "seed": args.seed, "val_ratio": args.val_ratio,
        "success_policy": SUCCESS_POLICY, "screenshot_policy": SCREENSHOT_POLICY,
        "label_policy": "full eval_summary.task_description",
        "removed_actions": ["memory_add", "memory_update", "memory_delete"],
        "max_train_trajectories": args.max_train_trajectories,
        "max_test_trajectories": args.max_test_trajectories,
        "source_counts": source_counts,
        "summary": {name: {"episodes": len(rows),
                           "steps": sum(len(r["input"]["trajectory"]) for r in rows)}
                    for name, rows in splits.items()},
        "splits": {name: [{"episode_id": r["episode_id"], **r["label"]} for r in rows]
                   for name, rows in splits.items()},
    }
    manifest_path = output_root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise FileExistsError(f"Dataset already frozen; choose a new output_root: {manifest_path}")
    for record in all_records:
        directory = output_root / "episodes" / record["episode_id"]
        write_frozen_json(directory / "input.json", record["input"])
        write_frozen_json(directory / "label.json", record["label"])
        record["source_dir"] = str(directory)
    link_episodes(output_root / "all", all_records)
    for name, rows in splits.items():
        link_episodes(output_root / name, rows)
    write_frozen_json(manifest_path, manifest)
    print(json.dumps({"manifest": str(manifest_path), "source_counts": source_counts,
                      "splits": manifest["summary"]}, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", type=Path, default=project.parent / "MemGUI-Agent/data/MemGUI-3K")
    parser.add_argument("--output_root", type=Path, default=project / "datasets/memgui3k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_train_trajectories", type=int, default=-1,
                        help="Seeded limit before train/validation splitting, for smoke runs")
    parser.add_argument("--max_test_trajectories", type=int, default=-1)
    prepare(parser.parse_args())
