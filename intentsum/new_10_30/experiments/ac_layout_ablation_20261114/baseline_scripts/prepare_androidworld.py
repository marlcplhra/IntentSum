"""Create reproducible AndroidWorld splits as symlinks, keeping equal goals together."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from androidworld_data import SCREENSHOT_POLICY, episode_dirs, normalize_goal, read_episode


def split_episodes(
    records: list[dict], seed: int = 42, split_mode: str = "iid",
    train_ratio: float = 0.8, val_ratio: float = 0.1,
) -> dict[str, list[dict]]:
    """Split goal groups; IID stratifies by template, OOD holds out whole templates."""
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 - train_ratio:
        raise ValueError("Ratios must leave nonempty train, validation, and test portions")
    if split_mode not in {"iid", "template_ood"}:
        raise ValueError(f"Unknown split mode: {split_mode}")
    # Union equal goals; OOD also unions equal templates. A goal can span templates.
    parents = list(range(len(records)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, record in enumerate(records):
        keys = [("goal", normalize_goal(record["goal"]))]
        if split_mode == "template_ood":
            keys.append(("template", record["task_template"]))
        for key in keys:
            if key in seen:
                parents[find(index)] = find(seen[key])
            seen[key] = index
    groups = defaultdict(list)
    for index, record in enumerate(records):
        groups[find(index)].append(record)
    strata = defaultdict(list)
    for group in groups.values():
        templates = tuple(sorted({record["task_template"] for record in group}))
        strata[templates if split_mode == "iid" else ()].append(group)

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for stratum in sorted(strata):
        units = sorted(strata[stratum], key=lambda unit: min(r["episode_id"] for r in unit))
        rng.shuffle(units)
        count = len(units)
        # A fixed goal cannot occur in both train and test. Such templates stay in train.
        if count == 1:
            counts = [1, 0, 0]
        elif count == 2:
            counts = [1, 0, 1]
        else:
            n_val = max(1, round(count * val_ratio))
            n_test = max(1, round(count * (1 - train_ratio - val_ratio)))
            n_train = max(1, count - n_val - n_test)
            if n_train + n_val + n_test != count:
                n_val = min(n_val, count - 2)
                n_test = count - n_train - n_val
            counts = [n_train, n_val, n_test]
        offset = 0
        for split, size in zip(splits, counts):
            for group in units[offset:offset + size]:
                splits[split].extend(group)
            offset += size
    for split in splits:
        splits[split].sort(key=lambda record: record["episode_id"])
    if any(not part for part in splits.values()):
        raise ValueError("Not enough independent goals/templates for three nonempty splits")
    for first, second in [("train", "val"), ("train", "test"), ("val", "test")]:
        for field in ("episode_id", "goal") + (("task_template",) if split_mode == "template_ood" else ()):
            left = {normalize_goal(r[field]) if field == "goal" else r[field] for r in splits[first]}
            right = {normalize_goal(r[field]) if field == "goal" else r[field] for r in splits[second]}
            if left & right:
                raise AssertionError(f"Split leakage in {field}: {first}, {second}")
    return splits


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


def prepare(args: argparse.Namespace) -> dict:
    """Validate native exports, create splits, and freeze provenance in a manifest."""
    records = []
    for directory in episode_dirs(args.source_root):
        trajectory, label = read_episode(directory)
        hashes = {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("input.json", "label.json")
        }
        records.append({
            "episode_id": directory.name, "source_dir": str(directory.resolve()),
            "goal": label["goal"], "task_template": label["task_template"],
            "seed": label.get("seed"), "instance_id": label.get("instance_id"),
            "num_actions": len(trajectory), "source_sha256": hashes,
        })
    splits = split_episodes(records, args.seed, args.split_mode, args.train_ratio, args.val_ratio)
    manifest = {
        "schema_version": 1, "source_root": str(args.source_root.resolve()),
        "seed": args.seed, "split_mode": args.split_mode,
        "requested_ratios": [args.train_ratio, args.val_ratio, 1 - args.train_ratio - args.val_ratio],
        "group_by": "normalized_goal" if args.split_mode == "iid" else "task_template_and_normalized_goal",
        "screenshot_policy": SCREENSHOT_POLICY,
        "total_episodes": len(records),
        "unique_goals": len({normalize_goal(r["goal"]) for r in records}),
        "task_templates": len({r["task_template"] for r in records}),
        "summary": {
            split: {"episodes": len(part),
                    "unique_goals": len({normalize_goal(r["goal"]) for r in part}),
                    "task_templates": len({r["task_template"] for r in part}),
                    "per_template": dict(sorted(Counter(r["task_template"] for r in part).items()))}
            for split, part in splits.items()
        },
        "splits": splits,
    }
    split_root = args.output_root / args.split_mode
    manifest_path = split_root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise FileExistsError(f"Split already frozen; choose a new --output_root: {manifest_path}")
    link_episodes(args.output_root / "all", records)
    for split, part in splits.items():
        link_episodes(split_root / split, part)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "total": len(records),
                      "unique_goals": manifest["unique_goals"],
                      "splits": {k: v["episodes"] for k, v in manifest["summary"].items()}}, indent=2))
    return manifest


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", type=Path, default=project_root.parent / "AndroidWorld/runs/gpt_seed32/successful")
    parser.add_argument("--output_root", type=Path, default=project_root / "datasets/androidworld")
    parser.add_argument("--split_mode", choices=["iid", "template_ood"], default="iid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    prepare(parser.parse_args())
