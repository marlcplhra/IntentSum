"""Shared explicit data splits and inference destinations for IntentSum models."""

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, Subset, random_split

from memgui3k_data import normalize_goal
from dataset import TrajectoryDataset


def add_data_arguments(parser):
    parser.add_argument('--train_original_data_path', default=None)
    parser.add_argument('--val_original_data_path', default=None)
    parser.add_argument('--val_ocr_data_path', default=None)
    parser.add_argument('--val_sample', type=int, default=-1)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--max_source_length', type=int, default=4096)
    parser.add_argument('--max_target_length', type=int, default=500)
    parser.add_argument('--keep_debug_overlay', action='store_true')


def configure_data_defaults(args, parser):
    if args.max_source_length <= 0 or args.max_target_length <= 1:
        raise ValueError('Token limits must be positive, with max_target_length > 1')
    if args.val_ocr_data_path is None:
        args.val_ocr_data_path = args.ocr_root


def build_training_datasets(
    *, ocr_root: str, dataset_mode: str, seed: int, train_sample: int = -1,
    subset_size: int = -1, train_original_data_path: str | None = None,
    val_original_data_path: str | None = None, val_ocr_data_path: str | None = None,
    val_sample: int = -1, sampling_seed: int | None = None, **dataset_options: Any,
) -> tuple[Dataset, Dataset]:
    """Use frozen native validation splits; use a seeded training/validation split for AitZ."""
    random.seed(seed)
    if train_original_data_path is None:
        root = Path(__file__).resolve().parents[2]
        roots = {'memgui3k': root / 'intentsum/datasets/memgui3k',
                 'android_control': root / 'Android-Control', 'aitz': root / 'android_in_the_zoo'}
        train_original_data_path = str(roots[dataset_mode] / 'train')
    if val_original_data_path is None and dataset_mode in {'memgui3k', 'android_control'}:
        split = 'val' if dataset_mode == 'memgui3k' else 'validation'
        val_original_data_path = str(Path(train_original_data_path).parent / split)
    full_dataset = TrajectoryDataset(
        original_root=train_original_data_path, ocr_root=ocr_root,
        dataset_mode=dataset_mode, **dataset_options,
    )
    val_dataset = None
    if val_original_data_path:
        val_dataset = TrajectoryDataset(
            original_root=val_original_data_path, ocr_root=val_ocr_data_path or ocr_root,
            dataset_mode=dataset_mode, **dataset_options,
        )
        if dataset_mode in {"memgui3k"}:
            train_sources = {Path(r["traj_path"]).resolve() for r in full_dataset.trajectories}
            val_sources = {Path(r["traj_path"]).resolve() for r in val_dataset.trajectories}
            train_goals = {normalize_goal(r["target_intent"]) for r in full_dataset.trajectories}
            val_goals = {normalize_goal(r["target_intent"]) for r in val_dataset.trajectories}
            if train_sources & val_sources or train_goals & val_goals:
                raise ValueError(f"{dataset_mode} training and validation splits overlap in episodes or goals")

    rng = random.Random(seed if sampling_seed is None else sampling_seed)

    def sample(dataset, limit):
        if 0 < limit < len(dataset):
            return Subset(dataset, sorted(rng.sample(range(len(dataset)), limit)))
        return dataset

    full_dataset = sample(full_dataset, train_sample)
    if subset_size > 0:
        full_dataset = Subset(full_dataset, range(min(subset_size, len(full_dataset))))
    if val_dataset is None:
        if len(full_dataset) < 2:
            raise ValueError("At least two episodes are needed for an internal train/validation split")
        val_size = max(1, int(0.1 * len(full_dataset)))
        train_dataset, val_dataset = random_split(
            full_dataset, [len(full_dataset) - val_size, val_size],
            generator=torch.Generator().manual_seed(seed),
        )
    else:
        train_dataset = full_dataset
    val_dataset = sample(val_dataset, val_sample)
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError("Training and validation splits must both be nonempty")
    print(f"Training episodes: {len(train_dataset)}; validation episodes: {len(val_dataset)}; seed={seed}")
    return train_dataset, val_dataset


def inference_paths(
    save_dir: str, checkpoint_path: str | None = None, output_dir: str | None = None,
    dataset_mode: str = "aitz",
) -> tuple[Path, Path]:
    """Honor exact checkpoint files and keep MemGUI-3K predictions separate."""
    checkpoint = Path(checkpoint_path) if checkpoint_path else Path(save_dir)
    if checkpoint.is_dir():
        checkpoint = checkpoint / "best_model.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    destination = Path(output_dir) if output_dir else Path(save_dir)
    if output_dir is None and dataset_mode in {"memgui3k"}:
        destination = destination / dataset_mode
    destination.mkdir(parents=True, exist_ok=True)
    return checkpoint, destination


def guard_inference_destination(destination: str | Path, **current: Any) -> None:
    """Refuse to overwrite inference artifacts from a different experiment."""
    config_path = Path(destination) / "inference_config.json"
    if not config_path.is_file():
        return
    try:
        previous = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise FileExistsError(
            f"Cannot verify the existing inference destination {config_path}; "
            "choose a new --output_dir"
        ) from exc
    def comparable(key: str, value: Any) -> Any:
        if key == "checkpoint_path" and isinstance(value, str):
            return str(Path(value).resolve())
        return value

    mismatches = {
        key: {"existing": previous.get(key), "requested": value}
        for key, value in current.items()
        if key in previous and comparable(key, previous.get(key)) != comparable(key, value)
    }
    if mismatches:
        raise FileExistsError(
            f"Refusing to overwrite results from another experiment in {destination}: "
            f"{json.dumps(mismatches, ensure_ascii=False, sort_keys=True)}. "
            "Choose a distinct --output_dir."
        )


def save_run_config(save_dir: str, **config: Any) -> None:
    """Store data and model settings alongside generated checkpoints or predictions."""
    filename = "training_config.json" if config.get("phase") == "train" else "inference_config.json"
    if config.get("dataset") == "memgui3k":
        data_path = config.get("train_original_data_path") or config.get("test_original_data_path")
        if data_path:
            manifest_path = Path(data_path).parent / "manifest.json"
            if manifest_path.is_file():
                contents = manifest_path.read_bytes()
                manifest = json.loads(contents)
                config["data_manifest_sha256"] = hashlib.sha256(contents).hexdigest()
                config["success_policy"] = manifest["success_policy"]
                config["removed_actions"] = manifest["removed_actions"]
                config["label_policy"] = manifest["label_policy"]
    path = Path(save_dir) / filename
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
