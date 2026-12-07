"""Complete GUI trajectories for the main method and input ablations."""
from pathlib import Path
from torch.utils.data import Dataset
from context_cache import build_records
from dataset_adapters import discover_episodes


class TrajectoryDataset(Dataset):
    def __init__(
        self,
        original_root,
        ocr_root,
        *,
        dataset_mode="aitz",
        ocr_thresh=0.8,
        remove_debug_overlay=None,
        context_mode="intentsum",
        context_token_budget=4096,
        context_tokenizer=None
    ):
        if context_tokenizer is None:
            raise ValueError(
                "A tokenizer is required to measure the font-filter budget"
            )
        self.trajectories, self.evidence_preprocessing_stats = build_records(
            discover_episodes(Path(original_root), dataset_mode),
            Path(ocr_root),
            context_tokenizer,
            context_token_budget,
            ocr_thresh,
            True if remove_debug_overlay is None else remove_debug_overlay,
            Path(original_root).name,
            dataset_mode,
            context_mode,
        )

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, index):
        return self.trajectories[index]


def text_collate_fn(batch):
    return dict(
        inputs=[item["input_prompt"] for item in batch],
        targets=[item["target_intent"] for item in batch],
        traj_paths=[item["traj_path"] for item in batch],
        context_compressions=[item["context_compression"] for item in batch],
    )
