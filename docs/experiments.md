# Main ablations

Run commands from the repository root after restoring annotations, model files, and OCR. The wrappers share the main training defaults. Use `DRY_RUN=1` to print commands without starting training or API evaluation.

| Experiment | Command | Options |
| --- | --- | --- |
| Training data scale | `bash ablate.sh data-scale 25 train` | `10`, `25`, `50`, `100`, `all` |
| Layout | `bash ablate.sh layout 3x2 train` | `none`, `3x1`, `3x2`, `3x3`, `all` |
| Modules | `bash ablate.sh modules no_font train` | `full`, `no_font`, `no_diff`, `no_action`, `all` |
| Numeric coordinates | `bash ablate.sh coordinates train` | normalized coordinates with three decimal places |

All four experiments use AndroidControl. The data-scale subsets contain 1,359 / 3,399 / 6,797 / 13,594 training trajectories, with unchanged validation and test membership. Other ablations use `TRAIN_PERCENT=100` by default; set `TRAIN_PERCENT=25` to use the same frozen 25% subset. Always compare matched data proportions and training settings.

`no_action` removes explicit action descriptions after fixing the evidence selection; it does not remove the internal use of actions for OCR selection. The coordinate ablation retains the internal 3×2 grouping and changes the displayed position representation.

The annotation restoration tool materializes the frozen data-scale inventory directly. Regenerating a new sampling inventory using the lower-level `prepare_ac_data_scale.py` additionally needs upstream app-package metadata, which is outside this distribution.

## Frozen sources

```bash
python intentsum/new_10_30/experiments/ac_layout_ablation_20261114/prepare_runtime.py --verify
python intentsum/new_10_30/experiments/ac_module_ablation_20261115/prepare_runtime.py --verify
python intentsum/new_10_30/experiments/ac_coordinate_ablation_20261115/prepare_runtime.py --verify
```

The complete `baseline_scripts/`, `runtime/`, and manifests remain byte-identical to the research workspace. Their historical scripts retain some environment assumptions, including localhost proxy assignments and local model locations in ancillary tests. Root wrappers provide portable model and interpreter defaults for the training entry points; full training of these frozen snapshots in a fresh environment has not been rerun during packaging.

`ablate.sh` forces `SKIP_BIFACT=1` and rejects the old `evaluate` mode. Evaluate generated predictions with the maintained `intentsum/scripts/evaluate_text_bifact_ocr_only.py --benchmark android_control`, as described in the root README. This preserves the current shared BiFact cache protocol.

Remote deployment scripts, process-specific queues, exploratory vision/decoder methods, and experiment outputs are retained in the original workspace and full local export, outside this compact distribution.
