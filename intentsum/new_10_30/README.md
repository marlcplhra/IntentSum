# Experiment sources

Use the repository-root [README](../../README.md) for setup and `run.sh` for the final `action_delta_v3_grid2_type` method. Use root `ablate.sh` for the four main ablations; see [experiment documentation](../../docs/experiments.md).

This directory preserves original relative source paths and frozen ablation manifests. The nested `run.sh` retains its historical default of plain `action_delta_v3`; the root entry point explicitly selects the final v3 + 3×2 + native TYPE configuration and its training defaults.
