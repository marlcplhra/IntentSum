#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/tools/defaults.sh"
if [[ $# == 0 || "${1:-}" == -h || "${1:-}" == --help ]]; then
  cat <<'EOF'
Usage: bash run.sh <android_control|aitz|memgui3k|all> <mode> [options]
Modes: ocr | train | inference | evaluate | precompute | samples | prepare | all
Default method: action_delta_v3_grid2_type (v3 + 3x2 layout + native TYPE).
Default source/target lengths: 4096/500; seed 42; GPU 0; bf16; batch 4 x accumulation 2.
First restore annotations: python tools/prepare_release_data.py
Then install upstream screenshots and download models/flan-t5-base (see README.md).
Use ocr followed by train; MemGUI-3K prepare/all also need raw upstream JSONL.
DRY_RUN=1 prints commands; SKIP_BIFACT=1 is the default (no API scoring).
Use --resume for training continuation. Environment overrides are in tools/defaults.sh.
For the underlying option list: bash intentsum/new_10_30/run.sh --help
EOF
  exit 0
fi
exec bash "${ROOT}/intentsum/new_10_30/run.sh" "$@"
