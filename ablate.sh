#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/tools/defaults.sh"
if [[ $# == 0 || "${1:-}" == -h || "${1:-}" == --help ]]; then
  cat <<'EOF'
Usage: bash ablate.sh <experiment> [arguments]
  data-scale  <10|25|50|100|all> [train|precompute|samples|inference]
  layout      <none|3x1|3x2|3x3|all> [train|precompute|samples|inference]
  modules     <full|no_font|no_diff|no_action|all> [train|precompute|samples|inference]
  coordinates [train|precompute|samples|inference]
Uses the frozen AndroidControl splits. TRAIN_PERCENT defaults to 100 for ablations.
Supports DRY_RUN=1 and --resume. BiFact is run separately with the maintained evaluator.
EOF
  exit 0
fi
case "$1" in
  data-scale) entry=run_ac_data_scale.sh ;;
  layout) entry=run_ac_layout_ablation.sh ;;
  modules) entry=run_ac_module_ablation.sh ;;
  coordinates) entry=run_ac_coordinate_ablation.sh ;;
  *) echo "Unknown experiment: $1" >&2; exit 2 ;;
esac
shift
# Frozen snapshots predate the shared BiFact cache; use the maintained evaluator separately.
for argument in "$@"; do
  if [[ "$argument" == evaluate ]]; then
    echo 'Evaluate saved predictions with intentsum/scripts/evaluate_text_bifact_ocr_only.py --benchmark android_control (see README.md).' >&2
    exit 2
  fi
done
export SKIP_BIFACT=1
exec bash "${ROOT}/intentsum/new_10_30/${entry}" "$@"
