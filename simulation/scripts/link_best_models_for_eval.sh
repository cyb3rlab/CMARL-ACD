#!/bin/bash
#
# Lay out the shipped best_models/ checkpoints in the directory structure the
# evaluation scripts expect:
#     <MODEL_BASE_DIR>/P<penalty>_R<rmax>/<POLICY_FILENAME>
#
# evaluate_vs_baselines.py reads MODEL_BASE_DIR / POLICY_FILENAME from the
# environment and appends P<penalty>_R<rmax>/ internally. This script builds a
# small directory (best_models_PR/) of symlinks so the evaluator can load the
# best models without copying the 4.6 MB checkpoints. Penalty/RMax default to
# 40.0 / 10.0 (the training grid point); override with the first two args.
#
# Usage:
#     scripts/link_best_models_for_eval.sh [PENALTY] [RMAX]
# Then, e.g. to evaluate the IPPO scenario-2 best defender:
#     MODEL_BASE_DIR=./best_models_PR/IPPO_scenario2 \
#     POLICY_FILENAME=defender_600K_policy.pth \
#     python scripts/evaluate_vs_baselines.py

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PENALTY="${1:-40.0}"
RMAX="${2:-10.0}"
SRC="$REPO_ROOT/best_models"
DST="$REPO_ROOT/best_models_PR"

if [ ! -d "$SRC" ]; then
    echo "Error: $SRC not found." >&2
    exit 1
fi

for scenario_dir in "$SRC"/*/; do
    scenario="$(basename "$scenario_dir")"
    pr_dir="$DST/$scenario/P${PENALTY}_R${RMAX}"
    mkdir -p "$pr_dir"
    for f in "$scenario_dir"*.pth; do
        [ -e "$f" ] || continue
        ln -sf "$f" "$pr_dir/$(basename "$f")"
    done
    echo "Linked $scenario -> $pr_dir"
done

echo
echo "Done. Example evaluation command:"
echo "  MODEL_BASE_DIR=$DST/IPPO_scenario2 POLICY_FILENAME=defender_600K_policy.pth \\"
echo "  python scripts/evaluate_vs_baselines.py"
