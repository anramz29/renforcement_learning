#!/usr/bin/env bash
# Usage: scripts/run_ablations.sh [seed ...]   (default seeds: 0 1 2)
# k=4/future is the main push_sac_her run (scripts/run_main.sh), not repeated here.
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=("${@:-0 1 2}")
if [ "${#SEEDS[@]}" -eq 1 ] && [[ "${SEEDS[0]}" == *" "* ]]; then
  read -ra SEEDS <<< "${SEEDS[0]}"
fi
NPROC="$(sysctl -n hw.ncpu 2>/dev/null || nproc)"

python scripts/launch.py --max-workers "$NPROC" --seeds "${SEEDS[@]}" --configs \
  configs/push_her_k0.yaml \
  configs/push_her_k2.yaml \
  configs/push_her_k6.yaml \
  configs/push_her_k8.yaml \
  configs/push_her_final.yaml
