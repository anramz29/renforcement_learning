#!/usr/bin/env bash
# Usage: scripts/run_main.sh [seed ...]   (default seeds: 0 1 2)
set -euo pipefail
cd "$(dirname "$0")/.."
SEEDS=("${@:-0 1 2}")
if [ "${#SEEDS[@]}" -eq 1 ] && [[ "${SEEDS[0]}" == *" "* ]]; then
  read -ra SEEDS <<< "${SEEDS[0]}"
fi
NPROC="$(sysctl -n hw.ncpu 2>/dev/null || nproc)"

python scripts/launch.py --max-workers "$NPROC" --seeds "${SEEDS[@]}" --configs \
  configs/reach_sac.yaml \
  configs/reach_sac_her.yaml \
  configs/reach_dense_sanity.yaml \
  configs/push_sac.yaml \
  configs/push_sac_her.yaml \
  configs/push_sac_dense.yaml
