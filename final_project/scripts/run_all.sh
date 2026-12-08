#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

echo "=== main runs: $(date) ==="
bash scripts/run_main.sh 0 1 2

echo "=== ablations: $(date) ==="
bash scripts/run_ablations.sh 0 1 2

echo "=== sb3 reference: $(date) ==="
python scripts/sb3_reference.py --env FetchPush-v4 --seed 0 --total-steps 100000

echo "=== ALL DONE: $(date) ==="
