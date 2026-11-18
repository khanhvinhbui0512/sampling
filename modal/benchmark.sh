#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
seed="${1:-0}"

# One GPU job; all ten methods run sequentially. Proposal samplers use best-of-16,
# matching BoN's candidate count. Their actual model-NFE totals are logged.
python -m modal run --detach modal/run_inference.py \
  --algorithm all --seed "$seed" --steps 32 --candidates 16 \
  --output-dir "outputs/comparison/seed-${seed}"
