#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
seed="${1:-0}"

# One GPU job; selected methods run sequentially. Existing proposal samplers
# use best-of-16; SMC has its own population size. Actual model NFE is logged.
python -m modal run --detach modal/run_inference.py \
  --algorithm all --seed "$seed" --steps 32 --candidates 16 \
  --output-dir "outputs/comparison/seed-${seed}"
