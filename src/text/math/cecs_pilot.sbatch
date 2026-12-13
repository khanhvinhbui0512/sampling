#!/bin/bash
#SBATCH --job-name=math_pilot
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source src/text/math/common.sh
offline
timing_dir "$out"
stage "B0 CPU tests" in_repo "$py" -m unittest src.text.math.test_math
for length in 256 512; do
    target="$out/length-$length"
    stage "Pilot length $length" in_repo "$py" -u -m src.text.math.run pilot --assets "$assets" \
        --out "$target" --draws 2 --length "$length" --budget "${MATH_PILOT_NFE:-32}"
    stage "Pilot Base sanity-gate accuracy length $length" in_repo "$py" -u -m src.text.math.diagnostics \
        "$target" --out "$target/summary.json" "${paper[@]}"
done
