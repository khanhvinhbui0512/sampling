#!/bin/bash
#SBATCH --job-name=math_pilot
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
source "${MATH_CODE_ROOT:?Set MATH_CODE_ROOT to the pinned MATH checkout}/src/text/math/common.sh"
sampling_setup
config=$(realpath "${MATH_REPORT_CONFIG:-src/text/math/report_config.json}")
timing_dir "$out"
target="$out/length-256"
stage "M1 CPU tests" in_repo "$py" -m unittest src.text.math.test_math
stage "Pilot at 256 and 32 NFE" in_repo "$py" -u -m src.text.math.run pilot --assets "$assets" \
    --out "$target" --draws "${MATH_PILOT_DRAWS:-4}" --length 256 --budget "${MATH_PILOT_NFE:-256}"
stage "Pilot Base 4-shot sanity gate" in_repo "$py" -u -m src.text.math.diagnostics \
    "$target" --out "$target/summary.json" --config "$config"
