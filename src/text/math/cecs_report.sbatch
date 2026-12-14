#!/bin/bash
#SBATCH --job-name=math_report
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
source "${MATH_CODE_ROOT:?Set MATH_CODE_ROOT to the pinned MATH checkout}/src/text/math/common.sh"
offline
export MPLCONFIGDIR="${TMPDIR:-/tmp}/math-matplotlib-$SLURM_JOB_ID"
config=$(realpath "${MATH_REPORT_CONFIG:-src/text/math/report_config.json}")
runs=()
for path in "$@"; do
    runs+=("$(realpath "$path")")
done
timing_dir "$out"
stage "B4 MATH accuracy and Pass@k at shared total compute" in_repo "$py" -u -m src.text.math.diagnostics \
    "${runs[@]}" --out "$out/summary.json" --config "$config"
