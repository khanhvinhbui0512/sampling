#!/bin/bash
#SBATCH --job-name=math_b1
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-19%1
#SBATCH --time=24:00:00
#SBATCH --output=/home/%u/data/logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source src/text/math/common.sh
sampling_setup
require_timing
sample_stage "B1 Base and TLC sweep" baseline --budget "${MATH_BUDGET:-$length}" --timing "$timing"
