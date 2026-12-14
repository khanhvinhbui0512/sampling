#!/bin/bash
#SBATCH --job-name=math_b1
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=0-19%1
#SBATCH --time=24:00:00
#SBATCH --output=/home/%u/data/logs/%x-%A_%a.out

set -euo pipefail
source "${MATH_CODE_ROOT:?Set MATH_CODE_ROOT to the pinned MATH checkout}/src/text/math/common.sh"
sampling_setup
require_timing
sample_stage "B1 Base and TLC" baseline --budget "${MATH_BUDGET:-$length}" --timing "$timing"
