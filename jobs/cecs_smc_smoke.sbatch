#!/bin/bash
#SBATCH --job-name=smc_vinh_smoke
#SBATCH --qos=student
#SBATCH --partition=rtx5090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:05:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
repo="${SAMPLING_REPO:-$HOME/data/sampling}"
python="${SAMPLING_PYTHON:-$HOME/data/envs/mdmvgb/bin/python}"
cd "$repo"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
source jobs/_timing.sh
stage smoke "$python" jobs/run_cecs_smoke.py
