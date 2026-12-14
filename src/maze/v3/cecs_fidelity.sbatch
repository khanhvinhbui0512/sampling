#!/bin/bash
#SBATCH --job-name=nam_maze_v3_fidelity
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
#SBATCH --time=24:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source src/maze/v3/cecs_common.sh
maze_v3_check_quota
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
maze_v3_python="$HOME/data/envs/mdmvgb/bin/python"
maze_v3_root="${MAZE_V3_ROOT:?Set MAZE_V3_ROOT to the run directory}"
maze_v3_run_shards fidelity "$@"
