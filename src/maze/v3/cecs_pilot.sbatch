#!/bin/bash
#SBATCH --job-name=nam_maze_v3_pilot
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MAZE_V3_CHECK_QUOTA=1
"$HOME/data/envs/mdmvgb/bin/python" -u -m src.maze.v3 --pilot --stage all \
    --output-dir "${MAZE_V3_OUTPUT:-outputs/cecs/maze_v3/pilot-$SLURM_JOB_ID}" "$@"
