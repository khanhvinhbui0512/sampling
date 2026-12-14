#!/bin/bash
#SBATCH --job-name=nam_maze_v3_analysis
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
"$HOME/data/envs/mdmvgb/bin/python" -u -m src.maze.v3.analysis "$@"
