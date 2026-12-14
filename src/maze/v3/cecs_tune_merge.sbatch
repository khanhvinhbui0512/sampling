#!/bin/bash
#SBATCH --job-name=nam_maze_v3_tune_merge
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source src/maze/v3/cecs_common.sh
maze_v3_check_quota
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
maze_v3_python="$HOME/data/envs/mdmvgb/bin/python"
maze_v3_root="${MAZE_V3_ROOT:?Set MAZE_V3_ROOT to the run directory}"
maze_v3_prepared=$(maze_v3_prepared_dir)
"$maze_v3_python" -u -m src.maze.v3 --full --stage tune-merge \
    --prepared-dir "$maze_v3_prepared" --output-dir "$maze_v3_root"
