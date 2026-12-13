#!/bin/bash
#SBATCH --job-name=nam_maze_v3_full
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
maze_v3_root="outputs/cecs/maze_v3"
maze_v3_python="$HOME/data/envs/mdmvgb/bin/python"

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    maze_v3_output="${MAZE_V3_OUTPUT:-$maze_v3_root/prepare-$SLURM_JOB_ID}"
    "$maze_v3_python" -u -m src.maze.v3 --full --stage prepare --output-dir "$maze_v3_output"
else
    : "${MAZE_V3_PREPARED:?Set MAZE_V3_PREPARED to the prepared directory printed by the preparation job}"
    maze_v3_output="${MAZE_V3_OUTPUT:-$maze_v3_root/eval-$(basename "$MAZE_V3_PREPARED")}"
    "$maze_v3_python" -u -m src.maze.v3 --full --stage evaluate \
        --prepared-dir "$MAZE_V3_PREPARED" --output-dir "$maze_v3_output" \
        --shard-index "$SLURM_ARRAY_TASK_ID" --shard-count "${MAZE_V3_SHARD_COUNT:-64}"
fi
