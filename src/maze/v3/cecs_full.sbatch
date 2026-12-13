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
maze_v3_output="$maze_v3_root/$SLURM_JOB_ID"
maze_v3_python="$HOME/data/envs/mdmvgb/bin/python"

if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    "$maze_v3_python" -u -m src.maze.v3 --full --stage prepare --output-dir "$maze_v3_output"
else
    : "${MAZE_V3_PREPARED:?Set MAZE_V3_PREPARED to the completed preparation job output directory}"
    "$maze_v3_python" -u -m src.maze.v3 --full --stage evaluate \
        --prepared-dir "$MAZE_V3_PREPARED" --output-dir "$maze_v3_output" \
        --shard-index "$SLURM_ARRAY_TASK_ID" --shard-count "${MAZE_V3_SHARD_COUNT:-64}"
    maze_v3_array="$maze_v3_root/array-$SLURM_ARRAY_JOB_ID"
    mkdir -p "$maze_v3_array"
    ln -sfn "../$SLURM_JOB_ID" "$maze_v3_array/task-$SLURM_ARRAY_TASK_ID"
fi
