#!/bin/bash
#SBATCH --job-name=nam_maze
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/data/sampling}"
source jobs/_timing.sh
out="outputs/maze/$SLURM_JOB_ID"
mkdir -p outputs/maze
mkdir "$out"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
py="$HOME/data/envs/mdmvgb/bin/python"
git rev-parse HEAD > "$out/commit.txt"
stage 'maze unit tests' "$py" -m unittest src.maze.test_pilot
stage 'train maze MDM' "$py" -m src.maze.model --checkpoint "$out/maze.pt" > "$out/train.jsonl"
stage 'paired maze repair' "$py" -m src.maze.pilot --checkpoint "$out/maze.pt" \
    --output "$out/paths.jsonl" > "$out/summary.jsonl"
