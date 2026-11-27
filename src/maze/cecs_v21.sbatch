#!/bin/bash
#SBATCH --job-name=nam_maze_v21
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/data/sampling}"
source jobs/_timing.sh
out="outputs/cecs/maze_v21/$SLURM_JOB_ID"
py="$HOME/data/envs/mdmvgb/bin/python"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
mkdir -p outputs/cecs/maze_v21
mkdir "$out"
stage "maze CPU unit tests" env CUDA_VISIBLE_DEVICES= "$py" -m unittest src.maze.test_pilot src.maze.test_v2 src.maze.test_v21
stage "v2.1 proposal checkpoints" "$py" -u -m src.maze.protocol_v21 prepare --output-dir "$out"
stage "v2.1 paired evaluation" "$py" -u -m src.maze.protocol_v21 evaluate --output-dir "$out"
