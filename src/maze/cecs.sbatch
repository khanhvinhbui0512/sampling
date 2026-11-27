#!/bin/bash
#SBATCH --job-name=nam_maze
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
out="outputs/maze/$SLURM_JOB_ID"
mkdir -p outputs/maze
mkdir "$out"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg MPLCONFIGDIR="${TMPDIR:-/tmp}/maze-matplotlib-$SLURM_JOB_ID"
py="$HOME/data/envs/mdmvgb/bin/python"
git rev-parse HEAD > "$out/commit.txt"
stage 'maze unit tests' "$py" -m unittest src.maze.test_pilot
stage 'maze difficulty sweep' "$py" -m src.maze.sweep --output-dir "$out" \
    --grids 6:0.30:17 8:0.34:23 10:0.38:29 --seeds 461 462 463 \
    --train-boards 3000 --eval-boards 216 --steps 1200 \
    --corrupt-fraction 0.30 --shortlist 3 --budgets 32 64 128 256 512 1024 \
    --verifier-weight 0.25 > "$out/train.jsonl"
