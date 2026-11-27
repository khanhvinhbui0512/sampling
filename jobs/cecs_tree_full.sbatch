#!/bin/bash
# Full-protocol Tree-Backtrack run (6695 outputs, seed 0, CECS assets) for the
# same-checkpoint table produced by jobs/cecs_qm9_full_table.sbatch.
#SBATCH --job-name=tree_full
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/data/sampling}"
source jobs/_timing.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python="$HOME/data/envs/mdmvgb/bin/python"
out="$PWD/outputs/cecs/tree_full/$SLURM_JOB_ID"
mkdir -p "$out"
git rev-parse HEAD > "$out/source_commit.txt"
for arm in full no_backtracking; do
    extra=()
    [[ $arm == no_backtracking ]] && extra=(--no-tree-backtracking)
    stage "tree seed0 $arm" "$python" src/qm9/inference.py --config config-cecs/qm9_inference.yaml \
        --algorithm Tree-Backtrack --device cuda --seed 0 --count 6695 "${extra[@]}" \
        --output "$out/$arm.jsonl" > "$out/$arm.log" 2>&1
done
