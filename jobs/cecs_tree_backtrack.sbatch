#!/bin/bash
#SBATCH --job-name=tree_backtrack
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
python="$HOME/data/envs/mdmvgb/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

run="$PWD/outputs/cecs/tree_backtrack/$SLURM_JOB_ID"
mkdir -p "$(dirname "$run")"
mkdir "$run"
stage "sampler unit tests" "$python" -m unittest discover -s tests -p 'test_*.py' -v

pilot() {
    local arm=$1 algorithm=$2
    shift 2
    stage "tree pilot $arm" "$python" src/qm9/inference.py --config config-cecs/qm9_inference.yaml \
        --algorithm "$algorithm" --device cuda --seed 1 --count 512 "$@" \
        --output "$run/$arm.jsonl" >"$run/$arm.log" 2>&1
}
old=(--tree-reveal-policy confidence --tree-backtrack-trigger drawdown)
pilot old_full Tree-Backtrack "${old[@]}" --tree-backtracking
pilot old_no_backtracking Tree-Backtrack "${old[@]}" --no-tree-backtracking
pilot terminal Tree-Backtrack --tree-backtracking
pilot no_cache Tree-Backtrack --tree-backtracking --no-tree-cache
pilot no_exclusion Tree-Backtrack --tree-backtracking --no-tree-exclusion
pilot no_backtracking Tree-Backtrack --no-tree-backtracking
pilot momentum VGB-Momentum
pilot base Base
stage "tree pilot comparison" "$python" jobs/summarize_tree_backtrack.py pilot "$run"
