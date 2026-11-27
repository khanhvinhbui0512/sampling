#!/bin/bash
#SBATCH --job-name=tree_round3
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/data/sampling}"
source jobs/_timing.sh
python="$HOME/data/envs/mdmvgb/bin/python"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

root="$PWD/outputs/cecs/tree_round3"
run="$root/$SLURM_JOB_ID"
mkdir -p "$root"
mkdir "$run"
stage "round 3 sampler unit tests" "$python" -m unittest discover -s tests -p 'test_*.py' -v

protocol=${1:-pilot}
case "$protocol" in
    pilot)
        seed=1
        slots=512
        budgets=(32 128 256)
        ;;
    full)
        pilot_id=${2:?supply the seed-1 pilot job ID}
        [[ $pilot_id =~ ^[0-9]+$ ]]
        cp "$root/$pilot_id/decision.txt" "$run/pilot_decision.txt"
        cp "$root/$pilot_id/selected_budget.txt" "$run/"
        printf '%s\n' "$pilot_id" > "$run/pilot_job_id.txt"
        chosen=$(<"$run/selected_budget.txt")
        case "$chosen" in
            none) echo "Pilot failed. Skipping seed 0." | tee "$run/decision.txt"; exit 0 ;;
            32|128|256) budgets=("$chosen") ;;
            *) echo "Invalid pilot selection '$chosen'" >&2; exit 1 ;;
        esac
        seed=0
        slots=6695
        ;;
    *) echo "Expected pilot or full <pilot_job_id>" >&2; exit 1 ;;
esac

arm() {
    local label=$1 algorithm=$2
    shift 2
    stage "tree round 3 $protocol $label" "$python" src/qm9/inference.py \
        --config config-cecs/qm9_inference.yaml --algorithm "$algorithm" --device cuda \
        --seed "$seed" --count "$slots" "$@" --output "$run/$label.jsonl" > "$run/$label.log" 2>&1
}

for b in "${budgets[@]}"; do
    arm "tree_b$b" Tree-Backtrack --tree-budget "$b" --no-tree-backtracking
done
arm momentum VGB-Momentum
arm base Base
stage "tree round 3 $protocol comparison" "$python" jobs/summarize_tree_round3.py "$protocol" "$run"
