#!/bin/bash
# Submit after the seed-1 pilot with TREE_PILOT_JOB_ID set.
#SBATCH --job-name=tree_full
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
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python="$HOME/data/envs/mdmvgb/bin/python"
out="$PWD/outputs/cecs/tree_full/$SLURM_JOB_ID"
pilot="$PWD/outputs/cecs/tree_backtrack/${TREE_PILOT_JOB_ID:?submit with the seed-1 pilot job ID}"
arm=$(cat "$pilot/selected_arm.txt")
case "$arm" in
    terminal) repair=--tree-backtracking ;;
    no_backtracking) repair=--no-tree-backtracking ;;
    *) echo "Invalid pilot selection: $arm" >&2; exit 1 ;;
esac
mkdir -p "$(dirname "$out")"
mkdir "$out"
git rev-parse HEAD > "$out/source_commit.txt"
cp "$pilot/decision.txt" "$pilot/selected_arm.txt" "$out/"
printf '%s\n' "$TREE_PILOT_JOB_ID" > "$out/pilot_job_id.txt"

full() {
    local label=$1 algorithm=$2
    shift 2
    stage "tree seed0 $label" "$python" src/qm9/inference.py --config config-cecs/qm9_inference.yaml \
        --algorithm "$algorithm" --device cuda --seed 0 --count 6695 "$@" \
        --output "$out/$label.jsonl" > "$out/$label.log" 2>&1
}
full "$arm" Tree-Backtrack "$repair"
full momentum VGB-Momentum
full vgr VGR
stage "tree full comparison" "$python" jobs/summarize_tree_backtrack.py full "$out"
