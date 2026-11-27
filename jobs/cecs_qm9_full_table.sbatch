#!/bin/bash
# Re-run the weekly-report QM9 table (10 methods) plus two SMC settings on the
# CECS assets (config-cecs), 6695 validation outputs, seed 0, one GPU at a time.
# Method commands follow scripts.sh; SMC settings follow
# reports/smc-comparison-2026-11-27/protocol.md (registered before any run).
#SBATCH --job-name=qm9_full_table
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --array=0-11%1
#SBATCH --output=/home/%u/data/logs/%x-%A_%a.out

set -euo pipefail
cd "$HOME/data/sampling"
source jobs/_timing.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python="${SAMPLING_PYTHON:-$HOME/data/envs/mdmvgb/bin/python}"

names=(Base BoN VGR VGB VGB-Momentum ReMDM Two-Temperatures Temperature VGR-SWR BoN-MMR SMC-one SMC-all)
name=${names[$SLURM_ARRAY_TASK_ID]}
case "$name" in
    Temperature) args=(--algorithm Temperature --token-temperature 1.25) ;;
    SMC-one) args=(--algorithm SMC --steps 32 --particles 16 --smc-output-mode weighted_one
                   --smc-resampling systematic --smc-ess-threshold 0.5 --no-smc-terminal-resample) ;;
    SMC-all) args=(--algorithm SMC --steps 32 --particles 16 --smc-output-mode population
                   --smc-resampling systematic --smc-ess-threshold 0.5 --no-smc-terminal-resample) ;;
    *) args=(--algorithm "$name") ;;
esac

out="$PWD/reports/cecs-full-table-2026-11-27/raw/$SLURM_ARRAY_JOB_ID"
mkdir -p "$out"
git rev-parse HEAD > "$out/source_commit.txt"
stage "full table $name" "$python" src/qm9/inference.py --config config-cecs/qm9_inference.yaml \
    "${args[@]}" --seed 0 --count 6695 --device cuda --output "$out/$name.jsonl" \
    > "$out/$name.log" 2>&1
