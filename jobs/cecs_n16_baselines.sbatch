#!/bin/bash
# ReMDM and Two-Temperatures at N=16 (512 model NFE/output), matching the
# sampler_config of the weekly-report rows. Job 1627 ran them at the YAML
# default N=1 (32 NFE/output); both settings are kept and labelled.
#SBATCH --job-name=n16_baselines
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/data/sampling}"
source jobs/_timing.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python="$HOME/data/envs/mdmvgb/bin/python"
out="$PWD/outputs/cecs/n16_baselines/$SLURM_JOB_ID"
mkdir -p "$out"
git rev-parse HEAD > "$out/source_commit.txt"
for name in ReMDM Two-Temperatures; do
    stage "N16 $name" "$python" src/qm9/inference.py --config config-cecs/qm9_inference.yaml \
        --algorithm "$name" --N 16 --steps 32 --seed 0 --count 6695 --device cuda \
        --output "$out/$name-N16.jsonl" > "$out/$name-N16.log" 2>&1
done
