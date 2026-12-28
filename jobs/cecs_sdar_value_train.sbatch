#!/bin/bash
#SBATCH --job-name=sdar_value_train
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
started=$SECONDS
finish() {
    local status=$?
    printf 'End %s | elapsed %ss | exit %s\n' "$(date -Is)" "$((SECONDS - started))" "$status"
}
trap finish EXIT
printf 'Start %s\n' "$(date -Is)"

repo="${SAMPLING_REPO:-$HOME/data/sampling}"
python="${SAMPLING_PYTHON:-$HOME/data/envs/mdmvgb/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

cd "$repo"
"$python" -u -m src.text_generation.sdar_value.train \
    --input-dir "${SDAR_VALUE_DATA_DIR:-$HOME/data/outputs/cecs/sdar_value/collection}" \
    --output-dir "${SDAR_VALUE_TRAIN_DIR:-$HOME/data/outputs/cecs/sdar_value/head}" \
    --seed "${SDAR_VALUE_TRAIN_SEED:-0}" --device cuda "$@"
