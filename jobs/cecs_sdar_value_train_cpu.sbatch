#!/bin/bash
#SBATCH --job-name=sdar_value_train_cpu
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out
# CPU-only training of the SDAR value head (MDM-VGB recipe) on the v2 trajectory collection.
set -uo pipefail
printf 'Start %s\n' "$(date -Is)"; t0=$SECONDS
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME=~/data/hf_cache HF_DATASETS_CACHE=~/data/hf_cache/datasets
DATA=~/data/outputs/cecs/sdar_value
cd "${SAMPLING_REPO:-$HOME/data/sampling-aime-a2265ad}"
for loss in ${SDAR_VALUE_LOSSES:-mse bce}; do
  echo "== loss $loss"
  ~/data/envs/mdmvgb/bin/python -u -m src.text_generation.sdar_value.train --input-dir $DATA/collection_v2 \
      --output-dir $DATA/head_v2_$loss --seed 0 --device cpu --loss $loss
  echo "train $loss exit $?"
done
echo "End $(date -Is) elapsed $((SECONDS - t0))s"
