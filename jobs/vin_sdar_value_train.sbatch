#!/bin/bash
#SBATCH --job-name=sdar_value_train_vin
#SBATCH --partition=main
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/logs/aime/%x-%j.out
# CPU job (no GPU budget). Train the SDAR value head on the v2 (trajectory) collection with the MDM-VGB recipe: sigmoid + MSE, min val loss.
set -uo pipefail
printf 'Start %s\n' "$(date -Is)"; t0=$SECONDS
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
DATA=/mnt/data/namn/sdar_value
cd "${SAMPLING_REPO:-$HOME/sampling-aime-sv}"
for loss in ${SDAR_VALUE_LOSSES:-mse bce}; do
  echo "== loss $loss"
  ~/envs/aime/bin/python -u -m src.text_generation.sdar_value.train --input-dir $DATA/collection_v2 \
      --output-dir $DATA/head_v2_$loss --seed 0 --device "${SDAR_VALUE_DEVICE:-cpu}" --loss $loss
  echo "train $loss exit $?"
done
echo "End $(date -Is) elapsed $((SECONDS - t0))s"
