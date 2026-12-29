#!/bin/bash
#SBATCH --job-name=sdar_value_collect_vin
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --array=0-59%4
#SBATCH --output=/home/%u/logs/aime/%x-%A_%a.out
# VinUni H100 version of cecs_sdar_value_collect.sbatch: 60 shards x 50 problems, output on /mnt/data.
set -euo pipefail
~/vin_gpu_budget.sh || { echo "VinUni GPU budget exceeded"; exit 1; }
started=$SECONDS
trap 'printf "End %s | elapsed %ss | exit %s\n" "$(date -Is)" "$((SECONDS - started))" "$?"' EXIT
printf 'Start %s\n' "$(date -Is)"
export HF_HOME=$HOME/hf_aime HF_HUB_CACHE=$HOME/hf_aime/hub HF_DATASETS_CACHE=$HOME/hf_aime/datasets HF_MODULES_CACHE=$HOME/hf_aime/modules
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export AIME_MODEL_REVISION=421b64ca04e1ca4d84faddb0fc7ab89e1dc25066
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
shard_size="${SDAR_VALUE_SHARD_SIZE:-50}"
start=$((SLURM_ARRAY_TASK_ID * shard_size))
cd "${SAMPLING_REPO:-$HOME/sampling-aime-sv}"
"$HOME/envs/aime/bin/python" -u -m src.text_generation.sdar_value.collect \
    --question-start "$start" --question-end "$((start + shard_size))" \
    --samples 4 --max-new-tokens 2048 --seed 0 \
    --masked-snapshots "${SDAR_VALUE_MASKED_SNAPSHOTS:-8}" \
    --masked-source "${SDAR_VALUE_MASKED_SOURCE:-trajectory}" \
    --output-dir "${SDAR_VALUE_DATA_DIR:-/mnt/data/namn/sdar_value/collection_v2}"
