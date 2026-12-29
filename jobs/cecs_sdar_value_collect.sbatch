#!/bin/bash
#SBATCH --job-name=sdar_value_collect
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=24:00:00
#SBATCH --array=0-159%1
#SBATCH --output=/home/%u/data/logs/%x-%A_%a.out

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
export HF_HOME="$HOME/data/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_MODULES_CACHE="$HF_HOME/modules"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-${HF_HUB_OFFLINE:-0}}"
export AIME_MODEL_REVISION="${AIME_MODEL_REVISION:-421b64ca04e1ca4d84faddb0fc7ab89e1dc25066}"
if [[ -n ${CECS_PROXY_URL:-} ]]; then
    export https_proxy="$CECS_PROXY_URL" HTTPS_PROXY="$CECS_PROXY_URL"
fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

task="${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"
shard_size="${SDAR_VALUE_SHARD_SIZE:-25}"
start=$((task * shard_size))
cd "$repo"
args=(
    --question-start "$start" --question-end "$((start + shard_size))"
    --samples "${SDAR_VALUE_SAMPLES:-4}"
    --max-new-tokens "${SDAR_VALUE_MAX_NEW_TOKENS:-2048}"
    --masked-snapshots "${SDAR_VALUE_MASKED_SNAPSHOTS:-8}"
    --masked-source "${SDAR_VALUE_MASKED_SOURCE:-trajectory}"
    --seed "${SDAR_VALUE_SEED:-0}"
    --output-dir "${SDAR_VALUE_DATA_DIR:-$HOME/data/outputs/cecs/sdar_value/collection}"
)
if [[ -n ${SDAR_VALUE_BATCH:-} ]]; then
    args+=(--batch "$SDAR_VALUE_BATCH")
fi
"$python" -u -m src.text_generation.sdar_value.collect "${args[@]}"
