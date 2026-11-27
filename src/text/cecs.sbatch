#!/bin/bash
#SBATCH --job-name=nam_llada_v2
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-3%1
#SBATCH --time=06:40:00
#SBATCH --output=/home/%u/data/logs/%x-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/data/sampling}"
repo=$PWD
source jobs/_timing.sh
run=${TEXT_RUN_ID:-$SLURM_ARRAY_JOB_ID}
shard=$SLURM_ARRAY_TASK_ID
[[ $run =~ ^[0-9]+$ && $shard =~ ^[0-3]$ ]]
out="$repo/outputs/cecs/text_v2/$run/shard-$shard"
mkdir -p "$out/docs"
exec 9>"$out/shard.lock"
flock 9
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$HOME/data/hf_cache}"
export HF_HUB_CACHE="$HF_HOME/hub" HF_MODULES_CACHE="$HF_HOME/modules"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=120
unset TRANSFORMERS_CACHE HF_HUB_ENABLE_HF_TRANSFER
proxy_url="${CECS_PROXY_URL:-${https_proxy:-${HTTPS_PROXY:-}}}"
if [[ -n "$proxy_url" ]]; then
    export https_proxy="$proxy_url" HTTPS_PROXY="$proxy_url" http_proxy="$proxy_url" HTTP_PROXY="$proxy_url"
    export NO_PROXY= no_proxy=
fi
py="$HOME/data/envs/mdmvgb/bin/python"
in_repo() (cd "$repo" && "$@")

# The shared stage helper appends to a relative docs/04_runtime_log.md.
cd "$out"
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
if [[ ! -f samples.jsonl ]]; then
    stage "CPU tests and sandbox check" in_repo "$py" -m unittest src.text.test_pilot src.text.test_experiment
fi
stage "Plan and reference preflight" in_repo "$py" -m src.text.experiment prepare --out "$out" --shard "$shard"
stage "Paired sampling and grading" in_repo "$py" -m src.text.experiment sample --out "$out" --shard "$shard"
