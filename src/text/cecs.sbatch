#!/bin/bash
#SBATCH --job-name=nam_llada
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/data/sampling}"
source jobs/_timing.sh
out="outputs/text/$SLURM_JOB_ID"
mkdir -p outputs/text
mkdir "$out"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$HOME/data/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub" HF_MODULES_CACHE="$HF_HOME/modules"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=120
unset TRANSFORMERS_CACHE HF_HUB_ENABLE_HF_TRANSFER
proxy_url="${CECS_PROXY_URL:-${https_proxy:-${HTTPS_PROXY:-}}}"
if [[ -n "$proxy_url" ]]; then
    export https_proxy="$proxy_url" HTTPS_PROXY="$proxy_url" http_proxy="$proxy_url" HTTP_PROXY="$proxy_url"
    export NO_PROXY= no_proxy=
fi
py="$HOME/data/envs/mdmvgb/bin/python"
git rev-parse HEAD > "$out/commit.txt"
# Run isolation and scoring checks before allocating disk for weights.
stage 'text unit tests and sandbox preflight' "$py" -m unittest src.text.test_pilot
export HF_HUB_OFFLINE=0
stage 'prepare text assets' "$py" -m src.text.assets --output "$out/assets.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
read -r -a policies <<< "${TEXT_POLICIES:-base remdm two_temperatures vgb}"
stage 'HumanEval paired sampling and grading' "$py" -m src.text.llada_pilot \
    --assets "$out/assets.json" --policies "${policies[@]}" --output "$out/samples.jsonl" > "$out/summary.jsonl"
