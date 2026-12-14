#!/bin/bash
#SBATCH --job-name=math_assets
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
source "${MATH_CODE_ROOT:?Set MATH_CODE_ROOT to the pinned MATH checkout}/src/text/math/common.sh"

export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0
proxy_url="${CECS_PROXY_URL:-${https_proxy:-${HTTPS_PROXY:-}}}"
if [[ -n $proxy_url ]]; then
    export https_proxy="$proxy_url" HTTPS_PROXY="$proxy_url" http_proxy="$proxy_url" HTTP_PROXY="$proxy_url"
    export NO_PROXY= no_proxy=
fi
quota -s || true
timing_dir "$out"
stage "B0 checkpoint and MATH assets" in_repo "$py" -u -m src.text.math.data --out "$out"
