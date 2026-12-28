#!/bin/bash
#SBATCH --job-name=prm_check
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out
set -uo pipefail
echo "Start $(date -Is)"; t0=$SECONDS
cd ~/data/sampling-aime-a2265ad
export HF_HOME=~/data/hf_cache HF_HUB_CACHE=~/data/hf_cache/hub HF_MODULES_CACHE=~/data/hf_cache/modules PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
~/data/envs/mdmvgb/bin/python -u -m jobs.prm_gpu_check 2>&1 | grep -v "Loading checkpoint" | tail -20; echo "check exit ${PIPESTATUS[0]}"
echo "End $(date -Is) elapsed $((SECONDS-t0))s"
