#!/bin/bash
#SBATCH --job-name=sdar_value_check_vin
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/logs/aime/%x-%j.out
set -uo pipefail
~/vin_gpu_budget.sh || { echo "VinUni GPU budget exceeded"; exit 1; }
echo "Start $(date -Is)"; t0=$SECONDS
cd ~/sampling-aime-sv
export HF_HOME=~/hf_aime HF_HUB_CACHE=~/hf_aime/hub HF_DATASETS_CACHE=~/hf_aime/datasets HF_MODULES_CACHE=~/hf_aime/modules PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
PY=~/envs/aime/bin/python
nvidia-smi -L
echo "== CPU tests"; $PY -m pytest -q -p no:cacheprovider tests/test_sdar_value.py tests/test_aime_screen.py 2>&1 | tail -5
echo "== GPU feature check"; $PY -u -m jobs.sdar_value_gpu_check 2>&1 | grep -v "Loading checkpoint" | tail -20; echo "check exit ${PIPESTATUS[0]}"
echo "End $(date -Is) elapsed $((SECONDS-t0))s"
