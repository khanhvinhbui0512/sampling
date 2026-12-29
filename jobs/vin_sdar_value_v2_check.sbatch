#!/bin/bash
#SBATCH --job-name=sdar_value_v2_check_vin
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=/home/%u/logs/aime/%x-%j.out
set -uo pipefail
~/vin_gpu_budget.sh || { echo "VinUni GPU budget exceeded"; exit 1; }
echo "Start $(date -Is)"; t0=$SECONDS
cd ~/sampling-aime-sv
export HF_HOME=~/hf_aime HF_HUB_CACHE=~/hf_aime/hub HF_DATASETS_CACHE=~/hf_aime/datasets HF_MODULES_CACHE=~/hf_aime/modules PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 AIME_MODEL_REVISION=421b64ca04e1ca4d84faddb0fc7ab89e1dc25066
PY=~/envs/aime/bin/python
PIN=/mnt/data/namn/sdar_value/collection/problems.json
set_pool() { $PY -c "import json,sys; d=json.load(open(sys.argv[1])); d[\"protocol\"]=\"sdar-8b-value-v2\"; json.dump(d,open(sys.argv[2],\"w\"),indent=2)" $PIN $1; }
echo "== CPU tests"; $PY -m pytest -q -p no:cacheprovider tests/test_sdar_value.py tests/test_aime_screen.py 2>&1 | tail -5
echo "== GPU feature check"; $PY -u -m jobs.sdar_value_gpu_check 2>&1 | grep -v "Loading checkpoint" | tail -4
OUT=/mnt/data/namn/sdar_value/v2_identity; rm -rf $OUT; mkdir -p $OUT; set_pool $OUT/problems.json
echo "== v2 collection on 4 problems"; $PY -u -m src.text_generation.sdar_value.collect --question-start 0 --question-end 4 --samples 4 --max-new-tokens 2048 --output-dir $OUT 2>&1 | grep -v "Loading checkpoint" | tail -6
echo "== identity vs v1"; $PY -u jobs/sdar_value_v2_identity.py /mnt/data/namn/sdar_value/collection $OUT; echo "identity exit $?"
echo "End $(date -Is) elapsed $((SECONDS-t0))s"
