#!/bin/bash
#SBATCH --job-name=sdar_verifiers_vin
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/logs/aime/%x-%j.out
# Train the SDAR value head, then score the same val/test rollouts with Qwen2.5-Math-PRM-7B.
set -uo pipefail
~/vin_gpu_budget.sh || { echo "VinUni GPU budget exceeded"; exit 1; }
printf 'Start %s\n' "$(date -Is)"; t0=$SECONDS
export HF_HOME=$HOME/hf_aime HF_HUB_CACHE=$HOME/hf_aime/hub HF_DATASETS_CACHE=$HOME/hf_aime/datasets HF_MODULES_CACHE=$HOME/hf_aime/modules
export HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=$HOME/envs/aime/bin/python
DATA=/mnt/data/namn/sdar_value
collection="${SDAR_VALUE_DATA_DIR:-$DATA/collection_v2}"
cd "${SAMPLING_REPO:-$HOME/sampling-aime-sv}"
nvidia-smi -L
echo "== [1] value head training"; s=$SECONDS
HF_HUB_OFFLINE=1 $PY -u -m src.text_generation.sdar_value.train --input-dir "$collection" --output-dir "$DATA/head_v2" --seed 0 --device cuda
echo "train exit $? ($((SECONDS - s))s)"
echo "== [2] PRM download"; s=$SECONDS
$PY - <<'PYEOF'
from huggingface_hub import snapshot_download
from src.text_generation.sdar_value.prm import PRM_NAME, PRM_REVISION
print(snapshot_download(PRM_NAME, revision=PRM_REVISION, allow_patterns=["*.json", "*.safetensors", "*.py", "*.txt"]))
PYEOF
echo "download exit $? ($((SECONDS - s))s)"
export HF_HUB_OFFLINE=1
echo "== [3] PRM sanity check"; $PY -u -m jobs.prm_gpu_check 2>&1 | grep -v "Loading checkpoint" | tail -6; echo "check exit ${PIPESTATUS[0]}"
echo "== [4] PRM scoring val+test"; s=$SECONDS
$PY -u -m src.text_generation.sdar_value.prm --input-dir "$collection" --output-dir "$DATA/prm_v2" --splits val,test 2>&1 | grep -v "Loading checkpoint"
echo "prm exit ${PIPESTATUS[0]} ($((SECONDS - s))s)"
echo "End $(date -Is) elapsed $((SECONDS - t0))s"
