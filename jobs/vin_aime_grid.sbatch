#!/bin/bash
#SBATCH --job-name=aime_grid_vin
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --array=0-5%2
#SBATCH --output=/home/%u/logs/aime/%x-%A_%a.out

set -euo pipefail
"$HOME/vin_gpu_budget.sh" || { echo "VinUni GPU budget exceeded"; exit 1; }
started=$SECONDS
trap 'printf "End %s | elapsed %ss | exit %s\n" "$(date -Is)" "$((SECONDS - started))" "$?"' EXIT
printf 'Start %s\n' "$(date -Is)"

export HF_HOME="$HOME/hf_aime" HF_HUB_CACHE="$HOME/hf_aime/hub"
export HF_DATASETS_CACHE="$HOME/hf_aime/datasets" HF_MODULES_CACHE="$HOME/hf_aime/modules"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export AIME_MODEL_REVISION=421b64ca04e1ca4d84faddb0fc7ab89e1dc25066
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

arm="${ARM:?Set ARM to a sampler study arm}"
budget="${BUDGET:?Set BUDGET to 64 or 128}"
dataset="${DATASET:?Set DATASET to aime24, aime25, or pilot}"
task="${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"
shard_size="${SHARD_SIZE:-5}"
if [[ ! $shard_size =~ ^[1-9][0-9]*$ ]]; then
    printf 'SHARD_SIZE must be a positive integer\n' >&2
    exit 2
fi
case "$dataset" in
    aime24|aime25)
        count=30
        samples=16
        dataset_args=(--dataset "$dataset")
        ;;
    pilot)
        count=20
        samples=4
        dataset_args=(--pilot-split val --pilot-count "$count"
            --pilot-pool "${PILOT_POOL:-/mnt/data/namn/sdar_value/collection_v2/problems.json}")
        ;;
    *) printf 'Unknown dataset %s\n' "$dataset" >&2; exit 2 ;;
esac
start=$((task * shard_size))
end=$((start + shard_size))
if ((start >= count)); then
    printf 'Array index %s starts after the %s questions in %s\n' "$task" "$count" "$dataset" >&2
    exit 2
fi
if ((end > count)); then
    end=$count
fi

args=(
    --model sdar8b --prompt-style rcd --arm "$arm" --search-budget "$budget"
    --samples "${AIME_SAMPLES:-$samples}" --batch 1 --seed 0 --max-new-tokens 1024
    --question-start "$start" --question-end "$end"
    --output-dir "${AIME_OUTPUT_DIR:-/mnt/data/namn/aime_grid}"
    --prm-device "${PRM_DEVICE:-cuda:0}"
    "${dataset_args[@]}"
)
if [[ $arm == vgb_head ]]; then
    args+=(--value-head "${VALUE_HEAD:-/mnt/data/namn/sdar_value/head_v2_mse_lr1e-4/value_head.pt}")
fi
if [[ $arm == tlc ]]; then
    args+=(--tlc-steps "${TLC_STEPS:-64}")
fi
if [[ ${PRM_RERANK:-0} == 1 ]]; then
    args+=(--prm-rerank)
fi

python="$HOME/envs/aime/bin/python"
"$python" - <<'PY'
import torch

if torch.cuda.device_count() != 1:
    raise SystemExit("Expected one visible CUDA device")
gpu = torch.cuda.get_device_properties(0)
print(gpu.name, gpu.total_memory)
if "H100" not in gpu.name or gpu.total_memory < 80_000_000_000:
    raise SystemExit("Expected an H100 with at least 80 GB of memory")
PY
cd "${SAMPLING_REPO:-$HOME/sampling-aime-sv}"
"$python" -u -m src.text_generation.aime_screen "${args[@]}"
