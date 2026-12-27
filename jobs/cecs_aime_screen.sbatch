#!/bin/bash
#SBATCH --job-name=aime_screen
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=24:00:00
#SBATCH --array=0-47%1
#SBATCH --output=/home/%u/data/logs/%x-%A_%a.out

set -euo pipefail
started=$SECONDS
finish() {
    local status=$?
    printf 'End %s | elapsed %ss | exit %s\n' "$(date -Is)" "$((SECONDS - started))" "$status"
}
trap finish EXIT
printf 'Start %s\n' "$(date -Is)"

task="${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}"
datasets=(aime24 aime25)
case "${1:-}" in
    --smoke)
        if ((task >= 4)); then
            exit 0
        fi
        models=(sdar8b trado8b)
        model="${models[task / 2]}"
        dataset="${datasets[task % 2]}"
        screen_args=(--smoke)
        ;;
    --rcd)
        # RCD paper (arXiv 2601.22954) Table 1 SDAR-8B-b64 Chat row: 1024 tokens, 16 samples.
        if ((task >= 12)); then
            exit 0
        fi
        model=sdar8b
        dataset="${datasets[task / 6]}"
        start=$(( (task % 6) * 5 ))
        screen_args=(
            --prompt-style rcd --samples 16 --max-new-tokens 1024
            --question-start "$start" --question-end "$((start + 5))"
        )
        ;;
    "")
        models=(sdar8b sdar8b trado8b trado8b)
        budgets=(2048 4096 2000 4096)
        model="${models[task / 12]}"
        budget="${budgets[task / 12]}"
        dataset="${datasets[(task % 12) / 6]}"
        start=$(( (task % 6) * 5 ))
        screen_args=(
            --samples "${AIME_SAMPLES:-8}"
            --max-new-tokens "$budget"
            --question-start "$start" --question-end "$((start + 5))"
        )
        ;;
    *) printf 'Expected no argument, --smoke or --rcd\n' >&2; exit 2 ;;
esac

repo="${SAMPLING_REPO:-$HOME/data/sampling}"
python="${SAMPLING_PYTHON:-$HOME/data/envs/mdmvgb/bin/python}"
export HF_HOME="$HOME/data/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_MODULES_CACHE="$HF_HOME/modules"
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0
if [[ -n ${CECS_PROXY_URL:-} ]]; then
    export https_proxy="$CECS_PROXY_URL" HTTPS_PROXY="$CECS_PROXY_URL"
fi
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

cd "$repo"
args=(
    --model "$model" --dataset "$dataset"
    --seed "${AIME_SEED:-0}"
    --output-dir "${AIME_OUTPUT_DIR:-$HOME/data/outputs/cecs/aime_screen}"
    "${screen_args[@]}"
)
if [[ -n ${AIME_BATCH:-} ]]; then
    args+=(--batch "$AIME_BATCH")
fi
"$python" -u -m src.text_generation.aime_screen "${args[@]}"
