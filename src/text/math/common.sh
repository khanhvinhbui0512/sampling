# Shared CECS job setup. Source from any working directory.
cd -- "${MATH_CODE_ROOT:?Set MATH_CODE_ROOT to the pinned MATH checkout}" || exit 2
repo=$(pwd -P)

check_pinned_checkout() {
    local root head commit changes
    export GIT_OPTIONAL_LOCKS=0
    [[ -f SOURCE_COMMIT ]] || return 1
    root=$(git rev-parse --show-toplevel) || return 1
    head=$(git rev-parse HEAD) || return 1
    commit=$(cat SOURCE_COMMIT) || return 1
    [[ $root == "$repo" && $head == "$commit" ]] || return 1
    changes=$(git status --porcelain --untracked-files=all --ignored=matching) || return 1
    [[ $changes == "?? SOURCE_COMMIT" ]]
}

if ! check_pinned_checkout; then
    echo "MATH_CODE_ROOT must be a clean Git checkout at the commit in SOURCE_COMMIT." >&2
    exit 2
fi

py="$HOME/data/envs/mdmvgb/bin/python"
source jobs/_timing.sh

export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$(realpath -m "${MATH_HF_CACHE:-${HF_HOME:-$HOME/data/hf_cache}}")"
export HF_HUB_CACHE="$HF_HOME/hub" HF_MODULES_CACHE="$HF_HOME/modules"
export HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=120
unset TRANSFORMERS_CACHE HF_HUB_ENABLE_HF_TRANSFER

run_id=${MATH_RUN_ID:-${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}}
shard=${SLURM_ARRAY_TASK_ID:-0}
[[ $run_id =~ ^[0-9]+$ && $shard =~ ^[0-9]+$ ]]
output_root=$(realpath -m "${MATH_OUTPUT_ROOT:-$HOME/data/outputs/cecs/math}")
if [[ $output_root == "$repo" || $output_root == "$repo/"* ]]; then
    echo "MATH_OUTPUT_ROOT must be outside the pinned checkout." >&2
    exit 2
fi
out="$output_root/$run_id"
in_repo() (cd "$repo" && "$@")

timing_dir() {
    mkdir -p "$1/docs"
    cd "$1"
    exec 9>"stage.lock"
    flock 9
    if [[ ! -f docs/04_runtime_log.md ]]; then
        printf '%s\n' '| Stage start (UTC) | Slurm job | Stage | Wall seconds | Exit code |' \
            '|---|---:|---|---:|---:|' > docs/04_runtime_log.md
    fi
}

offline() {
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
}

sampling_setup() {
    offline
    assets=$(realpath "${MATH_ASSETS:?Set MATH_ASSETS to the B0 job output directory}")
    length=${MATH_LENGTH:-256}
    draws=${MATH_DRAWS:-${1:-8}}
    shards=${MATH_SHARDS:-20}
}

require_timing() {
    timing=$(realpath "${MATH_TIMING:?Set MATH_TIMING to the pilot timing.json}")
}

sample_stage() {
    local label=$1 mode=$2
    shift 2
    timing_dir "$out/shard-$shard"
    stage "$label" in_repo "$py" -u -m src.text.math.run "$mode" --assets "$assets" --out "$out" \
        --shard "$shard" --shards "$shards" --length "$length" --draws "$draws" "$@"
}
