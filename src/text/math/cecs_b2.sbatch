#!/bin/bash
#SBATCH --job-name=math_b2
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --array=0-19%1
#SBATCH --time=24:00:00
#SBATCH --output=/home/%u/data/logs/%x-%A_%a.out

set -euo pipefail
source "${MATH_CODE_ROOT:?Set MATH_CODE_ROOT to the pinned MATH checkout}/src/text/math/common.sh"
offline
mode=${1:?Choose rollout, features, train, guided or score_final}
shift
case "$mode" in
    rollout)
        sampling_setup
        draws=${MATH_ROLLOUT_DRAWS:-2}
        sample_stage "B2 Base training rollouts" rollout --budget "${MATH_ROLLOUT_NFE:-32}" \
            --train-problems "${MATH_TRAIN_PROBLEMS:-4096}"
        ;;
    features)
        sampling_setup
        rollouts=$(realpath "${MATH_ROLLOUTS:?Set MATH_ROLLOUTS to the rollout job output directory}")
        timing_dir "$out/shard-$shard"
        stage "B2 frozen LLaDA fp16 features" in_repo "$py" -u -m src.text.math.features \
            --assets "$assets" --rollouts "$rollouts" --out "$out" --shards "$shards" --shard "$shard" \
            --batch-size "${MATH_FEATURE_BATCH:-4}" "$@"
        ;;
    train)
        if [[ ${SLURM_ARRAY_TASK_COUNT:-1} != 1 ]]; then
            echo "Submit training with --array=0-0." >&2
            exit 2
        fi
        features=$(realpath "${MATH_FEATURES:?Set MATH_FEATURES to the feature cache directory}")
        timing_dir "$out"
        stage "B2 train and assess value heads" in_repo "$py" -u -m src.text.math.verifier \
            --features "$features" --out "$out" --epochs "${MATH_VALUE_EPOCHS:-10}" \
            --device "${MATH_VALUE_DEVICE:-cpu}" "$@"
        ;;
    guided)
        sampling_setup 2
        require_timing
        extra=()
        if [[ -n ${MATH_VALUE:-} ]]; then
            extra+=(--value "$(realpath "$MATH_VALUE")")
        fi
        sample_stage "B2 VGB, VGB-Momentum and constant-value control" guided "${extra[@]}" --timing "$timing" \
            --budget "${MATH_BUDGET:-$length}"
        ;;
    score_final)
        sampling_setup
        baseline=$(realpath "${MATH_BASELINE:?Set MATH_BASELINE to the completed B1 run directory}")
        value=$(realpath "${MATH_VALUE:?Set MATH_VALUE to one trained value.pt}")
        sample_stage "Score B1 final states" score_final --value "$value" --baseline "$baseline"
        ;;
    *) echo "Choose rollout, features, train, guided or score_final." >&2; exit 2 ;;
esac
