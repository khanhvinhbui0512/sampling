#!/bin/bash
#SBATCH --job-name=math_b2
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-19%1
#SBATCH --time=24:00:00
#SBATCH --output=/home/%u/data/logs/%x-%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source src/text/math/common.sh
offline
case "${1:?Choose rollout, features, train or guided}" in
    rollout)
        sampling_setup
        draws=${MATH_ROLLOUT_DRAWS:-4}
        sample_stage "B2 Base training rollouts" rollout --budget "${MATH_ROLLOUT_NFE:-32}" \
            --train-problems "${MATH_TRAIN_PROBLEMS:-4096}"
        ;;
    features)
        sampling_setup
        rollouts=$(realpath "${MATH_ROLLOUTS:?Set MATH_ROLLOUTS to the rollout job output directory}")
        timing_dir "$out/shard-$shard"
        stage "B2 frozen LLaDA fp16 features" in_repo "$py" -u -m src.text.math.features \
            --assets "$assets" --rollouts "$rollouts" --out "$out" --shards "$shards" --shard "$shard" \
            --batch-size "${MATH_FEATURE_BATCH:-4}"
        ;;
    train)
        if [[ ${SLURM_ARRAY_TASK_COUNT:-1} != 1 ]]; then
            echo "Submit training with --array=0-0." >&2
            exit 2
        fi
        features=$(realpath "${MATH_FEATURES:?Set MATH_FEATURES to the feature cache directory}")
        timing_dir "$out"
        stage "B2 train and assess 2k, 8k and 32k heads" in_repo "$py" -u -m src.text.math.verifier \
            --features "$features" --out "$out" --epochs "${MATH_VALUE_EPOCHS:-10}" \
            --device "${MATH_VALUE_DEVICE:-cpu}"
        ;;
    guided)
        sampling_setup
        require_timing
        value=$(realpath "${MATH_VALUE:?Set MATH_VALUE to one trained value.pt}")
        sample_stage "B2 BoN, VGB and VGB-Momentum" guided --value "$value" --timing "$timing" \
            --budget "${MATH_BUDGET:-$length}" --bon-n "${MATH_BON_N:-4}"
        ;;
    *) echo "Choose rollout, features, train or guided." >&2; exit 2 ;;
esac
