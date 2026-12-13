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
case "${1:?Choose rollout, train or guided}" in
    rollout)
        draws=${MATH_ROLLOUT_DRAWS:-2}
        sample_stage "B2 $model verifier rollouts" rollout --budget "${MATH_ROLLOUT_NFE:-64}" \
            --train-problems "${MATH_TRAIN_PROBLEMS:-512}"
        ;;
    train)
        if [[ ${SLURM_ARRAY_TASK_COUNT:-1} != 1 ]]; then
            echo "Submit training with --array=0-0." >&2
            exit 2
        fi
        rollouts=$(realpath "${MATH_ROLLOUTS:?Set MATH_ROLLOUTS to the rollout job output directory}")
        timing_dir "$out"
        stage "B2 verifier train and validation AUC" in_repo "$py" -u -m src.text.math.verifier \
            --rollouts "$rollouts" --out "$out" --epochs "${MATH_VERIFIER_EPOCHS:-10}"
        ;;
    guided)
        verifier=$(realpath "${MATH_VERIFIER:?Set MATH_VERIFIER to the trained verifier.pt}")
        model=base
        sample_stage "B2 VGB and VGB-Momentum split sweep" guided --verifier "$verifier"
        ;;
    *) echo "Choose rollout, train or guided." >&2; exit 2 ;;
esac
