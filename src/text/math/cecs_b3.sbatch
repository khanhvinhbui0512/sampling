#!/bin/bash
#SBATCH --job-name=math_b3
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
verifier=$(realpath "${MATH_VERIFIER:?Set MATH_VERIFIER to the trained verifier.pt}")
case "${1:?Choose calibrate, oracle or repeat}" in
    calibrate)
        model=base
        draws=${MATH_CALIBRATION_DRAWS:-2}
        sample_stage "B3 V_MC and learned calibration" calibrate --verifier "$verifier" \
            --budget "${MATH_ROLLOUT_NFE:-64}" --mc-steps "${MATH_MC_STEPS:-16}" \
            --oracle-steps "${MATH_ORACLE_STEPS:-3}"
        ;;
    oracle)
        model=base
        sample_stage "B3 matched-budget oracle and controls" oracle --verifier "$verifier" \
            --oracle-steps "${MATH_ORACLE_STEPS:-3}"
        ;;
    repeat)
        model=instruct
        sample_stage "B3 Instruct repeat" repeat --verifier "$verifier"
        ;;
    *) echo "Choose calibrate, oracle or repeat." >&2; exit 2 ;;
esac
