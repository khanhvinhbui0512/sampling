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
sampling_setup
case "${1:?Choose calibrate or oracle}" in
    calibrate)
        draws=${MATH_CALIBRATION_DRAWS:-4}
        read -r -a value_paths <<< "${MATH_VALUES:?Set MATH_VALUES to the space-delimited trained value.pt paths}"
        extra=()
        for path in "${value_paths[@]}"; do
            extra+=(--value "$(realpath "$path")")
        done
        if [[ -n ${MATH_PRM:-} ]]; then
            extra+=(--prm "$MATH_PRM")
        fi
        sample_stage "B3 V_MC calibration by reward-model scale" calibrate \
            --budget "${MATH_ROLLOUT_NFE:-32}" --mc-steps "${MATH_MC_STEPS:-8}" "${extra[@]}"
        ;;
    oracle)
        require_timing
        value=$(realpath "${MATH_VALUE:?Set MATH_VALUE to the trained value.pt for the short-walk control}")
        draws=${MATH_ORACLE_DRAWS:-4}
        sample_stage "B3 oracle VGB and paired short learned walk" oracle --value "$value" --timing "$timing" \
            --budget "${MATH_BUDGET:-$length}" --mc-steps "${MATH_MC_STEPS:-8}" \
            --oracle-walks "${MATH_ORACLE_WALKS:-4}"
        ;;
    *) echo "Choose calibrate or oracle." >&2; exit 2 ;;
esac
