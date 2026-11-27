#!/bin/bash
#SBATCH --job-name=smc_qm9_comparison
#SBATCH --partition=rtx5090
#SBATCH --qos=student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/home/%u/data/logs/%x-%j.out

set -euo pipefail
cd "$HOME/data/sampling"
source jobs/_timing.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
python="${SAMPLING_PYTHON:-$HOME/data/envs/mdmvgb/bin/python}"
report="$PWD/reports/smc-comparison-2026-11-27"
run="$report/raw/$SLURM_JOB_ID"
mkdir -p "$report/raw"
mkdir "$run"
stage 'SMC tests' "$python" -m unittest discover -s tests -p test_smc.py -v
stage 'comparison assets and examples' "$python" jobs/prepare_smc_comparison.py "$run"
for mode in weighted_one population; do
    stage "SMC $mode" "$python" src/qm9/inference.py --config "$run/config.yaml" \
        --algorithm SMC --steps 32 --seed 0 --device cuda --count 6695 --particles 16 \
        --smc-output-mode "$mode" --smc-resampling systematic --smc-ess-threshold 0.5 \
        --no-smc-terminal-resample --token-temperature 1 --output "$run/$mode.jsonl" \
        >"$run/$mode.log" 2>&1
    stage "compress $mode" gzip "$run/$mode.jsonl"
done
export MPLCONFIGDIR="${TMPDIR:-/tmp}/smc-matplotlib-$SLURM_JOB_ID"
stage 'table and figure' "$python" "$report/build_report.py" "$run"
for engine in pdflatex lualatex xelatex tectonic; do
    if command -v "$engine" >/dev/null; then
        if [[ "$engine" == tectonic ]]; then
            stage 'addendum PDF' bash -c 'cd "$1" && tectonic weekly.tex' _ "$report"
        else
            stage 'addendum PDF' bash -c 'cd "$1" && "$2" -interaction=nonstopmode -halt-on-error weekly.tex' _ "$report" "$engine"
        fi
        exit 0
    fi
done
echo "No LaTeX engine found. Addendum source, table and figure are in $report."
