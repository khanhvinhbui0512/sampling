#!/usr/bin/env bash
set -euo pipefail

report_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
report_python=${REPORT_PYTHON:-"$HOME/data/envs/report/bin/python"}
if [[ -z ${REPORT_PYTHON:-} && ! -x "$report_python" ]]; then
    report_python="$HOME/data/envs/mdmvgb/bin/python"
fi
if [[ ! -x "$report_python" ]]; then
    echo "Missing interpreter $report_python. Set REPORT_PYTHON to the CECS interpreter." >&2
    exit 1
fi

"$report_python" -IB "$report_dir/build.py" "$@"
cd -- "$report_dir"
tectonic="$HOME/data/bin/tectonic"
if [[ -x "$tectonic" ]] && "$tectonic" --only-cached main.tex; then
    exit 0
fi
if command -v pdflatex >/dev/null; then
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
else
    echo "Built the report fragments. PDF compilation requires a working cached Tectonic bundle or pdflatex." >&2
    exit 1
fi
