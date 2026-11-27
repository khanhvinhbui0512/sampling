#!/usr/bin/env bash
set -euo pipefail

report_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
report_python="$HOME/data/envs/report/bin/python"
tectonic="$HOME/data/bin/tectonic"
if [[ ! -x "$report_python" || ! -x "$tectonic" ]]; then
    echo "Run $report_dir/setup_env.sh on CECS first." >&2
    exit 1
fi

"$report_python" -I "$report_dir/build.py" "$@"
cd -- "$report_dir"
"$tectonic" main.tex
