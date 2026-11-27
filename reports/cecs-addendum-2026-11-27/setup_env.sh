#!/usr/bin/env bash
# One-time setup on a CECS node with package and GitHub access.
set -euo pipefail

env_dir="$HOME/data/envs/report"
source_python="$HOME/data/envs/mdmvgb/bin/python"
bin_dir="$HOME/data/bin"
version=0.15.0
asset="tectonic-$version-x86_64-unknown-linux-musl.tar.gz"
url="https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%40$version/$asset"

if [[ -e "$env_dir" || -L "$env_dir" ]]; then
    echo "Setup requires a new directory. $env_dir already exists." >&2
    exit 1
fi
[[ -x "$source_python" ]] || { echo "Missing interpreter $source_python" >&2; exit 1; }
mkdir -p -- "$bin_dir"
stage=$(mktemp -d "$bin_dir/.tectonic-XXXXXXXX")
created_env=false
cleanup() {
    local status=$?
    rm -rf -- "$stage"
    if [[ $status != 0 && $created_env == true ]]; then
        rm -rf -- "$env_dir"
    fi
}
trap cleanup EXIT

curl --fail --location --silent --show-error --retry 3 "$url" --output "$stage/$asset"
tar -xzf "$stage/$asset" -C "$stage"
"$stage/tectonic" --version
mkdir -- "$env_dir"
created_env=true
"$source_python" -IB -m venv "$env_dir"
"$env_dir/bin/python" -I -m pip --isolated install matplotlib numpy rdkit
mv -fT -- "$stage/tectonic" "$bin_dir/tectonic"
echo "Installed $env_dir and $bin_dir/tectonic"
