#!/bin/bash

maze_v3_check_quota() {
    local report
    report=$(LC_ALL=C quota -s 2>&1) || :
    printf '%s\n' "$report"
    awk '
        function blocks(text, value, unit) {
            text = toupper(text)
            sub(/\*$/, "", text)
            if (text !~ /^[0-9]+([.][0-9]+)?([KMGT](I?B)?)?$/) return -1
            value = text + 0
            unit = text
            sub(/^[0-9.]+/, "", unit)
            if (unit ~ /^M/) return value * 1024
            if (unit ~ /^G/) return value * 1024^2
            if (unit ~ /^T/) return value * 1024^3
            return value
        }
        {
            # quota may wrap filesystem names onto their own line.
            first = (blocks($1) < 0 ? 2 : 1)
            used = blocks($first)
            soft = blocks($(first + 1))
            if (used >= 0 && soft == 80 * 1024^2) {
                remaining = soft - used
                if (!found || remaining < free) free = remaining
                found = 1
            }
        }
        END {
            if (!found) {
                print "Maze v3: could not read the 80 GB soft quota from quota -s" > "/dev/stderr"
                exit 1
            }
            printf "Maze v3: %.2f GB free under the 80 GB soft quota\n", free / 1024^2
            if (free < 10 * 1024^2) {
                print "Maze v3: stage aborted because free quota is below 10 GB" > "/dev/stderr"
                exit 1
            }
        }
    ' <<< "$report"
}

maze_v3_prepared_dir() {
    "$maze_v3_python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["prepared_dir"])' \
        "$maze_v3_root/prepared-path.json"
}

maze_v3_run_shards() {
    local stage=$1
    local array_index=${SLURM_ARRAY_TASK_ID:?Submit this stage as a Slurm array}
    local array_size=${MAZE_V3_ARRAY_SIZE:?Set MAZE_V3_ARRAY_SIZE to the full number of array indices for this stage}
    local processes=4 offset pid failed=0 prepared
    local -a pids=()
    shift
    prepared=$(maze_v3_prepared_dir)
    for ((offset = 0; offset < processes; offset++)); do
        "$maze_v3_python" -u -m src.maze.v3 --full --stage "$stage" \
            --prepared-dir "$prepared" --output-dir "$maze_v3_root" \
            --shard-index "$((array_index * processes + offset))" --shard-count "$((array_size * processes))" "$@" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then failed=1; fi
    done
    return "$failed"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    maze_v3_check_quota
fi
