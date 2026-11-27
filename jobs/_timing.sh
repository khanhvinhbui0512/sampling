# Source from a CECS Slurm job in the sampling repository.
stage() {
    local name=$1 start end started rc=0
    shift
    start=$(date -u +%s)
    started=$(date -u +%FT%TZ)
    "$@" || rc=$?
    end=$(date -u +%s)
    printf '| %s | %s | %s | %s | %s |\n' "$started" "$SLURM_JOB_ID" \
        "$name" "$((end - start))" "$rc" >> docs/04_runtime_log.md
    return "$rc"
}
