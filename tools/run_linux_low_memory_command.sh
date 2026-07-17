#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
    echo "usage: $0 <swap-file> <swap-size> <log> <status-json> -- <command> [args...]" >&2
    exit 64
fi

swap_file=$1
swap_size=$2
log_path=$3
status_path=$4
shift 4
if [[ $1 != -- ]]; then
    echo "missing -- before command" >&2
    exit 64
fi
shift
if [[ $# -eq 0 ]]; then
    echo "missing command" >&2
    exit 64
fi

mkdir -p "$(dirname "$log_path")" "$(dirname "$status_path")"
: >"$log_path"
exec >>"$log_path" 2>&1

started_at=$(date -u +%FT%TZ)
cleanup() {
    rc=$?
    trap - EXIT INT TERM
    cleanup_ok=true
    echo "cleanup_begin rc=$rc"
    if swapon --show=NAME --noheadings | grep -Fxq "$swap_file"; then
        if sudo swapoff "$swap_file"; then
            sudo rm -f "$swap_file"
            echo temporary_swap_removed
        else
            echo temporary_swap_cleanup_failed
            cleanup_ok=false
            rc=90
        fi
    else
        sudo rm -f "$swap_file"
    fi
    free -h
    swapon --show || true
    finished_at=$(date -u +%FT%TZ)
    temporary="${status_path}.tmp.$$"
    printf '{\n  "started_at": "%s",\n  "finished_at": "%s",\n  "exit_code": %d,\n  "swap_cleanup_ok": %s\n}\n' \
        "$started_at" "$finished_at" "$rc" "$cleanup_ok" >"$temporary"
    mv "$temporary" "$status_path"
    exit "$rc"
}
trap cleanup EXIT INT TERM

if [[ -e "$swap_file" ]]; then
    echo "refusing existing swap path: $swap_file"
    exit 91
fi

echo "started_at=$started_at"
free -h
swapon --show || true
sudo fallocate -l "$swap_size" "$swap_file"
sudo chmod 600 "$swap_file"
sudo mkswap "$swap_file"
sudo swapon --priority 100 "$swap_file"
echo "temporary_swap_enabled=$swap_file size=$swap_size priority=100"
free -h
swapon --show

ulimit -c 0
/usr/bin/time -v env \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    "$@"
