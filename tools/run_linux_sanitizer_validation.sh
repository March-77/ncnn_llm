#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 6 ]]; then
    echo "usage: $0 <source-dir> <cmake> <ctest> <preset> <log> <status-json>" >&2
    exit 64
fi

source_dir=$1
cmake_bin=$2
ctest_bin=$3
preset=$4
log_path=$5
status_path=$6

mkdir -p "$(dirname "$log_path")" "$(dirname "$status_path")"
: >"$log_path"
exec >>"$log_path" 2>&1
started_at=$(date -u +%FT%TZ)

finish() {
    rc=$?
    trap - EXIT INT TERM
    finished_at=$(date -u +%FT%TZ)
    temporary="${status_path}.tmp.$$"
    printf '{\n  "started_at": "%s",\n  "finished_at": "%s",\n  "exit_code": %d\n}\n' \
        "$started_at" "$finished_at" "$rc" >"$temporary"
    mv "$temporary" "$status_path"
    exit "$rc"
}
trap finish EXIT INT TERM

cd "$source_dir"
uname -a
"$cmake_bin" --version
"$cmake_bin" --preset "$preset" --fresh
"$cmake_bin" --build --preset "$preset" \
    --target ncnn_llm_tests qwen3_tts_generation_tests qwen3_tts_main \
    --parallel 1
ASAN_OPTIONS=halt_on_error=1:detect_leaks=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
"$ctest_bin" --preset "$preset" \
    --output-on-failure \
    --no-tests=error \
    -j1
