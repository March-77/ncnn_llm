#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 6 ]]; then
    echo "usage: $0 <source-dir> <cmake> <preset> <asset-manifest> <e2e-timeout> <log>" >&2
    exit 64
fi

source_dir=$1
cmake_bin=$2
preset=$3
asset_manifest=$4
e2e_timeout=$5
log_path=$6
status_path="${log_path}.status.json"

mkdir -p "$(dirname "$log_path")"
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
"$cmake_bin" --preset "$preset" \
    -DQWEN3_TTS_ASSET_MANIFEST="$asset_manifest" \
    -DQWEN3_TTS_E2E_TIMEOUT="$e2e_timeout"
"$cmake_bin" --build --preset "$preset" \
    --target ncnn_llm_tests qwen3_tts_generation_tests qwen3_tts_main \
    --parallel 1
"$source_dir/build/$preset/qwen3_tts_generation_tests"
"$source_dir/build/$preset/qwen3_tts_main" --help 2>&1 | grep -F -- '--float-out'
