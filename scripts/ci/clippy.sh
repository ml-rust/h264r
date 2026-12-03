#!/usr/bin/env bash
# Run clippy on every crate and feature set in the workspace.
set -uo pipefail

run_set() {
    local crate="$1"
    local features="$2"
    local label="${features:-no features}"
    echo "::group::clippy $crate ($label)"
    if [[ -z "$features" ]]; then
        cargo clippy -p "$crate" --no-default-features --all-targets -- -D warnings
    else
        cargo clippy -p "$crate" --no-default-features --features "$features" --all-targets -- -D warnings
    fi
    local status=$?
    echo "::endgroup::"
    if [[ $status -ne 0 ]]; then
        failed+=("$crate ($label)")
    fi
}

failed=()

run_set h264r-common ""
run_set h264r-common "simd"
run_set h264r-decoder ""
run_set h264r-decoder "threading"
run_set h264r-encoder ""
run_set h264r-encoder "threading"
run_set h264r ""
run_set h264r "decoder"
run_set h264r "encoder"
run_set h264r "decoder,encoder"
run_set h264r "decoder,encoder,threading,simd"

if [[ ${#failed[@]} -gt 0 ]]; then
    printf 'clippy failed on: %s\n' "${failed[@]}" >&2
    exit 1
fi
echo "clippy: all feature sets passed"
