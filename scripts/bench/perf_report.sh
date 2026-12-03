#!/usr/bin/env bash
# Measure deterministic user-space instruction count via perf stat (never wall-clock time).
set -euo pipefail

if ! command -v perf >/dev/null 2>&1; then
    echo "notice: perf not found on PATH; skipping instruction-count benchmark"
    exit 0
fi

target_dir="${CARGO_TARGET_DIR:-target}"
bin_path="${target_dir}/release/examples/quality_report"

measured_count=""

measure_instructions() {
    local features="$1"
    cargo build --release --quiet -p h264r --features "$features" --example quality_report || return 1
    if [[ ! -x "$bin_path" ]]; then
        echo "error: expected binary not found at ${bin_path}" >&2
        return 1
    fi

    local perf_out=""
    local status=0
    set +e
    perf_out="$(perf stat -x, -e instructions:u -- "$bin_path" --bench 2>&1)"
    status=$?
    set -e

    if [[ $status -ne 0 ]]; then
        echo "notice: perf stat -e instructions:u failed or is restricted on this host" >&2
        printf '%s\n' "$perf_out" >&2
        return 2
    fi

    local count
    count="$(printf '%s\n' "$perf_out" | awk -F, '$3 == "instructions:u" { print $1; exit }')"
    if [[ -z "$count" || "$count" == "<not supported>" || "$count" == "<not counted>" ]]; then
        echo "notice: perf instructions:u counter unavailable (${count:-empty})" >&2
        return 2
    fi
    measured_count="$count"
}

run_measure() {
    local features="$1"
    local rc=0
    measure_instructions "$features" || rc=$?
    if [[ $rc -eq 2 ]]; then
        exit 0
    elif [[ $rc -ne 0 ]]; then
        exit "$rc"
    fi
}

run_measure "encoder,decoder"
scalar_instr="$measured_count"
run_measure "encoder,decoder,simd"
simd_instr="$measured_count"

echo "| Build | Features | instructions:u |"
echo "| --- | --- | ---: |"
echo "| scalar | encoder,decoder | ${scalar_instr} |"
echo "| simd | encoder,decoder,simd | ${simd_instr} |"
