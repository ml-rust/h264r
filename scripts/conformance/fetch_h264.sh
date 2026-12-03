#!/usr/bin/env bash
# Fetch ITU-T H.264/AVC conformance bitstreams (Baseline/Main/High) into a local directory.
set -euo pipefail

TARGET_DIR="${1:-${H264R_CONFORMANCE_DIR:-/mnt/tmp/h264r-conformance}}"
BASE_URL="https://www.itu.int/wftp3/av-arch/jvt-site/draft_conformance"

for cmd in curl unzip grep sed sort; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "error: required command not found: $cmd" >&2
        exit 1
    fi
done

mkdir -p "$TARGET_DIR"

fetch_suite() {
    local suite="$1"
    local suite_url="${BASE_URL}/${suite}/"
    local suite_dir="${TARGET_DIR}/${suite}"
    local zip_dir="${suite_dir}/.zips"

    mkdir -p "$suite_dir" "$zip_dir"
    echo "Listing ${suite_url}..."

    local index_html
    index_html="$(curl -fsSL "$suite_url")"

    local archives
    archives="$(printf '%s\n' "$index_html" \
        | { grep -oE 'href="[^"]+\.zip"' || true; } \
        | sed -E 's/^href="//; s/"$//; s#.*/##' \
        | sort -u)"

    if [[ -z "$archives" ]]; then
        echo "error: no .zip archives found at ${suite_url}" >&2
        exit 1
    fi

    local archive
    while IFS= read -r archive; do
        [[ -z "$archive" ]] && continue
        local zip_path="${zip_dir}/${archive}"
        local out_subdir="${suite_dir}/${archive%.zip}"
        if [[ ! -f "$zip_path" ]]; then
            echo "Downloading ${suite}/${archive}..."
            curl -fsSL "${suite_url}${archive}" -o "$zip_path"
        fi
        if [[ ! -d "$out_subdir" ]]; then
            mkdir -p "$out_subdir"
            unzip -q -o "$zip_path" -d "$out_subdir"
        fi
    done <<< "$archives"
}

fetch_suite "AVCv1"
fetch_suite "FRExt"

echo "Fetched conformance suites into ${TARGET_DIR}"
echo "Run: H264R_CONFORMANCE_DIR=${TARGET_DIR} cargo nextest run -p h264r --features decoder --test conformance"
