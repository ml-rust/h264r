#!/usr/bin/env bash
# Run h264r quality/bitrate report and optionally compare against x264 on the same sequence.
set -euo pipefail

cargo run --release --quiet -p h264r --features encoder,decoder --example quality_report

if ! command -v x264 >/dev/null 2>&1; then
    echo
    echo "notice: x264 not found on PATH; skipping x264 comparison"
    exit 0
fi

tmp_dir="$(mktemp -d)"
cleanup() {
    rm -rf "$tmp_dir"
}
trap cleanup EXIT

yuv_path="${tmp_dir}/seq.yuv"
bit_path="${tmp_dir}/out.264"

cargo run --release --quiet -p h264r --features encoder,decoder --example quality_report -- --dump-yuv "$yuv_path"

echo
echo "x264 comparison: 128x96, 12 frames @ 30 fps (CQP, bframes=0)"
echo
echo "| Profile | QP | Bitrate (kbps) | Y-PSNR (dB) | U-PSNR (dB) | V-PSNR (dB) | Y-SSIM |"
echo "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"

for profile in high main baseline; do
    for qp in 18 22 26 30 34 38; do
        log="$(x264 \
            --profile "$profile" \
            --qp "$qp" \
            --keyint 12 \
            --bframes 0 \
            --psnr \
            --ssim \
            --fps 30 \
            --input-res 128x96 \
            -o "$bit_path" \
            "$yuv_path" 2>&1)"
        parsed="$(printf '%s\n' "$log" | awk '
            /PSNR Mean Y:/ {
                for (i = 1; i <= NF; i++) {
                    if ($i ~ /^Y:/) { y = substr($i, 3) }
                    else if ($i ~ /^U:/) { u = substr($i, 3) }
                    else if ($i ~ /^V:/) { v = substr($i, 3) }
                }
            }
            /SSIM Mean Y:/ {
                for (i = 1; i <= NF; i++) {
                    if ($i ~ /^Y:/) { ssim = substr($i, 3) }
                }
            }
            /^encoded [0-9]+ frames/ {
                for (i = 1; i <= NF; i++) {
                    if ($i == "kb/s") { kbps = $(i - 1) }
                }
            }
            END {
                printf "%s|%s|%s|%s|%s\n", kbps, y, u, v, ssim
            }
        ')"
        IFS='|' read -r kbps y_psnr u_psnr v_psnr y_ssim <<< "$parsed"
        printf '| %s | %s | %s | %s | %s | %s | %s |\n' \
            "$profile" "$qp" "${kbps:-n/a}" "${y_psnr:-n/a}" "${u_psnr:-n/a}" "${v_psnr:-n/a}" "${y_ssim:-n/a}"
    done
done
