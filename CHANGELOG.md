# Changelog

All user-visible changes to `h264r` are documented here.

## [Unreleased]

## [0.1.0]

- `h264r-decoder`: enforce even 4:2:0 dimensions, refuse multi-slice frames explicitly, complete CAVLC `P_8x8` sub-partition decoding, fix DPB MMCO and `frame_num` wrap handling, check `avcC` High-profile extensions, and add P-slice explicit weighted prediction.
- `h264r-encoder`: add P-slice and B-slice Intra-MB fallback for high-motion or scene-cut macroblocks.
- `ci`, `h264r`: run `ffmpeg` cross-decode oracle tests in CI, check fuzz targets in CI, expand `shellcheck` coverage, document opt-in features, include `LICENSE`, `PATENTS.md`, and `README.md` in every crate package, and add release validation/prepare/publish workflows.
- `h264r-decoder`, `h264r-encoder`, `h264r`: add CABAC B-slice decoding (`cabac_b` with spatial and temporal direct, `B_L0_16x16`, `B_L1_16x16`, `B_Bi_16x16`, I-in-B, and weighted bi-prediction), encoder B-frame lookahead with POC/DTS/PTS reordering and CABAC B-slice encoding (`b_frame`), and B-frame round-trip, determinism, and `ffmpeg` oracle tests.
- `h264r-encoder`, `h264r-decoder`: add High-profile `Intra_8x8` SATD+RD mode decision (`intra8x8`), `transform_8x8_mode_flag` CABAC I/P parity (`cabac_mb`), and Clause 8.7.1 8x8 deblocking edge skip.
- `h264r-common`, `h264r-encoder`: add safe `fearless_simd` kernels (`sad_16x16`, `satd_4x4`, `inverse_4x4`, `add_residual_4x4`) behind the `simd` feature, matching scalar output bit for bit across `Level::new()` and `Level::fallback()`.
- `h264r`: add `quality_report` example (Y/U/V PSNR, 8x8 Y-SSIM, bitrate across High/Main/Constrained Baseline and `--bench` mode) and `scripts/bench/{quality_report,perf_report}.sh`.
- `h264r`, `fuzz/`: add 4 `cargo-fuzz` targets (`nal_parse`, `sps_pps_parse`, `slice_decode`, `stream_decode`), deterministic bitstream mutation safety test (`hardening`), `ffmpeg` I/P cross-decode oracle (`ffmpeg_oracle`), and `H264R_CONFORMANCE_DIR` JVT sweep harness (`conformance`) with `scripts/conformance/fetch_h264.sh`.
- `h264r-encoder`: add `Intra_4x4` SATD+RD mode decision (`intra4x4`) across CAVLC and CABAC I-slice paths.
- `h264r-common`: complete ITU-T H.264 Tables 9-12..9-33 CABAC context initialization for I/P/B slices and add `BitWriter::align_to_byte_ones`.
- `h264r-decoder`: add CABAC macroblock syntax decoding (`cabac_mb`) for I slices (`I_16x16`, `I_4x4`, `I_8x8`, `I_PCM`) and P slices (`P_Skip`, `P_L0_16x16`, `P_16x8`, `P_8x16`, `P_8x8`, I-in-P).
- `h264r-encoder`: add CABAC I/P slice encoding (`cabac_mb`) and enable `entropy_coding_mode_flag = true` for `Profile::High` and `Profile::Main` (keeping `Profile::ConstrainedBaseline` on CAVLC).
- `workspace`: initialize `h264r` multi-crate workspace with `forbid(unsafe_code)`, patent notice, and CI gates.
