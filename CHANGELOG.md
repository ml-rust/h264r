# Changelog

All user-visible changes to `h264r` are documented here.

## [Unreleased]

- `h264r-encoder`: add `Intra_4x4` SATD+RD mode decision (`intra4x4`) across CAVLC and CABAC I-slice paths.
- `h264r-common`: complete ITU-T H.264 Tables 9-12..9-33 CABAC context initialization for I/P/B slices and add `BitWriter::align_to_byte_ones`.
- `h264r-decoder`: add CABAC macroblock syntax decoding (`cabac_mb`) for I slices (`I_16x16`, `I_4x4`, `I_8x8`, `I_PCM`) and P slices (`P_Skip`, `P_L0_16x16`, `P_16x8`, `P_8x16`, `P_8x8`, I-in-P).
- `h264r-encoder`: add CABAC I/P slice encoding (`cabac_mb`) and enable `entropy_coding_mode_flag = true` for `Profile::High` and `Profile::Main` (keeping `Profile::ConstrainedBaseline` on CAVLC).
- `workspace`: initialize `h264r` multi-crate workspace with `forbid(unsafe_code)`, patent notice, and CI gates.
