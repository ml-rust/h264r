# Changelog

All notable changes to `h264r` are documented here.

## [Unreleased]

## [0.1.0]

Initial release of `h264r`, a pure-Rust (`#![forbid(unsafe_code)]`), deterministic H.264/AVC decoder and encoder library.

- **Pure Rust, zero `unsafe`**: No C dependencies and `#![forbid(unsafe_code)]` across every crate.
- **Deterministic output**: Identical inputs and config produce identical bytes across machines and thread counts.
- **Decoder (`decoder` feature)**: Progressive 4:2:0 8-bit decoding for Constrained Baseline, Main, and High profiles (I, P, and B slices), Annex B and `avcC` input, NV12 and I420 output with color metadata, and clear errors for unsupported profiles or formats.
- **Encoder (`encoder` feature)**: High profile (default) and Constrained Baseline encoding, I/P/B frames with lookahead, CQP/CRF/ABR rate control, zero-copy borrowed frame inputs, and `avcC` config generation.
- **Opt-in features**: Default features are off so callers pick `decoder`, `encoder`, or both, plus optional safe `simd` acceleration and `threading`.
- **Verified against `ffmpeg`**: Byte-for-byte cross-decode parity with `ffmpeg` across Constrained Baseline, Main, and High profiles (I/P and B frames, QP 0–51).
- **Clear patent notice**: Apache-2.0 source library only; third-party H.264 patent ownership is documented in `PATENTS.md`.
