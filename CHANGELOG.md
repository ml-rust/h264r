# Changelog

All notable changes to `h264r` are documented here.

## [Unreleased]

## [0.2.0]

### Breaking

- `EncoderConfig` adds public `preset`, `keep_reconstructed`, and `fixed_frame_rate` fields, so struct literal construction must specify them or spread `EncoderConfig::default()`.

### Added

- `Preset::FastScreen` provides a faster screen-content preset with intra 16x16 prediction and shorter motion search.
- `Encoder::last_reconstructed_frames` and `Encoder::reconstructed_frame` expose recent in-loop reconstructed frames when `keep_reconstructed` is enabled.
- `EncoderConfig::fixed_frame_rate` configures the SPS VUI `fixed_frame_rate_flag` for fixed or variable frame rate streams.

## [0.1.0]

Initial release of `h264r`, a deterministic H.264/AVC decoder and encoder library in safe Rust.

- **Safe Rust, no C dependencies**: Written in pure Rust with no unsafe code and zero C libraries.
- **Deterministic output**: Identical inputs and config produce identical bytes across machines and thread counts.
- **Decoder (`decoder` feature)**: Progressive 4:2:0 8-bit decoding for Constrained Baseline, Main, and High profiles (I, P, and B slices), Annex B and `avcC` input, NV12 and I420 output with color metadata, and clear errors for unsupported profiles or formats.
- **Encoder (`encoder` feature)**: High profile (default) and Constrained Baseline encoding, I/P/B frames with lookahead, CQP/CRF/ABR rate control, zero-copy borrowed frame inputs, and `avcC` config generation.
- **Opt-in features**: Default features are off so callers pick `decoder`, `encoder`, or both, plus optional safe `simd` acceleration and `threading`.
- **Verified against `ffmpeg`**: Byte-for-byte cross-decode parity with `ffmpeg` across Constrained Baseline, Main, and High profiles (I/P and B frames, QP 0–51).
- **Clear patent notice**: Apache-2.0 source library only; third-party H.264 patent ownership is documented in `PATENTS.md`.
