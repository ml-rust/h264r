# Changelog

All notable changes to `h264r` are documented here.

## [0.2.1]

### Added

- The decoder reads every B macroblock type: 16x8, 8x16, and 8x8 partitions with all sub-block sizes, and direct 8x8 blocks. Ordinary `x264` MP4 files need these.
- The decoder reads pictures made of several slices, including deblocking that stops at slice borders.

### Changed

- The decoder is faster, with the same output bytes. A noisy 1080p High profile test stream takes about 45% less time per picture.
- The low-level `h264r-decoder` functions `mb::deblock_picture` and `dpb` reference list building take different arguments. The `h264r` crate keeps its API.

### Fixed

- Pictures leave the decoder in display order when the picture buffer is full.
- The default picture buffer size follows the stream's level.
- CAVLC B slices use motion prediction for both lists, weighted prediction, and full direct and skip prediction.
- CAVLC inter blocks read the 8x8 transform.
- CABAC P slices no longer swap the 4x8 and 4x4 sub-block shapes.
- Reference lists that name one picture several times, as weighted prediction does, keep every entry.
- Streams that skip frame numbers on purpose keep the right reference pictures.
- Pictures cropped by a whole block or more, or from the left or top, no longer crash the decoder.
- Streams with constrained intra prediction, PCM macroblocks, and default scaling matrices decode correctly.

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
