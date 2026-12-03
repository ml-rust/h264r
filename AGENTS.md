# h264r — Agent Guidelines

Pure-Rust H.264/AVC (ITU-T H.264) decoder and encoder workspace for the `ml-rust` ecosystem.

## Placement

- `crates/h264r-common`: bit I/O, RBSP emulation prevention, NAL/Annex B/`avcC`, SPS/PPS/VUI/SEI, CAVLC/CABAC tables, 4x4 and 8x8 transforms, Hadamard DC, quant/dequant, intra predictors, inter interpolation, deblocking filter, frame views, and optional safe SIMD dispatch.
- `crates/h264r-decoder`: slice header, CAVLC/CABAC macroblock decode, I/P/B (skip and spatial/temporal direct), DPB/POC/MMCO/ref-list reordering, High profile (8x8 transform, scaling lists, weighted pred), NV12/I420 + `ColorFacts` output, and named refusals.
- `crates/h264r-encoder`: High (default) and Constrained Baseline encode, SATD/RDO intra and inter mode decision, motion estimation, CABAC/CAVLC writers, shared in-loop reconstruction and deblocking, GOP/IDR/B-frame lookahead, CQP/CRF/ABR rate control, deterministic wavefront/row parallelism.
- `crates/h264r`: public facade crate (`Encoder`, `Decoder`, `Config`, `Frame`, `FrameView`, `Packet`, `ColorFacts`, `Error`).
- `fuzz/`: `cargo-fuzz` targets (excluded from default workspace build and `cargo deny`).
- `containr`: MP4/MOV and MKV/WebM containers. NEVER parse or write containers here.
- `vidr`: GPU tensors, hardware decode/encode, filter graphs, CLI. NEVER add GPU paths, containers, or a CLI here.

## Invariants

- Pure Rust with `#![forbid(unsafe_code)]` across every crate. Zero C dependencies. NEVER depend on `openh264` or `rusty_h264`.
- Scalar code is the default and defines reference output. Optional SIMD sits behind `simd` (`fearless_simd`) and must match scalar output bit for bit.
- Deterministic output: identical input and config produce identical bytes on every machine and at every thread count. Avoid `HashMap` iteration order, wall-clock time, and randomness.
- Library code returns `Result` with typed errors naming the field and value. No `unwrap`, `expect`, `panic`, or unchecked indexing on bitstream input.
- Keep source files under ~1000 lines.
- Single reconstruction path: encoder in-loop reconstruction and deblocking call `h264r-common` directly so encoder reconstruction matches decoder output bit for bit.
- Scope is progressive 4:2:0 at 8 bits for Constrained Baseline, Main, and High. Interlaced, MBAFF, 4:2:2, 4:4:4, >8-bit, FMO/slice groups, data partitioning, and SP/SI slices return a named refusal error.
- Every input frame to the encoder produces exactly one output picture. No frame skipping.
- NEVER commit media fixtures or conformance bitstreams. Load them from an environment variable at run time.
- A dependency must have a release or commit in the last year. `cargo deny --exclude-dev check` must pass.
- Clear patent notice: `PATENTS.md` and `README.md` state that third-party patent holders and pools (e.g. Via LA) own H.264 patents, and `h264r` is a source library only with no patent licence.

## Implemented vs roadmap

This table is the single source of truth on what works. NEVER describe a roadmap item as working in code, docs, or replies.

| Capability | Crate / Feature | Scope and limits | Status |
| --- | --- | --- | --- |
| Workspace, CI, lints, patent notice | workspace | `forbid(unsafe_code)`, `deny.toml`, `clippy.toml`, `PATENTS.md`, CI scripts | Implemented |
| Shared codec core (`h264r-common`) | `h264r-common` | Bit I/O, RBSP, NAL/Annex B/`avcC`, SPS/PPS/VUI/SEI, CAVLC/CABAC tables, 4x4 & 8x8 transforms, Hadamard, quant/dequant, intra 4x4/8x8/16x16/chroma, inter luma/chroma/weighted, deblock | Implemented |
| Decoder (`h264r-decoder`) | `h264r-decoder` | Slice header, CAVLC I/P/B decode, CABAC I/P decode (`I_16x16`, `I_4x4`, `I_8x8`, `I_PCM`, `P_Skip`, `P_16x16`, `P_16x8`, `P_8x16`, `P_8x8`, I-in-P), DPB/POC 0/1/2, MMCO & ref list mod, High 8x8, named refusals; CABAC B-slice MB syntax pending | Partial |
| Encoder (`h264r-encoder`) | `h264r-encoder` | High (default, CABAC), Main (CABAC), & Constrained Baseline (CAVLC); Intra_4x4 SATD+RD + Intra_16x16 SATD + P_16x16 hex/subpel ME + P_Skip; CAVLC & CABAC I/P writers; shared in-loop recon/deblock; CQP/CRF/ABR; forced IDR; deterministic `rayon` row ME; Intra_8x8 RDO & B-frame lookahead pending | Partial |
| Public facade (`h264r`) | `h264r` | `Encoder`, `Decoder`, zero-copy `FrameView` (NV12/I420), `Config`, `Packet`, `ColorFacts`, typed `Error` | Implemented |
| Round-trip & determinism tests | `h264r` | Encoder recon == decoder output byte-for-byte across QP 0–51, High/Main (CABAC) & Constrained Baseline (CAVLC), odd sizes, NV12/I420, `avcC`, CQP/CRF/ABR, `threads=1 == threads=4` | Implemented |
| JVT conformance & fuzz harnesses | `h264r`, `fuzz/` | `H264R_CONFORMANCE_DIR` YUV/MD5 sweep harness (`conformance`), mutation safety (`hardening`), `scripts/conformance/fetch_h264.sh`, and 4 `cargo-fuzz` targets (`nal_parse`, `sps_pps_parse`, `slice_decode`, `stream_decode`) implemented; JVT media sweep runs when `H264R_CONFORMANCE_DIR` is populated | Implemented |
| Cross-decode with `ffmpeg` oracle | `h264r` | `h264r` vs `ffmpeg` byte-exact I/P decode check across High, Main, and Constrained Baseline (`48x32` and `50x34`, QP 0/18/36/51); B-frame oracle coverage pending | Partial |
| Optional safe SIMD kernels | `simd` | `fearless_simd` v1.3 safe kernels (`sad_16x16`, `satd_4x4`, `inverse_4x4`, `add_residual_4x4`) wired behind `simd` feature, matching scalar output bit-for-bit across `Level::new()` and `Level::fallback()` | Implemented |
| x264 quality/size report & instruction/alloc benches | benchmarks | `examples/quality_report.rs` (Y/U/V PSNR, 8x8 Y-SSIM, bitrate, `--bench`), `scripts/bench/quality_report.sh` (optional `x264` comparison), and `scripts/bench/perf_report.sh` (`perf stat -e instructions:u`); allocation-count bench pending | Partial |

Update this table in the same change that implements a capability.

## Commands

- `bash scripts/ci/clippy.sh`
- `cargo nextest run --workspace --all-features --no-fail-fast`
- `cargo test --workspace --all-features --doc`
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`
- `cargo fmt --all --check`
- `cargo deny --exclude-dev check`
- `shellcheck scripts/ci/*.sh scripts/bench/*.sh`
