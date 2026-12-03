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
| Workspace, CI, lints, patent notice | workspace | `forbid(unsafe_code)`, `deny.toml`, `clippy.toml`, CI scripts | Implemented |
| Shared codec core (`h264r-common`) | `h264r-common` | Bit I/O, RBSP, NAL/Annex B/`avcC`, SPS/PPS/VUI/SEI, tables, transforms, quant/dequant, intra, inter, deblock | Roadmap |
| Decoder (`h264r-decoder`) | `h264r-decoder` | Progressive 4:2:0 8-bit Constrained Baseline, Main, High; named refusals | Roadmap |
| Encoder (`h264r-encoder`) | `h264r-encoder` | High (default) & Constrained Baseline; SATD/RDO; ME; CQP/CRF/ABR; deterministic threading | Roadmap |
| Public facade (`h264r`) | `h264r` | `Encoder`, `Decoder`, zero-copy `FrameView`, typed `Error` | Roadmap |
| JVT conformance & fuzz harnesses | `h264r-decoder`, `fuzz/` | Byte-exact reference YUV match, `cargo fuzz` targets | Roadmap |
| Cross-decode & round-trip gates | `h264r` | `h264r` + `ffmpeg` oracle across QP 0–51, profiles, odd sizes, B-frames | Roadmap |
| Optional safe SIMD | `simd` | `fearless_simd` kernels matching scalar bit for bit | Roadmap |
| x264 quality/size report & instruction/alloc benches | benchmarks | PSNR/SSIM/bitrate report; instruction and allocation counts | Roadmap |

Update this table in the same change that implements a capability.

## Commands

- `bash scripts/ci/clippy.sh`
- `cargo nextest run --workspace --all-features --no-fail-fast`
- `cargo test --workspace --all-features --doc`
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps`
- `cargo fmt --all --check`
- `cargo deny --exclude-dev check`
- `shellcheck scripts/ci/*.sh`
