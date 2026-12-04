# h264r

Pure-Rust, `#![forbid(unsafe_code)]`, deterministic H.264/AVC (ITU-T H.264) decoder and encoder library workspace for the [ml-rust](https://github.com/ml-rust) ecosystem.

## Design Properties

- **Pure Rust, zero `unsafe`**: `#![forbid(unsafe_code)]` across every crate, zero C dependencies.
- **Deterministic**: identical input and config produce identical bytes on any machine and at any thread count.
- **Shared reconstruction**: `h264r-common` provides the single transform, prediction, and deblocking implementation used by both decoder and encoder.
- **Scoped and hardened**: progressive 4:2:0 at 8 bits for Constrained Baseline, Main, and High. Unsupported profiles, interlaced/MBAFF, 4:2:2/4:4:4, 10-bit, FMO, and data partitioning return typed named errors.
- **Optional safe SIMD**: scalar code is the default and defines reference output. Optional SIMD sits behind the `simd` feature.

## Features

`h264r` has `default = []`. Callers opt in to `decoder`, `encoder`, or both:

```toml
# Decoder only
h264r = { version = "0.1", features = ["decoder"] }

# Encoder only
h264r = { version = "0.1", features = ["encoder"] }

# Decoder and encoder
h264r = { version = "0.1", features = ["decoder", "encoder"] }
```

Optional acceleration features:

- `simd`: safe `fearless_simd` kernels matching scalar output bit for bit.
- `threading`: deterministic multi-threaded row/wavefront execution.

## Workspace Crates

| Crate | Role |
| --- | --- |
| `h264r-common` | Bit I/O, RBSP, NAL/Annex B/`avcC`, SPS/PPS/VUI/SEI, tables, 4x4/8x8 transforms, quant/dequant, intra/inter prediction, deblocking |
| `h264r-decoder` | Progressive 4:2:0 8-bit decoder (Constrained Baseline, Main, High) |
| `h264r-encoder` | Deterministic encoder (High default, Constrained Baseline option) |
| `h264r` | Public facade (`Encoder`, `Decoder`, zero-copy `FrameView`, typed `Error`) |

## Patents and Licence

`h264r` is licensed under Apache-2.0 (see [LICENSE](LICENSE)).

H.264/AVC is covered by patents owned by third-party patent holders and patent pools (including Via LA's AVC/H.264 Patent Pool, formerly MPEG LA). `h264r` is a source-code library only. Neither `h264r` nor `ml-rust` owns H.264 patents or grants an H.264 patent licence. Anyone distributing compiled binaries incorporating `h264r` is responsible for obtaining any required patent licences. See [PATENTS.md](PATENTS.md).
