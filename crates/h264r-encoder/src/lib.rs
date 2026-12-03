//! Pure-Rust deterministic H.264/AVC encoder.
//!
//! Supports High profile (default) and Constrained Baseline, sharing
//! reconstruction and deblocking with `h264r-decoder` through `h264r-common`.

#![forbid(unsafe_code)]
