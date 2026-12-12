//! Pure-Rust, `#![forbid(unsafe_code)]`, deterministic H.264/AVC library.
//!
//! # Features
//!
//! No features are enabled by default (`default = []`). Opt in to what you need:
//!
//! ```toml
//! h264r = { version = "0.1", features = ["decoder"] }
//! h264r = { version = "0.1", features = ["encoder"] }
//! h264r = { version = "0.1", features = ["decoder", "encoder"] }
//! ```
//!
//! Optional features:
//!
//! - `simd`: safe `fearless_simd` kernels matching scalar output bit for bit.
//! - `threading`: deterministic multi-threaded execution.
//!
//! # Patents
//!
//! `h264r` is a source-code library licensed under Apache-2.0. H.264/AVC is
//! covered by third-party patents (e.g., Via LA's AVC/H.264 Patent Pool).
//! Neither `h264r` nor `ml-rust` owns H.264 patents or grants an H.264 patent
//! licence. See `PATENTS.md`.

#![forbid(unsafe_code)]

pub use h264r_common::error::{Error, Result};
pub use h264r_common::frame::{
    ChromaLocation, ColorFacts, FrameBuf as Frame, FrameView, PixelFormat,
};
pub use h264r_common::nal::avcc::AvccConfig;
pub use h264r_common::params::Profile;

#[cfg(feature = "decoder")]
pub use h264r_decoder::Decoder;

#[cfg(feature = "encoder")]
pub use h264r_encoder::{Encoder, EncoderConfig as Config, Packet, Preset, RateControl};
