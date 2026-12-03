//! Shared H.264/AVC syntax, tables, transforms, prediction, and deblocking core.
//!
//! Both `h264r-decoder` and `h264r-encoder` call this crate directly so
//! encoder reconstruction matches decoder output bit for bit.

#![forbid(unsafe_code)]

pub mod bits;
pub mod deblock;
pub mod error;
pub mod frame;
pub mod inter;
pub mod intra;
pub mod nal;
pub mod params;
#[cfg(feature = "simd")]
pub mod simd;
pub mod tables;
pub mod transform;

pub use error::{Error, Result};
pub use frame::{ChromaLocation, ColorFacts, FrameBuf, FrameView, PixelFormat};
