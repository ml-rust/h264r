//! Shared H.264/AVC syntax, tables, transforms, prediction, and deblocking core.
//!
//! Both `h264r-decoder` and `h264r-encoder` call this crate directly so
//! encoder reconstruction matches decoder output bit for bit.

#![forbid(unsafe_code)]
