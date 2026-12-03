//! Pure-Rust progressive 4:2:0 8-bit H.264/AVC decoder.
//!
//! Supports Constrained Baseline, Main, and High profiles. Out-of-scope
//! stream features return typed refusal errors.

#![forbid(unsafe_code)]
