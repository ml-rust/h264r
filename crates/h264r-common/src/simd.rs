//! Optional safe SIMD dispatch via `fearless_simd` (scalar path defines reference output).

/// Active runtime SIMD level detected by `fearless_simd`.
#[must_use]
pub fn active_simd_level() -> fearless_simd::Level {
    fearless_simd::Level::new()
}
