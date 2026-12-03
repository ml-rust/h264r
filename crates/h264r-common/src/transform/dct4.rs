//! 4x4 forward and inverse integer DCT (ITU-T H.264 Clause 8.5.12).

/// Forward 4x4 integer transform (matches H.264 core transform `Cf * X * Cf^T`).
#[must_use]
pub fn forward_4x4(input: &[i16; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    // Horizontal pass.
    for row in 0..4 {
        let i = row * 4;
        let s0 = i32::from(input[i]);
        let s1 = i32::from(input[i + 1]);
        let s2 = i32::from(input[i + 2]);
        let s3 = i32::from(input[i + 3]);

        let a0 = s0 + s3;
        let a1 = s1 + s2;
        let a2 = s1 - s2;
        let a3 = s0 - s3;

        tmp[i] = a0 + a1;
        tmp[i + 1] = (a3 << 1) + a2;
        tmp[i + 2] = a0 - a1;
        tmp[i + 3] = a3 - (a2 << 1);
    }

    // Vertical pass.
    let mut out = [0i32; 16];
    for col in 0..4 {
        let s0 = tmp[col];
        let s1 = tmp[col + 4];
        let s2 = tmp[col + 8];
        let s3 = tmp[col + 12];

        let a0 = s0 + s3;
        let a1 = s1 + s2;
        let a2 = s1 - s2;
        let a3 = s0 - s3;

        out[col] = a0 + a1;
        out[col + 4] = (a3 << 1) + a2;
        out[col + 8] = a0 - a1;
        out[col + 12] = a3 - (a2 << 1);
    }
    out
}

/// Inverse 4x4 integer transform (ITU-T H.264 Clause 8.5.12.2, equations 8-376..8-385).
///
/// Output residuals are right-shifted by 6 with rounding `(x + 32) >> 6`.
#[must_use]
pub fn inverse_4x4(coeffs: &[i32; 16]) -> [i16; 16] {
    #[cfg(feature = "simd")]
    {
        crate::simd::inverse_4x4(coeffs)
    }
    #[cfg(not(feature = "simd"))]
    {
        inverse_4x4_scalar(coeffs)
    }
}

/// Scalar reference implementation of [`inverse_4x4`].
#[cfg_attr(feature = "simd", allow(dead_code))]
#[must_use]
pub(crate) fn inverse_4x4_scalar(coeffs: &[i32; 16]) -> [i16; 16] {
    let mut tmp = [0i32; 16];
    // Horizontal pass.
    for row in 0..4 {
        let i = row * 4;
        let c0 = coeffs[i];
        let c1 = coeffs[i + 1];
        let c2 = coeffs[i + 2];
        let c3 = coeffs[i + 3];

        let e0 = c0 + c2;
        let e1 = c0 - c2;
        let e2 = (c1 >> 1) - c3;
        let e3 = c1 + (c3 >> 1);

        tmp[i] = e0 + e3;
        tmp[i + 1] = e1 + e2;
        tmp[i + 2] = e1 - e2;
        tmp[i + 3] = e0 - e3;
    }

    // Vertical pass + rounding right shift by 6.
    let mut out = [0i16; 16];
    for col in 0..4 {
        let t0 = tmp[col];
        let t1 = tmp[col + 4];
        let t2 = tmp[col + 8];
        let t3 = tmp[col + 12];

        let f0 = t0 + t2;
        let f1 = t0 - t2;
        let f2 = (t1 >> 1) - t3;
        let f3 = t1 + (t3 >> 1);

        out[col] = ((f0 + f3 + 32) >> 6).clamp(-512, 511) as i16;
        out[col + 4] = ((f1 + f2 + 32) >> 6).clamp(-512, 511) as i16;
        out[col + 8] = ((f1 - f2 + 32) >> 6).clamp(-512, 511) as i16;
        out[col + 12] = ((f0 - f3 + 32) >> 6).clamp(-512, 511) as i16;
    }
    out
}

/// Add a 4x4 residual block to a predicted 4x4 region in-place, clamping to `0..=255`.
pub fn add_residual_4x4(dst: &mut [u8], stride: usize, residual: &[i16; 16]) {
    #[cfg(feature = "simd")]
    {
        crate::simd::add_residual_4x4(dst, stride, residual);
    }
    #[cfg(not(feature = "simd"))]
    {
        add_residual_4x4_scalar(dst, stride, residual);
    }
}

/// Scalar reference implementation of [`add_residual_4x4`].
#[cfg_attr(feature = "simd", allow(dead_code))]
pub(crate) fn add_residual_4x4_scalar(dst: &mut [u8], stride: usize, residual: &[i16; 16]) {
    for row in 0..4 {
        let row_slice = &mut dst[row * stride..row * stride + 4];
        for col in 0..4 {
            let sum = i16::from(row_slice[col]).saturating_add(residual[row * 4 + col]);
            row_slice[col] = sum.clamp(0, 255) as u8;
        }
    }
}
