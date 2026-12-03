//! Optional safe SIMD dispatch via `fearless_simd` (scalar path defines reference output).

use fearless_simd::{Level, dispatch, i16x8, i32x4, prelude::*, u8x16, u16x8, u32x4, u64x2};

/// Active runtime SIMD level detected by `fearless_simd`.
#[must_use]
pub fn active_simd_level() -> Level {
    Level::new()
}

/// Sum of Absolute Differences (SAD) for a `16x16` luma block using `level`.
#[must_use]
pub fn sad_16x16_with_level(
    level: Level,
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
) -> u32 {
    dispatch!(level, simd => sad_16x16_impl(simd, src, src_stride, pred, pred_stride))
}

/// Sum of Absolute Differences (SAD) for a `16x16` luma block using the active SIMD level.
#[must_use]
pub fn sad_16x16(src: &[u8], src_stride: usize, pred: &[u8], pred_stride: usize) -> u32 {
    sad_16x16_with_level(active_simd_level(), src, src_stride, pred, pred_stride)
}

/// 4x4 Hadamard Sum of Absolute Transformed Differences (SATD) using `level`.
#[must_use]
pub fn satd_4x4_with_level(
    level: Level,
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
) -> u32 {
    dispatch!(level, simd => satd_4x4_impl(simd, src, src_stride, pred, pred_stride))
}

/// 4x4 Hadamard Sum of Absolute Transformed Differences (SATD) using the active SIMD level.
#[must_use]
pub fn satd_4x4(src: &[u8], src_stride: usize, pred: &[u8], pred_stride: usize) -> u32 {
    satd_4x4_with_level(active_simd_level(), src, src_stride, pred, pred_stride)
}

/// Inverse 4x4 integer transform (ITU-T H.264 Clause 8.5.12.2) using `level`.
#[must_use]
pub fn inverse_4x4_with_level(level: Level, coeffs: &[i32; 16]) -> [i16; 16] {
    dispatch!(level, simd => inverse_4x4_impl(simd, coeffs))
}

/// Inverse 4x4 integer transform (ITU-T H.264 Clause 8.5.12.2) using the active SIMD level.
#[must_use]
pub fn inverse_4x4(coeffs: &[i32; 16]) -> [i16; 16] {
    inverse_4x4_with_level(active_simd_level(), coeffs)
}

/// Add a 4x4 residual block to a predicted 4x4 region in-place, clamping to `0..=255`, using `level`.
pub fn add_residual_4x4_with_level(
    level: Level,
    dst: &mut [u8],
    stride: usize,
    residual: &[i16; 16],
) {
    dispatch!(level, simd => add_residual_4x4_impl(simd, dst, stride, residual));
}

/// Add a 4x4 residual block to a predicted 4x4 region in-place, clamping to `0..=255`, using the
/// active SIMD level.
pub fn add_residual_4x4(dst: &mut [u8], stride: usize, residual: &[i16; 16]) {
    add_residual_4x4_with_level(active_simd_level(), dst, stride, residual);
}

#[inline(always)]
fn transpose_4x4_i32<S: Simd>(
    r0: i32x4<S>,
    r1: i32x4<S>,
    r2: i32x4<S>,
    r3: i32x4<S>,
) -> (i32x4<S>, i32x4<S>, i32x4<S>, i32x4<S>) {
    let (p0, p1) = r0.interleave(r1);
    let (p2, p3) = r2.interleave(r3);
    let (q0, q1) = p0
        .bitcast::<u64x2<S>>()
        .interleave(p2.bitcast::<u64x2<S>>());
    let (q2, q3) = p1
        .bitcast::<u64x2<S>>()
        .interleave(p3.bitcast::<u64x2<S>>());
    (q0.bitcast(), q1.bitcast(), q2.bitcast(), q3.bitcast())
}

fn sad_16x16_impl<S: Simd>(
    simd: S,
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
) -> u32 {
    simd.vectorize(
        #[inline(always)]
        || {
            // Maximum per-lane u16 sum over 16 rows is 16 * (255 + 255) = 8160 (< u16::MAX).
            let mut acc = u16x8::splat(simd, 0);
            for r in 0..16 {
                let s = u8x16::from_slice(simd, &src[r * src_stride..r * src_stride + 16]);
                let p = u8x16::from_slice(simd, &pred[r * pred_stride..r * pred_stride + 16]);
                let diff = s.saturating_sub(p) | p.saturating_sub(s);
                acc += diff.pairwise_widening_add();
            }
            let quads: u32x4<S> = acc.pairwise_widening_add();
            quads.reduce_sum()
        },
    )
}

fn satd_4x4_impl<S: Simd>(
    simd: S,
    src: &[u8],
    src_stride: usize,
    pred: &[u8],
    pred_stride: usize,
) -> u32 {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut src_blk = [0u8; 16];
            let mut pred_blk = [0u8; 16];
            for r in 0..4 {
                src_blk[r * 4..r * 4 + 4].copy_from_slice(&src[r * src_stride..r * src_stride + 4]);
                pred_blk[r * 4..r * 4 + 4]
                    .copy_from_slice(&pred[r * pred_stride..r * pred_stride + 4]);
            }
            let s = u8x16::from_slice(simd, &src_blk);
            let p = u8x16::from_slice(simd, &pred_blk);
            let (s_lo, s_hi) = s.widen();
            let (p_lo, p_hi) = p.widen();
            let d_lo = s_lo.cast_signed() - p_lo.cast_signed();
            let d_hi = s_hi.cast_signed() - p_hi.cast_signed();
            let (r0, r1) = d_lo.widen();
            let (r2, r3) = d_hi.widen();

            let v0 = r0 + r2;
            let v1 = r1 + r3;
            let v2 = r0 - r2;
            let v3 = r1 - r3;

            let (c0, c1, c2, c3) = transpose_4x4_i32(v0 + v1, v2 + v3, v0 - v1, v2 - v3);

            let u0 = c0 + c2;
            let u1 = c1 + c3;
            let u2 = c0 - c2;
            let u3 = c1 - c3;

            let h0 = (u0 + u1).unsigned_abs();
            let h1 = (u2 + u3).unsigned_abs();
            let h2 = (u0 - u1).unsigned_abs();
            let h3 = (u2 - u3).unsigned_abs();

            let satd = (h0 + h1 + h2 + h3).reduce_sum();
            (satd + 1) >> 1
        },
    )
}

fn inverse_4x4_impl<S: Simd>(simd: S, coeffs: &[i32; 16]) -> [i16; 16] {
    simd.vectorize(
        #[inline(always)]
        || {
            let r0 = i32x4::from_slice(simd, &coeffs[0..4]);
            let r1 = i32x4::from_slice(simd, &coeffs[4..8]);
            let r2 = i32x4::from_slice(simd, &coeffs[8..12]);
            let r3 = i32x4::from_slice(simd, &coeffs[12..16]);

            let (c0, c1, c2, c3) = transpose_4x4_i32(r0, r1, r2, r3);

            let e0 = c0 + c2;
            let e1 = c0 - c2;
            let e2 = (c1 >> 1u32) - c3;
            let e3 = c1 + (c3 >> 1u32);

            let (t0, t1, t2, t3) = transpose_4x4_i32(e0 + e3, e1 + e2, e1 - e2, e0 - e3);

            let f0 = t0 + t2;
            let f1 = t0 - t2;
            let f2 = (t1 >> 1u32) - t3;
            let f3 = t1 + (t3 >> 1u32);

            let min = i32x4::splat(simd, -512);
            let max = i32x4::splat(simd, 511);

            let o0 = ((f0 + f3 + 32) >> 6u32).clamp(min, max);
            let o1 = ((f1 + f2 + 32) >> 6u32).clamp(min, max);
            let o2 = ((f1 - f2 + 32) >> 6u32).clamp(min, max);
            let o3 = ((f0 - f3 + 32) >> 6u32).clamp(min, max);

            let row01: i16x8<S> = o0.saturating_narrow(o1);
            let row23: i16x8<S> = o2.saturating_narrow(o3);
            let mut out = [0i16; 16];
            row01.store_slice(&mut out[0..8]);
            row23.store_slice(&mut out[8..16]);
            out
        },
    )
}

fn add_residual_4x4_impl<S: Simd>(simd: S, dst: &mut [u8], stride: usize, residual: &[i16; 16]) {
    simd.vectorize(
        #[inline(always)]
        || {
            let mut pred_blk = [0u8; 16];
            for row in 0..4 {
                pred_blk[row * 4..row * 4 + 4]
                    .copy_from_slice(&dst[row * stride..row * stride + 4]);
            }
            let pred = u8x16::from_slice(simd, &pred_blk);
            let (pred_lo, pred_hi) = pred.widen();
            let res_lo = i16x8::from_slice(simd, &residual[0..8]);
            let res_hi = i16x8::from_slice(simd, &residual[8..16]);

            let sum_lo = pred_lo.cast_signed().saturating_add(res_lo);
            let sum_hi = pred_hi.cast_signed().saturating_add(res_hi);

            let zero = i16x8::splat(simd, 0);
            let clamped_lo: u16x8<S> = sum_lo.max(zero).cast_unsigned();
            let clamped_hi: u16x8<S> = sum_hi.max(zero).cast_unsigned();

            let packed = clamped_lo.saturating_narrow(clamped_hi);
            let mut out_blk = [0u8; 16];
            packed.store_slice(&mut out_blk);
            for row in 0..4 {
                dst[row * stride..row * stride + 4].copy_from_slice(&out_blk[row * 4..row * 4 + 4]);
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::dct4::{add_residual_4x4_scalar, forward_4x4, inverse_4x4_scalar};

    fn sad_16x16_ref(src: &[u8], src_stride: usize, pred: &[u8], pred_stride: usize) -> u32 {
        let mut sum = 0u32;
        for r in 0..16 {
            let s = &src[r * src_stride..r * src_stride + 16];
            let p = &pred[r * pred_stride..r * pred_stride + 16];
            for (&a, &b) in s.iter().zip(p.iter()) {
                sum += u32::from(a.abs_diff(b));
            }
        }
        sum
    }

    fn satd_4x4_ref(src: &[u8], src_stride: usize, pred: &[u8], pred_stride: usize) -> u32 {
        let mut tmp = [[0i32; 4]; 4];
        for r in 0..4 {
            let s = &src[r * src_stride..r * src_stride + 4];
            let p = &pred[r * pred_stride..r * pred_stride + 4];
            let d0 = i32::from(s[0]) - i32::from(p[0]);
            let d1 = i32::from(s[1]) - i32::from(p[1]);
            let d2 = i32::from(s[2]) - i32::from(p[2]);
            let d3 = i32::from(s[3]) - i32::from(p[3]);

            let a0 = d0 + d2;
            let a1 = d1 + d3;
            let a2 = d0 - d2;
            let a3 = d1 - d3;

            tmp[r][0] = a0 + a1;
            tmp[r][1] = a2 + a3;
            tmp[r][2] = a0 - a1;
            tmp[r][3] = a2 - a3;
        }

        let mut satd = 0u32;
        for c in 0..4 {
            let a0 = tmp[0][c] + tmp[2][c];
            let a1 = tmp[1][c] + tmp[3][c];
            let a2 = tmp[0][c] - tmp[2][c];
            let a3 = tmp[1][c] - tmp[3][c];

            satd += (a0 + a1).unsigned_abs();
            satd += (a2 + a3).unsigned_abs();
            satd += (a0 - a1).unsigned_abs();
            satd += (a2 - a3).unsigned_abs();
        }
        (satd + 1) >> 1
    }

    fn levels() -> [Level; 2] {
        [Level::new(), Level::fallback()]
    }

    #[test]
    fn sad_16x16_matches_scalar_across_levels() {
        for (src_stride, pred_stride) in [(16usize, 16usize), (17, 19), (23, 31)] {
            let mut cases: Vec<(Vec<u8>, Vec<u8>)> = vec![
                (vec![0u8; 16 * src_stride], vec![0u8; 16 * pred_stride]),
                (vec![255u8; 16 * src_stride], vec![0u8; 16 * pred_stride]),
                (vec![0u8; 16 * src_stride], vec![255u8; 16 * pred_stride]),
                (vec![255u8; 16 * src_stride], vec![255u8; 16 * pred_stride]),
            ];

            let mut alt_a = vec![0u8; 16 * src_stride];
            let mut alt_b = vec![0u8; 16 * pred_stride];
            for r in 0..16 {
                for c in 0..16 {
                    alt_a[r * src_stride + c] = if (r + c).is_multiple_of(2) { 0 } else { 255 };
                    alt_b[r * pred_stride + c] = if (r + c).is_multiple_of(2) { 255 } else { 0 };
                }
            }
            cases.push((alt_a, alt_b));

            let mut mix_a = vec![99u8; 16 * src_stride];
            let mut mix_b = vec![44u8; 16 * pred_stride];
            for r in 0..16 {
                for c in 0..16 {
                    mix_a[r * src_stride + c] = ((r * 37 + c * 53 + 11) % 256) as u8;
                    mix_b[r * pred_stride + c] = ((r * 19 + c * 71 + 200) % 256) as u8;
                }
            }
            cases.push((mix_a, mix_b));

            for (idx, (src, pred)) in cases.iter().enumerate() {
                let expected = sad_16x16_ref(src, src_stride, pred, pred_stride);
                for level in levels() {
                    let got = sad_16x16_with_level(level, src, src_stride, pred, pred_stride);
                    assert_eq!(
                        got, expected,
                        "sad_16x16 mismatch case={idx} strides=({src_stride},{pred_stride}) level={level:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn satd_4x4_matches_scalar_across_levels() {
        for (src_stride, pred_stride) in [(4usize, 4usize), (5, 7), (13, 11)] {
            let mut cases: Vec<(Vec<u8>, Vec<u8>)> = vec![
                (vec![0u8; 4 * src_stride], vec![0u8; 4 * pred_stride]),
                (vec![255u8; 4 * src_stride], vec![0u8; 4 * pred_stride]),
                (vec![0u8; 4 * src_stride], vec![255u8; 4 * pred_stride]),
                (vec![255u8; 4 * src_stride], vec![255u8; 4 * pred_stride]),
            ];

            let mut alt_a = vec![123u8; 4 * src_stride];
            let mut alt_b = vec![77u8; 4 * pred_stride];
            for r in 0..4 {
                for c in 0..4 {
                    alt_a[r * src_stride + c] = if (r ^ c) & 1 == 0 { 0 } else { 255 };
                    alt_b[r * pred_stride + c] = if (r ^ c) & 1 == 0 { 255 } else { 0 };
                }
            }
            cases.push((alt_a, alt_b));

            let mut ramp_a = vec![0u8; 4 * src_stride];
            let mut ramp_b = vec![0u8; 4 * pred_stride];
            for r in 0..4 {
                for c in 0..4 {
                    ramp_a[r * src_stride + c] = ((r * 61 + c * 43 + 7) % 256) as u8;
                    ramp_b[r * pred_stride + c] = ((r * 29 + c * 83 + 150) % 256) as u8;
                }
            }
            cases.push((ramp_a, ramp_b));

            for (idx, (src, pred)) in cases.iter().enumerate() {
                let expected = satd_4x4_ref(src, src_stride, pred, pred_stride);
                for level in levels() {
                    let got = satd_4x4_with_level(level, src, src_stride, pred, pred_stride);
                    assert_eq!(
                        got, expected,
                        "satd_4x4 mismatch case={idx} strides=({src_stride},{pred_stride}) level={level:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn inverse_4x4_matches_scalar_across_levels() {
        let mut cases: Vec<[i32; 16]> = vec![
            [0; 16],
            [65536; 16],
            [-65536; 16],
            [-1, 1, -3, 3, -5, 5, -7, 7, -9, 9, -11, 11, -13, 13, -15, 15],
            [
                32768, -32768, 16384, -16384, -32768, 32768, -16384, 16384, 8192, -8192, 4096,
                -4096, -1024, 1024, -512, 512,
            ],
        ];

        // Forward transform of extreme residual patterns to verify full dynamic range.
        let mut alt_res = [0i16; 16];
        for (i, v) in alt_res.iter_mut().enumerate() {
            *v = if i.is_multiple_of(2) { 255 } else { -255 };
        }
        cases.push(forward_4x4(&alt_res));

        for seed in 0..32i32 {
            let mut blk = [0i32; 16];
            for (i, c) in blk.iter_mut().enumerate() {
                let v = ((seed * 131 + (i as i32) * 97) % 8191) - 4095;
                *c = v;
            }
            cases.push(blk);
        }

        for (idx, coeffs) in cases.iter().enumerate() {
            let expected = inverse_4x4_scalar(coeffs);
            for level in levels() {
                let got = inverse_4x4_with_level(level, coeffs);
                assert_eq!(
                    got, expected,
                    "inverse_4x4 mismatch case={idx} level={level:?}"
                );
            }
        }
    }

    #[test]
    fn add_residual_4x4_matches_scalar_across_levels() {
        let mut residuals: Vec<[i16; 16]> = vec![
            [0; 16],
            [-512; 16],
            [511; 16],
            [
                -512, 511, -511, 510, -256, 255, -128, 127, -1, 1, 0, -512, 511, -300, 300, -400,
            ],
        ];
        let mut sweep = [0i16; 16];
        for base in (-512i16..=511).step_by(64) {
            for (i, v) in sweep.iter_mut().enumerate() {
                *v = (base + (i as i16) * 7).clamp(-512, 511);
            }
            residuals.push(sweep);
        }

        for stride in [4usize, 5, 7, 11] {
            let initial_dsts = [
                vec![0u8; 4 * stride],
                vec![255u8; 4 * stride],
                (0..4 * stride)
                    .map(|i| if i.is_multiple_of(2) { 0 } else { 255 })
                    .collect(),
                (0..4 * stride)
                    .map(|i| ((i * 41 + 17) % 256) as u8)
                    .collect(),
            ];

            for (d_idx, base_dst) in initial_dsts.iter().enumerate() {
                for (r_idx, res) in residuals.iter().enumerate() {
                    let mut expected = base_dst.clone();
                    add_residual_4x4_scalar(&mut expected, stride, res);

                    for level in levels() {
                        let mut got = base_dst.clone();
                        add_residual_4x4_with_level(level, &mut got, stride, res);
                        assert_eq!(
                            got, expected,
                            "add_residual_4x4 mismatch stride={stride} dst={d_idx} res={r_idx} level={level:?}"
                        );
                    }
                }
            }
        }
    }
}
