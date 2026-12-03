//! H.264 quantization and inverse dequantization (ITU-T H.264 Clause 8.5.10–8.5.13).

/// 4x4 dequantization factor `v(qp % 6, pos_class)` where:
/// - class 0: `(r % 2 == 0 && c % 2 == 0)`
/// - class 1: `(r % 2 == 1 && c % 2 == 1)`
/// - class 2: other
const DEQUANT_4X4_V: [[i32; 3]; 6] = [
    [10, 16, 13],
    [11, 18, 14],
    [13, 20, 16],
    [14, 23, 18],
    [16, 25, 20],
    [18, 29, 23],
];

/// 4x4 forward quantization multiplier `mf(qp % 6, pos_class)`.
const QUANT_4X4_MF: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// 8x8 dequantization factor `v8(qp % 6, pos_class)` (6 classes, Clause 8.5.13.1).
const DEQUANT_8X8_V: [[i32; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

/// 8x8 forward quantization multiplier `mf8(qp % 6, pos_class)`.
const QUANT_8X8_MF: [[i32; 6]; 6] = [
    [13107, 11428, 20972, 12222, 16777, 15481],
    [11916, 10826, 19174, 11058, 14980, 14290],
    [10082, 8943, 15978, 9675, 12710, 11985],
    [9362, 8228, 14913, 8931, 11984, 11259],
    [8192, 7346, 13159, 7740, 10486, 9777],
    [7282, 6428, 11570, 6830, 9118, 8640],
];

#[inline]
const fn pos_class_4x4(idx: usize) -> usize {
    let r = idx >> 2;
    let c = idx & 3;
    match (r & 1, c & 1) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

#[inline]
const fn pos_class_8x8(idx: usize) -> usize {
    let r = (idx >> 3) & 3;
    let c = idx & 3;
    match (r, c) {
        (0, 0) => 0,
        (1 | 3, 1 | 3) => 1,
        (2, 2) => 2,
        (0, 1 | 3) | (1 | 3, 0) => 3,
        (0, 2) | (2, 0) => 4,
        _ => 5,
    }
}

/// Forward quantize a 4x4 block (deadzone rounding: `intra = true` uses `1/3`, inter uses `1/6`).
#[must_use]
pub fn quant_4x4(
    coeffs: &[i32; 16],
    qp: u8,
    intra: bool,
    scaling_list: &[u8; 16],
) -> [i32; 16] {
    let qp_per = (qp / 6) as u32;
    let qp_rem = (qp % 6) as usize;
    let qbits = 15 + qp_per;
    let f = if intra {
        (1i64 << qbits) / 3
    } else {
        (1i64 << qbits) / 6
    };
    let mut out = [0i32; 16];
    for i in 0..16 {
        let mf = i64::from(QUANT_4X4_MF[qp_rem][pos_class_4x4(i)]) * 16
            / i64::from(scaling_list[i].max(1));
        let c = i64::from(coeffs[i]);
        let sign = if c < 0 { -1 } else { 1 };
        let level = ((c.abs() * mf + f) >> qbits) as i32;
        out[i] = level * sign;
    }
    out
}

/// Inverse dequantize a 4x4 block (ITU-T H.264 Clause 8.5.12.1).
#[must_use]
pub fn dequant_4x4(levels: &[i32; 16], qp: u8, scaling_list: &[u8; 16]) -> [i32; 16] {
    let qp_per = (qp / 6) as u32;
    let qp_rem = (qp % 6) as usize;
    let mut out = [0i32; 16];
    for i in 0..16 {
        let level_scale = i32::from(scaling_list[i]) * DEQUANT_4X4_V[qp_rem][pos_class_4x4(i)];
        out[i] = if qp_per >= 4 {
            (levels[i] * level_scale) << (qp_per - 4)
        } else {
            let shift = 4 - qp_per;
            (levels[i] * level_scale + (1 << (shift - 1))) >> shift
        };
    }
    out
}

/// Inverse dequantize 4x4 Intra_16x16 luma DC coefficients after `inverse_hadamard_4x4`
/// (ITU-T H.264 Clause 8.5.10).
#[must_use]
pub fn dequant_luma_dc_4x4(dc_hadamard: &[i32; 16], qp: u8, scale0: u8) -> [i32; 16] {
    let qp_per = (qp / 6) as u32;
    let qp_rem = (qp % 6) as usize;
    let ls0 = i32::from(scale0) * DEQUANT_4X4_V[qp_rem][0];
    let mut out = [0i32; 16];
    for i in 0..16 {
        out[i] = if qp >= 36 {
            (dc_hadamard[i] * ls0) << (qp_per - 6)
        } else {
            let shift = 6 - qp_per;
            (dc_hadamard[i] * ls0 + (1 << (shift - 1))) >> shift
        };
    }
    out
}

/// Forward quantize 4x4 Intra_16x16 luma DC coefficients after `forward_hadamard_4x4`.
#[must_use]
pub fn quant_luma_dc_4x4(dc_hadamard: &[i32; 16], qp: u8, scale0: u8) -> [i32; 16] {
    let qp_per = (qp / 6) as u32;
    let qp_rem = (qp % 6) as usize;
    let qbits = 16 + qp_per;
    let f = (1i64 << qbits) / 3;
    let mf = i64::from(QUANT_4X4_MF[qp_rem][0]) * 16 / i64::from(scale0.max(1));
    let mut out = [0i32; 16];
    for i in 0..16 {
        let c = i64::from(dc_hadamard[i]);
        let sign = if c < 0 { -1 } else { 1 };
        let level = ((c.abs() * mf + f) >> qbits) as i32;
        out[i] = level * sign;
    }
    out
}

/// Inverse dequantize 2x2 chroma DC coefficients after `hadamard_2x2` (Clause 8.5.11.1).
#[must_use]
pub fn dequant_chroma_dc_2x2(dc_hadamard: &[i32; 4], qp_c: u8, scale0: u8) -> [i32; 4] {
    let qp_per = (qp_c / 6) as u32;
    let qp_rem = (qp_c % 6) as usize;
    let ls0 = i32::from(scale0) * DEQUANT_4X4_V[qp_rem][0];
    let mut out = [0i32; 4];
    for i in 0..4 {
        out[i] = if qp_c >= 30 {
            (dc_hadamard[i] * ls0) << (qp_per - 5)
        } else {
            (dc_hadamard[i] * ls0) >> (5 - qp_per)
        };
    }
    out
}

/// Forward quantize 2x2 chroma DC coefficients after `hadamard_2x2`.
#[must_use]
pub fn quant_chroma_dc_2x2(
    dc_hadamard: &[i32; 4],
    qp_c: u8,
    intra: bool,
    scale0: u8,
) -> [i32; 4] {
    let qp_per = (qp_c / 6) as u32;
    let qp_rem = (qp_c % 6) as usize;
    let qbits = 16 + qp_per;
    let f = if intra {
        (1i64 << qbits) / 3
    } else {
        (1i64 << qbits) / 6
    };
    let mf = i64::from(QUANT_4X4_MF[qp_rem][0]) * 16 / i64::from(scale0.max(1));
    let mut out = [0i32; 4];
    for i in 0..4 {
        let c = i64::from(dc_hadamard[i]);
        let sign = if c < 0 { -1 } else { 1 };
        let level = ((c.abs() * mf + f) >> qbits) as i32;
        out[i] = level * sign;
    }
    out
}

/// Forward quantize an 8x8 block (High profile).
#[must_use]
pub fn quant_8x8(
    coeffs: &[i32; 64],
    qp: u8,
    intra: bool,
    scaling_list: &[u8; 64],
) -> [i32; 64] {
    let qp_per = (qp / 6) as u32;
    let qp_rem = (qp % 6) as usize;
    let qbits = 16 + qp_per;
    let f = if intra {
        (1i64 << qbits) / 3
    } else {
        (1i64 << qbits) / 6
    };
    let mut out = [0i32; 64];
    for i in 0..64 {
        let mf = i64::from(QUANT_8X8_MF[qp_rem][pos_class_8x8(i)]) * 16
            / i64::from(scaling_list[i].max(1));
        let c = i64::from(coeffs[i]);
        let sign = if c < 0 { -1 } else { 1 };
        let level = ((c.abs() * mf + f) >> qbits) as i32;
        out[i] = level * sign;
    }
    out
}

/// Inverse dequantize an 8x8 block (ITU-T H.264 Clause 8.5.13.1).
#[must_use]
pub fn dequant_8x8(levels: &[i32; 64], qp: u8, scaling_list: &[u8; 64]) -> [i32; 64] {
    let qp_per = (qp / 6) as u32;
    let qp_rem = (qp % 6) as usize;
    let mut out = [0i32; 64];
    for i in 0..64 {
        let level_scale = i32::from(scaling_list[i]) * DEQUANT_8X8_V[qp_rem][pos_class_8x8(i)];
        out[i] = if qp_per >= 6 {
            (levels[i] * level_scale) << (qp_per - 6)
        } else {
            let shift = 6 - qp_per;
            (levels[i] * level_scale + (1 << (shift - 1))) >> shift
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::scan::{FLAT_SCALING_4X4, FLAT_SCALING_8X8};
    use crate::transform::dct4::{forward_4x4, inverse_4x4};
    use crate::transform::dct8::{forward_8x8, inverse_8x8};

    #[test]
    fn quant_dequant_4x4_qp0_near_lossless() {
        let input: [i16; 16] = [
            10, -5, 3, -1, 8, 2, -4, 6, -3, 7, 1, -2, 4, -6, 5, 0,
        ];
        let fwd = forward_4x4(&input);
        let q = quant_4x4(&fwd, 0, true, &FLAT_SCALING_4X4);
        let dq = dequant_4x4(&q, 0, &FLAT_SCALING_4X4);
        let rec = inverse_4x4(&dq);
        for (a, b) in input.iter().zip(rec.iter()) {
            assert!((a - b).abs() <= 1, "mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn quant_dequant_8x8_qp0_near_lossless() {
        let mut input = [0i16; 64];
        for (i, v) in input.iter_mut().enumerate() {
            *v = ((i as i16 * 7) % 31) - 15;
        }
        let fwd = forward_8x8(&input);
        let q = quant_8x8(&fwd, 0, true, &FLAT_SCALING_8X8);
        let dq = dequant_8x8(&q, 0, &FLAT_SCALING_8X8);
        let rec = inverse_8x8(&dq);
        for (a, b) in input.iter().zip(rec.iter()) {
            assert!((a - b).abs() <= 2, "mismatch: {a} vs {b}");
        }
    }
}
