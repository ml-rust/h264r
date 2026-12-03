//! Weighted prediction (ITU-T H.264 Clause 8.4.2.3).

/// Explicit weight and offset for one reference picture component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightParam {
    /// Weight multiplier `w`.
    pub weight: i32,
    /// Offset `o`.
    pub offset: i32,
}

/// Default unweighted bi-prediction average `(p0 + p1 + 1) >> 1`.
pub fn avg_pred(
    p0: &[u8],
    p0_stride: usize,
    p1: &[u8],
    p1_stride: usize,
    bw: usize,
    bh: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    for r in 0..bh {
        for c in 0..bw {
            let a = u16::from(p0[r * p0_stride + c]);
            let b = u16::from(p1[r * p1_stride + c]);
            dst[r * dst_stride + c] = ((a + b + 1) >> 1) as u8;
        }
    }
}

/// Apply uni-directional explicit weighted prediction (Clause 8.4.2.3.2).
pub fn apply_uni_weight(
    pred: &[u8],
    pred_stride: usize,
    bw: usize,
    bh: usize,
    log2_wd: u8,
    w: WeightParam,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let shift = u32::from(log2_wd);
    let round = if log2_wd >= 1 {
        1i32 << (shift - 1)
    } else {
        0
    };
    for r in 0..bh {
        for c in 0..bw {
            let p = i32::from(pred[r * pred_stride + c]);
            let val = if log2_wd >= 1 {
                ((w.weight * p + round) >> shift) + w.offset
            } else {
                w.weight * p + w.offset
            };
            dst[r * dst_stride + c] = val.clamp(0, 255) as u8;
        }
    }
}

/// Apply bi-directional weighted prediction (explicit or implicit, Clause 8.4.2.3.2).
#[allow(clippy::too_many_arguments)]
pub fn apply_bi_weight(
    p0: &[u8],
    p0_stride: usize,
    p1: &[u8],
    p1_stride: usize,
    bw: usize,
    bh: usize,
    log2_wd: u8,
    w0: WeightParam,
    w1: WeightParam,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let shift = u32::from(log2_wd) + 1;
    let round = 1i32 << u32::from(log2_wd);
    let off = (w0.offset + w1.offset + 1) >> 1;
    for r in 0..bh {
        for c in 0..bw {
            let a = i32::from(p0[r * p0_stride + c]);
            let b = i32::from(p1[r * p1_stride + c]);
            let val = ((w0.weight * a + w1.weight * b + round) >> shift) + off;
            dst[r * dst_stride + c] = val.clamp(0, 255) as u8;
        }
    }
}

/// Compute implicit bi-prediction weights `(w0, w1)` from POC distances (Clause 8.4.2.3.2).
#[must_use]
pub fn implicit_weights(poc_cur: i32, poc_0: i32, poc_1: i32) -> (WeightParam, WeightParam) {
    let td = (poc_1 - poc_0).clamp(-128, 127);
    if td == 0 {
        return (
            WeightParam {
                weight: 32,
                offset: 0,
            },
            WeightParam {
                weight: 32,
                offset: 0,
            },
        );
    }
    let tb = (poc_cur - poc_0).clamp(-128, 127);
    let tx = (16384 + (td.abs() >> 1)) / td;
    let dist_scale_factor = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
    let w1 = dist_scale_factor >> 2;
    let (w0, w1) = if (-64..=128).contains(&w1) {
        (64 - w1, w1)
    } else {
        (32, 32)
    };
    (
        WeightParam {
            weight: w0,
            offset: 0,
        },
        WeightParam {
            weight: w1,
            offset: 0,
        },
    )
}
