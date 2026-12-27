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
        let a = &p0[r * p0_stride..][..bw];
        let b = &p1[r * p1_stride..][..bw];
        for ((out, &a), &b) in dst[r * dst_stride..][..bw].iter_mut().zip(a).zip(b) {
            *out = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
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
    let round = if log2_wd >= 1 { 1i32 << (shift - 1) } else { 0 };
    for r in 0..bh {
        let row = &pred[r * pred_stride..][..bw];
        for (out, &p) in dst[r * dst_stride..][..bw].iter_mut().zip(row) {
            let val = ((w.weight * i32::from(p) + round) >> shift) + w.offset;
            *out = val.clamp(0, 255) as u8;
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
    if off == 0 && w0.weight == round && w1.weight == round {
        // Equal weights that add up to one.
        avg_pred(p0, p0_stride, p1, p1_stride, bw, bh, dst, dst_stride);
        return;
    }
    for r in 0..bh {
        let a = &p0[r * p0_stride..][..bw];
        let b = &p1[r * p1_stride..][..bw];
        for ((out, &a), &b) in dst[r * dst_stride..][..bw].iter_mut().zip(a).zip(b) {
            let sum = w0.weight * i32::from(a) + w1.weight * i32::from(b);
            *out = (((sum + round) >> shift) + off).clamp(0, 255) as u8;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_equal_the_formulas_for_every_sample() {
        let p0: Vec<u8> = (0..16 * 9).map(|at| (at * 73 % 256) as u8).collect();
        let p1: Vec<u8> = (0..16 * 9).map(|at| (at * 151 % 256) as u8).collect();
        let param = |weight, offset| WeightParam { weight, offset };
        for log2_wd in 0..=7u8 {
            let one = 1 << log2_wd;
            for (w0, w1) in [
                (param(one, 0), param(one, 0)),
                (param(one, 1), param(one, -1)),
                (param(one, 3), param(one, 4)),
                (param(-64, 0), param(127, -128)),
                (param(40, 127), param(24, 9)),
            ] {
                let mut bi = vec![0; 16 * 9];
                let mut uni = bi.clone();
                apply_bi_weight(&p0, 16, &p1, 16, 11, 9, log2_wd, w0, w1, &mut bi, 16);
                apply_uni_weight(&p0, 16, 11, 9, log2_wd, w0, &mut uni, 16);
                for at in (0..16 * 9).filter(|at| at % 16 < 11) {
                    let (a, b) = (i32::from(p0[at]), i32::from(p1[at]));
                    let sum = w0.weight * a + w1.weight * b + (1 << log2_wd);
                    let off = (w0.offset + w1.offset + 1) >> 1;
                    let expected = ((sum >> (log2_wd + 1)) + off).clamp(0, 255);
                    assert_eq!(i32::from(bi[at]), expected, "{log2_wd} {w0:?} {w1:?}");
                    let half = if log2_wd > 0 { 1 << (log2_wd - 1) } else { 0 };
                    let expected = ((w0.weight * a + half) >> log2_wd) + w0.offset;
                    assert_eq!(i32::from(uni[at]), expected.clamp(0, 255), "{w0:?}");
                }
            }
        }
    }
}
