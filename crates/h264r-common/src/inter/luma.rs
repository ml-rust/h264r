//! Luma motion compensation: 6-tap half-pel and bilinear quarter-pel (ITU-T H.264 Clause 8.4.2.2.1).

use super::patch::load_patch;

/// Widest and tallest block of one step. Larger blocks run in several steps.
const TILE: usize = 16;
/// Samples that the 6-tap filter reads to the left of and above a block.
const REACH: usize = 2;
/// Rows of reference samples for one step.
const ROWS: usize = TILE + 5;
/// Samples in one row of the reference patch.
const COLS: usize = 24;

type Patch = [[u8; COLS]; ROWS];
type Block<const W: usize> = [[u8; W]; TILE];

/// Interpolate a `bw x bh` luma block at quarter-pel position `(x_qpel, y_qpel)`.
///
/// `x_qpel` and `y_qpel` are in 1/4-luma-sample units (i.e. `full_x * 4 + mv_x`).
pub fn mc_luma(
    ref_y: &[u8],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    x_qpel: i32,
    y_qpel: i32,
    bw: usize,
    bh: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let fx = x_qpel.rem_euclid(4) as usize;
    let fy = y_qpel.rem_euclid(4) as usize;
    let x = i64::from(x_qpel.div_euclid(4)) - REACH as i64;
    let y = i64::from(y_qpel.div_euclid(4)) - REACH as i64;
    let mut patch = [[0u8; COLS]; ROWS];
    for ty in (0..bh).step_by(TILE) {
        let rows = (bh - ty).min(TILE);
        for tx in (0..bw).step_by(TILE) {
            let cols = (bw - tx).min(TILE);
            load_patch(
                (ref_y, ref_stride, ref_w, ref_h),
                (x + tx as i64, y + ty as i64),
                (cols + 5, rows + 5),
                &mut patch,
            );
            let out = &mut dst[ty * dst_stride + tx..];
            if cols <= 8 {
                store::<8>(
                    &interpolate(&patch, fx, fy, rows),
                    out,
                    dst_stride,
                    cols,
                    rows,
                );
            } else {
                store::<16>(
                    &interpolate(&patch, fx, fy, rows),
                    out,
                    dst_stride,
                    cols,
                    rows,
                );
            }
        }
    }
}

fn store<const W: usize>(
    block: &Block<W>,
    dst: &mut [u8],
    dst_stride: usize,
    cols: usize,
    rows: usize,
) {
    for (row, out) in block[..rows].iter().zip(dst.chunks_mut(dst_stride)) {
        if cols == W {
            out[..W].copy_from_slice(row);
        } else {
            out[..cols].copy_from_slice(&row[..cols]);
        }
    }
}

/// Predict `rows` rows. The patch starts [`REACH`] samples left of and above the block.
fn interpolate<const W: usize>(patch: &Patch, fx: usize, fy: usize, rows: usize) -> Block<W> {
    match (fx, fy) {
        (0, 0) => full(patch, 0, 0, rows),
        (2, 0) => half_h(patch, 0, rows),
        (_, 0) => average(&half_h(patch, 0, rows), &full(patch, fx / 2, 0, rows), rows),
        (0, 2) => half_v(patch, 0, rows),
        (0, _) => average(&half_v(patch, 0, rows), &full(patch, 0, fy / 2, rows), rows),
        (2, 2) => half_hv(patch, rows),
        (2, _) => average(&half_hv(patch, rows), &half_h(patch, fy / 2, rows), rows),
        (_, 2) => average(&half_hv(patch, rows), &half_v(patch, fx / 2, rows), rows),
        _ => average(
            &half_h(patch, fy / 2, rows),
            &half_v(patch, fx / 2, rows),
            rows,
        ),
    }
}

/// Whole samples, `dx` to the right and `dy` down.
#[inline]
fn full<const W: usize>(patch: &Patch, dx: usize, dy: usize, rows: usize) -> Block<W> {
    let mut out = [[0; W]; TILE];
    for (row, out) in patch[REACH + dy..].iter().zip(&mut out[..rows]) {
        out.copy_from_slice(&row[REACH + dx..REACH + dx + W]);
    }
    out
}

#[inline(always)]
fn filter6(s: [i16; 6]) -> i16 {
    (s[0] + s[5]) - 5 * (s[1] + s[4]) + 20 * (s[2] + s[3])
}

#[inline(always)]
fn round5(sum: i16) -> u8 {
    ((sum + 16) >> 5).clamp(0, 255) as u8
}

/// 6-tap sums along one row. Each sum fits: it lies in `-2550..=10710`.
#[inline(always)]
fn sums_h<const W: usize>(row: &[u8; COLS]) -> [i16; W] {
    let mut out = [0; W];
    for (at, out) in out.iter_mut().enumerate() {
        *out = filter6([0, 1, 2, 3, 4, 5].map(|k| i16::from(row[at + k])));
    }
    out
}

/// Half samples between columns, `dy` rows down.
#[inline]
fn half_h<const W: usize>(patch: &Patch, dy: usize, rows: usize) -> Block<W> {
    let mut out = [[0; W]; TILE];
    for (row, out) in patch[REACH + dy..].iter().zip(&mut out[..rows]) {
        *out = sums_h(row).map(round5);
    }
    out
}

/// Half samples between rows, `dx` columns to the right.
#[inline]
fn half_v<const W: usize>(patch: &Patch, dx: usize, rows: usize) -> Block<W> {
    let mut out = [[0; W]; TILE];
    for (six, out) in patch.array_windows::<6>().zip(&mut out[..rows]) {
        for (at, out) in out.iter_mut().enumerate() {
            let sum = filter6([0, 1, 2, 3, 4, 5].map(|k| i16::from(six[k][REACH + dx + at])));
            *out = round5(sum);
        }
    }
    out
}

/// Samples in the center of four whole samples.
#[inline]
fn half_hv<const W: usize>(patch: &Patch, rows: usize) -> Block<W> {
    let mut sums = [[0i16; W]; ROWS];
    for (row, sums) in patch.iter().zip(&mut sums[..rows + 5]) {
        *sums = sums_h(row);
    }
    let mut out = [[0; W]; TILE];
    for (six, out) in sums.array_windows::<6>().zip(&mut out[..rows]) {
        for (at, out) in out.iter_mut().enumerate() {
            let s = [0, 1, 2, 3, 4, 5].map(|k| i32::from(six[k][at]));
            let sum = (s[0] + s[5]) - 5 * (s[1] + s[4]) + 20 * (s[2] + s[3]);
            *out = ((sum + 512) >> 10).clamp(0, 255) as u8;
        }
    }
    out
}

#[inline]
fn average<const W: usize>(a: &Block<W>, b: &Block<W>, rows: usize) -> Block<W> {
    let mut out = [[0; W]; TILE];
    for ((a, b), out) in a.iter().zip(b).zip(&mut out[..rows]) {
        for ((&a, &b), out) in a.iter().zip(b).zip(out) {
            *out = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::patch::tests::{Picture, blocks};

    /// The formulas of the standard for one sample at a time.
    #[inline]
    fn sample_clamped(plane: &[u8], stride: usize, w: i32, h: i32, x: i32, y: i32) -> i32 {
        let cx = x.clamp(0, w - 1) as usize;
        let cy = y.clamp(0, h - 1) as usize;
        i32::from(plane[cy * stride + cx])
    }

    #[inline]
    fn filter6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> i32 {
        a - 5 * b + 20 * c + 20 * d - 5 * e + f
    }

    #[inline]
    fn clip_u8(v: i32) -> u8 {
        v.clamp(0, 255) as u8
    }

    /// Interpolate a `bw x bh` luma block at quarter-pel position `(x_qpel, y_qpel)`.
    ///
    /// `x_qpel` and `y_qpel` are in 1/4-luma-sample units (i.e. `full_x * 4 + mv_x`).
    fn mc_luma_by_sample(
        ref_y: &[u8],
        ref_stride: usize,
        ref_w: usize,
        ref_h: usize,
        x_qpel: i32,
        y_qpel: i32,
        bw: usize,
        bh: usize,
        dst: &mut [u8],
        dst_stride: usize,
    ) {
        let iw = ref_w as i32;
        let ih = ref_h as i32;
        let ix = x_qpel.div_euclid(4);
        let iy = y_qpel.div_euclid(4);
        let fx = x_qpel.rem_euclid(4);
        let fy = y_qpel.rem_euclid(4);

        if fx == 0 && fy == 0 {
            for r in 0..bh {
                let cy = (iy + r as i32).clamp(0, ih - 1) as usize;
                let dst_row = &mut dst[r * dst_stride..r * dst_stride + bw];
                for (c, out) in dst_row.iter_mut().enumerate() {
                    let cx = (ix + c as i32).clamp(0, iw - 1) as usize;
                    *out = ref_y[cy * ref_stride + cx];
                }
            }
            return;
        }

        if fy == 0 {
            // Horizontal only: half-pel b, quarter-pel a or c.
            for r in 0..bh {
                let y = iy + r as i32;
                let dst_row = &mut dst[r * dst_stride..r * dst_stride + bw];
                for (c, out) in dst_row.iter_mut().enumerate() {
                    let x = ix + c as i32;
                    let hval = clip_u8(
                        (filter6(
                            sample_clamped(ref_y, ref_stride, iw, ih, x - 2, y),
                            sample_clamped(ref_y, ref_stride, iw, ih, x - 1, y),
                            sample_clamped(ref_y, ref_stride, iw, ih, x, y),
                            sample_clamped(ref_y, ref_stride, iw, ih, x + 1, y),
                            sample_clamped(ref_y, ref_stride, iw, ih, x + 2, y),
                            sample_clamped(ref_y, ref_stride, iw, ih, x + 3, y),
                        ) + 16)
                            >> 5,
                    );
                    *out = match fx {
                        2 => hval,
                        1 => {
                            let g = sample_clamped(ref_y, ref_stride, iw, ih, x, y);
                            ((g + i32::from(hval) + 1) >> 1) as u8
                        }
                        _ => {
                            let g = sample_clamped(ref_y, ref_stride, iw, ih, x + 1, y);
                            ((g + i32::from(hval) + 1) >> 1) as u8
                        }
                    };
                }
            }
            return;
        }

        if fx == 0 {
            // Vertical only: half-pel h, quarter-pel d or n.
            for r in 0..bh {
                let y = iy + r as i32;
                let dst_row = &mut dst[r * dst_stride..r * dst_stride + bw];
                for (c, out) in dst_row.iter_mut().enumerate() {
                    let x = ix + c as i32;
                    let vval = clip_u8(
                        (filter6(
                            sample_clamped(ref_y, ref_stride, iw, ih, x, y - 2),
                            sample_clamped(ref_y, ref_stride, iw, ih, x, y - 1),
                            sample_clamped(ref_y, ref_stride, iw, ih, x, y),
                            sample_clamped(ref_y, ref_stride, iw, ih, x, y + 1),
                            sample_clamped(ref_y, ref_stride, iw, ih, x, y + 2),
                            sample_clamped(ref_y, ref_stride, iw, ih, x, y + 3),
                        ) + 16)
                            >> 5,
                    );
                    *out = match fy {
                        2 => vval,
                        1 => {
                            let g = sample_clamped(ref_y, ref_stride, iw, ih, x, y);
                            ((g + i32::from(vval) + 1) >> 1) as u8
                        }
                        _ => {
                            let g = sample_clamped(ref_y, ref_stride, iw, ih, x, y + 1);
                            ((g + i32::from(vval) + 1) >> 1) as u8
                        }
                    };
                }
            }
            return;
        }

        // 2D subpel: compute intermediate horizontal 6-tap values for bh + 5 rows.
        let tmp_rows = bh + 5;
        let mut h_unscaled = vec![0i32; tmp_rows * bw];
        for r in 0..tmp_rows {
            let y = iy + r as i32 - 2;
            for c in 0..bw {
                let x = ix + c as i32;
                h_unscaled[r * bw + c] = filter6(
                    sample_clamped(ref_y, ref_stride, iw, ih, x - 2, y),
                    sample_clamped(ref_y, ref_stride, iw, ih, x - 1, y),
                    sample_clamped(ref_y, ref_stride, iw, ih, x, y),
                    sample_clamped(ref_y, ref_stride, iw, ih, x + 1, y),
                    sample_clamped(ref_y, ref_stride, iw, ih, x + 2, y),
                    sample_clamped(ref_y, ref_stride, iw, ih, x + 3, y),
                );
            }
        }

        for r in 0..bh {
            let y = iy + r as i32;
            let dst_row = &mut dst[r * dst_stride..r * dst_stride + bw];
            for (c, out) in dst_row.iter_mut().enumerate() {
                let x = ix + c as i32;
                // Center half-pel j: 6-tap vertical on unscaled horizontal 6-tap values.
                let j_raw = filter6(
                    h_unscaled[r * bw + c],
                    h_unscaled[(r + 1) * bw + c],
                    h_unscaled[(r + 2) * bw + c],
                    h_unscaled[(r + 3) * bw + c],
                    h_unscaled[(r + 4) * bw + c],
                    h_unscaled[(r + 5) * bw + c],
                );
                let j = clip_u8((j_raw + 512) >> 10);

                if fx == 2 && fy == 2 {
                    *out = j;
                } else if fx == 2 {
                    // f (fy=1) or q (fy=3): average j with b (top) or s (bottom).
                    let h_row = if fy == 1 { r + 2 } else { r + 3 };
                    let hb = clip_u8((h_unscaled[h_row * bw + c] + 16) >> 5);
                    *out = ((i32::from(j) + i32::from(hb) + 1) >> 1) as u8;
                } else if fy == 2 {
                    // i (fx=1) or k (fx=3): average j with h (left) or m (right).
                    let vx = if fx == 1 { x } else { x + 1 };
                    let vh = clip_u8(
                        (filter6(
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y - 2),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y - 1),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y + 1),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y + 2),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y + 3),
                        ) + 16)
                            >> 5,
                    );
                    *out = ((i32::from(j) + i32::from(vh) + 1) >> 1) as u8;
                } else {
                    // Diagonal quarter-pels e (1,1), g (3,1), p (1,3), r (3,3):
                    // average horizontal half-pel (b or s) with vertical half-pel (h or m).
                    let h_row = if fy == 1 { r + 2 } else { r + 3 };
                    let hb = clip_u8((h_unscaled[h_row * bw + c] + 16) >> 5);
                    let vx = if fx == 1 { x } else { x + 1 };
                    let vh = clip_u8(
                        (filter6(
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y - 2),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y - 1),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y + 1),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y + 2),
                            sample_clamped(ref_y, ref_stride, iw, ih, vx, y + 3),
                        ) + 16)
                            >> 5,
                    );
                    *out = ((i32::from(hb) + i32::from(vh) + 1) >> 1) as u8;
                }
            }
        }
    }

    #[test]
    fn equals_the_formulas_for_every_sample() {
        let picture = Picture::new(61, 45, 64);
        for (x, y, bw, bh) in blocks(4, 61, 45, &[4, 8, 16, 2, 12, 33]) {
            let mut expected = vec![0; 40 * bh];
            let mut actual = expected.clone();
            let (samples, stride, w, h) = picture.view();
            mc_luma_by_sample(samples, stride, w, h, x, y, bw, bh, &mut expected, 40);
            super::mc_luma(samples, stride, w, h, x, y, bw, bh, &mut actual, 40);
            assert!(actual == expected, "{bw}x{bh} at quarter sample ({x}, {y})");
        }
    }
}
