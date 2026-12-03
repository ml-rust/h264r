//! Luma motion compensation: 6-tap half-pel and bilinear quarter-pel (ITU-T H.264 Clause 8.4.2.2.1).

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
