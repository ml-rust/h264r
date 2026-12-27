//! Chroma eighth-pel bilinear motion compensation (ITU-T H.264 Clause 8.4.2.2.2).

use super::patch::load_patch;

/// Widest and tallest block of one step. Larger blocks run in several steps.
const TILE: usize = 8;

/// Interpolate a `bw x bh` 4:2:0 chroma block at eighth-pel position `(x_epel, y_epel)`.
///
/// For 4:2:0, luma quarter-pel MVs directly index chroma eighth-pels:
/// `x_epel = chroma_x * 8 + mv_x`, `y_epel = chroma_y * 8 + mv_y`.
pub fn mc_chroma(
    ref_c: &[u8],
    ref_stride: usize,
    ref_w: usize,
    ref_h: usize,
    x_epel: i32,
    y_epel: i32,
    bw: usize,
    bh: usize,
    dst: &mut [u8],
    dst_stride: usize,
) {
    let dx = x_epel.rem_euclid(8) as u16;
    let dy = y_epel.rem_euclid(8) as u16;
    let weights = [(8 - dx) * (8 - dy), dx * (8 - dy), (8 - dx) * dy, dx * dy];
    let x = i64::from(x_epel.div_euclid(8));
    let y = i64::from(y_epel.div_euclid(8));
    let mut patch = [[0u8; 16]; TILE + 1];
    for ty in (0..bh).step_by(TILE) {
        let rows = (bh - ty).min(TILE);
        for tx in (0..bw).step_by(TILE) {
            let cols = (bw - tx).min(TILE);
            load_patch(
                (ref_c, ref_stride, ref_w, ref_h),
                (x + tx as i64, y + ty as i64),
                (cols + 1, rows + 1),
                &mut patch,
            );
            let block = blend(&patch, weights);
            let out = dst[ty * dst_stride + tx..].chunks_mut(dst_stride);
            for (row, out) in block.as_chunks::<TILE>().0.iter().zip(out).take(rows) {
                if cols == TILE {
                    out[..TILE].copy_from_slice(row);
                } else {
                    out[..cols].copy_from_slice(&row[..cols]);
                }
            }
        }
    }
}

/// Weigh the four neighbors of each sample. The sum is at most `64 * 255 + 32`.
///
/// One flat loop over the whole block becomes vector code. Short loops per row do not.
#[inline]
fn blend(patch: &[[u8; 16]; TILE + 1], [a, b, c, d]: [u16; 4]) -> [u8; TILE * TILE] {
    const BELOW: usize = TILE;
    let mut left = [0u8; TILE * (TILE + 1)];
    let mut right = left;
    for (at, row) in patch.iter().enumerate() {
        left[at * TILE..(at + 1) * TILE].copy_from_slice(&row[..TILE]);
        right[at * TILE..(at + 1) * TILE].copy_from_slice(&row[1..=TILE]);
    }
    let mut out = [0; TILE * TILE];
    for (at, out) in out.iter_mut().enumerate() {
        let sum = a * u16::from(left[at])
            + b * u16::from(right[at])
            + c * u16::from(left[at + BELOW])
            + d * u16::from(right[at + BELOW]);
        *out = ((sum + 32) >> 6) as u8;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::patch::tests::{Picture, blocks};

    /// The formulas of the standard for one sample at a time.
    fn mc_chroma_by_sample(
        ref_c: &[u8],
        ref_stride: usize,
        ref_w: usize,
        ref_h: usize,
        x_epel: i32,
        y_epel: i32,
        bw: usize,
        bh: usize,
        dst: &mut [u8],
        dst_stride: usize,
    ) {
        let iw = ref_w as i32;
        let ih = ref_h as i32;
        let ix = x_epel.div_euclid(8);
        let iy = y_epel.div_euclid(8);
        let dx = x_epel.rem_euclid(8);
        let dy = y_epel.rem_euclid(8);

        let w00 = (8 - dx) * (8 - dy);
        let w10 = dx * (8 - dy);
        let w01 = (8 - dx) * dy;
        let w11 = dx * dy;

        for r in 0..bh {
            let y0 = (iy + r as i32).clamp(0, ih - 1) as usize;
            let y1 = (iy + r as i32 + 1).clamp(0, ih - 1) as usize;
            let dst_row = &mut dst[r * dst_stride..r * dst_stride + bw];
            for (c, out) in dst_row.iter_mut().enumerate() {
                let x0 = (ix + c as i32).clamp(0, iw - 1) as usize;
                let x1 = (ix + c as i32 + 1).clamp(0, iw - 1) as usize;
                let a = i32::from(ref_c[y0 * ref_stride + x0]);
                let b = i32::from(ref_c[y0 * ref_stride + x1]);
                let d = i32::from(ref_c[y1 * ref_stride + x0]);
                let e = i32::from(ref_c[y1 * ref_stride + x1]);
                *out = ((w00 * a + w10 * b + w01 * d + w11 * e + 32) >> 6) as u8;
            }
        }
    }

    #[test]
    fn equals_the_formulas_for_every_sample() {
        let picture = Picture::new(31, 23, 32);
        for (x, y, bw, bh) in blocks(8, 31, 23, &[2, 4, 8, 6, 17]) {
            let mut expected = vec![0; 20 * bh];
            let mut actual = expected.clone();
            let (samples, stride, w, h) = picture.view();
            mc_chroma_by_sample(samples, stride, w, h, x, y, bw, bh, &mut expected, 20);
            super::mc_chroma(samples, stride, w, h, x, y, bw, bh, &mut actual, 20);
            assert!(actual == expected, "{bw}x{bh} at eighth sample ({x}, {y})");
        }
    }
}
