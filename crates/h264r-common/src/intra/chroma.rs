//! Intra 8x8 chroma prediction for 4:2:0 (ITU-T H.264 Clause 8.3.4, modes 0..=3).

use crate::intra::IntraChromaMode;

/// Reference samples surrounding an 8x8 chroma block.
#[derive(Debug, Clone, Copy)]
pub struct IntraChromaRef {
    /// Top 8 samples `p[0..=7, -1]`.
    pub top: [u8; 8],
    /// Left 8 samples `p[-1, 0..=7]`.
    pub left: [u8; 8],
    /// Top-left sample `p[-1, -1]`.
    pub top_left: u8,
    /// Whether top neighbor is available.
    pub has_top: bool,
    /// Whether left neighbor is available.
    pub has_left: bool,
}

/// Predict an 8x8 chroma block into `dst` (row stride `stride`).
pub fn predict_chroma_8x8(
    mode: IntraChromaMode,
    r: &IntraChromaRef,
    dst: &mut [u8],
    stride: usize,
) {
    match mode {
        IntraChromaMode::Dc => {
            let s_top0: u16 = r.top[0..4].iter().map(|&v| u16::from(v)).sum();
            let s_top1: u16 = r.top[4..8].iter().map(|&v| u16::from(v)).sum();
            let s_left0: u16 = r.left[0..4].iter().map(|&v| u16::from(v)).sum();
            let s_left1: u16 = r.left[4..8].iter().map(|&v| u16::from(v)).sum();

            let (dc00, dc01, dc10, dc11) = match (r.has_top, r.has_left) {
                (true, true) => (
                    ((s_top0 + s_left0 + 4) >> 3) as u8,
                    ((s_top1 + 2) >> 2) as u8,
                    ((s_left1 + 2) >> 2) as u8,
                    ((s_top1 + s_left1 + 4) >> 3) as u8,
                ),
                (true, false) => {
                    let a = ((s_top0 + 2) >> 2) as u8;
                    let b = ((s_top1 + 2) >> 2) as u8;
                    (a, b, a, b)
                }
                (false, true) => {
                    let a = ((s_left0 + 2) >> 2) as u8;
                    let b = ((s_left1 + 2) >> 2) as u8;
                    (a, a, b, b)
                }
                (false, false) => (128, 128, 128, 128),
            };

            for y in 0..4 {
                dst[y * stride..y * stride + 4].fill(dc00);
                dst[y * stride + 4..y * stride + 8].fill(dc01);
            }
            for y in 4..8 {
                dst[y * stride..y * stride + 4].fill(dc10);
                dst[y * stride + 4..y * stride + 8].fill(dc11);
            }
        }
        IntraChromaMode::Horizontal => {
            for y in 0..8 {
                dst[y * stride..y * stride + 8].fill(r.left[y]);
            }
        }
        IntraChromaMode::Vertical => {
            for y in 0..8 {
                dst[y * stride..y * stride + 8].copy_from_slice(&r.top);
            }
        }
        IntraChromaMode::Plane => {
            let mut h = 0i32;
            let mut v = 0i32;
            for x in 0..3usize {
                let k = (x + 1) as i32;
                h += k * (i32::from(r.top[4 + x]) - i32::from(r.top[2 - x]));
                v += k * (i32::from(r.left[4 + x]) - i32::from(r.left[2 - x]));
            }
            h += 4 * (i32::from(r.top[7]) - i32::from(r.top_left));
            v += 4 * (i32::from(r.left[7]) - i32::from(r.top_left));

            let a = 16 * (i32::from(r.left[7]) + i32::from(r.top[7]));
            let b = (34 * h + 32) >> 6;
            let c = (34 * v + 32) >> 6;

            for y in 0..8 {
                let row = &mut dst[y * stride..y * stride + 8];
                for (x, px) in row.iter_mut().enumerate() {
                    let val = (a + b * (x as i32 - 3) + c * (y as i32 - 3) + 16) >> 5;
                    *px = val.clamp(0, 255) as u8;
                }
            }
        }
    }
}
