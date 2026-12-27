//! Deblocking of one whole macroblock edge at a time (ITU-T H.264 Clause 8.7.2.2–8.7.2.4).
//!
//! The functions give the same samples as the filters for single 4x4 blocks in
//! [`filter`](super::filter).

use super::filter::{ALPHA_TABLE, BETA_TABLE, TC0_TABLE};

/// Strength and thresholds of one macroblock edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EdgeFilter {
    alpha: i16,
    beta: i16,
    /// `tC0` of each quarter of the edge. `-1` leaves the quarter as it is.
    tc0: [i16; 4],
    /// All quarters have `bS` 4.
    strong: bool,
}

impl EdgeFilter {
    /// Look up the thresholds for `bs`, the boundary strengths of the four quarters of the edge.
    ///
    /// Return `None` when the filter changes nothing. A `bS` of 4 comes from an intra macroblock,
    /// so it holds for the whole edge.
    #[must_use]
    pub fn new(bs: [u8; 4], qp_av: u8, alpha_offset: i8, beta_offset: i8) -> Option<Self> {
        let index = |offset: i8| (i32::from(qp_av) + i32::from(offset)).clamp(0, 51) as usize;
        let index_a = index(alpha_offset);
        let alpha = ALPHA_TABLE[index_a] as i16;
        let beta = BETA_TABLE[index(beta_offset)] as i16;
        if bs == [0; 4] || alpha == 0 || beta == 0 {
            return None;
        }
        Some(Self {
            alpha,
            beta,
            tc0: bs.map(|bs| match bs {
                0 => -1,
                bs => TC0_TABLE[index_a][usize::from(bs.min(3)) - 1] as i16,
            }),
            strong: bs[0] == 4,
        })
    }

    /// `tC0` for each of the `N` samples along the edge.
    #[inline(always)]
    fn tc0_per_sample<const N: usize>(&self) -> [i16; N] {
        let mut all = [0; N];
        for (part, tc0) in all.chunks_exact_mut(N / 4).zip(self.tc0) {
            part.fill(tc0);
        }
        all
    }

    /// Filter the 16 luma samples above and below the horizontal edge at `(x, y)`.
    pub fn luma_h(&self, plane: &mut [u8], stride: usize, x: usize, y: usize) {
        if y < 4 {
            return;
        }
        let at = |row: usize| (y - 4 + row) * stride + x;
        let mut lines = [[0u8; 16]; 8];
        for (row, line) in lines.iter_mut().enumerate() {
            line.copy_from_slice(&plane[at(row)..at(row) + 16]);
        }
        self.luma(&mut lines);
        for (row, line) in lines.iter().enumerate().take(7).skip(1) {
            plane[at(row)..at(row) + 16].copy_from_slice(line);
        }
    }

    /// Filter the 16 luma samples left and right of the vertical edge at `(x, y)`.
    pub fn luma_v(&self, plane: &mut [u8], stride: usize, x: usize, y: usize) {
        if x < 4 {
            return;
        }
        let at = |row: usize| (y + row) * stride + x - 4;
        let mut lines = [[0u8; 16]; 8];
        for half in 0..2 {
            let mut block = [[0u8; 8]; 8];
            for (row, out) in block.iter_mut().enumerate() {
                let at = at(half * 8 + row);
                out.copy_from_slice(&plane[at..at + 8]);
            }
            for (line, part) in lines.iter_mut().zip(transpose(block)) {
                line[half * 8..half * 8 + 8].copy_from_slice(&part);
            }
        }
        self.luma(&mut lines);
        for half in 0..2 {
            let mut block = [[0u8; 8]; 8];
            for (part, line) in block.iter_mut().zip(&lines) {
                part.copy_from_slice(&line[half * 8..half * 8 + 8]);
            }
            for (row, samples) in transpose(block).iter().enumerate() {
                let at = at(half * 8 + row);
                plane[at..at + 8].copy_from_slice(samples);
            }
        }
    }

    /// Filter the 8 chroma samples above and below the horizontal edge at `(x, y)`.
    pub fn chroma_h(&self, plane: &mut [u8], stride: usize, x: usize, y: usize) {
        if y < 2 {
            return;
        }
        let at = |row: usize| (y - 2 + row) * stride + x;
        let mut lines = [[0u8; 8]; 4];
        for (row, line) in lines.iter_mut().enumerate() {
            line.copy_from_slice(&plane[at(row)..at(row) + 8]);
        }
        let inner = self.chroma(&lines);
        for (row, line) in inner.iter().enumerate() {
            plane[at(row + 1)..at(row + 1) + 8].copy_from_slice(line);
        }
    }

    /// Filter the 8 chroma samples left and right of the vertical edge at `(x, y)`.
    pub fn chroma_v(&self, plane: &mut [u8], stride: usize, x: usize, y: usize) {
        if x < 2 {
            return;
        }
        let at = |row: usize| (y + row) * stride + x - 2;
        let mut lines = [[0u8; 8]; 4];
        for row in 0..8 {
            let samples = &plane[at(row)..at(row) + 4];
            for (line, &sample) in lines.iter_mut().zip(samples) {
                line[row] = sample;
            }
        }
        let inner = self.chroma(&lines);
        for row in 0..8 {
            let at = at(row) + 1;
            plane[at..at + 2].copy_from_slice(&[inner[0][row], inner[1][row]]);
        }
    }

    /// Filter the lines `p3 p2 p1 p0 q0 q1 q2 q3`, which run along the edge.
    ///
    /// The loops index plain arrays, because the compiler turns this form into vector code.
    #[inline]
    fn luma(&self, lines: &mut [[u8; 16]; 8]) {
        let mut old = [[0i16; 16]; 8];
        for (old, line) in old.iter_mut().zip(&*lines) {
            for (old, &sample) in old.iter_mut().zip(line) {
                *old = i16::from(sample);
            }
        }
        let [p3, p2, p1, p0, q0, q1, q2, q3] = &old;
        let mut new = [[0i16; 16]; 6];
        let [n0, n1, n2, n3, n4, n5] = &mut new;
        if self.strong {
            for at in 0..16 {
                let samples = [
                    p3[at], p2[at], p1[at], p0[at], q0[at], q1[at], q2[at], q3[at],
                ];
                [n0[at], n1[at], n2[at], n3[at], n4[at], n5[at]] = self.strong_luma(samples);
            }
        } else {
            let tc0 = self.tc0_per_sample::<16>();
            (*n0, *n5) = (*p2, *q2);
            for at in 0..16 {
                let samples = [p2[at], p1[at], p0[at], q0[at], q1[at], q2[at]];
                [n1[at], n2[at], n3[at], n4[at]] = self.normal_luma(samples, tc0[at]);
            }
        }
        for (line, new) in lines[1..7].iter_mut().zip(&new) {
            for (sample, &new) in line.iter_mut().zip(new) {
                *sample = new as u8;
            }
        }
    }

    /// `true` when the step across the edge looks like a coding error, not like the picture.
    #[inline(always)]
    fn applies(&self, p1: i16, p0: i16, q0: i16, q1: i16) -> bool {
        ((p0 - q0).abs() < self.alpha)
            & ((p1 - p0).abs() < self.beta)
            & ((q1 - q0).abs() < self.beta)
    }

    /// New `p1 p0 q0 q1` for `bS` below 4.
    #[inline(always)]
    fn normal_luma(&self, [p2, p1, p0, q0, q1, q2]: [i16; 6], tc0: i16) -> [i16; 4] {
        let on = self.applies(p1, p0, q0, q1) & (tc0 >= 0);
        let near_p = (p2 - p0).abs() < self.beta;
        let near_q = (q2 - q0).abs() < self.beta;
        let tc = tc0 + i16::from(near_p) + i16::from(near_q);
        let delta = limit((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, tc);
        let middle = (p0 + q0 + 1) >> 1;
        let step_p = limit((p2 + middle - (p1 << 1)) >> 1, tc0);
        let step_q = limit((q2 + middle - (q1 << 1)) >> 1, tc0);
        [
            choose(on & near_p, p1 + step_p, p1),
            choose(on, clip(p0 + delta), p0),
            choose(on, clip(q0 - delta), q0),
            choose(on & near_q, q1 + step_q, q1),
        ]
    }

    /// New `p2 p1 p0 q0 q1 q2` for `bS` 4.
    #[inline(always)]
    fn strong_luma(&self, [p3, p2, p1, p0, q0, q1, q2, q3]: [i16; 8]) -> [i16; 6] {
        let on = self.applies(p1, p0, q0, q1);
        let small_gap = (p0 - q0).abs() < (self.alpha >> 2) + 2;
        let smooth_p = on & small_gap & ((p2 - p0).abs() < self.beta);
        let smooth_q = on & small_gap & ((q2 - q0).abs() < self.beta);
        let edge = p0 + q0;
        let new_p0 = choose(
            smooth_p,
            (p2 + 2 * p1 + 2 * edge + q1 + 4) >> 3,
            (2 * p1 + p0 + q1 + 2) >> 2,
        );
        let new_q0 = choose(
            smooth_q,
            (p1 + 2 * edge + 2 * q1 + q2 + 4) >> 3,
            (2 * q1 + q0 + p1 + 2) >> 2,
        );
        [
            choose(smooth_p, (2 * p3 + 3 * p2 + p1 + edge + 4) >> 3, p2),
            choose(smooth_p, (p2 + p1 + edge + 2) >> 2, p1),
            choose(on, new_p0, p0),
            choose(on, new_q0, q0),
            choose(smooth_q, (edge + q1 + q2 + 2) >> 2, q1),
            choose(smooth_q, (2 * q3 + 3 * q2 + q1 + edge + 4) >> 3, q2),
        ]
    }

    /// New lines `p0 q0` for the lines `p1 p0 q0 q1`, which run along the edge.
    #[inline]
    fn chroma(&self, lines: &[[u8; 8]; 4]) -> [[u8; 8]; 2] {
        let tc0 = self.tc0_per_sample::<8>();
        let mut old = [[0i16; 8]; 4];
        for (old, line) in old.iter_mut().zip(lines) {
            for (old, &sample) in old.iter_mut().zip(line) {
                *old = i16::from(sample);
            }
        }
        let [p1, p0, q0, q1] = &old;
        let (mut new_p0, mut new_q0) = ([0i16; 8], [0i16; 8]);
        for at in 0..8 {
            let (p1, p0, q0, q1) = (p1[at], p0[at], q0[at], q1[at]);
            let on = self.applies(p1, p0, q0, q1) & (tc0[at] >= 0);
            let (new_p, new_q) = if self.strong {
                ((2 * p1 + p0 + q1 + 2) >> 2, (2 * q1 + q0 + p1 + 2) >> 2)
            } else {
                let delta = limit((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, tc0[at] + 1);
                (clip(p0 + delta), clip(q0 - delta))
            };
            new_p0[at] = choose(on, new_p, p0);
            new_q0[at] = choose(on, new_q, q0);
        }
        let mut new = [[0; 8]; 2];
        for (line, samples) in new.iter_mut().zip([new_p0, new_q0]) {
            for (out, sample) in line.iter_mut().zip(samples) {
                *out = sample as u8;
            }
        }
        new
    }
}

/// `value` as a sample.
#[inline(always)]
fn clip(value: i16) -> i16 {
    value.clamp(0, 255)
}

/// `value` within `-most..=most`.
#[inline(always)]
fn limit(value: i16, most: i16) -> i16 {
    value.min(most).max(-most)
}

#[inline(always)]
fn choose(condition: bool, yes: i16, no: i16) -> i16 {
    if condition { yes } else { no }
}

/// Swap the rows and columns of 8x8 samples.
#[inline]
fn transpose(block: [[u8; 8]; 8]) -> [[u8; 8]; 8] {
    let mut rows = block.map(u64::from_le_bytes);
    for (distance, mask) in [
        (4, 0x0000_0000_ffff_ffffu64),
        (2, 0x0000_ffff_0000_ffff),
        (1, 0x00ff_00ff_00ff_00ff),
    ] {
        let bits = distance * 8;
        for pair in 0..4 {
            // Rows whose number has the bit `distance` clear.
            let low = (pair & !(distance - 1)) * 2 + (pair & (distance - 1));
            let (a, b) = (rows[low], rows[low + distance]);
            rows[low] = (a & mask) | ((b & mask) << bits);
            rows[low + distance] = ((a >> bits) & mask) | (b & !mask);
        }
    }
    rows.map(u64::to_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::super::filter::{
        deblock_chroma_edge_h, deblock_chroma_edge_v, deblock_luma_edge_h, deblock_luma_edge_v,
    };
    use super::*;

    #[test]
    fn transpose_swaps_rows_and_columns() {
        let block: [[u8; 8]; 8] =
            std::array::from_fn(|row| std::array::from_fn(|col| (row * 8 + col) as u8));
        let swapped = transpose(block);
        for row in 0..8 {
            for col in 0..8 {
                assert_eq!(swapped[col][row], block[row][col]);
            }
        }
    }

    #[test]
    fn whole_edges_equal_the_filters_for_single_blocks() {
        const STRIDE: usize = 24;
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state >> 20
        };
        let mut changed = 0;
        for round in 0..20_000 {
            // Samples close to each other reach the inner branches.
            let spread = [2, 6, 20, 256][round % 4];
            let base = random() % (257 - spread);
            let plane: Vec<u8> = (0..STRIDE * 24)
                .map(|_| (base + random() % spread) as u8)
                .collect();
            let bs = if round % 5 == 0 {
                [4; 4]
            } else {
                [(); 4].map(|()| (random() % 4) as u8)
            };
            let qp = (random() % 52) as u8;
            let offsets = [(); 2].map(|()| (random() % 25) as i8 - 12);
            let mut expected = [(); 4].map(|()| plane.clone());
            for (part, &bs) in bs.iter().enumerate() {
                let [luma_h, luma_v, chroma_h, chroma_v] = &mut expected;
                let (l, c, [a, b]) = (part * 4, part * 2, offsets);
                deblock_luma_edge_h(luma_h, STRIDE, 4 + l, 8, bs, qp, a, b);
                deblock_luma_edge_v(luma_v, STRIDE, 8, 4 + l, bs, qp, a, b);
                deblock_chroma_edge_h(chroma_h, STRIDE, 4 + c, 8, bs, qp, a, b);
                deblock_chroma_edge_v(chroma_v, STRIDE, 8, 4 + c, bs, qp, a, b);
            }
            let mut actual = [(); 4].map(|()| plane.clone());
            if let Some(filter) = EdgeFilter::new(bs, qp, offsets[0], offsets[1]) {
                let [luma_h, luma_v, chroma_h, chroma_v] = &mut actual;
                filter.luma_h(luma_h, STRIDE, 4, 8);
                filter.luma_v(luma_v, STRIDE, 8, 4);
                filter.chroma_h(chroma_h, STRIDE, 4, 8);
                filter.chroma_v(chroma_v, STRIDE, 8, 4);
            }
            assert!(
                actual == expected,
                "bS {bs:?}, QP {qp}, offsets {offsets:?}"
            );
            changed += usize::from(actual[0] != plane);
        }
        assert!(changed > 2_000, "only {changed} rounds changed samples");
    }
}
