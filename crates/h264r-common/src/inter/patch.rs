//! Copy of the reference samples that one interpolation step reads.

/// Copy `cols x rows` samples at `(x, y)` into the first rows and columns of `patch`.
///
/// `plane` is `(samples, stride, width, height)`. Positions outside the plane give its nearest
/// sample. Columns of `patch` after `cols` get undefined samples.
#[inline]
pub(super) fn load_patch<const C: usize, const R: usize>(
    plane: (&[u8], usize, usize, usize),
    (x, y): (i64, i64),
    (cols, rows): (usize, usize),
    patch: &mut [[u8; C]; R],
) {
    let (samples, stride, width, height) = plane;
    let inside = x >= 0
        && y >= 0
        && x as usize + cols <= width
        && y as usize + rows <= height
        // A whole patch row is one copy of a fixed size.
        && (y as usize + rows - 1) * stride + x as usize + C <= samples.len();
    if inside {
        let first = y as usize * stride + x as usize;
        for (row, out) in patch[..rows].iter_mut().enumerate() {
            let at = first + row * stride;
            out.copy_from_slice(&samples[at..at + C]);
        }
        return;
    }
    let last = |length: usize| length as i64 - 1;
    for (row, out) in patch[..rows].iter_mut().enumerate() {
        let at = (y + row as i64).clamp(0, last(height)) as usize * stride;
        let line = &samples[at..at + width];
        for (col, out) in out[..cols].iter_mut().enumerate() {
            *out = line[(x + col as i64).clamp(0, last(width)) as usize];
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    /// Plane of samples without a pattern, with many extreme values.
    pub(crate) struct Picture {
        samples: Vec<u8>,
        stride: usize,
        width: usize,
        height: usize,
    }

    impl Picture {
        pub(crate) fn new(width: usize, height: usize, stride: usize) -> Self {
            let mut state = 0x2545_f491_4f6c_dd1du64;
            let samples = (0..stride * height)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    match state % 4 {
                        0 => 0,
                        1 => 255,
                        _ => (state >> 32) as u8,
                    }
                })
                .collect();
            Self {
                samples,
                stride,
                width,
                height,
            }
        }

        pub(crate) fn view(&self) -> (&[u8], usize, usize, usize) {
            (&self.samples, self.stride, self.width, self.height)
        }
    }

    /// Blocks inside, across, and outside a plane, at every fraction of `1 / unit` samples.
    pub(crate) fn blocks(
        unit: i32,
        width: i32,
        height: i32,
        sizes: &[usize],
    ) -> Vec<(i32, i32, usize, usize)> {
        let mut all = Vec::new();
        for &bw in sizes {
            for &bh in sizes {
                for x in [-300, -7, -1, 0, 3, 11, width - 9, width - 1, width + 300] {
                    for y in [-300, -3, 0, 5, height - 10, height + 300] {
                        for fraction in 0..unit * unit {
                            let (fx, fy) = (fraction % unit, fraction / unit);
                            all.push((x * unit + fx, y * unit + fy, bw, bh));
                        }
                    }
                }
            }
        }
        all
    }
}
