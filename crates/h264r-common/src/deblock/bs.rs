//! Deblocking boundary strength (`bS`) derivation (ITU-T H.264 Clause 8.7.2.1).

/// Per-4x4-block metadata needed to derive deblocking boundary strength.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BlockDeblockInfo {
    /// True if the macroblock containing this 4x4 block is Intra coded.
    pub is_intra: bool,
    /// True if this 4x4 block has non-zero coded transform coefficients.
    pub has_nz_coeff: bool,
    /// Reference picture POCs for L0 and L1 (`None` if list not used).
    pub ref_poc: [Option<i32>; 2],
    /// Motion vectors in quarter-pel units for L0 and L1.
    pub mv: [[i16; 2]; 2],
}

/// Compute H.264 Clause 8.7.2.1 boundary strength `bS` in `0..=4` between adjacent 4x4 blocks `p` and `q`.
#[must_use]
#[inline]
pub fn compute_bs(p: &BlockDeblockInfo, q: &BlockDeblockInfo, is_mb_edge: bool) -> u8 {
    if p.is_intra || q.is_intra {
        return if is_mb_edge { 4 } else { 3 };
    }
    if p.has_nz_coeff || q.has_nz_coeff {
        return 2;
    }

    // Check whether reference sets and MVs match (handling swapped L0/L1 in B slices).
    let same_direct = p.ref_poc[0] == q.ref_poc[0]
        && p.ref_poc[1] == q.ref_poc[1]
        && mv_close(p.ref_poc[0], p.mv[0], q.mv[0])
        && mv_close(p.ref_poc[1], p.mv[1], q.mv[1]);
    if same_direct {
        return 0;
    }

    let same_swapped = p.ref_poc[0] == q.ref_poc[1]
        && p.ref_poc[1] == q.ref_poc[0]
        && mv_close(p.ref_poc[0], p.mv[0], q.mv[1])
        && mv_close(p.ref_poc[1], p.mv[1], q.mv[0]);
    if same_swapped {
        return 0;
    }

    1
}

#[inline]
fn mv_close(ref_poc: Option<i32>, a: [i16; 2], b: [i16; 2]) -> bool {
    if ref_poc.is_none() {
        return true;
    }
    (i32::from(a[0]) - i32::from(b[0])).abs() < 4 && (i32::from(a[1]) - i32::from(b[1])).abs() < 4
}
