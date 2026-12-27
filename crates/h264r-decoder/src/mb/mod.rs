//! Macroblock decoding, reconstruction, and in-loop deblocking for I, P, and B slices.

mod cavlc;
mod cavlc_inter;
mod deblock;
mod inter_mc;
mod intra_ref;
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;

pub use cavlc::decode_cavlc_slice;
pub use deblock::deblock_picture;
pub(crate) use inter_mc::{decode_p_skip_mb, mc_p_partition};
pub(crate) use intra_ref::{
    gather_intra_4x4_ref, gather_intra_8x8_ref, gather_intra_16x16_ref, most_probable_mode,
    recon_chroma_from_coeffs, write_intra_chroma_pred,
};

use h264r_common::deblock::BlockDeblockInfo;
use h264r_common::params::Pps;

use crate::cabac_mb::{b4_avail_a, b4_avail_b, mb_avail_a, mb_avail_b};
use crate::slice::SliceHeader;

/// Deblocking parameters of one slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SliceDeblock {
    /// `disable_deblocking_filter_idc` (0, 1, or 2).
    pub disable_idc: u8,
    /// Offset for the alpha table index.
    pub alpha_offset: i8,
    /// Offset for the beta table index.
    pub beta_offset: i8,
    /// Chroma QP offset for Cb.
    pub cb_qp_offset: i8,
    /// Chroma QP offset for Cr.
    pub cr_qp_offset: i8,
}

/// Neighbor macroblocks that intra prediction of the current macroblock can read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IntraNeighbors {
    pub(crate) left: bool,
    pub(crate) top: bool,
    pub(crate) top_right: bool,
    pub(crate) top_left: bool,
}

/// Per-picture macroblock decode context holding neighbor state for CAVLC/CABAC/MV/intra/deblock.
pub struct PictureState {
    /// Width in macroblocks.
    pub mb_w: usize,
    /// Height in macroblocks.
    pub mb_h: usize,
    /// Current picture POC (for temporal direct and implicit weighted bipred).
    pub cur_poc: i32,
    /// Per-4x4-block non-zero coefficient counts for luma (`4*mb_w * 4*mb_h`).
    pub nz_luma: Vec<u8>,
    /// Per-4x4-block non-zero coefficient counts for Cb and Cr (`2*mb_w * 2*mb_h` each).
    pub nz_cb: Vec<u8>,
    /// Cr non-zero counts.
    pub nz_cr: Vec<u8>,
    /// Per-4x4 intra prediction mode (default 2 = DC).
    pub intra_4x4_mode: Vec<u8>,
    /// Per-MB QP.
    pub mb_qp: Vec<u8>,
    /// Per-MB intra flag.
    pub mb_is_intra: Vec<bool>,
    /// Per-MB `mb_skip_flag`.
    pub mb_skip: Vec<bool>,
    /// Per-MB `I_NxN` (`I_4x4` or `I_8x8`) flag.
    pub mb_is_i_nxn: Vec<bool>,
    /// Per-MB `I_PCM` flag.
    pub mb_is_pcm: Vec<bool>,
    /// Per-MB `transform_size_8x8_flag`.
    pub mb_transform_8x8: Vec<bool>,
    /// Per-MB `intra_chroma_pred_mode` (`0..=3`).
    pub intra_chroma_mode: Vec<u8>,
    /// Per-MB packed CBP (`(cbp_chroma << 4) | cbp_luma`).
    pub mb_cbp: Vec<u8>,
    /// Per-4x4 L0 motion vector (for temporal B_Direct and MVP).
    pub mv_l0: Vec<[i16; 2]>,
    /// Per-4x4 L0 motion vector difference (for CABAC `mvd_l0` context).
    pub mvd_l0: Vec<[i16; 2]>,
    /// Per-4x4 L0 reference POC.
    pub ref_poc_l0: Vec<Option<i32>>,
    /// Per-4x4 L0 reference index (`-1` = unused).
    pub ref_idx_l0: Vec<i8>,
    /// Per-4x4 L1 motion vector (for L1 prediction and MVP).
    pub mv_l1: Vec<[i16; 2]>,
    /// Per-4x4 L1 motion vector difference (for CABAC `mvd_l1` context).
    pub mvd_l1: Vec<[i16; 2]>,
    /// Per-4x4 L1 reference POC.
    pub ref_poc_l1: Vec<Option<i32>>,
    /// Per-4x4 L1 reference index (`-1` = unused).
    pub ref_idx_l1: Vec<i8>,
    /// Per-MB direct (`B_Skip` or `B_Direct_16x16`) flag.
    pub mb_is_direct: Vec<bool>,
    /// Per-4x4 direct (`B_Skip`, `B_Direct_16x16`, or `B_Direct_8x8`) flag.
    pub b4_is_direct: Vec<bool>,
    /// Per-MB `coded_block_flag` for `Intra_16x16` Luma DC.
    pub cbf_luma_dc: Vec<bool>,
    /// Per-4x4 `coded_block_flag` for Luma AC / Luma 4x4.
    pub cbf_luma_ac: Vec<bool>,
    /// Per-MB `coded_block_flag` for Cb DC.
    pub cbf_cb_dc: Vec<bool>,
    /// Per-MB `coded_block_flag` for Cr DC.
    pub cbf_cr_dc: Vec<bool>,
    /// Per-4x4 chroma `coded_block_flag` for Cb AC.
    pub cbf_cb_ac: Vec<bool>,
    /// Per-4x4 chroma `coded_block_flag` for Cr AC.
    pub cbf_cr_ac: Vec<bool>,
    /// Whether the previous MB in slice order had a non-zero `mb_qp_delta`.
    pub prev_qp_delta_nz: bool,
    /// Per-4x4 deblocking metadata.
    pub deblock_info: Vec<BlockDeblockInfo>,
    /// Address of the first macroblock in the current slice.
    pub slice_first_mb: usize,
    /// `constrained_intra_pred_flag` of the current slice.
    pub constrained_intra: bool,
    /// Per-MB index into `slices`.
    pub mb_slice: Vec<u32>,
    /// Deblocking parameters of every slice in the picture.
    pub slices: Vec<SliceDeblock>,
}

impl PictureState {
    /// Allocate state arrays for a picture of `mb_w x mb_h` macroblocks.
    #[must_use]
    pub fn new(mb_w: usize, mb_h: usize, init_qp: u8) -> Self {
        let total_mbs = mb_w * mb_h;
        let b4_count = (mb_w * 4) * (mb_h * 4);
        let bc_count = (mb_w * 2) * (mb_h * 2);
        Self {
            mb_w,
            mb_h,
            cur_poc: 0,
            nz_luma: vec![0; b4_count],
            nz_cb: vec![0; bc_count],
            nz_cr: vec![0; bc_count],
            intra_4x4_mode: vec![2; b4_count],
            mb_qp: vec![init_qp; total_mbs],
            mb_is_intra: vec![false; total_mbs],
            mb_skip: vec![false; total_mbs],
            mb_is_i_nxn: vec![false; total_mbs],
            mb_is_pcm: vec![false; total_mbs],
            mb_transform_8x8: vec![false; total_mbs],
            intra_chroma_mode: vec![0; total_mbs],
            mb_cbp: vec![0; total_mbs],
            mv_l0: vec![[0, 0]; b4_count],
            mvd_l0: vec![[0, 0]; b4_count],
            ref_poc_l0: vec![None; b4_count],
            ref_idx_l0: vec![-1; b4_count],
            mv_l1: vec![[0, 0]; b4_count],
            mvd_l1: vec![[0, 0]; b4_count],
            ref_poc_l1: vec![None; b4_count],
            ref_idx_l1: vec![-1; b4_count],
            mb_is_direct: vec![false; total_mbs],
            b4_is_direct: vec![false; b4_count],
            cbf_luma_dc: vec![false; total_mbs],
            cbf_luma_ac: vec![false; b4_count],
            cbf_cb_dc: vec![false; total_mbs],
            cbf_cr_dc: vec![false; total_mbs],
            cbf_cb_ac: vec![false; bc_count],
            cbf_cr_ac: vec![false; bc_count],
            prev_qp_delta_nz: false,
            deblock_info: vec![BlockDeblockInfo::default(); b4_count],
            slice_first_mb: 0,
            constrained_intra: false,
            mb_slice: vec![0; total_mbs],
            slices: Vec::new(),
        }
    }

    /// Enter a slice. Every macroblock from its first one onwards belongs to it until the next
    /// slice starts.
    pub(crate) fn begin_slice(&mut self, pps: &Pps, sh: &SliceHeader) {
        self.slice_first_mb = sh.first_mb_in_slice as usize;
        self.constrained_intra = pps.constrained_intra_pred_flag;
        let number = self.slices.len() as u32;
        self.slices.push(SliceDeblock {
            disable_idc: sh.disable_deblocking_filter_idc,
            alpha_offset: sh.slice_alpha_c0_offset,
            beta_offset: sh.slice_beta_offset,
            cb_qp_offset: pps.chroma_qp_index_offset,
            cr_qp_offset: pps.second_chroma_qp_index_offset,
        });
        if let Some(rest) = self.mb_slice.get_mut(self.slice_first_mb..) {
            rest.fill(number);
        }
    }

    /// Find the neighbors in the same slice whose samples intra prediction can read.
    pub(crate) fn intra_neighbors(&self, mb_x: usize, mb_y: usize) -> IntraNeighbors {
        let usable = |x: usize, y: usize| {
            let addr = y * self.mb_w + x;
            addr >= self.slice_first_mb && (!self.constrained_intra || self.mb_is_intra[addr])
        };
        IntraNeighbors {
            left: mb_x > 0 && usable(mb_x - 1, mb_y),
            top: mb_y > 0 && usable(mb_x, mb_y - 1),
            top_right: mb_y > 0 && mb_x + 1 < self.mb_w && usable(mb_x + 1, mb_y - 1),
            top_left: mb_y > 0 && mb_x > 0 && usable(mb_x - 1, mb_y - 1),
        }
    }

    #[inline]
    pub(crate) fn b4_idx(&self, bx: usize, by: usize) -> usize {
        by * (self.mb_w * 4) + bx
    }

    #[inline]
    pub(crate) fn bc_idx(&self, bx: usize, by: usize) -> usize {
        by * (self.mb_w * 2) + bx
    }

    fn luma_nc(&self, bx: usize, by: usize) -> i8 {
        let first = self.slice_first_mb;
        average_nc(
            b4_avail_a(self, bx, by, first).map(|i| self.nz_luma[i]),
            b4_avail_b(self, bx, by, first).map(|i| self.nz_luma[i]),
        )
    }

    fn chroma_nc(&self, is_cr: bool, bx: usize, by: usize) -> i8 {
        let counts = if is_cr { &self.nz_cr } else { &self.nz_cb };
        let (mb_x, mb_y) = (bx / 2, by / 2);
        let mb_addr = mb_y * self.mb_w + mb_x;
        let first = self.slice_first_mb;
        let has_left = bx % 2 == 1 || mb_avail_a(mb_x, mb_addr, first).is_some();
        let has_top = by % 2 == 1 || mb_avail_b(mb_y, self.mb_w, mb_addr, first).is_some();
        average_nc(
            has_left.then(|| counts[self.bc_idx(bx - 1, by)]),
            has_top.then(|| counts[self.bc_idx(bx, by - 1)]),
        )
    }
}

/// Coefficient table selector `nC` from the left and upper counts (Clause 9.2.1).
fn average_nc(left: Option<u8>, top: Option<u8>) -> i8 {
    match (left, top) {
        (Some(a), Some(b)) => ((u16::from(a) + u16::from(b) + 1) >> 1) as i8,
        (Some(n), None) | (None, Some(n)) => n as i8,
        (None, None) => 0,
    }
}
