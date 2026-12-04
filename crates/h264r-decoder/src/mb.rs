//! Macroblock decoding, reconstruction, and in-loop deblocking for I, P, and B slices.

use h264r_common::bits::BitReader;
use h264r_common::deblock::{
    BlockDeblockInfo, compute_bs, deblock_chroma_edge_h, deblock_chroma_edge_v,
    deblock_luma_edge_h, deblock_luma_edge_v,
};
use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;
use h264r_common::inter::{apply_uni_weight, avg_pred, mc_chroma, mc_luma};
use h264r_common::intra::chroma::{IntraChromaRef, predict_chroma_8x8};
use h264r_common::intra::pred4::{Intra4x4Ref, predict_4x4};
use h264r_common::intra::pred8::{Intra8x8Ref, predict_8x8};
use h264r_common::intra::pred16::{Intra16x16Ref, predict_16x16};
use h264r_common::intra::{Intra4x4Mode, Intra16x16Mode, IntraChromaMode};
use h264r_common::params::{Pps, ScalingLists, Sps};
use h264r_common::tables::cavlc::{CBP_INTER_420, CBP_INTRA_420};
use h264r_common::tables::scan::{BLOCK_4X4_XY, ZIGZAG_4X4, ZIGZAG_8X8, chroma_qp};
use h264r_common::transform::dct4::{add_residual_4x4, inverse_4x4};
use h264r_common::transform::dct8::{add_residual_8x8, inverse_8x8};
use h264r_common::transform::hadamard::{hadamard_2x2, inverse_hadamard_4x4};
use h264r_common::transform::quant::{
    dequant_4x4, dequant_8x8, dequant_chroma_dc_2x2, dequant_luma_dc_4x4,
};

use crate::cavlc::decode_cavlc_block;
use crate::dpb::Dpb;
use crate::slice::{SliceHeader, SliceType};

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

    fn neighbor_nc(arr: &[u8], stride: usize, bx: usize, by: usize) -> i8 {
        let left = (bx > 0).then(|| arr[by * stride + bx - 1]);
        let top = (by > 0).then(|| arr[(by - 1) * stride + bx]);
        match (left, top) {
            (Some(a), Some(b)) => ((u16::from(a) + u16::from(b) + 1) >> 1) as i8,
            (Some(a), None) => a as i8,
            (None, Some(b)) => b as i8,
            (None, None) => 0,
        }
    }

    fn luma_nc(&self, bx: usize, by: usize) -> i8 {
        Self::neighbor_nc(&self.nz_luma, self.mb_w * 4, bx, by)
    }

    fn chroma_nc(&self, is_cr: bool, bx: usize, by: usize) -> i8 {
        let arr = if is_cr { &self.nz_cr } else { &self.nz_cb };
        Self::neighbor_nc(arr, self.mb_w * 2, bx, by)
    }

    /// Median motion vector predictor for a 16x16 macroblock (Clause 8.4.1.3.1).
    pub(crate) fn mvp_16x16(&self, mb_x: usize, mb_y: usize, ref_idx: i8) -> [i16; 2] {
        self.mvp_16x16_list(&self.mv_l0, &self.ref_idx_l0, mb_x, mb_y, ref_idx)
    }

    /// Median motion vector predictor for a 16x16 macroblock on either L0 or L1 (Clause 8.4.1.3.1).
    pub(crate) fn mvp_16x16_list(
        &self,
        mv_list: &[[i16; 2]],
        ref_idx_list: &[i8],
        mb_x: usize,
        mb_y: usize,
        ref_idx: i8,
    ) -> [i16; 2] {
        let bx = mb_x * 4;
        let by = mb_y * 4;
        let a = if bx > 0 {
            let idx = self.b4_idx(bx - 1, by);
            Some((mv_list[idx], ref_idx_list[idx]))
        } else {
            None
        };
        let b = if by > 0 {
            let idx = self.b4_idx(bx, by - 1);
            Some((mv_list[idx], ref_idx_list[idx]))
        } else {
            None
        };
        let c = if by > 0 && bx + 4 < self.mb_w * 4 {
            let idx = self.b4_idx(bx + 4, by - 1);
            Some((mv_list[idx], ref_idx_list[idx]))
        } else if by > 0 && bx > 0 {
            let idx = self.b4_idx(bx - 1, by - 1);
            Some((mv_list[idx], ref_idx_list[idx]))
        } else {
            None
        };

        let mut matched_mv = [0i16; 2];
        let mut match_count = 0usize;
        for n in [a, b, c].into_iter().flatten() {
            if n.1 == ref_idx {
                matched_mv = n.0;
                match_count += 1;
            }
        }
        if match_count == 1 {
            return matched_mv;
        }
        if b.is_none() && c.is_none() {
            return a.map_or([0, 0], |x| x.0);
        }
        let va = a.map_or([0, 0], |x| x.0);
        let vb = b.map_or([0, 0], |x| x.0);
        let vc = c.map_or([0, 0], |x| x.0);
        [median3(va[0], vb[0], vc[0]), median3(va[1], vb[1], vc[1])]
    }
}

#[inline]
fn apply_qp_delta(cur_qp: &mut u8, qp_delta: i32) {
    *cur_qp = (i64::from(*cur_qp) + i64::from(qp_delta)).rem_euclid(52) as u8;
}

#[inline]
fn median3(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(c.max(a.min(b)))
}

/// Decode all macroblocks of a CAVLC slice into `frame` and `state`.
#[allow(clippy::too_many_arguments)]
pub fn decode_cavlc_slice(
    r: &mut BitReader<'_>,
    sps: &Sps,
    pps: &Pps,
    sh: &SliceHeader,
    dpb: &Dpb,
    ref_l0: &[usize],
    ref_l1: &[usize],
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let total_mbs = state.mb_w * state.mb_h;
    let mut mb_addr = sh.first_mb_in_slice as usize;
    let mut cur_qp = sh.slice_qp_y;
    let scaling = pps.scaling_lists.as_ref().unwrap_or(&sps.scaling_lists);

    while mb_addr < total_mbs {
        if matches!(sh.slice_type, SliceType::P | SliceType::B) {
            let skip_run = r.read_ue("mb_skip_run")? as usize;
            if skip_run > total_mbs - mb_addr {
                return Err(Error::InvalidValue {
                    field: "mb_skip_run",
                    value: skip_run as i64,
                    reason: "exceeds remaining macroblocks in picture",
                });
            }
            for _ in 0..skip_run {
                decode_skip_mb(mb_addr, pps, sh, dpb, ref_l0, ref_l1, cur_qp, frame, state)?;
                mb_addr += 1;
            }
            if mb_addr >= total_mbs || !r.more_rbsp_data() {
                break;
            }
        }

        let mb_x = mb_addr % state.mb_w;
        let mb_y = mb_addr / state.mb_w;
        let mb_type = r.read_ue("mb_type")?;

        match sh.slice_type {
            SliceType::I => {
                decode_i_mb_cavlc(
                    r,
                    pps,
                    scaling,
                    mb_x,
                    mb_y,
                    mb_type,
                    &mut cur_qp,
                    frame,
                    state,
                )?;
            }
            SliceType::P => {
                if mb_type >= 5 {
                    decode_i_mb_cavlc(
                        r,
                        pps,
                        scaling,
                        mb_x,
                        mb_y,
                        mb_type - 5,
                        &mut cur_qp,
                        frame,
                        state,
                    )?;
                } else {
                    decode_p_mb_cavlc(
                        r,
                        pps,
                        sh,
                        scaling,
                        dpb,
                        ref_l0,
                        mb_x,
                        mb_y,
                        mb_type,
                        &mut cur_qp,
                        frame,
                        state,
                    )?;
                }
            }
            SliceType::B => {
                if mb_type >= 23 {
                    decode_i_mb_cavlc(
                        r,
                        pps,
                        scaling,
                        mb_x,
                        mb_y,
                        mb_type - 23,
                        &mut cur_qp,
                        frame,
                        state,
                    )?;
                } else {
                    decode_b_mb_cavlc(
                        r,
                        pps,
                        sh,
                        scaling,
                        dpb,
                        ref_l0,
                        ref_l1,
                        mb_x,
                        mb_y,
                        mb_type,
                        &mut cur_qp,
                        frame,
                        state,
                    )?;
                }
            }
        }

        mb_addr += 1;
        if !r.more_rbsp_data() {
            break;
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_skip_mb(
    mb_addr: usize,
    pps: &Pps,
    sh: &SliceHeader,
    dpb: &Dpb,
    ref_l0: &[usize],
    ref_l1: &[usize],
    qp: u8,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let slice_type = sh.slice_type;
    let mb_x = mb_addr % state.mb_w;
    let mb_y = mb_addr / state.mb_w;
    state.mb_qp[mb_addr] = qp;
    state.mb_is_intra[mb_addr] = false;
    state.mb_skip[mb_addr] = true;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_is_pcm[mb_addr] = false;
    state.mb_transform_8x8[mb_addr] = false;
    state.mb_cbp[mb_addr] = 0;
    state.cbf_luma_dc[mb_addr] = false;
    state.cbf_cb_dc[mb_addr] = false;
    state.cbf_cr_dc[mb_addr] = false;
    state.prev_qp_delta_nz = false;

    let ref0_idx = *ref_l0.first().ok_or(Error::InvalidState {
        operation: "decode_skip_mb",
        reason: "RefPicList0 is empty",
    })?;
    let ref0 = dpb.get(ref0_idx).ok_or(Error::InvalidState {
        operation: "decode_skip_mb",
        reason: "missing reference picture in DPB",
    })?;

    // P_Skip MV derivation (Clause 8.4.1.1).
    let mv0 = if slice_type == SliceType::P {
        let bx = mb_x * 4;
        let by = mb_y * 4;
        let zero_a = bx == 0 || {
            let i = state.b4_idx(bx - 1, by);
            state.ref_idx_l0[i] == 0 && state.mv_l0[i] == [0, 0]
        };
        let zero_b = by == 0 || {
            let i = state.b4_idx(bx, by - 1);
            state.ref_idx_l0[i] == 0 && state.mv_l0[i] == [0, 0]
        };
        if zero_a || zero_b {
            [0, 0]
        } else {
            state.mvp_16x16(mb_x, mb_y, 0)
        }
    } else {
        state.mvp_16x16(mb_x, mb_y, 0)
    };

    let px = (mb_x * 16) as i32;
    let py = (mb_y * 16) as i32;

    let mut pred_y0 = [0u8; 256];
    let mut pred_u0 = [0u8; 64];
    let mut pred_v0 = [0u8; 64];
    mc_luma(
        &ref0.frame.y,
        ref0.frame.y_stride(),
        ref0.frame.coded_width,
        ref0.frame.coded_height,
        px * 4 + i32::from(mv0[0]),
        py * 4 + i32::from(mv0[1]),
        16,
        16,
        &mut pred_y0,
        16,
    );
    mc_chroma(
        &ref0.frame.u,
        ref0.frame.c_stride(),
        ref0.frame.coded_width / 2,
        ref0.frame.coded_height / 2,
        (mb_x * 8) as i32 * 8 + i32::from(mv0[0]),
        (mb_y * 8) as i32 * 8 + i32::from(mv0[1]),
        8,
        8,
        &mut pred_u0,
        8,
    );
    mc_chroma(
        &ref0.frame.v,
        ref0.frame.c_stride(),
        ref0.frame.coded_width / 2,
        ref0.frame.coded_height / 2,
        (mb_x * 8) as i32 * 8 + i32::from(mv0[0]),
        (mb_y * 8) as i32 * 8 + i32::from(mv0[1]),
        8,
        8,
        &mut pred_v0,
        8,
    );

    if slice_type == SliceType::B
        && let Some(&ref1_idx) = ref_l1.first()
        && let Some(ref1) = dpb.get(ref1_idx)
    {
        let mut pred_y1 = [0u8; 256];
        let mut pred_u1 = [0u8; 64];
        let mut pred_v1 = [0u8; 64];
        mc_luma(
            &ref1.frame.y,
            ref1.frame.y_stride(),
            ref1.frame.coded_width,
            ref1.frame.coded_height,
            px * 4,
            py * 4,
            16,
            16,
            &mut pred_y1,
            16,
        );
        mc_chroma(
            &ref1.frame.u,
            ref1.frame.c_stride(),
            ref1.frame.coded_width / 2,
            ref1.frame.coded_height / 2,
            (mb_x * 8) as i32 * 8,
            (mb_y * 8) as i32 * 8,
            8,
            8,
            &mut pred_u1,
            8,
        );
        mc_chroma(
            &ref1.frame.v,
            ref1.frame.c_stride(),
            ref1.frame.coded_width / 2,
            ref1.frame.coded_height / 2,
            (mb_x * 8) as i32 * 8,
            (mb_y * 8) as i32 * 8,
            8,
            8,
            &mut pred_v1,
            8,
        );
        let mut avg_y = [0u8; 256];
        let mut avg_u = [0u8; 64];
        let mut avg_v = [0u8; 64];
        avg_pred(&pred_y0, 16, &pred_y1, 16, 16, 16, &mut avg_y, 16);
        avg_pred(&pred_u0, 8, &pred_u1, 8, 8, 8, &mut avg_u, 8);
        avg_pred(&pred_v0, 8, &pred_v1, 8, 8, 8, &mut avg_v, 8);
        pred_y0 = avg_y;
        pred_u0 = avg_u;
        pred_v0 = avg_v;
    }

    let weighted_l0 = (slice_type == SliceType::P && pps.weighted_pred_flag).then_some((sh, 0));
    store_p_pred_planes(
        weighted_l0,
        (mb_x, mb_y),
        [0, 0, 16, 16],
        &pred_y0,
        &pred_u0,
        &pred_v0,
        frame,
    )?;

    for dy in 0..4 {
        for dx in 0..4 {
            let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
            state.nz_luma[idx] = 0;
            state.cbf_luma_ac[idx] = false;
            state.mv_l0[idx] = mv0;
            state.mvd_l0[idx] = [0, 0];
            state.ref_idx_l0[idx] = 0;
            state.ref_poc_l0[idx] = Some(ref0.poc);
            state.deblock_info[idx] = BlockDeblockInfo {
                is_intra: false,
                has_nz_coeff: false,
                ref_poc: [Some(ref0.poc), None],
                mv: [mv0, [0, 0]],
            };
        }
    }
    for dy in 0..2 {
        for dx in 0..2 {
            let bc = state.bc_idx(mb_x * 2 + dx, mb_y * 2 + dy);
            state.nz_cb[bc] = 0;
            state.nz_cr[bc] = 0;
            state.cbf_cb_ac[bc] = false;
            state.cbf_cr_ac[bc] = false;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_i_mb_cavlc(
    r: &mut BitReader<'_>,
    pps: &Pps,
    scaling: &ScalingLists,
    mb_x: usize,
    mb_y: usize,
    mb_type: u32,
    cur_qp: &mut u8,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_is_intra[mb_addr] = true;

    if mb_type == 25 {
        // I_PCM: byte-align then read 256 Y + 64 Cb + 64 Cr raw bytes.
        r.align_to_byte("pcm_alignment_zero_bit")?;
        let y_stride = frame.y_stride();
        let c_stride = frame.c_stride();
        for row in 0..16 {
            for col in 0..16 {
                frame.y[(mb_y * 16 + row) * y_stride + mb_x * 16 + col] =
                    r.read_bits(8, "pcm_sample_luma")? as u8;
            }
        }
        for row in 0..8 {
            for col in 0..8 {
                frame.u[(mb_y * 8 + row) * c_stride + mb_x * 8 + col] =
                    r.read_bits(8, "pcm_sample_chroma_u")? as u8;
            }
        }
        for row in 0..8 {
            for col in 0..8 {
                frame.v[(mb_y * 8 + row) * c_stride + mb_x * 8 + col] =
                    r.read_bits(8, "pcm_sample_chroma_v")? as u8;
            }
        }
        state.mb_qp[mb_addr] = 0;
        for dy in 0..4 {
            for dx in 0..4 {
                let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
                state.nz_luma[idx] = 16;
                state.deblock_info[idx].is_intra = true;
            }
        }
        return Ok(());
    }

    if mb_type > 25 {
        return Err(Error::InvalidValue {
            field: "i_mb_type",
            value: i64::from(mb_type),
            reason: "must be in 0..=25",
        });
    }

    let y_stride = frame.y_stride();

    if mb_type == 0 {
        // Intra_4x4 or Intra_8x8 (High profile).
        let use_8x8 = if pps.transform_8x8_mode_flag {
            r.read_bit("transform_size_8x8_flag")?
        } else {
            false
        };

        let mut modes_4x4 = [2u8; 16];
        let mut modes_8x8 = [2u8; 4];

        if use_8x8 {
            for (blk8, mode_slot) in modes_8x8.iter_mut().enumerate() {
                let bx = mb_x * 4 + (blk8 & 1) * 2;
                let by = mb_y * 4 + (blk8 >> 1) * 2;
                let pred = most_probable_mode(state, bx, by);
                let mode = if r.read_bit("prev_intra8x8_pred_mode_flag")? {
                    pred
                } else {
                    let rem = r.read_bits(3, "rem_intra8x8_pred_mode")? as u8;
                    if rem < pred { rem } else { rem + 1 }
                };
                *mode_slot = mode;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let idx = state.b4_idx(bx + dx, by + dy);
                        state.intra_4x4_mode[idx] = mode;
                    }
                }
            }
        } else {
            for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
                let bx = mb_x * 4 + usize::from(ox / 4);
                let by = mb_y * 4 + usize::from(oy / 4);
                let pred = most_probable_mode(state, bx, by);
                let mode = if r.read_bit("prev_intra4x4_pred_mode_flag")? {
                    pred
                } else {
                    let rem = r.read_bits(3, "rem_intra4x4_pred_mode")? as u8;
                    if rem < pred { rem } else { rem + 1 }
                };
                modes_4x4[blk_idx] = mode;
                let idx = state.b4_idx(bx, by);
                state.intra_4x4_mode[idx] = mode;
            }
        }

        let chroma_mode_u32 = r.read_ue("intra_chroma_pred_mode")?;
        let chroma_mode = u8::try_from(chroma_mode_u32)
            .ok()
            .and_then(IntraChromaMode::from_u8)
            .ok_or(Error::InvalidValue {
                field: "intra_chroma_pred_mode",
                value: i64::from(chroma_mode_u32),
                reason: "must be in 0..=3",
            })?;

        let cbp_code = r.read_ue("coded_block_pattern")? as usize;
        let cbp = *CBP_INTRA_420.get(cbp_code).ok_or(Error::InvalidValue {
            field: "coded_block_pattern",
            value: cbp_code as i64,
            reason: "must be in 0..=47",
        })?;
        let cbp_luma = cbp & 0x0F;
        let cbp_chroma = cbp >> 4;

        if cbp_luma != 0 || cbp_chroma != 0 {
            let qp_delta = r.read_se("mb_qp_delta")?;
            apply_qp_delta(cur_qp, qp_delta);
        }
        state.mb_qp[mb_addr] = *cur_qp;

        // Decode & reconstruct luma blocks.
        if use_8x8 {
            for (blk8, &mode_u8) in modes_8x8.iter().enumerate() {
                let ox = (blk8 & 1) * 8;
                let oy = (blk8 >> 1) * 8;
                let px = mb_x * 16 + ox;
                let py = mb_y * 16 + oy;
                let mode = Intra4x4Mode::from_u8(mode_u8).unwrap_or(Intra4x4Mode::Dc);
                let ref8 = gather_intra_8x8_ref(&frame.y, y_stride, frame.coded_width, px, py);
                let mut pred_blk = [0u8; 64];
                predict_8x8(mode, &ref8, &mut pred_blk, 8);
                for row in 0..8 {
                    frame.y[(py + row) * y_stride + px..(py + row) * y_stride + px + 8]
                        .copy_from_slice(&pred_blk[row * 8..row * 8 + 8]);
                }
                if (cbp_luma & (1 << blk8)) != 0 {
                    let mut coeffs8 = [0i32; 64];
                    for sub in 0..4usize {
                        let sub_bx = mb_x * 4 + (blk8 & 1) * 2 + (sub & 1);
                        let sub_by = mb_y * 4 + (blk8 >> 1) * 2 + (sub >> 1);
                        let nc = state.luma_nc(sub_bx, sub_by);
                        let mut sub_c = [0i32; 16];
                        let tc = decode_cavlc_block(r, nc, 16, &mut sub_c)?;
                        let idx = state.b4_idx(sub_bx, sub_by);
                        state.nz_luma[idx] = tc;
                        state.deblock_info[idx].has_nz_coeff = tc > 0;
                        for (k, &v) in sub_c.iter().enumerate() {
                            coeffs8[usize::from(ZIGZAG_8X8[k * 4 + sub])] = v;
                        }
                    }
                    let dq = dequant_8x8(&coeffs8, *cur_qp, &scaling.scaling_8x8[0]);
                    let res = inverse_8x8(&dq);
                    add_residual_8x8(&mut frame.y[py * y_stride + px..], y_stride, &res);
                }
            }
        } else {
            for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
                let px = mb_x * 16 + usize::from(ox);
                let py = mb_y * 16 + usize::from(oy);
                let bx = mb_x * 4 + usize::from(ox / 4);
                let by = mb_y * 4 + usize::from(oy / 4);
                let mode = Intra4x4Mode::from_u8(modes_4x4[blk_idx]).unwrap_or(Intra4x4Mode::Dc);
                let ref4 =
                    gather_intra_4x4_ref(&frame.y, y_stride, frame.coded_width, px, py, blk_idx);
                let mut pred_blk = [0u8; 16];
                predict_4x4(mode, &ref4, &mut pred_blk, 4);
                for row in 0..4 {
                    frame.y[(py + row) * y_stride + px..(py + row) * y_stride + px + 4]
                        .copy_from_slice(&pred_blk[row * 4..row * 4 + 4]);
                }
                let blk8 = blk_idx / 4;
                if (cbp_luma & (1 << blk8)) != 0 {
                    let nc = state.luma_nc(bx, by);
                    let mut scan_c = [0i32; 16];
                    let tc = decode_cavlc_block(r, nc, 16, &mut scan_c)?;
                    let idx = state.b4_idx(bx, by);
                    state.nz_luma[idx] = tc;
                    state.deblock_info[idx].has_nz_coeff = tc > 0;
                    if tc > 0 {
                        let mut raster = [0i32; 16];
                        for (k, &v) in scan_c.iter().enumerate() {
                            raster[usize::from(ZIGZAG_4X4[k])] = v;
                        }
                        let dq = dequant_4x4(&raster, *cur_qp, &scaling.scaling_4x4[0]);
                        let res = inverse_4x4(&dq);
                        add_residual_4x4(&mut frame.y[py * y_stride + px..], y_stride, &res);
                    }
                }
            }
        }

        // Chroma prediction & residual.
        reconstruct_intra_chroma_cavlc(
            r,
            pps,
            scaling,
            mb_x,
            mb_y,
            chroma_mode,
            cbp_chroma,
            *cur_qp,
            frame,
            state,
        )?;
    } else {
        // Intra_16x16 (mb_type 1..=24).
        let t = mb_type - 1;
        let pred_mode = Intra16x16Mode::from_u8((t % 4) as u8).unwrap_or(Intra16x16Mode::Dc);
        let cbp_chroma = ((t / 4) % 3) as u8;
        let cbp_luma = if t >= 12 { 15u8 } else { 0u8 };

        let chroma_mode_u32 = r.read_ue("intra_chroma_pred_mode")?;
        let chroma_mode = u8::try_from(chroma_mode_u32)
            .ok()
            .and_then(IntraChromaMode::from_u8)
            .ok_or(Error::InvalidValue {
                field: "intra_chroma_pred_mode",
                value: i64::from(chroma_mode_u32),
                reason: "must be in 0..=3",
            })?;
        let qp_delta = r.read_se("mb_qp_delta")?;
        apply_qp_delta(cur_qp, qp_delta);
        state.mb_qp[mb_addr] = *cur_qp;

        // Predict 16x16 luma.
        let ref16 = gather_intra_16x16_ref(&frame.y, y_stride, mb_x * 16, mb_y * 16);
        let mut pred16 = [0u8; 256];
        predict_16x16(pred_mode, &ref16, &mut pred16, 16);
        for row in 0..16 {
            let off = (mb_y * 16 + row) * y_stride + mb_x * 16;
            frame.y[off..off + 16].copy_from_slice(&pred16[row * 16..row * 16 + 16]);
        }

        // Decode 4x4 Luma DC Hadamard block.
        let nc_dc = state.luma_nc(mb_x * 4, mb_y * 4);
        let mut dc_scan = [0i32; 16];
        let _ = decode_cavlc_block(r, nc_dc, 16, &mut dc_scan)?;
        let mut dc_raster = [0i32; 16];
        for (k, &v) in dc_scan.iter().enumerate() {
            dc_raster[usize::from(ZIGZAG_4X4[k])] = v;
        }
        let dc_had = inverse_hadamard_4x4(&dc_raster);
        let dc_dq = dequant_luma_dc_4x4(&dc_had, *cur_qp, scaling.scaling_4x4[0][0]);

        // Decode 16 AC blocks and reconstruct.
        for &(ox, oy) in &BLOCK_4X4_XY {
            let px = mb_x * 16 + usize::from(ox);
            let py = mb_y * 16 + usize::from(oy);
            let bx = mb_x * 4 + usize::from(ox / 4);
            let by = mb_y * 4 + usize::from(oy / 4);
            let dc_pos = usize::from(oy / 4) * 4 + usize::from(ox / 4);
            let mut raster = [0i32; 16];
            let mut tc = 0u8;
            if cbp_luma != 0 {
                let nc = state.luma_nc(bx, by);
                let mut ac_scan = [0i32; 15];
                tc = decode_cavlc_block(r, nc, 15, &mut ac_scan)?;
                for (k, &v) in ac_scan.iter().enumerate() {
                    raster[usize::from(ZIGZAG_4X4[k + 1])] = v;
                }
            }
            let idx = state.b4_idx(bx, by);
            state.nz_luma[idx] = tc;
            state.deblock_info[idx].has_nz_coeff = tc > 0 || dc_dq[dc_pos] != 0;

            let mut dq = dequant_4x4(&raster, *cur_qp, &scaling.scaling_4x4[0]);
            dq[0] = dc_dq[dc_pos];
            let res = inverse_4x4(&dq);
            add_residual_4x4(&mut frame.y[py * y_stride + px..], y_stride, &res);
        }

        reconstruct_intra_chroma_cavlc(
            r,
            pps,
            scaling,
            mb_x,
            mb_y,
            chroma_mode,
            cbp_chroma,
            *cur_qp,
            frame,
            state,
        )?;
    }

    for dy in 0..4 {
        for dx in 0..4 {
            let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
            state.deblock_info[idx].is_intra = true;
            state.ref_idx_l0[idx] = -1;
            state.mv_l0[idx] = [0, 0];
        }
    }
    Ok(())
}

pub(crate) fn write_intra_chroma_pred(
    frame: &mut FrameBuf,
    mb_x: usize,
    mb_y: usize,
    chroma_mode: IntraChromaMode,
) {
    let c_stride = frame.c_stride();
    let cx = mb_x * 8;
    let cy = mb_y * 8;

    let ref_u = gather_intra_chroma_ref(&frame.u, c_stride, cx, cy);
    let mut pred_u = [0u8; 64];
    predict_chroma_8x8(chroma_mode, &ref_u, &mut pred_u, 8);
    for row in 0..8 {
        frame.u[(cy + row) * c_stride + cx..(cy + row) * c_stride + cx + 8]
            .copy_from_slice(&pred_u[row * 8..row * 8 + 8]);
    }

    let ref_v = gather_intra_chroma_ref(&frame.v, c_stride, cx, cy);
    let mut pred_v = [0u8; 64];
    predict_chroma_8x8(chroma_mode, &ref_v, &mut pred_v, 8);
    for row in 0..8 {
        frame.v[(cy + row) * c_stride + cx..(cy + row) * c_stride + cx + 8]
            .copy_from_slice(&pred_v[row * 8..row * 8 + 8]);
    }
}

#[allow(clippy::too_many_arguments)]
fn reconstruct_intra_chroma_cavlc(
    r: &mut BitReader<'_>,
    pps: &Pps,
    scaling: &ScalingLists,
    mb_x: usize,
    mb_y: usize,
    chroma_mode: IntraChromaMode,
    cbp_chroma: u8,
    luma_qp: u8,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    write_intra_chroma_pred(frame, mb_x, mb_y, chroma_mode);
    decode_chroma_residual_cavlc(
        r, pps, scaling, mb_x, mb_y, cbp_chroma, luma_qp, true, frame, state,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_chroma_from_coeffs(
    pps: &Pps,
    scaling: &ScalingLists,
    mb_x: usize,
    mb_y: usize,
    luma_qp: u8,
    is_intra: bool,
    dc_u: &[i32; 4],
    dc_v: &[i32; 4],
    ac_u: &[[i32; 16]; 4],
    ac_v: &[[i32; 16]; 4],
    tc_u: &[u8; 4],
    tc_v: &[u8; 4],
    frame: &mut FrameBuf,
    state: &mut PictureState,
) {
    let c_stride = frame.c_stride();
    let qp_cb = chroma_qp(luma_qp, pps.chroma_qp_index_offset);
    let qp_cr = chroma_qp(luma_qp, pps.second_chroma_qp_index_offset);
    let scale_cb = if is_intra {
        &scaling.scaling_4x4[1]
    } else {
        &scaling.scaling_4x4[4]
    };
    let scale_cr = if is_intra {
        &scaling.scaling_4x4[2]
    } else {
        &scaling.scaling_4x4[5]
    };
    let dc_u_dq = dequant_chroma_dc_2x2(&hadamard_2x2(dc_u), qp_cb, scale_cb[0]);
    let dc_v_dq = dequant_chroma_dc_2x2(&hadamard_2x2(dc_v), qp_cr, scale_cr[0]);

    for is_cr in [false, true] {
        let qp_c = if is_cr { qp_cr } else { qp_cb };
        let scale = if is_cr { scale_cr } else { scale_cb };
        let dc_dq = if is_cr { &dc_v_dq } else { &dc_u_dq };
        let ac_blocks = if is_cr { ac_v } else { ac_u };
        let tc_blocks = if is_cr { tc_v } else { tc_u };
        for (blk, &dc_val) in dc_dq.iter().enumerate() {
            let bx = mb_x * 2 + (blk & 1);
            let by = mb_y * 2 + (blk >> 1);
            let tc = tc_blocks[blk];
            let bc = state.bc_idx(bx, by);
            if is_cr {
                state.nz_cr[bc] = tc;
            } else {
                state.nz_cb[bc] = tc;
            }
            if tc > 0 || dc_val != 0 {
                let mut dq = dequant_4x4(&ac_blocks[blk], qp_c, scale);
                dq[0] = dc_val;
                let res = inverse_4x4(&dq);
                let px = bx * 4;
                let py = by * 4;
                let plane = if is_cr { &mut frame.v } else { &mut frame.u };
                add_residual_4x4(&mut plane[py * c_stride + px..], c_stride, &res);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_chroma_residual_cavlc(
    r: &mut BitReader<'_>,
    pps: &Pps,
    scaling: &ScalingLists,
    mb_x: usize,
    mb_y: usize,
    cbp_chroma: u8,
    luma_qp: u8,
    is_intra: bool,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    if cbp_chroma == 0 {
        return Ok(());
    }
    let mut dc_u = [0i32; 4];
    let mut dc_v = [0i32; 4];
    let _ = decode_cavlc_block(r, -1, 4, &mut dc_u)?;
    let _ = decode_cavlc_block(r, -1, 4, &mut dc_v)?;

    let mut ac_u = [[0i32; 16]; 4];
    let mut ac_v = [[0i32; 16]; 4];
    let mut tc_u = [0u8; 4];
    let mut tc_v = [0u8; 4];
    if cbp_chroma == 2 {
        for is_cr in [false, true] {
            for blk in 0..4usize {
                let bx = mb_x * 2 + (blk & 1);
                let by = mb_y * 2 + (blk >> 1);
                let nc = state.chroma_nc(is_cr, bx, by);
                let mut ac = [0i32; 15];
                let tc = decode_cavlc_block(r, nc, 15, &mut ac)?;
                let dst = if is_cr {
                    &mut ac_v[blk]
                } else {
                    &mut ac_u[blk]
                };
                for (k, &v) in ac.iter().enumerate() {
                    dst[usize::from(ZIGZAG_4X4[k + 1])] = v;
                }
                let bc = state.bc_idx(bx, by);
                if is_cr {
                    tc_v[blk] = tc;
                    state.nz_cr[bc] = tc;
                } else {
                    tc_u[blk] = tc;
                    state.nz_cb[bc] = tc;
                }
            }
        }
    }

    recon_chroma_from_coeffs(
        pps, scaling, mb_x, mb_y, luma_qp, is_intra, &dc_u, &dc_v, &ac_u, &ac_v, &tc_u, &tc_v,
        frame, state,
    );
    Ok(())
}

/// Apply explicit L0 weighting when enabled, or copy predicted partition samples into `frame`.
fn store_p_pred_planes(
    weighted_l0: Option<(&SliceHeader, u32)>,
    mb_xy: (usize, usize),
    rect: [usize; 4],
    pred_y: &[u8],
    pred_u: &[u8],
    pred_v: &[u8],
    frame: &mut FrameBuf,
) -> Result<()> {
    let (mb_x, mb_y) = mb_xy;
    let [ox, oy, pw, ph] = rect;
    let (cw, ch, cox, coy) = (pw / 2, ph / 2, ox / 2, oy / 2);
    let y_stride = frame.y_stride();
    let c_stride = frame.c_stride();
    if let Some((sh, ref_idx)) = weighted_l0 {
        let pwt = sh.pred_weight_table.as_ref().ok_or(Error::InvalidValue {
            field: "pred_weight_table",
            value: 0,
            reason: "missing weight table for weighted P slice",
        })?;
        let &(wy, wu, wv) = pwt.l0.get(ref_idx as usize).ok_or(Error::InvalidValue {
            field: "ref_idx_l0",
            value: i64::from(ref_idx),
            reason: "ref_idx_l0 out of range for pred_weight_table",
        })?;
        let y_off = (mb_y * 16 + oy) * y_stride + mb_x * 16 + ox;
        apply_uni_weight(
            pred_y,
            pw,
            pw,
            ph,
            pwt.luma_log2_wd,
            wy,
            &mut frame.y[y_off..],
            y_stride,
        );
        let c_off = (mb_y * 8 + coy) * c_stride + mb_x * 8 + cox;
        apply_uni_weight(
            pred_u,
            cw,
            cw,
            ch,
            pwt.chroma_log2_wd,
            wu,
            &mut frame.u[c_off..],
            c_stride,
        );
        apply_uni_weight(
            pred_v,
            cw,
            cw,
            ch,
            pwt.chroma_log2_wd,
            wv,
            &mut frame.v[c_off..],
            c_stride,
        );
    } else {
        for row in 0..ph {
            let off = (mb_y * 16 + oy + row) * y_stride + mb_x * 16 + ox;
            frame.y[off..off + pw].copy_from_slice(&pred_y[row * pw..row * pw + pw]);
        }
        for row in 0..ch {
            let off = (mb_y * 8 + coy + row) * c_stride + mb_x * 8 + cox;
            frame.u[off..off + cw].copy_from_slice(&pred_u[row * cw..row * cw + cw]);
            frame.v[off..off + cw].copy_from_slice(&pred_v[row * cw..row * cw + cw]);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mc_p_partition(
    pps: &Pps,
    sh: &SliceHeader,
    dpb: &Dpb,
    ref_l0: &[usize],
    ref_idx: u32,
    mv: [i16; 2],
    mb_x: usize,
    mb_y: usize,
    ox: usize,
    oy: usize,
    pw: usize,
    ph: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let dpb_idx = *ref_l0.get(ref_idx as usize).ok_or(Error::InvalidValue {
        field: "ref_idx_l0",
        value: i64::from(ref_idx),
        reason: "out of RefPicList0 bounds",
    })?;
    let ref_pic = dpb.get(dpb_idx).ok_or(Error::InvalidState {
        operation: "mc_p_partition",
        reason: "missing DPB reference",
    })?;
    if pw > 16 || ph > 16 {
        return Err(Error::InvalidState {
            operation: "mc_p_partition",
            reason: "partition dimensions exceed 16x16 macroblock",
        });
    }
    let mut py_buf = [0u8; 256];
    let py_slice = &mut py_buf[..pw * ph];
    mc_luma(
        &ref_pic.frame.y,
        ref_pic.frame.y_stride(),
        ref_pic.frame.coded_width,
        ref_pic.frame.coded_height,
        (mb_x * 16 + ox) as i32 * 4 + i32::from(mv[0]),
        (mb_y * 16 + oy) as i32 * 4 + i32::from(mv[1]),
        pw,
        ph,
        py_slice,
        pw,
    );

    let cw = pw / 2;
    let ch = ph / 2;
    let cox = ox / 2;
    let coy = oy / 2;
    let mut pu_buf = [0u8; 64];
    let mut pv_buf = [0u8; 64];
    let pu_slice = &mut pu_buf[..cw * ch];
    let pv_slice = &mut pv_buf[..cw * ch];
    mc_chroma(
        &ref_pic.frame.u,
        ref_pic.frame.c_stride(),
        ref_pic.frame.coded_width / 2,
        ref_pic.frame.coded_height / 2,
        (mb_x * 8 + cox) as i32 * 8 + i32::from(mv[0]),
        (mb_y * 8 + coy) as i32 * 8 + i32::from(mv[1]),
        cw,
        ch,
        pu_slice,
        cw,
    );
    mc_chroma(
        &ref_pic.frame.v,
        ref_pic.frame.c_stride(),
        ref_pic.frame.coded_width / 2,
        ref_pic.frame.coded_height / 2,
        (mb_x * 8 + cox) as i32 * 8 + i32::from(mv[0]),
        (mb_y * 8 + coy) as i32 * 8 + i32::from(mv[1]),
        cw,
        ch,
        pv_slice,
        cw,
    );

    let weighted_l0 = pps.weighted_pred_flag.then_some((sh, ref_idx));
    store_p_pred_planes(
        weighted_l0,
        (mb_x, mb_y),
        [ox, oy, pw, ph],
        py_slice,
        pu_slice,
        pv_slice,
        frame,
    )?;

    for dy in (oy / 4)..((oy + ph) / 4) {
        for dx in (ox / 4)..((ox + pw) / 4) {
            let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
            state.mv_l0[idx] = mv;
            state.ref_idx_l0[idx] = ref_idx as i8;
            state.ref_poc_l0[idx] = Some(ref_pic.poc);
            state.deblock_info[idx] = BlockDeblockInfo {
                is_intra: false,
                has_nz_coeff: false,
                ref_poc: [Some(ref_pic.poc), None],
                mv: [mv, [0, 0]],
            };
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_inter_residual_cavlc(
    r: &mut BitReader<'_>,
    pps: &Pps,
    scaling: &ScalingLists,
    mb_x: usize,
    mb_y: usize,
    cur_qp: &mut u8,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let cbp_code = r.read_ue("coded_block_pattern")? as usize;
    let cbp = *CBP_INTER_420.get(cbp_code).ok_or(Error::InvalidValue {
        field: "coded_block_pattern",
        value: cbp_code as i64,
        reason: "must be in 0..=47",
    })?;
    let cbp_luma = cbp & 0x0F;
    let cbp_chroma = cbp >> 4;

    if cbp_luma != 0 || cbp_chroma != 0 {
        let qp_delta = r.read_se("mb_qp_delta")?;
        apply_qp_delta(cur_qp, qp_delta);
    }
    state.mb_qp[mb_y * state.mb_w + mb_x] = *cur_qp;

    let y_stride = frame.y_stride();
    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let blk8 = blk_idx / 4;
        if (cbp_luma & (1 << blk8)) != 0 {
            let px = mb_x * 16 + usize::from(ox);
            let py = mb_y * 16 + usize::from(oy);
            let bx = mb_x * 4 + usize::from(ox / 4);
            let by = mb_y * 4 + usize::from(oy / 4);
            let nc = state.luma_nc(bx, by);
            let mut scan_c = [0i32; 16];
            let tc = decode_cavlc_block(r, nc, 16, &mut scan_c)?;
            let idx = state.b4_idx(bx, by);
            state.nz_luma[idx] = tc;
            state.deblock_info[idx].has_nz_coeff = tc > 0;
            if tc > 0 {
                let mut raster = [0i32; 16];
                for (k, &v) in scan_c.iter().enumerate() {
                    raster[usize::from(ZIGZAG_4X4[k])] = v;
                }
                let dq = dequant_4x4(&raster, *cur_qp, &scaling.scaling_4x4[3]);
                let res = inverse_4x4(&dq);
                add_residual_4x4(&mut frame.y[py * y_stride + px..], y_stride, &res);
            }
        }
    }

    decode_chroma_residual_cavlc(
        r, pps, scaling, mb_x, mb_y, cbp_chroma, *cur_qp, false, frame, state,
    )
}

#[allow(clippy::too_many_arguments)]
fn decode_p_mb_cavlc(
    r: &mut BitReader<'_>,
    pps: &Pps,
    sh: &SliceHeader,
    scaling: &ScalingLists,
    dpb: &Dpb,
    ref_l0: &[usize],
    mb_x: usize,
    mb_y: usize,
    mb_type: u32,
    cur_qp: &mut u8,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_is_intra[mb_addr] = false;

    // Determine partition layout (P_16x16 = 0, P_16x8 = 1, P_8x16 = 2, P_8x8 = 3/4).
    let parts: &[(usize, usize, usize, usize)] = match mb_type {
        0 => &[(0, 0, 16, 16)],
        1 => &[(0, 0, 16, 8), (0, 8, 16, 8)],
        2 => &[(0, 0, 8, 16), (8, 0, 8, 16)],
        3 | 4 => &[(0, 0, 8, 8), (8, 0, 8, 8), (0, 8, 8, 8), (8, 8, 8, 8)],
        _ => {
            return Err(Error::InvalidValue {
                field: "p_mb_type",
                value: i64::from(mb_type),
                reason: "must be in 0..=4",
            });
        }
    };

    let mut sub_mb_types = [0u8; 4];
    if mb_type == 3 || mb_type == 4 {
        for slot in &mut sub_mb_types {
            let sub = r.read_ue("sub_mb_type")?;
            if sub > 3 {
                return Err(Error::InvalidValue {
                    field: "sub_mb_type",
                    value: i64::from(sub),
                    reason: "must be in 0..=3",
                });
            }
            *slot = sub as u8;
        }
    }

    let mut ref_indices = [0u32; 4];
    if sh.num_ref_idx_l0_active > 1 && mb_type != 4 {
        for slot in ref_indices.iter_mut().take(parts.len()) {
            let r_idx = r.read_te(u32::from(sh.num_ref_idx_l0_active - 1), "ref_idx_l0")?;
            if r_idx >= u32::from(sh.num_ref_idx_l0_active) {
                return Err(Error::InvalidValue {
                    field: "ref_idx_l0",
                    value: i64::from(r_idx),
                    reason: "exceeds active reference list length",
                });
            }
            *slot = r_idx;
        }
    }
    for (p, &(ox, oy, pw, ph)) in parts.iter().enumerate() {
        for dy in (oy / 4)..((oy + ph) / 4) {
            for dx in (ox / 4)..((ox + pw) / 4) {
                let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
                state.ref_idx_l0[idx] = ref_indices[p] as i8;
            }
        }
    }

    for (p, &(ox, oy, pw, ph)) in parts.iter().enumerate() {
        let sub_parts: &[(usize, usize, usize, usize)] = if mb_type == 3 || mb_type == 4 {
            match sub_mb_types[p] {
                0 => &[(0, 0, 8, 8)],
                1 => &[(0, 0, 8, 4), (0, 4, 8, 4)],
                2 => &[(0, 0, 4, 8), (4, 0, 4, 8)],
                _ => &[(0, 0, 4, 4), (4, 0, 4, 4), (0, 4, 4, 4), (4, 4, 4, 4)],
            }
        } else {
            &[(0, 0, pw, ph)]
        };
        for &(sox, soy, spw, sph) in sub_parts {
            let (px, py) = (ox + sox, oy + soy);
            let (bx, by) = (mb_x * 4 + px / 4, mb_y * 4 + py / 4);
            let mvd_x = r.read_se("mvd_l0_x")? as i16;
            let mvd_y = r.read_se("mvd_l0_y")? as i16;
            let mvp = crate::cabac_mb::mvp_partition_list(
                state,
                &state.mv_l0,
                &state.ref_idx_l0,
                bx,
                by,
                spw / 4,
                ref_indices[p] as i8,
                mb_type,
                p,
                sh.first_mb_in_slice as usize,
            );
            let mv = [mvp[0].wrapping_add(mvd_x), mvp[1].wrapping_add(mvd_y)];
            mc_p_partition(
                pps,
                sh,
                dpb,
                ref_l0,
                ref_indices[p],
                mv,
                mb_x,
                mb_y,
                px,
                py,
                spw,
                sph,
                frame,
                state,
            )?;
        }
    }

    decode_inter_residual_cavlc(r, pps, scaling, mb_x, mb_y, cur_qp, frame, state)
}

#[allow(clippy::too_many_arguments)]
fn decode_b_mb_cavlc(
    r: &mut BitReader<'_>,
    pps: &Pps,
    sh: &SliceHeader,
    scaling: &ScalingLists,
    dpb: &Dpb,
    ref_l0: &[usize],
    ref_l1: &[usize],
    mb_x: usize,
    mb_y: usize,
    mb_type: u32,
    cur_qp: &mut u8,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    // B_Direct_16x16 (mb_type == 0) uses skip-like direct prediction + optional residual.
    if mb_type == 0 {
        decode_skip_mb(
            mb_y * state.mb_w + mb_x,
            pps,
            sh,
            dpb,
            ref_l0,
            ref_l1,
            *cur_qp,
            frame,
            state,
        )?;
        return decode_inter_residual_cavlc(r, pps, scaling, mb_x, mb_y, cur_qp, frame, state);
    }

    // B_L0_16x16 (1), B_L1_16x16 (2), B_Bi_16x16 (3): map cleanly onto L0/L1 MC + residual.
    let use_l0 = matches!(mb_type, 1 | 3);
    let use_l1 = matches!(mb_type, 2 | 3);
    if !use_l0 && !use_l1 {
        return Err(Error::Unsupported {
            feature: "b_mb_type",
            value: i64::from(mb_type),
            reason: "sub-partitioned B macroblock type not yet wired in CAVLC path",
        });
    }
    let ref0_i = if use_l0 && sh.num_ref_idx_l0_active > 1 {
        r.read_te(u32::from(sh.num_ref_idx_l0_active - 1), "ref_idx_l0")? as usize
    } else {
        0
    };
    let ref1_i = if use_l1 && sh.num_ref_idx_l1_active > 1 {
        r.read_te(u32::from(sh.num_ref_idx_l1_active - 1), "ref_idx_l1")? as usize
    } else {
        0
    };
    let mv0 = if use_l0 {
        let dx = r.read_se("mvd_l0_x")? as i16;
        let dy = r.read_se("mvd_l0_y")? as i16;
        let mvp = state.mvp_16x16(mb_x, mb_y, ref0_i as i8);
        [mvp[0].wrapping_add(dx), mvp[1].wrapping_add(dy)]
    } else {
        [0, 0]
    };
    let mv1 = if use_l1 {
        let dx = r.read_se("mvd_l1_x")? as i16;
        let dy = r.read_se("mvd_l1_y")? as i16;
        [dx, dy]
    } else {
        [0, 0]
    };

    let mut py0 = [0u8; 256];
    let mut pu0 = [0u8; 64];
    let mut pv0 = [0u8; 64];
    let mut py1 = [0u8; 256];
    let mut pu1 = [0u8; 64];
    let mut pv1 = [0u8; 64];

    if use_l0 {
        let dpb_idx = *ref_l0.get(ref0_i).ok_or(Error::InvalidValue {
            field: "ref_idx_l0",
            value: ref0_i as i64,
            reason: "out of RefPicList0 bounds",
        })?;
        let rp = dpb.get(dpb_idx).ok_or(Error::InvalidState {
            operation: "decode_b_mb",
            reason: "missing L0 reference",
        })?;
        mc_luma(
            &rp.frame.y,
            rp.frame.y_stride(),
            rp.frame.coded_width,
            rp.frame.coded_height,
            (mb_x * 16) as i32 * 4 + i32::from(mv0[0]),
            (mb_y * 16) as i32 * 4 + i32::from(mv0[1]),
            16,
            16,
            &mut py0,
            16,
        );
        mc_chroma(
            &rp.frame.u,
            rp.frame.c_stride(),
            rp.frame.coded_width / 2,
            rp.frame.coded_height / 2,
            (mb_x * 8) as i32 * 8 + i32::from(mv0[0]),
            (mb_y * 8) as i32 * 8 + i32::from(mv0[1]),
            8,
            8,
            &mut pu0,
            8,
        );
        mc_chroma(
            &rp.frame.v,
            rp.frame.c_stride(),
            rp.frame.coded_width / 2,
            rp.frame.coded_height / 2,
            (mb_x * 8) as i32 * 8 + i32::from(mv0[0]),
            (mb_y * 8) as i32 * 8 + i32::from(mv0[1]),
            8,
            8,
            &mut pv0,
            8,
        );
    }
    if use_l1 {
        let dpb_idx = *ref_l1.get(ref1_i).ok_or(Error::InvalidValue {
            field: "ref_idx_l1",
            value: ref1_i as i64,
            reason: "out of RefPicList1 bounds",
        })?;
        let rp = dpb.get(dpb_idx).ok_or(Error::InvalidState {
            operation: "decode_b_mb",
            reason: "missing L1 reference",
        })?;
        mc_luma(
            &rp.frame.y,
            rp.frame.y_stride(),
            rp.frame.coded_width,
            rp.frame.coded_height,
            (mb_x * 16) as i32 * 4 + i32::from(mv1[0]),
            (mb_y * 16) as i32 * 4 + i32::from(mv1[1]),
            16,
            16,
            &mut py1,
            16,
        );
        mc_chroma(
            &rp.frame.u,
            rp.frame.c_stride(),
            rp.frame.coded_width / 2,
            rp.frame.coded_height / 2,
            (mb_x * 8) as i32 * 8 + i32::from(mv1[0]),
            (mb_y * 8) as i32 * 8 + i32::from(mv1[1]),
            8,
            8,
            &mut pu1,
            8,
        );
        mc_chroma(
            &rp.frame.v,
            rp.frame.c_stride(),
            rp.frame.coded_width / 2,
            rp.frame.coded_height / 2,
            (mb_x * 8) as i32 * 8 + i32::from(mv1[0]),
            (mb_y * 8) as i32 * 8 + i32::from(mv1[1]),
            8,
            8,
            &mut pv1,
            8,
        );
    }

    let (fy, fu, fv) = match (use_l0, use_l1) {
        (true, true) => {
            let mut ay = [0u8; 256];
            let mut au = [0u8; 64];
            let mut av = [0u8; 64];
            avg_pred(&py0, 16, &py1, 16, 16, 16, &mut ay, 16);
            avg_pred(&pu0, 8, &pu1, 8, 8, 8, &mut au, 8);
            avg_pred(&pv0, 8, &pv1, 8, 8, 8, &mut av, 8);
            (ay, au, av)
        }
        (true, false) => (py0, pu0, pv0),
        _ => (py1, pu1, pv1),
    };

    let y_stride = frame.y_stride();
    let c_stride = frame.c_stride();
    for row in 0..16 {
        let off = (mb_y * 16 + row) * y_stride + mb_x * 16;
        frame.y[off..off + 16].copy_from_slice(&fy[row * 16..row * 16 + 16]);
    }
    for row in 0..8 {
        let off = (mb_y * 8 + row) * c_stride + mb_x * 8;
        frame.u[off..off + 8].copy_from_slice(&fu[row * 8..row * 8 + 8]);
        frame.v[off..off + 8].copy_from_slice(&fv[row * 8..row * 8 + 8]);
    }

    decode_inter_residual_cavlc(r, pps, scaling, mb_x, mb_y, cur_qp, frame, state)
}

/// Apply ITU-T H.264 Clause 8.7 in-loop deblocking across the decoded picture.
pub fn deblock_picture(frame: &mut FrameBuf, state: &PictureState, pps: &Pps, sh: &SliceHeader) {
    if sh.disable_deblocking_filter_idc == 1 {
        return;
    }
    let y_stride = frame.y_stride();
    let c_stride = frame.c_stride();
    let alpha = sh.slice_alpha_c0_offset;
    let beta = sh.slice_beta_offset;

    for mb_y in 0..state.mb_h {
        for mb_x in 0..state.mb_w {
            let mb_addr = mb_y * state.mb_w + mb_x;
            let qp_q = state.mb_qp[mb_addr];

            // Vertical edges (x = 0, 4, 8, 12 inside MB).
            for ex in 0..4usize {
                let bx = mb_x * 4 + ex;
                if bx == 0 || ((ex & 1) != 0 && state.mb_transform_8x8[mb_addr]) {
                    continue;
                }
                let is_mb_edge = ex == 0;
                let qp_p = if is_mb_edge {
                    state.mb_qp[mb_y * state.mb_w + (mb_x - 1)]
                } else {
                    qp_q
                };
                let qp_av = (qp_p + qp_q + 1) >> 1;
                let deblock_chroma = (ex & 1) == 0;
                let qp_cb = if deblock_chroma {
                    (chroma_qp(qp_p, pps.chroma_qp_index_offset)
                        + chroma_qp(qp_q, pps.chroma_qp_index_offset)
                        + 1)
                        >> 1
                } else {
                    0
                };
                let qp_cr = if deblock_chroma {
                    (chroma_qp(qp_p, pps.second_chroma_qp_index_offset)
                        + chroma_qp(qp_q, pps.second_chroma_qp_index_offset)
                        + 1)
                        >> 1
                } else {
                    0
                };
                for ey in 0..4usize {
                    let by = mb_y * 4 + ey;
                    let p_info = &state.deblock_info[state.b4_idx(bx - 1, by)];
                    let q_info = &state.deblock_info[state.b4_idx(bx, by)];
                    let bs = compute_bs(p_info, q_info, is_mb_edge);
                    deblock_luma_edge_v(
                        &mut frame.y,
                        y_stride,
                        bx * 4,
                        by * 4,
                        bs,
                        qp_av,
                        alpha,
                        beta,
                    );
                    if deblock_chroma {
                        deblock_chroma_edge_v(
                            &mut frame.u,
                            c_stride,
                            bx * 2,
                            by * 2,
                            bs,
                            qp_cb,
                            alpha,
                            beta,
                        );
                        deblock_chroma_edge_v(
                            &mut frame.v,
                            c_stride,
                            bx * 2,
                            by * 2,
                            bs,
                            qp_cr,
                            alpha,
                            beta,
                        );
                    }
                }
            }

            // Horizontal edges (y = 0, 4, 8, 12 inside MB).
            for ey in 0..4usize {
                let by = mb_y * 4 + ey;
                if by == 0 || ((ey & 1) != 0 && state.mb_transform_8x8[mb_addr]) {
                    continue;
                }
                let is_mb_edge = ey == 0;
                let qp_p = if is_mb_edge {
                    state.mb_qp[(mb_y - 1) * state.mb_w + mb_x]
                } else {
                    qp_q
                };
                let qp_av = (qp_p + qp_q + 1) >> 1;
                let deblock_chroma = (ey & 1) == 0;
                let qp_cb = if deblock_chroma {
                    (chroma_qp(qp_p, pps.chroma_qp_index_offset)
                        + chroma_qp(qp_q, pps.chroma_qp_index_offset)
                        + 1)
                        >> 1
                } else {
                    0
                };
                let qp_cr = if deblock_chroma {
                    (chroma_qp(qp_p, pps.second_chroma_qp_index_offset)
                        + chroma_qp(qp_q, pps.second_chroma_qp_index_offset)
                        + 1)
                        >> 1
                } else {
                    0
                };
                for ex in 0..4usize {
                    let bx = mb_x * 4 + ex;
                    let p_info = &state.deblock_info[state.b4_idx(bx, by - 1)];
                    let q_info = &state.deblock_info[state.b4_idx(bx, by)];
                    let bs = compute_bs(p_info, q_info, is_mb_edge);
                    deblock_luma_edge_h(
                        &mut frame.y,
                        y_stride,
                        bx * 4,
                        by * 4,
                        bs,
                        qp_av,
                        alpha,
                        beta,
                    );
                    if deblock_chroma {
                        deblock_chroma_edge_h(
                            &mut frame.u,
                            c_stride,
                            bx * 2,
                            by * 2,
                            bs,
                            qp_cb,
                            alpha,
                            beta,
                        );
                        deblock_chroma_edge_h(
                            &mut frame.v,
                            c_stride,
                            bx * 2,
                            by * 2,
                            bs,
                            qp_cr,
                            alpha,
                            beta,
                        );
                    }
                }
            }
        }
    }
}

pub(crate) fn most_probable_mode(state: &PictureState, bx: usize, by: usize) -> u8 {
    if bx == 0 || by == 0 {
        return 2; // DC
    }
    let left = state.intra_4x4_mode[state.b4_idx(bx - 1, by)];
    let top = state.intra_4x4_mode[state.b4_idx(bx, by - 1)];
    left.min(top)
}

pub(crate) fn gather_intra_4x4_ref(
    y: &[u8],
    stride: usize,
    width: usize,
    px: usize,
    py: usize,
    blk_idx: usize,
) -> Intra4x4Ref {
    let has_top = py > 0;
    let has_left = px > 0;
    let mut top = [128u8; 8];
    let mut left = [128u8; 4];

    if has_top {
        let tr_avail = px + 4 < width && !matches!(blk_idx, 3 | 7 | 11 | 13 | 15);
        for (i, slot) in top.iter_mut().take(4).enumerate() {
            *slot = y[(py - 1) * stride + px + i];
        }
        if tr_avail {
            for i in 0..4 {
                top[4 + i] = y[(py - 1) * stride + px + 4 + i];
            }
        } else {
            let edge = top[3];
            top[4..8].fill(edge);
        }
    }
    if has_left {
        for (i, slot) in left.iter_mut().enumerate() {
            *slot = y[(py + i) * stride + px - 1];
        }
    }
    let top_left = if has_top && has_left {
        y[(py - 1) * stride + px - 1]
    } else {
        128
    };
    Intra4x4Ref {
        top,
        left,
        top_left,
        has_top,
        has_left,
    }
}

pub(crate) fn gather_intra_8x8_ref(
    y: &[u8],
    stride: usize,
    width: usize,
    px: usize,
    py: usize,
) -> Intra8x8Ref {
    let has_top = py > 0;
    let has_left = px > 0;
    let has_top_left = has_top && has_left;
    let mut top = [128u8; 16];
    let mut left = [128u8; 8];
    if has_top {
        for (i, slot) in top.iter_mut().take(8).enumerate() {
            *slot = y[(py - 1) * stride + px + i];
        }
        let tr_avail = px + 8 < width && !((px & 15) == 8 && (py & 15) == 8);
        if tr_avail {
            for i in 0..8 {
                top[8 + i] = y[(py - 1) * stride + px + 8 + i];
            }
        } else {
            let edge = top[7];
            top[8..16].fill(edge);
        }
    }
    if has_left {
        for (i, slot) in left.iter_mut().enumerate() {
            *slot = y[(py + i) * stride + px - 1];
        }
    }
    let top_left = if has_top_left {
        y[(py - 1) * stride + px - 1]
    } else {
        128
    };
    Intra8x8Ref {
        top,
        left,
        top_left,
        has_top,
        has_left,
        has_top_left,
    }
}

pub(crate) fn gather_intra_16x16_ref(
    y: &[u8],
    stride: usize,
    px: usize,
    py: usize,
) -> Intra16x16Ref {
    let has_top = py > 0;
    let has_left = px > 0;
    let mut top = [128u8; 16];
    let mut left = [128u8; 16];
    if has_top {
        top.copy_from_slice(&y[(py - 1) * stride + px..(py - 1) * stride + px + 16]);
    }
    if has_left {
        for (i, slot) in left.iter_mut().enumerate() {
            *slot = y[(py + i) * stride + px - 1];
        }
    }
    let top_left = if has_top && has_left {
        y[(py - 1) * stride + px - 1]
    } else {
        128
    };
    Intra16x16Ref {
        top,
        left,
        top_left,
        has_top,
        has_left,
    }
}

pub(crate) fn gather_intra_chroma_ref(
    c: &[u8],
    stride: usize,
    cx: usize,
    cy: usize,
) -> IntraChromaRef {
    let has_top = cy > 0;
    let has_left = cx > 0;
    let mut top = [128u8; 8];
    let mut left = [128u8; 8];
    if has_top {
        top.copy_from_slice(&c[(cy - 1) * stride + cx..(cy - 1) * stride + cx + 8]);
    }
    if has_left {
        for (i, slot) in left.iter_mut().enumerate() {
            *slot = c[(cy + i) * stride + cx - 1];
        }
    }
    let top_left = if has_top && has_left {
        c[(cy - 1) * stride + cx - 1]
    } else {
        128
    };
    IntraChromaRef {
        top,
        left,
        top_left,
        has_top,
        has_left,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use h264r_common::bits::BitWriter;
    use h264r_common::frame::ColorFacts;
    use h264r_common::params::sps::CropRect;

    use crate::dpb::{DpbPicture, RefStatus};

    #[test]
    fn cavlc_p_8x8_sub_partitions_decode_mvds_and_reconstruct() {
        let sps = Sps {
            profile_idc: 66,
            constraint_flags: 0xC0,
            level_idc: 20,
            id: 0,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 2,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 1,
            gaps_in_frame_num_allowed: false,
            width_in_mbs: 1,
            height_in_mbs: 1,
            direct_8x8_inference_flag: true,
            crop: CropRect::default(),
            scaling_matrix_present: false,
            scaling_lists: ScalingLists::flat(),
            vui: None,
        };
        let pps = Pps {
            id: 0,
            sps_id: 0,
            entropy_coding_mode_flag: false,
            pic_order_present_flag: false,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_pred_flag: false,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            deblocking_filter_control_present_flag: false,
            constrained_intra_pred_flag: false,
            redundant_pic_cnt_present_flag: false,
            transform_8x8_mode_flag: false,
            second_chroma_qp_index_offset: 0,
            scaling_lists: None,
        };

        let mut ref_frame = FrameBuf::new(16, 16, ColorFacts::UNSPECIFIED, 0).unwrap();
        for r in 0..16usize {
            for c in 0..16usize {
                ref_frame.y[r * 16 + c] = (r * 16 + c) as u8;
            }
        }
        ref_frame.u.fill(128);
        ref_frame.v.fill(128);

        let idr_sh = SliceHeader {
            first_mb_in_slice: 0,
            slice_type: SliceType::I,
            pps_id: 0,
            frame_num: 0,
            is_idr: true,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0, 0],
            direct_spatial_mv_pred_flag: false,
            num_ref_idx_l0_active: 1,
            num_ref_idx_l1_active: 1,
            ref_pic_list_mod_l0: Vec::new(),
            ref_pic_list_mod_l1: Vec::new(),
            pred_weight_table: None,
            no_output_of_prior_pics_flag: false,
            long_term_reference_flag: false,
            mmco_ops: Vec::new(),
            cabac_init_idc: 0,
            slice_qp_y: 26,
            disable_deblocking_filter_idc: 1,
            slice_alpha_c0_offset: 0,
            slice_beta_offset: 0,
            nal_ref_idc: 3,
        };
        let mut dpb = Dpb::new();
        dpb.insert_picture(
            &sps,
            &idr_sh,
            DpbPicture {
                frame: ref_frame.clone(),
                poc: 0,
                frame_num: 0,
                frame_num_wrap: 0,
                ref_status: RefStatus::ShortTerm,
                needed_for_output: false,
                mv_l0: vec![[0, 0]; 16],
                ref_idx_l0: vec![-1; 16],
                ref_poc_l0: vec![None; 16],
                mv_l1: vec![[0, 0]; 16],
                ref_idx_l1: vec![-1; 16],
                ref_poc_l1: vec![None; 16],
            },
        )
        .unwrap();

        let p_sh = SliceHeader {
            slice_type: SliceType::P,
            frame_num: 1,
            is_idr: false,
            ..idr_sh
        };
        let ref_l0 = dpb.build_ref_list_l0(&sps, &p_sh, 2);

        // Encode 1 MB: mb_skip_run=0, mb_type=3 (P_8x8), sub_mb_types=[0, 1, 2, 3] (8x8, 8x4, 4x8, 4x4).
        let mvds: &[(i32, i32)] = &[
            (4, 0),   // part 0 (8x8): mvp=(0,0) -> mv=(4,0)
            (4, 4),   // part 1 sub 0 (8x4): mvp=(4,0) -> mv=(8,4)
            (0, 4),   // part 1 sub 1 (8x4): mvp=(4,0) -> mv=(4,4)
            (-4, 8),  // part 2 sub 0 (4x8): mvp=(4,0) -> mv=(0,8)
            (4, -4),  // part 2 sub 1 (4x8): mvp=(4,4) -> mv=(8,0)
            (-4, 0),  // part 3 sub 0 (4x4): mvp=(4,4) -> mv=(0,4)
            (0, 4),   // part 3 sub 1 (4x4): mvp=(4,4) -> mv=(4,8)
            (-4, -4), // part 3 sub 2 (4x4): mvp=(4,4) -> mv=(0,0)
            (4, -4),  // part 3 sub 3 (4x4): mvp=(0,4) -> mv=(4,0)
        ];
        let mut bw = BitWriter::new();
        bw.write_ue(0); // mb_skip_run = 0
        bw.write_ue(3); // mb_type = P_8x8
        for sub in [0u32, 1, 2, 3] {
            bw.write_ue(sub);
        }
        for &(dx, dy) in mvds {
            bw.write_se(dx);
            bw.write_se(dy);
        }
        bw.write_ue(0); // coded_block_pattern = 0
        bw.write_rbsp_trailing_bits();
        let bytes = bw.into_bytes();

        let mut frame = FrameBuf::new(16, 16, ColorFacts::UNSPECIFIED, 1).unwrap();
        let mut state = PictureState::new(1, 1, 26);
        let mut r = BitReader::new(&bytes);
        decode_cavlc_slice(
            &mut r,
            &sps,
            &pps,
            &p_sh,
            &dpb,
            &ref_l0,
            &[],
            &mut frame,
            &mut state,
        )
        .unwrap();
        assert!(
            !r.more_rbsp_data(),
            "all 9 sub-partition MVDs and CBP must be consumed cleanly"
        );

        let expected_mvs: [[i16; 2]; 16] = [
            // row 0: part 0 (8x8), part 1 sub 0 (8x4)
            [4, 0],
            [4, 0],
            [8, 4],
            [8, 4],
            // row 1: part 0 (8x8), part 1 sub 1 (8x4)
            [4, 0],
            [4, 0],
            [4, 4],
            [4, 4],
            // row 2: part 2 sub 0 (4x8), part 2 sub 1 (4x8), part 3 sub 0/1 (4x4)
            [0, 8],
            [8, 0],
            [0, 4],
            [4, 8],
            // row 3: part 2 sub 0 (4x8), part 2 sub 1 (4x8), part 3 sub 2/3 (4x4)
            [0, 8],
            [8, 0],
            [0, 0],
            [4, 0],
        ];
        assert_eq!(state.mv_l0, expected_mvs);

        for y in 0..16usize {
            for x in 0..16usize {
                let mv = expected_mvs[(y / 4) * 4 + (x / 4)];
                let rx = (x as i32 + i32::from(mv[0]) / 4).clamp(0, 15) as usize;
                let ry = (y as i32 + i32::from(mv[1]) / 4).clamp(0, 15) as usize;
                assert_eq!(
                    frame.y[y * 16 + x],
                    ref_frame.y[ry * 16 + rx],
                    "luma mismatch at ({x}, {y}) with mv={mv:?}"
                );
            }
        }
    }

    #[test]
    fn p_slice_weighted_pred_applies_to_p_16x16_and_p_skip() {
        use h264r_common::inter::WeightParam;

        use crate::slice::PredWeightTable;

        let sps = Sps {
            profile_idc: 77,
            constraint_flags: 0x40,
            level_idc: 20,
            id: 0,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 2,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 1,
            gaps_in_frame_num_allowed: false,
            width_in_mbs: 2,
            height_in_mbs: 1,
            direct_8x8_inference_flag: true,
            crop: CropRect::default(),
            scaling_matrix_present: false,
            scaling_lists: ScalingLists::flat(),
            vui: None,
        };
        let pps = Pps {
            id: 0,
            sps_id: 0,
            entropy_coding_mode_flag: false,
            pic_order_present_flag: false,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_pred_flag: true,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            deblocking_filter_control_present_flag: false,
            constrained_intra_pred_flag: false,
            redundant_pic_cnt_present_flag: false,
            transform_8x8_mode_flag: false,
            second_chroma_qp_index_offset: 0,
            scaling_lists: None,
        };

        let mut ref_frame = FrameBuf::new(32, 16, ColorFacts::UNSPECIFIED, 0).unwrap();
        for r in 0..16usize {
            for c in 0..32usize {
                ref_frame.y[r * 32 + c] = ((r * 7 + c * 5 + 20) % 200) as u8;
            }
        }
        for r in 0..8usize {
            for c in 0..16usize {
                ref_frame.u[r * 16 + c] = ((r * 9 + c * 6 + 40) % 180) as u8;
                ref_frame.v[r * 16 + c] = ((r * 5 + c * 11 + 30) % 180) as u8;
            }
        }

        let idr_sh = SliceHeader {
            first_mb_in_slice: 0,
            slice_type: SliceType::I,
            pps_id: 0,
            frame_num: 0,
            is_idr: true,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0, 0],
            direct_spatial_mv_pred_flag: false,
            num_ref_idx_l0_active: 1,
            num_ref_idx_l1_active: 1,
            ref_pic_list_mod_l0: Vec::new(),
            ref_pic_list_mod_l1: Vec::new(),
            pred_weight_table: None,
            no_output_of_prior_pics_flag: false,
            long_term_reference_flag: false,
            mmco_ops: Vec::new(),
            cabac_init_idc: 0,
            slice_qp_y: 26,
            disable_deblocking_filter_idc: 1,
            slice_alpha_c0_offset: 0,
            slice_beta_offset: 0,
            nal_ref_idc: 3,
        };
        let mut dpb = Dpb::new();
        dpb.insert_picture(
            &sps,
            &idr_sh,
            DpbPicture {
                frame: ref_frame.clone(),
                poc: 0,
                frame_num: 0,
                frame_num_wrap: 0,
                ref_status: RefStatus::ShortTerm,
                needed_for_output: false,
                mv_l0: vec![[0, 0]; 32],
                ref_idx_l0: vec![-1; 32],
                ref_poc_l0: vec![None; 32],
                mv_l1: vec![[0, 0]; 32],
                ref_idx_l1: vec![-1; 32],
                ref_poc_l1: vec![None; 32],
            },
        )
        .unwrap();

        let wy = WeightParam {
            weight: 48,
            offset: 10,
        };
        let wu = WeightParam {
            weight: 20,
            offset: -5,
        };
        let wv = WeightParam {
            weight: 12,
            offset: 7,
        };
        let p_sh = SliceHeader {
            slice_type: SliceType::P,
            frame_num: 1,
            is_idr: false,
            pred_weight_table: Some(PredWeightTable {
                luma_log2_wd: 5,
                chroma_log2_wd: 4,
                l0: vec![(wy, wu, wv)],
                l1: Vec::new(),
            }),
            ..idr_sh
        };
        let ref_l0 = dpb.build_ref_list_l0(&sps, &p_sh, 2);

        // MB 0: P_L0_16x16 with mvd=(0,0) and cbp=0; MB 1: P_Skip.
        let mut bw = BitWriter::new();
        bw.write_ue(0); // mb_skip_run = 0
        bw.write_ue(0); // mb_type = P_L0_16x16
        bw.write_se(0); // mvd_l0_x = 0
        bw.write_se(0); // mvd_l0_y = 0
        bw.write_ue(0); // coded_block_pattern = 0
        bw.write_ue(1); // mb_skip_run = 1 (MB 1 is P_Skip)
        bw.write_rbsp_trailing_bits();
        let bytes = bw.into_bytes();

        let mut frame = FrameBuf::new(32, 16, ColorFacts::UNSPECIFIED, 1).unwrap();
        let mut state = PictureState::new(2, 1, 26);
        let mut r = BitReader::new(&bytes);
        decode_cavlc_slice(
            &mut r,
            &sps,
            &pps,
            &p_sh,
            &dpb,
            &ref_l0,
            &[],
            &mut frame,
            &mut state,
        )
        .unwrap();

        let mut exp_y = vec![0u8; 32 * 16];
        let mut exp_u = vec![0u8; 16 * 8];
        let mut exp_v = vec![0u8; 16 * 8];
        apply_uni_weight(&ref_frame.y, 32, 32, 16, 5, wy, &mut exp_y, 32);
        apply_uni_weight(&ref_frame.u, 16, 16, 8, 4, wu, &mut exp_u, 16);
        apply_uni_weight(&ref_frame.v, 16, 16, 8, 4, wv, &mut exp_v, 16);
        assert_eq!(frame.y, exp_y, "weighted P luma mismatch");
        assert_eq!(frame.u, exp_u, "weighted P Cb mismatch");
        assert_eq!(frame.v, exp_v, "weighted P Cr mismatch");
    }
}
