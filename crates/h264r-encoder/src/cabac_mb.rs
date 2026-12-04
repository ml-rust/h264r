//! CABAC macroblock syntax encoding for I, P, and B slices (ITU-T H.264 Clause 7.3.5 / 9.3).

use h264r_common::bits::BitWriter;
use h264r_common::frame::FrameBuf;
use h264r_common::nal::{NalHeader, NalUnit, NalUnitType};
use h264r_common::params::{Pps, Sps};
use h264r_common::tables::cabac::{LAST_8X8_CTX, SIG_8X8_CTX};
use h264r_common::tables::scan::{BLOCK_4X4_XY, ZIGZAG_8X8, chroma_qp};

use crate::cabac_write::CabacEncoder;
use crate::cost::{lambda_motion, satd_16x16};
use crate::encoder::{
    EncState, compute_deterministic_mvs, write_i_slice_header, write_p_slice_header,
};
use crate::intra4x4::{Intra4x4Prep, intra_4x4_mpm, prepare_intra_4x4_mb, recon_intra_4x4_mb};
use crate::intra8x8::{Intra8x8Prep, intra_8x8_mpm, prepare_intra_8x8_mb, recon_intra_8x8_mb};
use crate::mb::{
    ChromaQuant, InterPPrep, Intra16x16Prep, deblock_recon, prepare_intra_16x16_mb, prepare_p_mb,
    recon_chroma_blocks, recon_intra_16x16_luma, recon_p_16x16_luma, recon_p_skip_mb, zigzag_scan,
};
use crate::me::mv_cost;

/// Slice syntax table used to select CABAC `mb_type` contexts and mode biases.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CabacSliceKind {
    I,
    P,
    B,
}

/// Prepared intra macroblock candidates and biased SATD costs for one macroblock.
pub(crate) struct IntraCandidates {
    i16x16: Intra16x16Prep,
    i4x4: Intra4x4Prep,
    i8x8: Option<Intra8x8Prep>,
    i16_cost: u32,
    i4_cost: u32,
    i8_cost: u32,
}

impl IntraCandidates {
    /// Prepare intra candidates and apply slice-specific `mb_type` overhead biases.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        src: &FrameBuf,
        recon: &FrameBuf,
        state: &EncState,
        pps: &Pps,
        mb_x: usize,
        mb_y: usize,
        qp: u8,
        qp_c: u8,
        slice_kind: CabacSliceKind,
    ) -> Self {
        let i16x16 = prepare_intra_16x16_mb(src, recon, mb_x, mb_y, qp, qp_c);
        let i4x4 = prepare_intra_4x4_mb(src, recon, state, mb_x, mb_y, qp);
        let i8x8 = pps
            .transform_8x8_mode_flag
            .then(|| prepare_intra_8x8_mb(src, recon, state, mb_x, mb_y, qp));
        // Bias intra modes in P/B slices by approximate `mb_type` header bit overhead.
        let (i16_pen, inxn_pen) = match slice_kind {
            CabacSliceKind::I => (0, 0),
            CabacSliceKind::P | CabacSliceKind::B => {
                let lambda = lambda_motion(qp);
                (lambda.saturating_mul(6), lambda.saturating_mul(4))
            }
        };
        let i16_cost = i16x16.luma_satd.saturating_add(i16_pen);
        let i4_cost = i4x4.total_cost.saturating_add(inxn_pen);
        let i8_cost = i8x8
            .as_ref()
            .map_or(u32::MAX, |p8| p8.total_cost.saturating_add(inxn_pen));
        Self {
            i16x16,
            i4x4,
            i8x8,
            i16_cost,
            i4_cost,
            i8_cost,
        }
    }

    /// Return the lowest biased cost among all prepared intra modes.
    pub(crate) fn best_cost(&self) -> u32 {
        self.i16_cost.min(self.i4_cost).min(self.i8_cost)
    }
}

/// Encode and reconstruct the lowest-cost intra candidate in `cand`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_best_intra_mb_cabac(
    cabac: &mut CabacEncoder,
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp: u8,
    qp_c: u8,
    pps: &Pps,
    slice_kind: CabacSliceKind,
    cand: &IntraCandidates,
) {
    if let Some(ref p8) = cand.i8x8
        && cand.i8_cost <= cand.i4_cost
        && cand.i8_cost < cand.i16_cost
    {
        encode_i8x8_mb_cabac(
            cabac,
            recon,
            state,
            mb_x,
            mb_y,
            qp_c,
            slice_kind,
            p8,
            &cand.i16x16,
        );
    } else if cand.i4_cost < cand.i16_cost {
        encode_i4x4_mb_cabac(
            cabac,
            recon,
            state,
            mb_x,
            mb_y,
            qp_c,
            pps,
            slice_kind,
            &cand.i4x4,
            &cand.i16x16,
        );
    } else {
        encode_i16x16_mb_cabac(
            cabac,
            recon,
            state,
            mb_x,
            mb_y,
            qp,
            qp_c,
            slice_kind,
            &cand.i16x16,
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockCat {
    LumaDc16x16 = 0,
    LumaAc16x16 = 1,
    Luma4x4 = 2,
    ChromaDc = 3,
    ChromaAc = 4,
    Luma8x8 = 5,
}

/// Encode an IDR I-slice using CABAC (`Intra_4x4` and `Intra_16x16` SATD/RD mode selection).
pub(crate) fn encode_i_slice_cabac(
    src: &FrameBuf,
    recon: &mut FrameBuf,
    sps: &Sps,
    pps: &Pps,
    idr_pic_id: u32,
    qp: u8,
) -> Vec<u8> {
    let mb_w = sps.width_in_mbs as usize;
    let mb_h = sps.height_in_mbs as usize;
    let total_mbs = mb_w * mb_h;
    let mut state = EncState::new(mb_w, mb_h);
    let mut w = BitWriter::with_capacity(total_mbs * 32);

    write_i_slice_header(&mut w, sps, pps, idr_pic_id, qp);
    w.align_to_byte_ones();

    let mut cabac = CabacEncoder::new(2, 0, qp);
    let qp_c = chroma_qp(qp, 0);
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let mb_idx = mb_y * mb_w + mb_x;
            let cand = IntraCandidates::prepare(
                src,
                recon,
                &state,
                pps,
                mb_x,
                mb_y,
                qp,
                qp_c,
                CabacSliceKind::I,
            );
            encode_best_intra_mb_cabac(
                &mut cabac,
                recon,
                &mut state,
                mb_x,
                mb_y,
                qp,
                qp_c,
                pps,
                CabacSliceKind::I,
                &cand,
            );
            cabac.encode_terminate(u8::from(mb_idx + 1 == total_mbs));
        }
    }

    w.write_bytes(&cabac.into_bytes());
    deblock_recon(recon, &state, pps, qp);

    NalUnit {
        header: NalHeader {
            nal_ref_idc: 3,
            nal_unit_type: NalUnitType::SliceIdr,
        },
        rbsp: w.into_bytes(),
    }
    .to_raw_bytes()
}

/// Encode a non-IDR P-slice using CABAC and return `(nal_bytes, mv_l0, ref_idx_l0)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_p_slice_cabac_with_state(
    src: &FrameBuf,
    ref_pic: &FrameBuf,
    recon: &mut FrameBuf,
    sps: &Sps,
    pps: &Pps,
    frame_num: u32,
    poc_lsb: u32,
    qp: u8,
    threads: usize,
) -> (Vec<u8>, Vec<[i16; 2]>, Vec<i8>) {
    let mb_w = sps.width_in_mbs as usize;
    let mb_h = sps.height_in_mbs as usize;
    let total_mbs = mb_w * mb_h;
    let mut state = EncState::new(mb_w, mb_h);
    let pre_mvs = compute_deterministic_mvs(src, ref_pic, mb_w, mb_h, qp, threads);

    let mut w = BitWriter::with_capacity(total_mbs * 24);
    write_p_slice_header(&mut w, sps, pps, frame_num, poc_lsb, qp);
    w.align_to_byte_ones();

    let mut cabac = CabacEncoder::new(0, 0, qp);
    let qp_c = chroma_qp(qp, 0);
    let lambda = lambda_motion(qp);
    let src_stride = src.y_stride();

    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let mb_idx = mb_y * mb_w + mb_x;
            let src_off = mb_y * 16 * src_stride + mb_x * 16;
            let prep = prepare_p_mb(src, ref_pic, &state, mb_x, mb_y, pre_mvs[mb_idx], qp, qp_c);
            let pred_satd = satd_16x16(&src.y[src_off..], src_stride, &prep.pred_y, 16);
            // Include MV rate and approximate P_L0_16x16 `mb_type` overhead (`3 * lambda`).
            let p_cost = pred_satd
                .saturating_add(mv_cost(prep.mv, prep.mvp, lambda))
                .saturating_add(lambda.saturating_mul(3));
            let intra = IntraCandidates::prepare(
                src,
                recon,
                &state,
                pps,
                mb_x,
                mb_y,
                qp,
                qp_c,
                CabacSliceKind::P,
            );
            let best_intra_cost = intra.best_cost();
            if prep.cbp_luma == 0
                && prep.chroma.4 == 0
                && prep.mv == prep.skip_mv
                && pred_satd <= best_intra_cost
            {
                encode_mb_skip_flag_p(&mut cabac, &state, mb_x, mb_y, true);
                recon_p_skip_mb(recon, &mut state, mb_x, mb_y, &prep);
            } else {
                encode_mb_skip_flag_p(&mut cabac, &state, mb_x, mb_y, false);
                if best_intra_cost < p_cost {
                    encode_best_intra_mb_cabac(
                        &mut cabac,
                        recon,
                        &mut state,
                        mb_x,
                        mb_y,
                        qp,
                        qp_c,
                        pps,
                        CabacSliceKind::P,
                        &intra,
                    );
                } else {
                    encode_p16x16_mb_cabac(
                        &mut cabac, recon, &mut state, mb_x, mb_y, qp, qp_c, pps, &prep,
                    );
                }
            }
            cabac.encode_terminate(u8::from(mb_idx + 1 == total_mbs));
        }
    }

    w.write_bytes(&cabac.into_bytes());
    deblock_recon(recon, &state, pps, qp);

    let nal = NalUnit {
        header: NalHeader {
            nal_ref_idc: 2,
            nal_unit_type: NalUnitType::SliceNonIdr,
        },
        rbsp: w.into_bytes(),
    }
    .to_raw_bytes();
    (nal, state.mv_l0, state.ref_idx_l0)
}

fn encode_intra_chroma_pred_mode_cabac(
    cabac: &mut CabacEncoder,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    cm: u8,
) {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let ca = usize::from(
        mb_x > 0 && state.mb_is_intra[mb_addr - 1] && state.intra_chroma_mode[mb_addr - 1] != 0,
    );
    let cb = usize::from(
        mb_y > 0
            && state.mb_is_intra[mb_addr - state.mb_w]
            && state.intra_chroma_mode[mb_addr - state.mb_w] != 0,
    );
    cabac.encode_tu(
        u32::from(cm),
        3,
        |bin| {
            if bin == 0 { 64 + ca + cb } else { 67 }
        },
    );
    state.intra_chroma_mode[mb_addr] = cm;
}

pub(crate) fn encode_use_8x8_cabac(
    cabac: &mut CabacEncoder,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    use_8x8: bool,
) {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let ca = usize::from(mb_x > 0 && state.mb_transform_8x8[mb_addr - 1]);
    let cb = usize::from(mb_y > 0 && state.mb_transform_8x8[mb_addr - state.mb_w]);
    cabac.encode_decision(399 + ca + cb, u8::from(use_8x8));
    state.mb_transform_8x8[mb_addr] = use_8x8;
}

fn encode_intra_nxn_mode_cabac(cabac: &mut CabacEncoder, mode: u8, mpm: u8) {
    if mode == mpm {
        cabac.encode_decision(68, 1);
    } else {
        cabac.encode_decision(68, 0);
        let rem = if mode < mpm { mode } else { mode - 1 };
        cabac.encode_fl(u32::from(rem), 3, 69);
    }
}

fn encode_i_mb_type_prefix(
    cabac: &mut CabacEncoder,
    state: &EncState,
    mb_x: usize,
    mb_y: usize,
    mb_addr: usize,
    bin: u8,
) {
    let ctx_a = usize::from(mb_x > 0 && !state.mb_is_i_nxn[mb_addr - 1]);
    let ctx_b = usize::from(mb_y > 0 && !state.mb_is_i_nxn[mb_addr - state.mb_w]);
    cabac.encode_decision(3 + ctx_a + ctx_b, bin);
}

/// Emit the B-slice intra `mb_type` prefix (`111101`, ITU-T H.264 Table 9-37, `mb_type >= 23`).
fn encode_b_intra_prefix_cabac(
    cabac: &mut CabacEncoder,
    state: &EncState,
    mb_x: usize,
    mb_y: usize,
    mb_addr: usize,
) {
    let ca =
        usize::from(mb_x > 0 && !state.mb_skip[mb_addr - 1] && !state.mb_is_direct[mb_addr - 1]);
    let cb = usize::from(
        mb_y > 0
            && !state.mb_skip[mb_addr - state.mb_w]
            && !state.mb_is_direct[mb_addr - state.mb_w],
    );
    cabac.encode_decision(27 + ca + cb, 1);
    cabac.encode_decision(30, 1);
    cabac.encode_decision(31, 1);
    cabac.encode_decision(32, 1);
    cabac.encode_decision(32, 0);
    cabac.encode_decision(32, 1);
}

/// Emit `I_NxN` `mb_type` prefix for I, P (`mb_type = 5`), or B (`mb_type = 23`) slices.
fn encode_i_nxn_mb_type_cabac(
    cabac: &mut CabacEncoder,
    state: &EncState,
    mb_x: usize,
    mb_y: usize,
    mb_addr: usize,
    slice_kind: CabacSliceKind,
) {
    match slice_kind {
        CabacSliceKind::I => encode_i_mb_type_prefix(cabac, state, mb_x, mb_y, mb_addr, 0),
        CabacSliceKind::P => {
            cabac.encode_decision(14, 1);
            cabac.encode_decision(17, 0);
        }
        CabacSliceKind::B => {
            encode_b_intra_prefix_cabac(cabac, state, mb_x, mb_y, mb_addr);
            cabac.encode_decision(32, 0);
        }
    }
}

/// Emit `Intra_16x16` `mb_type` and coded/pred-mode suffixes (Table 9-34 / Table 9-37).
#[allow(clippy::too_many_arguments)]
fn encode_i16x16_mb_type_cabac(
    cabac: &mut CabacEncoder,
    state: &EncState,
    mb_x: usize,
    mb_y: usize,
    mb_addr: usize,
    slice_kind: CabacSliceKind,
    has_luma_ac: bool,
    cbp_chroma: u8,
    pred_mode: u8,
) {
    let (luma_c, c0, c1, pm1, pm0) = match slice_kind {
        CabacSliceKind::I => {
            encode_i_mb_type_prefix(cabac, state, mb_x, mb_y, mb_addr, 1);
            (6usize, 7usize, 8usize, 9usize, 10usize)
        }
        CabacSliceKind::P => {
            cabac.encode_decision(14, 1);
            cabac.encode_decision(17, 1);
            (18, 19, 19, 20, 20)
        }
        CabacSliceKind::B => {
            encode_b_intra_prefix_cabac(cabac, state, mb_x, mb_y, mb_addr);
            cabac.encode_decision(32, 1);
            (33, 34, 34, 35, 35)
        }
    };
    cabac.encode_terminate(0);
    cabac.encode_decision(luma_c, u8::from(has_luma_ac));
    cabac.encode_decision(c0, u8::from(cbp_chroma > 0));
    if cbp_chroma > 0 {
        cabac.encode_decision(c1, u8::from(cbp_chroma == 2));
    }
    cabac.encode_decision(pm1, (pred_mode >> 1) & 1);
    cabac.encode_decision(pm0, pred_mode & 1);
}

#[allow(clippy::too_many_arguments)]
fn encode_i8x8_mb_cabac(
    cabac: &mut CabacEncoder,
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp_c: u8,
    slice_kind: CabacSliceKind,
    i8x8: &Intra8x8Prep,
    i16x16: &Intra16x16Prep,
) {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let cbp_luma = i8x8.cbp_luma;
    let cbp_chroma = i16x16.chroma.4;

    state.mb_is_intra[mb_addr] = true;
    state.mb_is_i_nxn[mb_addr] = true;
    state.mb_skip[mb_addr] = false;
    state.mb_is_direct[mb_addr] = false;
    state.cbf_luma_dc[mb_addr] = false;

    encode_i_nxn_mb_type_cabac(cabac, state, mb_x, mb_y, mb_addr, slice_kind);
    encode_use_8x8_cabac(cabac, state, mb_x, mb_y, true);

    for blk8 in 0..4usize {
        let mpm = intra_8x8_mpm(state, &i8x8.modes, mb_x, mb_y, blk8);
        encode_intra_nxn_mode_cabac(cabac, i8x8.modes[blk8], mpm);
    }

    encode_intra_chroma_pred_mode_cabac(cabac, state, mb_x, mb_y, i16x16.chroma_mode as u8);
    encode_cbp_cabac(cabac, state, mb_x, mb_y, cbp_luma, cbp_chroma);
    if cbp_luma != 0 || cbp_chroma != 0 {
        cabac.encode_decision(60 + usize::from(state.prev_qp_delta_nz), 0);
    }
    state.prev_qp_delta_nz = false;

    for (blk8, luma_blk) in i8x8.luma_q.iter().enumerate() {
        if (cbp_luma & (1 << blk8)) != 0 {
            let mut scan8 = [0i32; 64];
            for (k, slot) in scan8.iter_mut().enumerate() {
                *slot = luma_blk[usize::from(ZIGZAG_8X8[k])];
            }
            let (bx, by) = (mb_x * 4 + (blk8 & 1) * 2, mb_y * 4 + (blk8 >> 1) * 2);
            encode_cabac_block(cabac, state, BlockCat::Luma8x8, bx, by, false, true, &scan8);
        }
    }

    recon_intra_8x8_mb(
        recon,
        state,
        mb_x,
        mb_y,
        i8x8,
        &i16x16.pred_u,
        &i16x16.pred_v,
        i16x16.chroma_mode,
        cbp_chroma,
    );
    encode_and_recon_chroma_cabac(cabac, recon, state, mb_x, mb_y, qp_c, true, &i16x16.chroma);
}

#[allow(clippy::too_many_arguments)]
fn encode_i4x4_mb_cabac(
    cabac: &mut CabacEncoder,
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp_c: u8,
    pps: &Pps,
    slice_kind: CabacSliceKind,
    i4x4: &Intra4x4Prep,
    i16x16: &Intra16x16Prep,
) {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let cbp_luma = i4x4.cbp_luma;
    let cbp_chroma = i16x16.chroma.4;

    state.mb_is_intra[mb_addr] = true;
    state.mb_is_i_nxn[mb_addr] = true;
    state.mb_skip[mb_addr] = false;
    state.mb_is_direct[mb_addr] = false;
    state.cbf_luma_dc[mb_addr] = false;

    encode_i_nxn_mb_type_cabac(cabac, state, mb_x, mb_y, mb_addr, slice_kind);
    if pps.transform_8x8_mode_flag {
        encode_use_8x8_cabac(cabac, state, mb_x, mb_y, false);
    }

    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let mpm = intra_4x4_mpm(state, &i4x4.modes, mb_x, mb_y, ox, oy);
        encode_intra_nxn_mode_cabac(cabac, i4x4.modes[blk_idx], mpm);
    }

    encode_intra_chroma_pred_mode_cabac(cabac, state, mb_x, mb_y, i16x16.chroma_mode as u8);
    encode_cbp_cabac(cabac, state, mb_x, mb_y, cbp_luma, cbp_chroma);
    if cbp_luma != 0 || cbp_chroma != 0 {
        cabac.encode_decision(60 + usize::from(state.prev_qp_delta_nz), 0);
    }
    state.prev_qp_delta_nz = false;

    let tc_luma =
        encode_luma_4x4_blocks_cabac(cabac, state, mb_x, mb_y, cbp_luma, true, &i4x4.luma_q);

    recon_intra_4x4_mb(
        recon,
        state,
        mb_x,
        mb_y,
        i4x4,
        &i16x16.pred_u,
        &i16x16.pred_v,
        i16x16.chroma_mode,
        cbp_chroma,
        &tc_luma,
    );
    encode_and_recon_chroma_cabac(cabac, recon, state, mb_x, mb_y, qp_c, true, &i16x16.chroma);
}

#[allow(clippy::too_many_arguments)]
fn encode_i16x16_mb_cabac(
    cabac: &mut CabacEncoder,
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp: u8,
    qp_c: u8,
    slice_kind: CabacSliceKind,
    prep: &Intra16x16Prep,
) {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let cbp_chroma = prep.chroma.4;
    let cbp_luma = if prep.has_luma_ac { 15u8 } else { 0u8 };

    state.mb_is_intra[mb_addr] = true;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_transform_8x8[mb_addr] = false;
    state.mb_skip[mb_addr] = false;
    state.mb_is_direct[mb_addr] = false;
    state.mb_cbp[mb_addr] = (cbp_chroma << 4) | cbp_luma;

    encode_i16x16_mb_type_cabac(
        cabac,
        state,
        mb_x,
        mb_y,
        mb_addr,
        slice_kind,
        prep.has_luma_ac,
        cbp_chroma,
        prep.pred_mode as u8,
    );

    // `intra_chroma_pred_mode`.
    encode_intra_chroma_pred_mode_cabac(cabac, state, mb_x, mb_y, prep.chroma_mode as u8);

    // `mb_qp_delta = 0`.
    cabac.encode_decision(60 + usize::from(state.prev_qp_delta_nz), 0);
    state.prev_qp_delta_nz = false;

    // Luma DC Hadamard block (cat 0).
    let dc_scan = zigzag_scan::<16>(&prep.dc_q, 0);
    state.cbf_luma_dc[mb_addr] = encode_cabac_block(
        cabac,
        state,
        BlockCat::LumaDc16x16,
        mb_x * 4,
        mb_y * 4,
        false,
        true,
        &dc_scan,
    );

    // Luma AC blocks (cat 1).
    let mut tc_ac = [0u8; 16];
    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let bx = mb_x * 4 + usize::from(ox / 4);
        let by = mb_y * 4 + usize::from(oy / 4);
        let idx = state.b4_idx(bx, by);
        if prep.has_luma_ac {
            let (ac_scan, tc) = zigzag_scan_nz::<15>(&prep.ac_q[blk_idx], 1);
            state.cbf_luma_ac[idx] = encode_cabac_block(
                cabac,
                state,
                BlockCat::LumaAc16x16,
                bx,
                by,
                false,
                true,
                &ac_scan,
            );
            tc_ac[blk_idx] = tc;
        } else {
            state.cbf_luma_ac[idx] = false;
        }
    }

    recon_intra_16x16_luma(recon, state, mb_x, mb_y, qp, prep, &tc_ac);
    encode_and_recon_chroma_cabac(cabac, recon, state, mb_x, mb_y, qp_c, true, &prep.chroma);
}

fn encode_mb_skip_flag_p(
    cabac: &mut CabacEncoder,
    state: &EncState,
    mb_x: usize,
    mb_y: usize,
    skip: bool,
) {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let ca = usize::from(mb_x > 0 && !state.mb_skip[mb_addr - 1]);
    let cb = usize::from(mb_y > 0 && !state.mb_skip[mb_addr - state.mb_w]);
    cabac.encode_decision(11 + ca + cb, u8::from(skip));
}

#[allow(clippy::too_many_arguments)]
fn encode_p16x16_mb_cabac(
    cabac: &mut CabacEncoder,
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp: u8,
    qp_c: u8,
    pps: &Pps,
    prep: &InterPPrep,
) {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let cbp_luma = prep.cbp_luma;
    let cbp_chroma = prep.chroma.4;

    state.mb_is_intra[mb_addr] = false;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_transform_8x8[mb_addr] = false;
    state.mb_skip[mb_addr] = false;
    state.cbf_luma_dc[mb_addr] = false;

    // `mb_type = 0` (`P_L0_16x16`, binarized as `0 0 0`).
    cabac.encode_decision(14, 0);
    cabac.encode_decision(15, 0);
    cabac.encode_decision(16, 0);

    // `mvd_l0`.
    let mvd = [
        prep.mv[0].wrapping_sub(prep.mvp[0]),
        prep.mv[1].wrapping_sub(prep.mvp[1]),
    ];
    encode_mvd_comp_cabac(cabac, &mut state.mvd_l0, state.mb_w, mb_x, mb_y, mvd);

    encode_cbp_cabac(cabac, state, mb_x, mb_y, cbp_luma, cbp_chroma);
    if pps.transform_8x8_mode_flag && cbp_luma != 0 {
        encode_use_8x8_cabac(cabac, state, mb_x, mb_y, false);
    }
    if cbp_luma != 0 || cbp_chroma != 0 {
        cabac.encode_decision(60 + usize::from(state.prev_qp_delta_nz), 0);
    }
    state.prev_qp_delta_nz = false;

    let tc_luma =
        encode_luma_4x4_blocks_cabac(cabac, state, mb_x, mb_y, cbp_luma, false, &prep.luma_q);

    recon_p_16x16_luma(recon, state, mb_x, mb_y, qp, prep, &tc_luma);
    encode_and_recon_chroma_cabac(cabac, recon, state, mb_x, mb_y, qp_c, false, &prep.chroma);
}

pub(crate) fn encode_mvd_comp_cabac(
    cabac: &mut CabacEncoder,
    mvd_list: &mut [[i16; 2]],
    mb_w: usize,
    mb_x: usize,
    mb_y: usize,
    mvd: [i16; 2],
) {
    let bx0 = mb_x * 4;
    let by0 = mb_y * 4;
    let stride = mb_w * 4;
    let mvd_a = if bx0 > 0 {
        mvd_list[by0 * stride + bx0 - 1]
    } else {
        [0, 0]
    };
    let mvd_b = if by0 > 0 {
        mvd_list[(by0 - 1) * stride + bx0]
    } else {
        [0, 0]
    };
    for (comp, base) in [(0usize, 40usize), (1usize, 47usize)] {
        let abs_sum = u32::from(mvd_a[comp].unsigned_abs()) + u32::from(mvd_b[comp].unsigned_abs());
        let inc0 = if abs_sum < 3 {
            0
        } else if abs_sum <= 32 {
            1
        } else {
            2
        };
        cabac.encode_ueg0(i32::from(mvd[comp]), base, inc0);
    }
    for dy in 0..4 {
        for dx in 0..4 {
            mvd_list[(by0 + dy) * stride + bx0 + dx] = mvd;
        }
    }
}

pub(crate) fn encode_cbp_cabac(
    cabac: &mut CabacEncoder,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    cbp_luma: u8,
    cbp_chroma: u8,
) {
    let mb_addr = mb_y * state.mb_w + mb_x;
    for blk8 in 0..4usize {
        let cond_a = if (blk8 & 1) != 0 {
            usize::from((cbp_luma & (1 << (blk8 - 1))) == 0)
        } else if mb_x > 0 && !state.mb_skip[mb_addr - 1] {
            usize::from((state.mb_cbp[mb_addr - 1] & (1 << (blk8 + 1))) == 0)
        } else {
            1
        };
        let cond_b = if blk8 >= 2 {
            usize::from((cbp_luma & (1 << (blk8 - 2))) == 0)
        } else if mb_y > 0 && !state.mb_skip[mb_addr - state.mb_w] {
            usize::from((state.mb_cbp[mb_addr - state.mb_w] & (1 << (blk8 + 2))) == 0)
        } else {
            1
        };
        cabac.encode_decision(73 + cond_a + 2 * cond_b, (cbp_luma >> blk8) & 1);
    }

    let c0_a = usize::from(
        mb_x > 0 && !state.mb_skip[mb_addr - 1] && (state.mb_cbp[mb_addr - 1] >> 4) != 0,
    );
    let c0_b = usize::from(
        mb_y > 0
            && !state.mb_skip[mb_addr - state.mb_w]
            && (state.mb_cbp[mb_addr - state.mb_w] >> 4) != 0,
    );
    cabac.encode_decision(77 + c0_a + 2 * c0_b, u8::from(cbp_chroma > 0));
    if cbp_chroma > 0 {
        let c1_a = usize::from(
            mb_x > 0 && !state.mb_skip[mb_addr - 1] && (state.mb_cbp[mb_addr - 1] >> 4) == 2,
        );
        let c1_b = usize::from(
            mb_y > 0
                && !state.mb_skip[mb_addr - state.mb_w]
                && (state.mb_cbp[mb_addr - state.mb_w] >> 4) == 2,
        );
        cabac.encode_decision(81 + c1_a + 2 * c1_b, u8::from(cbp_chroma == 2));
    }

    state.mb_cbp[mb_addr] = (cbp_chroma << 4) | cbp_luma;
}

pub(crate) fn encode_luma_4x4_blocks_cabac(
    cabac: &mut CabacEncoder,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    cbp_luma: u8,
    is_intra_cur: bool,
    luma_q: &[[i32; 16]; 16],
) -> [u8; 16] {
    let mut tc_luma = [0u8; 16];
    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let bx = mb_x * 4 + usize::from(ox / 4);
        let by = mb_y * 4 + usize::from(oy / 4);
        let idx = state.b4_idx(bx, by);
        if (cbp_luma & (1 << (blk_idx / 4))) != 0 {
            let (scan, tc) = zigzag_scan_nz::<16>(&luma_q[blk_idx], 0);
            state.cbf_luma_ac[idx] = encode_cabac_block(
                cabac,
                state,
                BlockCat::Luma4x4,
                bx,
                by,
                false,
                is_intra_cur,
                &scan,
            );
            tc_luma[blk_idx] = tc;
        } else {
            state.cbf_luma_ac[idx] = false;
        }
    }
    tc_luma
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_and_recon_chroma_cabac(
    cabac: &mut CabacEncoder,
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp_c: u8,
    is_intra: bool,
    chroma: &ChromaQuant,
) {
    let (u_dc_q, u_ac_q, v_dc_q, v_ac_q, cbp_chroma) = chroma;
    let mb_addr = mb_y * state.mb_w + mb_x;
    let mut tc_u = [0u8; 4];
    let mut tc_v = [0u8; 4];

    if *cbp_chroma == 0 {
        state.cbf_cb_dc[mb_addr] = false;
        state.cbf_cr_dc[mb_addr] = false;
        for blk in 0..4usize {
            let bc = state.bc_idx(mb_x * 2 + (blk & 1), mb_y * 2 + (blk >> 1));
            state.cbf_cb_ac[bc] = false;
            state.cbf_cr_ac[bc] = false;
        }
    } else {
        state.cbf_cb_dc[mb_addr] = encode_cabac_block(
            cabac,
            state,
            BlockCat::ChromaDc,
            mb_x * 2,
            mb_y * 2,
            false,
            is_intra,
            u_dc_q,
        );
        state.cbf_cr_dc[mb_addr] = encode_cabac_block(
            cabac,
            state,
            BlockCat::ChromaDc,
            mb_x * 2,
            mb_y * 2,
            true,
            is_intra,
            v_dc_q,
        );
        for is_cr in [false, true] {
            let ac_q = if is_cr { v_ac_q } else { u_ac_q };
            let tc_arr = if is_cr { &mut tc_v } else { &mut tc_u };
            for (blk, ac_block) in ac_q.iter().enumerate() {
                let bx = mb_x * 2 + (blk & 1);
                let by = mb_y * 2 + (blk >> 1);
                let bc = state.bc_idx(bx, by);
                let cbf = if *cbp_chroma == 2 {
                    let (ac_scan, tc) = zigzag_scan_nz::<15>(ac_block, 1);
                    tc_arr[blk] = tc;
                    encode_cabac_block(
                        cabac,
                        state,
                        BlockCat::ChromaAc,
                        bx,
                        by,
                        is_cr,
                        is_intra,
                        &ac_scan,
                    )
                } else {
                    false
                };
                if is_cr {
                    state.cbf_cr_ac[bc] = cbf;
                } else {
                    state.cbf_cb_ac[bc] = cbf;
                }
            }
        }
    }

    recon_chroma_blocks(recon, state, mb_x, mb_y, qp_c, chroma, &tc_u, &tc_v);
}

fn cbf_ctx_inc(
    state: &EncState,
    cat: BlockCat,
    bx: usize,
    by: usize,
    is_cr: bool,
    is_intra_cur: bool,
) -> usize {
    let mb_x = match cat {
        BlockCat::ChromaDc | BlockCat::ChromaAc => bx / 2,
        _ => bx / 4,
    };
    let mb_y = match cat {
        BlockCat::ChromaDc | BlockCat::ChromaAc => by / 2,
        _ => by / 4,
    };
    let mb_addr = mb_y * state.mb_w + mb_x;

    match cat {
        BlockCat::LumaDc16x16 => {
            let ca = if mb_x == 0 {
                usize::from(is_intra_cur)
            } else {
                let a = mb_addr - 1;
                usize::from(
                    !state.mb_skip[a]
                        && state.mb_is_intra[a]
                        && !state.mb_is_i_nxn[a]
                        && state.cbf_luma_dc[a],
                )
            };
            let cb = if mb_y == 0 {
                usize::from(is_intra_cur)
            } else {
                let b = mb_addr - state.mb_w;
                usize::from(
                    !state.mb_skip[b]
                        && state.mb_is_intra[b]
                        && !state.mb_is_i_nxn[b]
                        && state.cbf_luma_dc[b],
                )
            };
            ca + 2 * cb
        }
        BlockCat::ChromaDc => {
            let arr = if is_cr {
                &state.cbf_cr_dc
            } else {
                &state.cbf_cb_dc
            };
            let ca = if mb_x == 0 {
                usize::from(is_intra_cur)
            } else {
                usize::from(!state.mb_skip[mb_addr - 1] && arr[mb_addr - 1])
            };
            let cb = if mb_y == 0 {
                usize::from(is_intra_cur)
            } else {
                usize::from(!state.mb_skip[mb_addr - state.mb_w] && arr[mb_addr - state.mb_w])
            };
            ca + 2 * cb
        }
        BlockCat::LumaAc16x16 | BlockCat::Luma4x4 => {
            let ca = if bx == 0 {
                usize::from(is_intra_cur)
            } else if (bx & 3) == 0 && state.mb_skip[mb_addr - 1] {
                0
            } else {
                usize::from(state.cbf_luma_ac[state.b4_idx(bx - 1, by)])
            };
            let cb = if by == 0 {
                usize::from(is_intra_cur)
            } else if (by & 3) == 0 && state.mb_skip[mb_addr - state.mb_w] {
                0
            } else {
                usize::from(state.cbf_luma_ac[state.b4_idx(bx, by - 1)])
            };
            ca + 2 * cb
        }
        BlockCat::ChromaAc => {
            let arr = if is_cr {
                &state.cbf_cr_ac
            } else {
                &state.cbf_cb_ac
            };
            let ca = if bx == 0 {
                usize::from(is_intra_cur)
            } else if (bx & 1) == 0 && state.mb_skip[mb_addr - 1] {
                0
            } else {
                usize::from(arr[state.bc_idx(bx - 1, by)])
            };
            let cb = if by == 0 {
                usize::from(is_intra_cur)
            } else if (by & 1) == 0 && state.mb_skip[mb_addr - state.mb_w] {
                0
            } else {
                usize::from(arr[state.bc_idx(bx, by - 1)])
            };
            ca + 2 * cb
        }
        BlockCat::Luma8x8 => 0,
    }
}

fn zigzag_scan_nz<const N: usize>(coeffs: &[i32; 16], offset: usize) -> ([i32; N], u8) {
    let scan = zigzag_scan::<N>(coeffs, offset);
    let tc = scan.iter().filter(|&&v| v != 0).count() as u8;
    (scan, tc)
}

#[allow(clippy::too_many_arguments)]
fn encode_cabac_block(
    cabac: &mut CabacEncoder,
    state: &EncState,
    cat: BlockCat,
    bx: usize,
    by: usize,
    is_cr: bool,
    is_intra_cur: bool,
    coeffs: &[i32],
) -> bool {
    let Some(last_nz) = coeffs.iter().rposition(|&c| c != 0) else {
        if cat != BlockCat::Luma8x8 {
            let inc = cbf_ctx_inc(state, cat, bx, by, is_cr, is_intra_cur);
            cabac.encode_decision(85 + (cat as usize) * 4 + inc, 0);
        }
        return false;
    };
    if cat != BlockCat::Luma8x8 {
        let inc = cbf_ctx_inc(state, cat, bx, by, is_cr, is_intra_cur);
        cabac.encode_decision(85 + (cat as usize) * 4 + inc, 1);
    }

    let (sig_base, last_base, level_base) = match cat {
        BlockCat::LumaDc16x16 => (105usize, 166usize, 227usize),
        BlockCat::LumaAc16x16 => (120, 181, 237),
        BlockCat::Luma4x4 => (134, 195, 247),
        BlockCat::ChromaDc => (149, 210, 257),
        BlockCat::ChromaAc => (152, 213, 266),
        BlockCat::Luma8x8 => (402, 417, 426),
    };

    let is_8x8 = cat == BlockCat::Luma8x8;
    for (i, &c) in coeffs
        .iter()
        .take(coeffs.len().saturating_sub(1))
        .enumerate()
    {
        let sig = u8::from(c != 0);
        let sig_ctx = sig_base + if is_8x8 { SIG_8X8_CTX[i] } else { i };
        cabac.encode_decision(sig_ctx, sig);
        if sig != 0 {
            let is_last = u8::from(i == last_nz);
            let last_ctx = last_base + if is_8x8 { LAST_8X8_CTX[i] } else { i };
            cabac.encode_decision(last_ctx, is_last);
            if is_last != 0 {
                break;
            }
        }
    }

    let mut num_eq1 = 0u32;
    let mut num_gt1 = 0u32;
    let max_gt1_ctx = if cat == BlockCat::ChromaDc {
        3u32
    } else {
        4u32
    };
    for &c in coeffs[..=last_nz].iter().rev() {
        if c == 0 {
            continue;
        }
        let abs_m1 = c.unsigned_abs() - 1;
        let ctx_bin0 = level_base
            + if num_gt1 != 0 {
                0
            } else {
                (1 + num_eq1).min(4) as usize
            };
        let ctx_gt0 = level_base + 5 + num_gt1.min(max_gt1_ctx) as usize;
        cabac.encode_ueg3(abs_m1, ctx_bin0, ctx_gt0);
        cabac.encode_bypass(u8::from(c < 0));
        if abs_m1 == 0 {
            num_eq1 += 1;
        } else {
            num_gt1 += 1;
        }
    }
    true
}
