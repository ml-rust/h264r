//! CABAC macroblock syntax decoding for I and P slices (ITU-T H.264 Clause 7.3.5 / 9.3).

use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;
use h264r_common::intra::pred4::predict_4x4;
use h264r_common::intra::pred8::predict_8x8;
use h264r_common::intra::pred16::predict_16x16;
use h264r_common::intra::{Intra4x4Mode, Intra16x16Mode, IntraChromaMode};
use h264r_common::params::{Pps, ScalingLists, Sps};
use h264r_common::tables::cabac::{LAST_8X8_CTX, SIG_8X8_CTX};
use h264r_common::tables::scan::{BLOCK_4X4_INDEX, BLOCK_4X4_XY, ZIGZAG_4X4, ZIGZAG_8X8};
use h264r_common::transform::dct4::{add_residual_4x4, inverse_4x4};
use h264r_common::transform::dct8::{add_residual_8x8, inverse_8x8};
use h264r_common::transform::hadamard::inverse_hadamard_4x4;
use h264r_common::transform::quant::{dequant_4x4, dequant_8x8, dequant_luma_dc_4x4};

use crate::cabac::CabacDecoder;
use crate::dpb::Dpb;
use crate::mb::{
    PictureState, decode_skip_mb, gather_intra_4x4_ref, gather_intra_8x8_ref,
    gather_intra_16x16_ref, mc_p_partition, recon_chroma_from_coeffs, write_intra_chroma_pred,
};
use crate::slice::{SliceHeader, SliceType};

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockCat {
    LumaDc16x16 = 0,
    LumaAc16x16 = 1,
    Luma4x4 = 2,
    ChromaDc = 3,
    ChromaAc = 4,
    Luma8x8 = 5,
}

pub(crate) struct CabacSliceCtx<'a> {
    pub(crate) pps: &'a Pps,
    pub(crate) sh: &'a SliceHeader,
    pub(crate) scaling: &'a ScalingLists,
    pub(crate) dpb: &'a Dpb,
    pub(crate) ref_l0: &'a [usize],
    pub(crate) ref_l1: &'a [usize],
    pub(crate) first_mb: usize,
    pub(crate) cur_qp: u8,
    pub(crate) cur_poc: i32,
    pub(crate) direct_8x8_inference_flag: bool,
}

/// Decode all macroblocks of a CABAC I, P, or B slice into `frame` and `state`.
#[allow(clippy::too_many_arguments)]
pub fn decode_cabac_slice(
    cabac: &mut CabacDecoder<'_>,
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
    let first_mb = sh.first_mb_in_slice as usize;
    let mut ctx = CabacSliceCtx {
        pps,
        sh,
        scaling: pps.scaling_lists.as_ref().unwrap_or(&sps.scaling_lists),
        dpb,
        ref_l0,
        ref_l1,
        first_mb,
        cur_qp: sh.slice_qp_y,
        cur_poc: state.cur_poc,
        direct_8x8_inference_flag: sps.direct_8x8_inference_flag,
    };
    state.prev_qp_delta_nz = false;
    if sh.slice_type == SliceType::B {
        return crate::cabac_b::decode_b_slice_cabac(cabac, &mut ctx, frame, state);
    }

    let mut mb_addr = first_mb;
    loop {
        if mb_addr >= total_mbs {
            return Err(Error::InvalidSyntax {
                field: "end_of_slice_flag",
                reason: "CABAC slice exceeded total macroblocks without termination",
            });
        }
        let (mb_x, mb_y) = (mb_addr % state.mb_w, mb_addr / state.mb_w);
        if sh.slice_type == SliceType::P {
            let ctx_idx = 11 + mb_ctx_inc(state, mb_x, mb_y, first_mb, |n| !state.mb_skip[n]);
            if cabac.decode_decision(ctx_idx)? != 0 {
                decode_skip_mb(
                    mb_addr,
                    ctx.pps,
                    ctx.sh,
                    dpb,
                    ref_l0,
                    &[],
                    ctx.cur_qp,
                    frame,
                    state,
                )?;
            } else {
                decode_p_or_i_mb_cabac(cabac, &mut ctx, mb_x, mb_y, frame, state)?;
            }
        } else {
            let mb_type = decode_i_mb_type_cabac(cabac, state, mb_x, mb_y, first_mb)?;
            decode_i_mb_body(cabac, &mut ctx, mb_x, mb_y, mb_type, frame, state)?;
        }
        mb_addr += 1;
        if cabac.decode_terminate() != 0 {
            break;
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn mb_avail_a(mb_x: usize, mb_addr: usize, first_mb: usize) -> Option<usize> {
    (mb_x > 0 && mb_addr > first_mb).then(|| mb_addr - 1)
}

#[inline]
pub(crate) fn mb_avail_b(
    mb_y: usize,
    mb_w: usize,
    mb_addr: usize,
    first_mb: usize,
) -> Option<usize> {
    (mb_y > 0 && mb_addr >= first_mb + mb_w).then(|| mb_addr - mb_w)
}

pub(crate) fn mb_ctx_inc(
    state: &PictureState,
    mb_x: usize,
    mb_y: usize,
    first_mb: usize,
    pred: impl Fn(usize) -> bool,
) -> usize {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let ca = usize::from(mb_avail_a(mb_x, mb_addr, first_mb).is_some_and(&pred));
    let cb = usize::from(mb_avail_b(mb_y, state.mb_w, mb_addr, first_mb).is_some_and(pred));
    ca + cb
}

pub(crate) fn b4_avail_a(
    state: &PictureState,
    bx: usize,
    by: usize,
    first_mb: usize,
) -> Option<usize> {
    if bx == 0 || ((bx & 3) == 0 && (by / 4) * state.mb_w + (bx / 4) - 1 < first_mb) {
        return None;
    }
    Some(state.b4_idx(bx - 1, by))
}

pub(crate) fn b4_avail_b(
    state: &PictureState,
    bx: usize,
    by: usize,
    first_mb: usize,
) -> Option<usize> {
    if by == 0 || ((by & 3) == 0 && (by / 4 - 1) * state.mb_w + (bx / 4) < first_mb) {
        return None;
    }
    Some(state.b4_idx(bx, by - 1))
}

pub(crate) fn b4_avail_c_or_d(
    state: &PictureState,
    bx: usize,
    by: usize,
    pw4: usize,
    first_mb: usize,
) -> Option<usize> {
    let cx = bx + pw4;
    let c_avail = if by == 0 || cx >= state.mb_w * 4 {
        false
    } else if (by & 3) == 0 {
        (by / 4 - 1) * state.mb_w + (cx / 4) >= first_mb
    } else if (bx & 3) + pw4 < 4 {
        BLOCK_4X4_INDEX[(by & 3) - 1][(bx & 3) + pw4] < BLOCK_4X4_INDEX[by & 3][bx & 3]
    } else {
        false
    };
    if c_avail {
        return Some(state.b4_idx(cx, by - 1));
    }
    if bx == 0 || by == 0 || ((by - 1) / 4) * state.mb_w + ((bx - 1) / 4) < first_mb {
        return None;
    }
    Some(state.b4_idx(bx - 1, by - 1))
}

#[inline]
fn median3(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(c.max(a.min(b)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn mvp_partition_list(
    state: &PictureState,
    mv_list: &[[i16; 2]],
    ref_idx_list: &[i8],
    bx: usize,
    by: usize,
    pw4: usize,
    ref_idx: i8,
    mb_type: u32,
    part_idx: usize,
    first_mb: usize,
) -> [i16; 2] {
    let a = b4_avail_a(state, bx, by, first_mb).map(|i| (mv_list[i], ref_idx_list[i]));
    let b = b4_avail_b(state, bx, by, first_mb).map(|i| (mv_list[i], ref_idx_list[i]));
    let c = b4_avail_c_or_d(state, bx, by, pw4, first_mb).map(|i| (mv_list[i], ref_idx_list[i]));

    if (mb_type == 1 && part_idx == 0) || (mb_type == 2 && part_idx == 1) {
        let dir = if mb_type == 1 { b } else { c };
        if let Some((mv, r)) = dir
            && r == ref_idx
        {
            return mv;
        }
    } else if ((mb_type == 1 && part_idx == 1) || (mb_type == 2 && part_idx == 0))
        && let Some((mv, r)) = a
        && r == ref_idx
    {
        return mv;
    }

    let mut matches = [None; 3];
    let mut match_count = 0usize;
    for n in [a, b, c].into_iter().flatten() {
        if n.1 == ref_idx {
            matches[match_count] = Some(n.0);
            match_count += 1;
        }
    }
    if match_count == 1
        && let Some(mv) = matches[0]
    {
        return mv;
    }
    if b.is_none() && c.is_none() {
        return a.map_or([0, 0], |x| x.0);
    }
    let (va, vb, vc) = (
        a.map_or([0, 0], |x| x.0),
        b.map_or([0, 0], |x| x.0),
        c.map_or([0, 0], |x| x.0),
    );
    [median3(va[0], vb[0], vc[0]), median3(va[1], vb[1], vc[1])]
}

#[allow(clippy::too_many_arguments)]
fn mvp_partition(
    state: &PictureState,
    bx: usize,
    by: usize,
    pw4: usize,
    ref_idx: i8,
    mb_type: u32,
    part_idx: usize,
    first_mb: usize,
) -> [i16; 2] {
    mvp_partition_list(
        state,
        &state.mv_l0,
        &state.ref_idx_l0,
        bx,
        by,
        pw4,
        ref_idx,
        mb_type,
        part_idx,
        first_mb,
    )
}

pub(crate) fn decode_i16x16_suffix(
    cabac: &mut CabacDecoder<'_>,
    luma_c: usize,
    c0: usize,
    c1: usize,
    pm1: usize,
    pm0: usize,
) -> Result<u32> {
    let cbp_luma = cabac.decode_decision(luma_c)?;
    let c0 = cabac.decode_decision(c0)?;
    let cbp_chroma = if c0 == 0 {
        0
    } else {
        1 + cabac.decode_decision(c1)?
    };
    let pred_mode = (cabac.decode_decision(pm1)? << 1) | cabac.decode_decision(pm0)?;
    Ok(1 + u32::from(pred_mode) + 4 * u32::from(cbp_chroma) + if cbp_luma != 0 { 12 } else { 0 })
}

fn decode_i_mb_type_cabac(
    cabac: &mut CabacDecoder<'_>,
    state: &PictureState,
    mb_x: usize,
    mb_y: usize,
    first_mb: usize,
) -> Result<u32> {
    let inc = mb_ctx_inc(state, mb_x, mb_y, first_mb, |n| !state.mb_is_i_nxn[n]);
    if cabac.decode_decision(3 + inc)? == 0 {
        return Ok(0);
    }
    if cabac.decode_terminate() != 0 {
        return Ok(25);
    }
    decode_i16x16_suffix(cabac, 6, 7, 8, 9, 10)
}

fn decode_p_or_i_mb_cabac(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    if cabac.decode_decision(14)? != 0 {
        let i_mb_type = if cabac.decode_decision(17)? == 0 {
            0
        } else if cabac.decode_terminate() != 0 {
            25
        } else {
            decode_i16x16_suffix(cabac, 18, 19, 19, 20, 20)?
        };
        return decode_i_mb_body(cabac, ctx, mb_x, mb_y, i_mb_type, frame, state);
    }
    let mb_type = if cabac.decode_decision(15)? == 0 {
        if cabac.decode_decision(16)? == 0 {
            0
        } else {
            3
        }
    } else if cabac.decode_decision(17)? == 0 {
        2
    } else {
        1
    };
    decode_p_mb_body(cabac, ctx, mb_x, mb_y, mb_type, frame, state)
}

fn decode_sub_mb_type_p(cabac: &mut CabacDecoder<'_>) -> Result<u8> {
    if cabac.decode_decision(21)? != 0 {
        Ok(0)
    } else if cabac.decode_decision(22)? == 0 {
        Ok(1)
    } else if cabac.decode_decision(23)? == 0 {
        Ok(2)
    } else {
        Ok(3)
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_ref_idx_cabac(
    cabac: &mut CabacDecoder<'_>,
    state: &PictureState,
    ref_idx_list: &[i8],
    num_ref: u8,
    field: &'static str,
    bx: usize,
    by: usize,
    first_mb: usize,
) -> Result<u32> {
    if num_ref <= 1 {
        return Ok(0);
    }
    let inc = |pos: Option<usize>| {
        usize::from(pos.is_some_and(|i| !state.b4_is_direct[i] && ref_idx_list[i] > 0))
    };
    let ctx0 = 54
        + inc(b4_avail_a(state, bx, by, first_mb))
        + 2 * inc(b4_avail_b(state, bx, by, first_mb));
    let val = cabac.decode_unary(u32::from(num_ref - 1), field, |b| match b {
        0 => ctx0,
        1 => 58,
        _ => 59,
    })?;
    if val >= u32::from(num_ref) {
        return Err(Error::InvalidValue {
            field,
            value: i64::from(val),
            reason: "exceeds active reference list length",
        });
    }
    Ok(val)
}

pub(crate) fn decode_mvd_comp(
    cabac: &mut CabacDecoder<'_>,
    state: &PictureState,
    mvd_list: &[[i16; 2]],
    bx: usize,
    by: usize,
    first_mb: usize,
    field: &'static str,
) -> Result<[i16; 2]> {
    let mvd_a = b4_avail_a(state, bx, by, first_mb).map_or([0, 0], |i| mvd_list[i]);
    let mvd_b = b4_avail_b(state, bx, by, first_mb).map_or([0, 0], |i| mvd_list[i]);
    let mut out = [0i16; 2];
    for (comp, base) in [(0usize, 40usize), (1usize, 47usize)] {
        let abs_sum = u32::from(mvd_a[comp].unsigned_abs()) + u32::from(mvd_b[comp].unsigned_abs());
        let inc0 = if abs_sum < 3 {
            0
        } else if abs_sum <= 32 {
            1
        } else {
            2
        };
        let v = cabac.decode_ueg0(base, inc0)?;
        out[comp] = i16::try_from(v).map_err(|_| Error::InvalidValue {
            field,
            value: i64::from(v),
            reason: "out of i16 range",
        })?;
    }
    Ok(out)
}

fn decode_intra_chroma_pred_mode(
    cabac: &mut CabacDecoder<'_>,
    state: &PictureState,
    mb_x: usize,
    mb_y: usize,
    first_mb: usize,
) -> Result<IntraChromaMode> {
    let inc = mb_ctx_inc(state, mb_x, mb_y, first_mb, |n| {
        state.mb_is_intra[n] && !state.mb_is_pcm[n] && state.intra_chroma_mode[n] != 0
    });
    let mode_u32 = cabac.decode_tu(3, |bin| if bin == 0 { 64 + inc } else { 67 })?;
    IntraChromaMode::from_u8(mode_u32 as u8).ok_or(Error::InvalidValue {
        field: "intra_chroma_pred_mode",
        value: i64::from(mode_u32),
        reason: "must be in 0..=3",
    })
}

fn decode_cbp_cabac(
    cabac: &mut CabacDecoder<'_>,
    state: &mut PictureState,
    mb_x: usize,
    mb_y: usize,
    first_mb: usize,
) -> Result<(u8, u8)> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let avail_a = mb_avail_a(mb_x, mb_addr, first_mb);
    let avail_b = mb_avail_b(mb_y, state.mb_w, mb_addr, first_mb);

    let mut cbp_luma = 0u8;
    for blk8 in 0..4usize {
        let ca = usize::from(if (blk8 & 1) != 0 {
            (cbp_luma & (1 << (blk8 - 1))) == 0
        } else {
            avail_a.is_none_or(|a| state.mb_skip[a] || (state.mb_cbp[a] & (1 << (blk8 + 1))) == 0)
        });
        let cb = usize::from(if blk8 >= 2 {
            (cbp_luma & (1 << (blk8 - 2))) == 0
        } else {
            avail_b.is_none_or(|b| state.mb_skip[b] || (state.mb_cbp[b] & (1 << (blk8 + 2))) == 0)
        });
        if cabac.decode_decision(73 + ca + 2 * cb)? != 0 {
            cbp_luma |= 1 << blk8;
        }
    }

    let c_avail = |n: Option<usize>, th: u8| -> usize {
        usize::from(n.is_some_and(|m| !state.mb_skip[m] && (state.mb_cbp[m] >> 4) >= th))
    };
    let cbp_chroma =
        if cabac.decode_decision(77 + c_avail(avail_a, 1) + 2 * c_avail(avail_b, 1))? == 0 {
            0
        } else {
            1 + cabac.decode_decision(81 + c_avail(avail_a, 2) + 2 * c_avail(avail_b, 2))?
        };
    state.mb_cbp[mb_addr] = (cbp_chroma << 4) | cbp_luma;
    Ok((cbp_luma, cbp_chroma))
}

fn decode_qp_if_coded(
    cabac: &mut CabacDecoder<'_>,
    state: &mut PictureState,
    ctx: &mut CabacSliceCtx<'_>,
    mb_addr: usize,
    coded: bool,
) -> Result<()> {
    if !coded {
        state.prev_qp_delta_nz = false;
        state.mb_qp[mb_addr] = ctx.cur_qp;
        return Ok(());
    }
    let code = cabac.decode_unary(64, "mb_qp_delta", |bin| {
        60 + match bin {
            0 => usize::from(state.prev_qp_delta_nz),
            1 => 2,
            _ => 3,
        }
    })?;
    let delta = if code == 0 {
        0
    } else if (code & 1) == 1 {
        code.div_ceil(2) as i32
    } else {
        -((code / 2) as i32)
    };
    if !(-26..=25).contains(&delta) {
        return Err(Error::InvalidValue {
            field: "mb_qp_delta",
            value: i64::from(delta),
            reason: "must be in -26..=25",
        });
    }
    state.prev_qp_delta_nz = delta != 0;
    ctx.cur_qp = (i32::from(ctx.cur_qp) + delta).rem_euclid(52) as u8;
    state.mb_qp[mb_addr] = ctx.cur_qp;
    Ok(())
}

fn cbf_cond(
    avail: Option<usize>,
    same_mb: bool,
    val: bool,
    state: &PictureState,
    con: bool,
    is_intra: bool,
) -> usize {
    if same_mb {
        return usize::from(val);
    }
    match avail {
        None => usize::from(is_intra),
        Some(n) if state.mb_skip[n] => 0,
        Some(n) if is_intra && con && !state.mb_is_intra[n] => 0,
        Some(n) if state.mb_is_pcm[n] => 1,
        Some(_) => usize::from(val),
    }
}

fn cbf_ctx_inc(
    state: &PictureState,
    ctx: &CabacSliceCtx<'_>,
    cat: BlockCat,
    bx: usize,
    by: usize,
    is_cr: bool,
    is_intra: bool,
) -> usize {
    let (mb_x, mb_y) = match cat {
        BlockCat::ChromaDc | BlockCat::ChromaAc => (bx / 2, by / 2),
        _ => (bx / 4, by / 4),
    };
    let mb_addr = mb_y * state.mb_w + mb_x;
    let avail_a = mb_avail_a(mb_x, mb_addr, ctx.first_mb);
    let avail_b = mb_avail_b(mb_y, state.mb_w, mb_addr, ctx.first_mb);
    let con = ctx.pps.constrained_intra_pred_flag;

    match cat {
        BlockCat::LumaDc16x16 => {
            let dc =
                |n: usize| state.mb_is_intra[n] && !state.mb_is_i_nxn[n] && state.cbf_luma_dc[n];
            cbf_cond(
                avail_a,
                false,
                avail_a.is_some_and(dc),
                state,
                con,
                is_intra,
            ) + 2 * cbf_cond(
                avail_b,
                false,
                avail_b.is_some_and(dc),
                state,
                con,
                is_intra,
            )
        }
        BlockCat::ChromaDc => {
            let arr = if is_cr {
                &state.cbf_cr_dc
            } else {
                &state.cbf_cb_dc
            };
            let (va, vb) = (
                avail_a.is_some_and(|n| arr[n]),
                avail_b.is_some_and(|n| arr[n]),
            );
            cbf_cond(avail_a, false, va, state, con, is_intra)
                + 2 * cbf_cond(avail_b, false, vb, state, con, is_intra)
        }
        BlockCat::LumaAc16x16 | BlockCat::Luma4x4 => {
            let na = bx > 0 && state.cbf_luma_ac[state.b4_idx(bx - 1, by)];
            let nb = by > 0 && state.cbf_luma_ac[state.b4_idx(bx, by - 1)];
            cbf_cond(avail_a, (bx & 3) != 0, na, state, con, is_intra)
                + 2 * cbf_cond(avail_b, (by & 3) != 0, nb, state, con, is_intra)
        }
        BlockCat::ChromaAc => {
            let arr = if is_cr {
                &state.cbf_cr_ac
            } else {
                &state.cbf_cb_ac
            };
            let na = bx > 0 && arr[state.bc_idx(bx - 1, by)];
            let nb = by > 0 && arr[state.bc_idx(bx, by - 1)];
            cbf_cond(avail_a, (bx & 1) != 0, na, state, con, is_intra)
                + 2 * cbf_cond(avail_b, (by & 1) != 0, nb, state, con, is_intra)
        }
        BlockCat::Luma8x8 => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_cabac_block(
    cabac: &mut CabacDecoder<'_>,
    state: &PictureState,
    ctx: &CabacSliceCtx<'_>,
    cat: BlockCat,
    bx: usize,
    by: usize,
    is_cr: bool,
    is_intra: bool,
    coeffs: &mut [i32],
) -> Result<(bool, u8)> {
    let (sig_base, last_base, level_base, max_coeffs) = match cat {
        BlockCat::LumaDc16x16 => (105usize, 166usize, 227usize, 16usize),
        BlockCat::LumaAc16x16 => (120, 181, 237, 15),
        BlockCat::Luma4x4 => (134, 195, 247, 16),
        BlockCat::ChromaDc => (149, 210, 257, 4),
        BlockCat::ChromaAc => (152, 213, 266, 15),
        BlockCat::Luma8x8 => (402, 417, 426, 64),
    };
    coeffs[..max_coeffs].fill(0);

    if cat != BlockCat::Luma8x8 {
        let inc = cbf_ctx_inc(state, ctx, cat, bx, by, is_cr, is_intra);
        if cabac.decode_decision(85 + (cat as usize) * 4 + inc)? == 0 {
            return Ok((false, 0));
        }
    }

    let is_8x8 = cat == BlockCat::Luma8x8;
    let mut sig_pos = [0usize; 64];
    let mut sig_count = 0usize;
    let mut saw_last = false;
    for i in 0..(max_coeffs - 1) {
        let sig_ctx = sig_base + if is_8x8 { SIG_8X8_CTX[i] } else { i };
        if cabac.decode_decision(sig_ctx)? != 0 {
            sig_pos[sig_count] = i;
            sig_count += 1;
            let last_ctx = last_base + if is_8x8 { LAST_8X8_CTX[i] } else { i };
            if cabac.decode_decision(last_ctx)? != 0 {
                saw_last = true;
                break;
            }
        }
    }
    if !saw_last {
        sig_pos[sig_count] = max_coeffs - 1;
        sig_count += 1;
    }

    let (mut num_eq1, mut num_gt1) = (0u32, 0u32);
    let max_gt1_ctx = if cat == BlockCat::ChromaDc {
        3u32
    } else {
        4u32
    };
    for &pos in sig_pos[..sig_count].iter().rev() {
        let ctx_bin0 = level_base
            + if num_gt1 != 0 {
                0
            } else {
                (1 + num_eq1).min(4) as usize
            };
        let ctx_gt0 = level_base + 5 + num_gt1.min(max_gt1_ctx) as usize;
        let abs_m1 = cabac.decode_ueg3(ctx_bin0, ctx_gt0)?;
        let sign = cabac.decode_bypass();
        let abs_val = abs_m1
            .checked_add(1)
            .and_then(|v| i32::try_from(v).ok())
            .ok_or(Error::InvalidValue {
                field: "coeff_abs_level_minus1",
                value: i64::from(abs_m1),
                reason: "coefficient out of i32 range",
            })?;
        coeffs[pos] = if sign != 0 { -abs_val } else { abs_val };
        if abs_m1 == 0 {
            num_eq1 += 1;
        } else {
            num_gt1 += 1;
        }
    }
    Ok((true, sig_count as u8))
}

fn most_probable_mode_slice(
    state: &PictureState,
    ctx: &CabacSliceCtx<'_>,
    bx: usize,
    by: usize,
) -> u8 {
    let Some(a) = b4_avail_a(state, bx, by, ctx.first_mb) else {
        return 2;
    };
    let Some(b) = b4_avail_b(state, bx, by, ctx.first_mb) else {
        return 2;
    };
    if ctx.pps.constrained_intra_pred_flag {
        let ma = (by / 4) * state.mb_w + (bx - 1) / 4;
        let mb = (by - 1) / 4 * state.mb_w + bx / 4;
        if !state.mb_is_intra[ma] || !state.mb_is_intra[mb] {
            return 2;
        }
    }
    state.intra_4x4_mode[a].min(state.intra_4x4_mode[b])
}

fn decode_intra_nxn_mode(
    cabac: &mut CabacDecoder<'_>,
    state: &PictureState,
    ctx: &CabacSliceCtx<'_>,
    bx: usize,
    by: usize,
) -> Result<u8> {
    let pred = most_probable_mode_slice(state, ctx, bx, by);
    if cabac.decode_decision(68)? != 0 {
        Ok(pred)
    } else {
        let rem = cabac.decode_fl(3, 69)? as u8;
        Ok(if rem < pred { rem } else { rem + 1 })
    }
}

fn mark_intra_4x4_blocks(state: &mut PictureState, mb_x: usize, mb_y: usize) {
    for dy in 0..4 {
        for dx in 0..4 {
            let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
            state.deblock_info[idx].is_intra = true;
            state.deblock_info[idx].ref_poc = [None, None];
            state.deblock_info[idx].mv = [[0, 0], [0, 0]];
            state.ref_idx_l0[idx] = -1;
            state.ref_poc_l0[idx] = None;
            state.mv_l0[idx] = [0, 0];
            state.mvd_l0[idx] = [0, 0];
            state.ref_idx_l1[idx] = -1;
            state.ref_poc_l1[idx] = None;
            state.mv_l1[idx] = [0, 0];
            state.mvd_l1[idx] = [0, 0];
            state.b4_is_direct[idx] = false;
        }
    }
}

fn copy_luma_block(dst: &mut FrameBuf, px: usize, py: usize, w: usize, src: &[u8]) {
    let y_stride = dst.y_stride();
    for (row, chunk) in src.chunks_exact(w).enumerate() {
        let off = (py + row) * y_stride + px;
        dst.y[off..off + w].copy_from_slice(chunk);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_4x4_residual(
    frame: &mut FrameBuf,
    px: usize,
    py: usize,
    scan: &[i32],
    dc_override: Option<i32>,
    qp: u8,
    scale: &[u8; 16],
    scan_offset: usize,
) {
    let mut raster = [0i32; 16];
    for (k, &v) in scan.iter().enumerate() {
        raster[usize::from(ZIGZAG_4X4[k + scan_offset])] = v;
    }
    let mut dq = dequant_4x4(&raster, qp, scale);
    if let Some(dc) = dc_override {
        dq[0] = dc;
    }
    let res = inverse_4x4(&dq);
    let y_stride = frame.y_stride();
    add_residual_4x4(&mut frame.y[py * y_stride + px..], y_stride, &res);
}

fn decode_i_pcm_cabac(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let raw = cabac.read_pcm_bytes(384, "pcm_samples")?;
    copy_luma_block(frame, mb_x * 16, mb_y * 16, 16, &raw[..256]);
    let c_stride = frame.c_stride();
    for row in 0..8 {
        let off = (mb_y * 8 + row) * c_stride + mb_x * 8;
        frame.u[off..off + 8].copy_from_slice(&raw[256 + row * 8..256 + row * 8 + 8]);
        frame.v[off..off + 8].copy_from_slice(&raw[320 + row * 8..320 + row * 8 + 8]);
    }

    ctx.cur_qp = 0;
    state.mb_qp[mb_addr] = 0;
    state.mb_is_intra[mb_addr] = true;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_is_pcm[mb_addr] = true;
    state.mb_transform_8x8[mb_addr] = false;
    state.mb_skip[mb_addr] = false;
    state.mb_is_direct[mb_addr] = false;
    state.mb_cbp[mb_addr] = 0x2F;
    state.cbf_luma_dc[mb_addr] = true;
    state.cbf_cb_dc[mb_addr] = true;
    state.cbf_cr_dc[mb_addr] = true;
    state.prev_qp_delta_nz = false;
    mark_intra_4x4_blocks(state, mb_x, mb_y);

    for dy in 0..4 {
        for dx in 0..4 {
            let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
            state.nz_luma[idx] = 16;
            state.cbf_luma_ac[idx] = true;
            state.intra_4x4_mode[idx] = 2;
            state.deblock_info[idx].has_nz_coeff = false;
        }
    }
    for dy in 0..2 {
        for dx in 0..2 {
            let bc = state.bc_idx(mb_x * 2 + dx, mb_y * 2 + dy);
            state.nz_cb[bc] = 16;
            state.nz_cr[bc] = 16;
            state.cbf_cb_ac[bc] = true;
            state.cbf_cr_ac[bc] = true;
        }
    }
    cabac.reinit_after_pcm()
}

pub(crate) fn decode_i_mb_body(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    mb_type: u32,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    if mb_type == 25 {
        return decode_i_pcm_cabac(cabac, ctx, mb_x, mb_y, frame, state);
    }
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_is_intra[mb_addr] = true;
    state.mb_is_pcm[mb_addr] = false;
    state.mb_skip[mb_addr] = false;
    state.mb_is_direct[mb_addr] = false;
    if mb_type == 0 {
        decode_i_nxn_cabac(cabac, ctx, mb_x, mb_y, frame, state)?;
    } else {
        decode_i_16x16_cabac(cabac, ctx, mb_x, mb_y, mb_type, frame, state)?;
    }
    mark_intra_4x4_blocks(state, mb_x, mb_y);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_luma_8x8_block(
    cabac: &mut CabacDecoder<'_>,
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    blk8: usize,
    coded: bool,
    is_intra: bool,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let (ox, oy) = ((blk8 & 1) * 8, (blk8 >> 1) * 8);
    let mut has_nz = false;
    if coded {
        let mut scan8 = [0i32; 64];
        let (_, tc) = decode_cabac_block(
            cabac,
            state,
            ctx,
            BlockCat::Luma8x8,
            mb_x * 4 + ox / 4,
            mb_y * 4 + oy / 4,
            false,
            is_intra,
            &mut scan8,
        )?;
        has_nz = tc > 0;
        if has_nz {
            let mut coeffs8 = [0i32; 64];
            for (k, &v) in scan8.iter().enumerate() {
                coeffs8[usize::from(ZIGZAG_8X8[k])] = v;
            }
            let scale = &ctx.scaling.scaling_8x8[usize::from(!is_intra)];
            let res = inverse_8x8(&dequant_8x8(&coeffs8, ctx.cur_qp, scale));
            let y_stride = frame.y_stride();
            let off = (mb_y * 16 + oy) * y_stride + mb_x * 16 + ox;
            add_residual_8x8(&mut frame.y[off..], y_stride, &res);
        }
    }
    for dy in 0..2 {
        for dx in 0..2 {
            let idx = state.b4_idx(mb_x * 4 + ox / 4 + dx, mb_y * 4 + oy / 4 + dy);
            state.cbf_luma_ac[idx] = coded;
            state.nz_luma[idx] = u8::from(has_nz);
            state.deblock_info[idx].has_nz_coeff = has_nz;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_luma_4x4_block(
    cabac: &mut CabacDecoder<'_>,
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    ox: u8,
    oy: u8,
    coded: bool,
    is_intra: bool,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let (bx, by) = (
        mb_x * 4 + usize::from(ox / 4),
        mb_y * 4 + usize::from(oy / 4),
    );
    let idx = state.b4_idx(bx, by);
    if !coded {
        state.cbf_luma_ac[idx] = false;
        state.nz_luma[idx] = 0;
        state.deblock_info[idx].has_nz_coeff = false;
        return Ok(());
    }
    let mut scan_c = [0i32; 16];
    let (cbf, tc) = decode_cabac_block(
        cabac,
        state,
        ctx,
        BlockCat::Luma4x4,
        bx,
        by,
        false,
        is_intra,
        &mut scan_c,
    )?;
    state.cbf_luma_ac[idx] = cbf;
    state.nz_luma[idx] = tc;
    state.deblock_info[idx].has_nz_coeff = tc > 0;
    if tc > 0 {
        let scale = &ctx.scaling.scaling_4x4[if is_intra { 0 } else { 3 }];
        apply_4x4_residual(
            frame,
            mb_x * 16 + usize::from(ox),
            mb_y * 16 + usize::from(oy),
            &scan_c,
            None,
            ctx.cur_qp,
            scale,
            0,
        );
    }
    Ok(())
}

fn decode_use_8x8(
    cabac: &mut CabacDecoder<'_>,
    state: &PictureState,
    mb_x: usize,
    mb_y: usize,
    first_mb: usize,
) -> Result<bool> {
    let inc = mb_ctx_inc(state, mb_x, mb_y, first_mb, |n| state.mb_transform_8x8[n]);
    Ok(cabac.decode_decision(399 + inc)? != 0)
}

fn decode_i_nxn_cabac(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_is_i_nxn[mb_addr] = true;
    state.cbf_luma_dc[mb_addr] = false;

    let use_8x8 =
        ctx.pps.transform_8x8_mode_flag && decode_use_8x8(cabac, state, mb_x, mb_y, ctx.first_mb)?;
    state.mb_transform_8x8[mb_addr] = use_8x8;

    let (mut modes_4x4, mut modes_8x8) = ([2u8; 16], [2u8; 4]);
    if use_8x8 {
        for (blk8, mode_slot) in modes_8x8.iter_mut().enumerate() {
            let (bx, by) = (mb_x * 4 + (blk8 & 1) * 2, mb_y * 4 + (blk8 >> 1) * 2);
            let mode = decode_intra_nxn_mode(cabac, state, ctx, bx, by)?;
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
            let (bx, by) = (
                mb_x * 4 + usize::from(ox / 4),
                mb_y * 4 + usize::from(oy / 4),
            );
            let mode = decode_intra_nxn_mode(cabac, state, ctx, bx, by)?;
            modes_4x4[blk_idx] = mode;
            let idx = state.b4_idx(bx, by);
            state.intra_4x4_mode[idx] = mode;
        }
    }

    let chroma_mode = decode_intra_chroma_pred_mode(cabac, state, mb_x, mb_y, ctx.first_mb)?;
    state.intra_chroma_mode[mb_addr] = chroma_mode as u8;
    let (cbp_luma, cbp_chroma) = decode_cbp_cabac(cabac, state, mb_x, mb_y, ctx.first_mb)?;
    decode_qp_if_coded(cabac, state, ctx, mb_addr, cbp_luma != 0 || cbp_chroma != 0)?;

    let y_stride = frame.y_stride();
    if use_8x8 {
        for (blk8, &mode_u8) in modes_8x8.iter().enumerate() {
            let (px, py) = (mb_x * 16 + (blk8 & 1) * 8, mb_y * 16 + (blk8 >> 1) * 8);
            let mode = Intra4x4Mode::from_u8(mode_u8).unwrap_or(Intra4x4Mode::Dc);
            let ref8 = gather_intra_8x8_ref(&frame.y, y_stride, frame.coded_width, px, py);
            let mut pred = [0u8; 64];
            predict_8x8(mode, &ref8, &mut pred, 8);
            copy_luma_block(frame, px, py, 8, &pred);
            decode_luma_8x8_block(
                cabac,
                ctx,
                mb_x,
                mb_y,
                blk8,
                (cbp_luma & (1 << blk8)) != 0,
                true,
                frame,
                state,
            )?;
        }
    } else {
        for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
            let (px, py) = (mb_x * 16 + usize::from(ox), mb_y * 16 + usize::from(oy));
            let mode = Intra4x4Mode::from_u8(modes_4x4[blk_idx]).unwrap_or(Intra4x4Mode::Dc);
            let ref4 = gather_intra_4x4_ref(&frame.y, y_stride, frame.coded_width, px, py, blk_idx);
            let mut pred = [0u8; 16];
            predict_4x4(mode, &ref4, &mut pred, 4);
            copy_luma_block(frame, px, py, 4, &pred);
            decode_luma_4x4_block(
                cabac,
                ctx,
                mb_x,
                mb_y,
                ox,
                oy,
                (cbp_luma & (1 << (blk_idx / 4))) != 0,
                true,
                frame,
                state,
            )?;
        }
    }

    write_intra_chroma_pred(frame, mb_x, mb_y, chroma_mode);
    decode_chroma_residual_cabac(cabac, ctx, mb_x, mb_y, cbp_chroma, true, frame, state)
}

fn decode_i_16x16_cabac(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    mb_type: u32,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_transform_8x8[mb_addr] = false;

    let t = mb_type - 1;
    let pred_mode = Intra16x16Mode::from_u8((t % 4) as u8).unwrap_or(Intra16x16Mode::Dc);
    let cbp_chroma = ((t / 4) % 3) as u8;
    let cbp_luma = if t >= 12 { 15u8 } else { 0u8 };
    state.mb_cbp[mb_addr] = (cbp_chroma << 4) | cbp_luma;

    let chroma_mode = decode_intra_chroma_pred_mode(cabac, state, mb_x, mb_y, ctx.first_mb)?;
    state.intra_chroma_mode[mb_addr] = chroma_mode as u8;
    decode_qp_if_coded(cabac, state, ctx, mb_addr, true)?;

    let ref16 = gather_intra_16x16_ref(&frame.y, frame.y_stride(), mb_x * 16, mb_y * 16);
    let mut pred16 = [0u8; 256];
    predict_16x16(pred_mode, &ref16, &mut pred16, 16);
    copy_luma_block(frame, mb_x * 16, mb_y * 16, 16, &pred16);

    let mut dc_scan = [0i32; 16];
    state.cbf_luma_dc[mb_addr] = decode_cabac_block(
        cabac,
        state,
        ctx,
        BlockCat::LumaDc16x16,
        mb_x * 4,
        mb_y * 4,
        false,
        true,
        &mut dc_scan,
    )?
    .0;
    let mut dc_raster = [0i32; 16];
    for (k, &v) in dc_scan.iter().enumerate() {
        dc_raster[usize::from(ZIGZAG_4X4[k])] = v;
    }
    let dc_dq = dequant_luma_dc_4x4(
        &inverse_hadamard_4x4(&dc_raster),
        ctx.cur_qp,
        ctx.scaling.scaling_4x4[0][0],
    );

    for &(ox, oy) in &BLOCK_4X4_XY {
        let (bx, by) = (
            mb_x * 4 + usize::from(ox / 4),
            mb_y * 4 + usize::from(oy / 4),
        );
        let dc_pos = usize::from(oy / 4) * 4 + usize::from(ox / 4);
        let mut ac_scan = [0i32; 15];
        let (cbf, tc) = if cbp_luma != 0 {
            decode_cabac_block(
                cabac,
                state,
                ctx,
                BlockCat::LumaAc16x16,
                bx,
                by,
                false,
                true,
                &mut ac_scan,
            )?
        } else {
            (false, 0)
        };
        let idx = state.b4_idx(bx, by);
        state.cbf_luma_ac[idx] = cbf;
        state.nz_luma[idx] = tc;
        let has_nz = tc > 0 || dc_dq[dc_pos] != 0;
        state.deblock_info[idx].has_nz_coeff = has_nz;
        if has_nz {
            apply_4x4_residual(
                frame,
                mb_x * 16 + usize::from(ox),
                mb_y * 16 + usize::from(oy),
                &ac_scan,
                Some(dc_dq[dc_pos]),
                ctx.cur_qp,
                &ctx.scaling.scaling_4x4[0],
                1,
            );
        }
    }

    write_intra_chroma_pred(frame, mb_x, mb_y, chroma_mode);
    decode_chroma_residual_cabac(cabac, ctx, mb_x, mb_y, cbp_chroma, true, frame, state)
}

#[allow(clippy::too_many_arguments)]
fn decode_chroma_residual_cabac(
    cabac: &mut CabacDecoder<'_>,
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    cbp_chroma: u8,
    is_intra: bool,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    if cbp_chroma == 0 {
        state.cbf_cb_dc[mb_addr] = false;
        state.cbf_cr_dc[mb_addr] = false;
        for blk in 0..4usize {
            let bc = state.bc_idx(mb_x * 2 + (blk & 1), mb_y * 2 + (blk >> 1));
            state.nz_cb[bc] = 0;
            state.nz_cr[bc] = 0;
            state.cbf_cb_ac[bc] = false;
            state.cbf_cr_ac[bc] = false;
        }
        return Ok(());
    }

    let (mut dc_u, mut dc_v) = ([0i32; 4], [0i32; 4]);
    state.cbf_cb_dc[mb_addr] = decode_cabac_block(
        cabac,
        state,
        ctx,
        BlockCat::ChromaDc,
        mb_x * 2,
        mb_y * 2,
        false,
        is_intra,
        &mut dc_u,
    )?
    .0;
    state.cbf_cr_dc[mb_addr] = decode_cabac_block(
        cabac,
        state,
        ctx,
        BlockCat::ChromaDc,
        mb_x * 2,
        mb_y * 2,
        true,
        is_intra,
        &mut dc_v,
    )?
    .0;

    let (mut ac_u, mut ac_v) = ([[0i32; 16]; 4], [[0i32; 16]; 4]);
    let (mut tc_u, mut tc_v) = ([0u8; 4], [0u8; 4]);
    for is_cr in [false, true] {
        for blk in 0..4usize {
            let (bx, by) = (mb_x * 2 + (blk & 1), mb_y * 2 + (blk >> 1));
            let bc = state.bc_idx(bx, by);
            let mut cbf = false;
            if cbp_chroma == 2 {
                let mut ac = [0i32; 15];
                let (c, tc) = decode_cabac_block(
                    cabac,
                    state,
                    ctx,
                    BlockCat::ChromaAc,
                    bx,
                    by,
                    is_cr,
                    is_intra,
                    &mut ac,
                )?;
                cbf = c;
                let (dst_ac, dst_tc) = if is_cr {
                    (&mut ac_v[blk], &mut tc_v[blk])
                } else {
                    (&mut ac_u[blk], &mut tc_u[blk])
                };
                *dst_tc = tc;
                for (k, &v) in ac.iter().enumerate() {
                    dst_ac[usize::from(ZIGZAG_4X4[k + 1])] = v;
                }
            }
            if is_cr {
                state.cbf_cr_ac[bc] = cbf;
            } else {
                state.cbf_cb_ac[bc] = cbf;
            }
        }
    }

    recon_chroma_from_coeffs(
        ctx.pps,
        ctx.scaling,
        mb_x,
        mb_y,
        ctx.cur_qp,
        is_intra,
        &dc_u,
        &dc_v,
        &ac_u,
        &ac_v,
        &tc_u,
        &tc_v,
        frame,
        state,
    );
    Ok(())
}

fn decode_p_mb_body(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    mb_type: u32,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_is_intra[mb_addr] = false;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_is_pcm[mb_addr] = false;
    state.mb_skip[mb_addr] = false;
    state.mb_is_direct[mb_addr] = false;
    state.cbf_luma_dc[mb_addr] = false;

    let mut sub_mb_types = [0u8; 4];
    if mb_type == 3 {
        for slot in &mut sub_mb_types {
            *slot = decode_sub_mb_type_p(cabac)?;
        }
    }

    let parts: &[(usize, usize, usize, usize)] = match mb_type {
        0 => &[(0, 0, 16, 16)],
        1 => &[(0, 0, 16, 8), (0, 8, 16, 8)],
        2 => &[(0, 0, 8, 16), (8, 0, 8, 16)],
        _ => &[(0, 0, 8, 8), (8, 0, 8, 8), (0, 8, 8, 8), (8, 8, 8, 8)],
    };

    let mut ref_indices = [0u32; 4];
    for (p, &(ox, oy, pw, ph)) in parts.iter().enumerate() {
        let r_idx = decode_ref_idx_cabac(
            cabac,
            state,
            &state.ref_idx_l0,
            ctx.sh.num_ref_idx_l0_active,
            "ref_idx_l0",
            mb_x * 4 + ox / 4,
            mb_y * 4 + oy / 4,
            ctx.first_mb,
        )?;
        ref_indices[p] = r_idx;
        for dy in (oy / 4)..((oy + ph) / 4) {
            for dx in (ox / 4)..((ox + pw) / 4) {
                let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
                state.ref_idx_l0[idx] = r_idx as i8;
            }
        }
    }

    for (p, &(ox, oy, pw, ph)) in parts.iter().enumerate() {
        let sub_parts: &[(usize, usize, usize, usize)] = if mb_type == 3 {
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
            let mvp = mvp_partition(
                state,
                bx,
                by,
                spw / 4,
                ref_indices[p] as i8,
                mb_type,
                p,
                ctx.first_mb,
            );
            let mvd = decode_mvd_comp(cabac, state, &state.mvd_l0, bx, by, ctx.first_mb, "mvd_l0")?;
            let mv = [mvp[0].wrapping_add(mvd[0]), mvp[1].wrapping_add(mvd[1])];
            for dy in (py / 4)..((py + sph) / 4) {
                for dx in (px / 4)..((px + spw) / 4) {
                    let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
                    state.mvd_l0[idx] = mvd;
                }
            }
            mc_p_partition(
                ctx.pps,
                ctx.sh,
                ctx.dpb,
                ctx.ref_l0,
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

    let no_sub_lt_8x8 = mb_type != 3 || sub_mb_types.iter().all(|&s| s == 0);
    decode_inter_residual_cabac(cabac, ctx, mb_x, mb_y, no_sub_lt_8x8, frame, state)
}

pub(crate) fn decode_inter_residual_cabac(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    no_sub_lt_8x8: bool,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    let (cbp_luma, cbp_chroma) = decode_cbp_cabac(cabac, state, mb_x, mb_y, ctx.first_mb)?;
    let use_8x8 = ctx.pps.transform_8x8_mode_flag
        && no_sub_lt_8x8
        && cbp_luma != 0
        && decode_use_8x8(cabac, state, mb_x, mb_y, ctx.first_mb)?;
    state.mb_transform_8x8[mb_addr] = use_8x8;
    decode_qp_if_coded(cabac, state, ctx, mb_addr, cbp_luma != 0 || cbp_chroma != 0)?;

    if use_8x8 {
        for blk8 in 0..4usize {
            decode_luma_8x8_block(
                cabac,
                ctx,
                mb_x,
                mb_y,
                blk8,
                (cbp_luma & (1 << blk8)) != 0,
                false,
                frame,
                state,
            )?;
        }
    } else {
        for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
            decode_luma_4x4_block(
                cabac,
                ctx,
                mb_x,
                mb_y,
                ox,
                oy,
                (cbp_luma & (1 << (blk_idx / 4))) != 0,
                false,
                frame,
                state,
            )?;
        }
    }

    decode_chroma_residual_cabac(cabac, ctx, mb_x, mb_y, cbp_chroma, false, frame, state)
}
