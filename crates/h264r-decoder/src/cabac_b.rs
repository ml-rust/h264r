//! CABAC macroblock syntax decoding for B slices (ITU-T H.264 Clause 7.3.5 / 8.4 / 9.3).

use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;

use crate::b_motion::{MotionBits, decode_b_motion, mc_direct_mb};
use crate::cabac::CabacDecoder;
use crate::cabac_mb::{
    CabacSliceCtx, decode_i_mb_body, decode_i16x16_suffix, decode_inter_residual_cabac, mb_ctx_inc,
};
use crate::mb::PictureState;

/// Decode all macroblocks of a CABAC B slice into `frame` and `state`.
pub(crate) fn decode_b_slice_cabac(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<usize> {
    let total_mbs = state.mb_w * state.mb_h;
    let mut mb_addr = ctx.first_mb;
    loop {
        if mb_addr >= total_mbs {
            return Err(Error::InvalidSyntax {
                field: "end_of_slice_flag",
                reason: "CABAC B slice exceeded total macroblocks without termination",
            });
        }
        let (mb_x, mb_y) = (mb_addr % state.mb_w, mb_addr / state.mb_w);
        let skip_ctx = 24 + mb_ctx_inc(state, mb_x, mb_y, ctx.first_mb, |n| !state.mb_skip[n]);
        if cabac.decode_decision(skip_ctx)? != 0 {
            decode_b_skip_mb(ctx, mb_x, mb_y, frame, state)?;
        } else {
            decode_b_mb_cabac(cabac, ctx, mb_x, mb_y, frame, state)?;
        }
        mb_addr += 1;
        if cabac.decode_terminate() != 0 {
            break;
        }
    }
    Ok(mb_addr)
}

fn decode_b_mb_type(
    cabac: &mut CabacDecoder<'_>,
    state: &PictureState,
    mb_x: usize,
    mb_y: usize,
    first_mb: usize,
) -> Result<u32> {
    let inc = mb_ctx_inc(state, mb_x, mb_y, first_mb, |n| {
        !state.mb_skip[n] && !state.mb_is_direct[n]
    });
    if cabac.decode_decision(27 + inc)? == 0 {
        return Ok(0);
    }
    if cabac.decode_decision(30)? == 0 {
        let b2 = u32::from(cabac.decode_decision(32)?);
        return Ok(1 + b2);
    }
    if cabac.decode_decision(31)? == 0 {
        let b3 = u32::from(cabac.decode_decision(32)?);
        let b4 = u32::from(cabac.decode_decision(32)?);
        let b5 = u32::from(cabac.decode_decision(32)?);
        return Ok(3 + ((b3 << 2) | (b4 << 1) | b5));
    }
    if cabac.decode_decision(32)? == 0 {
        let b4 = u32::from(cabac.decode_decision(32)?);
        let b5 = u32::from(cabac.decode_decision(32)?);
        let b6 = u32::from(cabac.decode_decision(32)?);
        return Ok(12 + ((b4 << 2) | (b5 << 1) | b6));
    }
    let b4 = cabac.decode_decision(32)?;
    let b5 = cabac.decode_decision(32)?;
    match (b4, b5) {
        (0, 0) => {
            let b6 = u32::from(cabac.decode_decision(32)?);
            Ok(20 + b6)
        }
        (0, 1) => {
            if cabac.decode_decision(32)? == 0 {
                Ok(23)
            } else if cabac.decode_terminate() != 0 {
                Ok(23 + 25)
            } else {
                Ok(23 + decode_i16x16_suffix(cabac, 33, 34, 34, 35, 35)?)
            }
        }
        (1, 0) => Ok(11),
        _ => Ok(22),
    }
}

fn decode_b_skip_mb(
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_qp[mb_addr] = ctx.cur_qp;
    state.mb_is_intra[mb_addr] = false;
    state.mb_skip[mb_addr] = true;
    state.mb_is_direct[mb_addr] = true;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_is_pcm[mb_addr] = false;
    state.mb_transform_8x8[mb_addr] = false;
    state.mb_cbp[mb_addr] = 0;
    state.cbf_luma_dc[mb_addr] = false;
    state.cbf_cb_dc[mb_addr] = false;
    state.cbf_cr_dc[mb_addr] = false;
    state.prev_qp_delta_nz = false;

    mc_direct_mb(ctx, mb_x, mb_y, frame, state)?;

    for dy in 0..4usize {
        for dx in 0..4usize {
            let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
            state.nz_luma[idx] = 0;
            state.cbf_luma_ac[idx] = false;
            state.deblock_info[idx].has_nz_coeff = false;
        }
    }
    for dy in 0..2usize {
        for dx in 0..2usize {
            let bc = state.bc_idx(mb_x * 2 + dx, mb_y * 2 + dy);
            state.nz_cb[bc] = 0;
            state.nz_cr[bc] = 0;
            state.cbf_cb_ac[bc] = false;
            state.cbf_cr_ac[bc] = false;
        }
    }
    Ok(())
}

fn decode_b_mb_cabac(
    cabac: &mut CabacDecoder<'_>,
    ctx: &mut CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_type = decode_b_mb_type(cabac, state, mb_x, mb_y, ctx.first_mb)?;
    if mb_type >= 23 {
        return decode_i_mb_body(cabac, ctx, mb_x, mb_y, mb_type - 23, frame, state);
    }
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_is_intra[mb_addr] = false;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_is_pcm[mb_addr] = false;
    state.mb_skip[mb_addr] = false;
    state.cbf_luma_dc[mb_addr] = false;

    state.mb_is_direct[mb_addr] = mb_type == 0;
    let no_sub_lt_8x8 = if mb_type == 0 {
        mc_direct_mb(ctx, mb_x, mb_y, frame, state)?;
        ctx.direct_8x8_inference_flag
    } else {
        let bits = &mut MotionBits::Cabac(cabac);
        decode_b_motion(bits, ctx, mb_x, mb_y, mb_type, frame, state)?
    };
    decode_inter_residual_cabac(cabac, ctx, mb_x, mb_y, no_sub_lt_8x8, frame, state)
}
