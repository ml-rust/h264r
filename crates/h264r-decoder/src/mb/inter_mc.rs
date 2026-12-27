use h264r_common::deblock::BlockDeblockInfo;
use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;
use h264r_common::inter::{apply_uni_weight, mc_chroma, mc_luma};
use h264r_common::params::Pps;

use crate::cabac_mb::{CabacSliceCtx, b4_avail_a, b4_avail_b, mvp_partition_list};
use crate::dpb::Dpb;
use crate::slice::SliceHeader;

use super::PictureState;

/// Predict and store a `P_Skip` macroblock (Clause 8.4.1.1).
pub(crate) fn decode_p_skip_mb(
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let mb_addr = mb_y * state.mb_w + mb_x;
    state.mb_qp[mb_addr] = ctx.cur_qp;
    state.mb_skip[mb_addr] = true;
    state.prev_qp_delta_nz = false;

    let (bx, by) = (mb_x * 4, mb_y * 4);
    let still = |neighbor: Option<usize>| {
        neighbor.is_none_or(|i| state.ref_idx_l0[i] == 0 && state.mv_l0[i] == [0, 0])
    };
    let mv = if still(b4_avail_a(state, bx, by, ctx.first_mb))
        || still(b4_avail_b(state, bx, by, ctx.first_mb))
    {
        [0, 0]
    } else {
        mvp_partition_list(
            state,
            &state.mv_l0,
            &state.ref_idx_l0,
            bx,
            by,
            4,
            0,
            0,
            0,
            ctx.first_mb,
        )
    };
    mc_p_partition(
        ctx.pps, ctx.sh, ctx.dpb, ctx.ref_l0, 0, mv, mb_x, mb_y, 0, 0, 16, 16, frame, state,
    )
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
