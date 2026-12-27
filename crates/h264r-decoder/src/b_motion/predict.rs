//! Sample prediction of one B partition, with default, explicit, or implicit weights.

use h264r_common::deblock::BlockDeblockInfo;
use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;
use h264r_common::inter::{
    apply_bi_weight, apply_uni_weight, avg_pred, implicit_weights, mc_chroma, mc_luma,
};

use crate::cabac_mb::CabacSliceCtx;
use crate::dpb::RefStatus;
use crate::mb::PictureState;

#[allow(clippy::too_many_arguments)]
fn mc_ref_planes(
    rp: &crate::dpb::DpbPicture,
    mv: [i16; 2],
    mb_x: usize,
    mb_y: usize,
    ox: usize,
    oy: usize,
    pw: usize,
    ph: usize,
    py: &mut [u8],
    pu: &mut [u8],
    pv: &mut [u8],
) {
    let (cw, ch, cox, coy) = (pw / 2, ph / 2, ox / 2, oy / 2);
    mc_luma(
        &rp.frame.y,
        rp.frame.y_stride(),
        rp.frame.coded_width,
        rp.frame.coded_height,
        (mb_x * 16 + ox) as i32 * 4 + i32::from(mv[0]),
        (mb_y * 16 + oy) as i32 * 4 + i32::from(mv[1]),
        pw,
        ph,
        py,
        pw,
    );
    mc_chroma(
        &rp.frame.u,
        rp.frame.c_stride(),
        rp.frame.coded_width / 2,
        rp.frame.coded_height / 2,
        (mb_x * 8 + cox) as i32 * 8 + i32::from(mv[0]),
        (mb_y * 8 + coy) as i32 * 8 + i32::from(mv[1]),
        cw,
        ch,
        pu,
        cw,
    );
    mc_chroma(
        &rp.frame.v,
        rp.frame.c_stride(),
        rp.frame.coded_width / 2,
        rp.frame.coded_height / 2,
        (mb_x * 8 + cox) as i32 * 8 + i32::from(mv[0]),
        (mb_y * 8 + coy) as i32 * 8 + i32::from(mv[1]),
        cw,
        ch,
        pv,
        cw,
    );
}

#[allow(clippy::too_many_arguments)]
pub(super) fn mc_b_partition(
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    ox: usize,
    oy: usize,
    pw: usize,
    ph: usize,
    use_l0: bool,
    ref0_i: usize,
    mv0: [i16; 2],
    mvd0: [i16; 2],
    use_l1: bool,
    ref1_i: usize,
    mv1: [i16; 2],
    mvd1: [i16; 2],
    is_direct: bool,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    if pw > 16 || ph > 16 || !pw.is_multiple_of(2) || !ph.is_multiple_of(2) {
        return Err(Error::InvalidState {
            operation: "mc_b_partition",
            reason: "invalid partition dimensions",
        });
    }

    let rp0 = if use_l0 {
        let dpb_idx = *ctx.ref_l0.get(ref0_i).ok_or(Error::InvalidValue {
            field: "ref_idx_l0",
            value: ref0_i as i64,
            reason: "out of RefPicList0 bounds",
        })?;
        Some(ctx.dpb.get(dpb_idx).ok_or(Error::InvalidState {
            operation: "mc_b_partition",
            reason: "missing L0 reference picture in DPB",
        })?)
    } else {
        None
    };

    let rp1 = if use_l1 {
        let dpb_idx = *ctx.ref_l1.get(ref1_i).ok_or(Error::InvalidValue {
            field: "ref_idx_l1",
            value: ref1_i as i64,
            reason: "out of RefPicList1 bounds",
        })?;
        Some(ctx.dpb.get(dpb_idx).ok_or(Error::InvalidState {
            operation: "mc_b_partition",
            reason: "missing L1 reference picture in DPB",
        })?)
    } else {
        None
    };

    let cw = pw / 2;
    let ch = ph / 2;
    let cox = ox / 2;
    let coy = oy / 2;

    let mut py0 = [0u8; 256];
    let mut pu0 = [0u8; 64];
    let mut pv0 = [0u8; 64];
    let mut py1 = [0u8; 256];
    let mut pu1 = [0u8; 64];
    let mut pv1 = [0u8; 64];

    if let Some(rp) = rp0 {
        mc_ref_planes(
            rp,
            mv0,
            mb_x,
            mb_y,
            ox,
            oy,
            pw,
            ph,
            &mut py0[..pw * ph],
            &mut pu0[..cw * ch],
            &mut pv0[..cw * ch],
        );
    }
    if let Some(rp) = rp1 {
        mc_ref_planes(
            rp,
            mv1,
            mb_x,
            mb_y,
            ox,
            oy,
            pw,
            ph,
            &mut py1[..pw * ph],
            &mut pu1[..cw * ch],
            &mut pv1[..cw * ch],
        );
    }

    let mut fy = [0u8; 256];
    let mut fu = [0u8; 64];
    let mut fv = [0u8; 64];
    combine_b_pred(
        ctx,
        rp0,
        rp1,
        ref0_i,
        ref1_i,
        pw,
        ph,
        &py0[..pw * ph],
        &pu0[..cw * ch],
        &pv0[..cw * ch],
        &py1[..pw * ph],
        &pu1[..cw * ch],
        &pv1[..cw * ch],
        &mut fy[..pw * ph],
        &mut fu[..cw * ch],
        &mut fv[..cw * ch],
    )?;

    let y_stride = frame.y_stride();
    let c_stride = frame.c_stride();
    for row in 0..ph {
        let off = (mb_y * 16 + oy + row) * y_stride + mb_x * 16 + ox;
        frame.y[off..off + pw].copy_from_slice(&fy[row * pw..row * pw + pw]);
    }
    for row in 0..ch {
        let off = (mb_y * 8 + coy + row) * c_stride + mb_x * 8 + cox;
        frame.u[off..off + cw].copy_from_slice(&fu[row * cw..row * cw + cw]);
        frame.v[off..off + cw].copy_from_slice(&fv[row * cw..row * cw + cw]);
    }

    let poc0 = rp0.map(|p| p.poc);
    let poc1 = rp1.map(|p| p.poc);
    for dy in (oy / 4)..((oy + ph) / 4) {
        for dx in (ox / 4)..((ox + pw) / 4) {
            let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
            state.mv_l0[idx] = if use_l0 { mv0 } else { [0, 0] };
            state.mvd_l0[idx] = if use_l0 && !is_direct { mvd0 } else { [0, 0] };
            state.ref_idx_l0[idx] = if use_l0 { ref0_i as i8 } else { -1 };
            state.ref_poc_l0[idx] = poc0;
            state.mv_l1[idx] = if use_l1 { mv1 } else { [0, 0] };
            state.mvd_l1[idx] = if use_l1 && !is_direct { mvd1 } else { [0, 0] };
            state.ref_idx_l1[idx] = if use_l1 { ref1_i as i8 } else { -1 };
            state.ref_poc_l1[idx] = poc1;
            state.b4_is_direct[idx] = is_direct;
            state.deblock_info[idx] = BlockDeblockInfo {
                is_intra: false,
                has_nz_coeff: false,
                ref_poc: [poc0, poc1],
                mv: [
                    if use_l0 { mv0 } else { [0, 0] },
                    if use_l1 { mv1 } else { [0, 0] },
                ],
            };
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn combine_b_pred(
    ctx: &CabacSliceCtx<'_>,
    rp0: Option<&crate::dpb::DpbPicture>,
    rp1: Option<&crate::dpb::DpbPicture>,
    ref0_i: usize,
    ref1_i: usize,
    pw: usize,
    ph: usize,
    py0: &[u8],
    pu0: &[u8],
    pv0: &[u8],
    py1: &[u8],
    pu1: &[u8],
    pv1: &[u8],
    fy: &mut [u8],
    fu: &mut [u8],
    fv: &mut [u8],
) -> Result<()> {
    let cw = pw / 2;
    let ch = ph / 2;
    match (rp0, rp1) {
        (Some(p0), Some(p1)) => match ctx.pps.weighted_bipred_idc {
            1 => {
                let pwt = ctx
                    .sh
                    .pred_weight_table
                    .as_ref()
                    .ok_or(Error::InvalidState {
                        operation: "combine_b_pred",
                        reason: "missing pred_weight_table for explicit bipred",
                    })?;
                let &(w0y, w0u, w0v) = pwt.l0.get(ref0_i).ok_or(Error::InvalidValue {
                    field: "ref_idx_l0",
                    value: ref0_i as i64,
                    reason: "out of pred_weight_table L0 bounds",
                })?;
                let &(w1y, w1u, w1v) = pwt.l1.get(ref1_i).ok_or(Error::InvalidValue {
                    field: "ref_idx_l1",
                    value: ref1_i as i64,
                    reason: "out of pred_weight_table L1 bounds",
                })?;
                apply_bi_weight(py0, pw, py1, pw, pw, ph, pwt.luma_log2_wd, w0y, w1y, fy, pw);
                apply_bi_weight(
                    pu0,
                    cw,
                    pu1,
                    cw,
                    cw,
                    ch,
                    pwt.chroma_log2_wd,
                    w0u,
                    w1u,
                    fu,
                    cw,
                );
                apply_bi_weight(
                    pv0,
                    cw,
                    pv1,
                    cw,
                    cw,
                    ch,
                    pwt.chroma_log2_wd,
                    w0v,
                    w1v,
                    fv,
                    cw,
                );
            }
            2 if p0.ref_status == RefStatus::ShortTerm && p1.ref_status == RefStatus::ShortTerm => {
                let (w0, w1) = implicit_weights(ctx.cur_poc, p0.poc, p1.poc);
                apply_bi_weight(py0, pw, py1, pw, pw, ph, 5, w0, w1, fy, pw);
                apply_bi_weight(pu0, cw, pu1, cw, cw, ch, 5, w0, w1, fu, cw);
                apply_bi_weight(pv0, cw, pv1, cw, cw, ch, 5, w0, w1, fv, cw);
            }
            _ => {
                avg_pred(py0, pw, py1, pw, pw, ph, fy, pw);
                avg_pred(pu0, cw, pu1, cw, cw, ch, fu, cw);
                avg_pred(pv0, cw, pv1, cw, cw, ch, fv, cw);
            }
        },
        (Some(_), None) => apply_uni_or_copy(ctx, true, ref0_i, pw, ph, py0, pu0, pv0, fy, fu, fv)?,
        (None, Some(_)) => {
            apply_uni_or_copy(ctx, false, ref1_i, pw, ph, py1, pu1, pv1, fy, fu, fv)?
        }
        (None, None) => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_uni_or_copy(
    ctx: &CabacSliceCtx<'_>,
    is_l0: bool,
    ref_i: usize,
    pw: usize,
    ph: usize,
    py: &[u8],
    pu: &[u8],
    pv: &[u8],
    fy: &mut [u8],
    fu: &mut [u8],
    fv: &mut [u8],
) -> Result<()> {
    let cw = pw / 2;
    let ch = ph / 2;
    if ctx.pps.weighted_bipred_idc == 1
        && let Some(ref pwt) = ctx.sh.pred_weight_table
    {
        let (list, field, reason) = if is_l0 {
            (&pwt.l0, "ref_idx_l0", "out of pred_weight_table L0 bounds")
        } else {
            (&pwt.l1, "ref_idx_l1", "out of pred_weight_table L1 bounds")
        };
        let &(wy, wu, wv) = list.get(ref_i).ok_or(Error::InvalidValue {
            field,
            value: ref_i as i64,
            reason,
        })?;
        apply_uni_weight(py, pw, pw, ph, pwt.luma_log2_wd, wy, fy, pw);
        apply_uni_weight(pu, cw, cw, ch, pwt.chroma_log2_wd, wu, fu, cw);
        apply_uni_weight(pv, cw, cw, ch, pwt.chroma_log2_wd, wv, fv, cw);
    } else {
        fy.copy_from_slice(py);
        fu.copy_from_slice(pu);
        fv.copy_from_slice(pv);
    }
    Ok(())
}
