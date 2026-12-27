//! Direct prediction of B macroblocks, spatial and temporal (ITU-T H.264 Clause 8.4.1.2).

use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;

use super::predict::mc_b_partition;
use crate::cabac_mb::{CabacSliceCtx, b4_avail_a, b4_avail_b, b4_avail_c_or_d, mvp_partition_list};
use crate::dpb::RefStatus;
use crate::mb::PictureState;

#[inline]
fn min_non_neg(vals: [i8; 3]) -> i8 {
    let mut best = -1i8;
    for v in vals {
        if v >= 0 && (best < 0 || v < best) {
            best = v;
        }
    }
    best
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct DirectBlk {
    use_l0: bool,
    ref0: usize,
    mv0: [i16; 2],
    use_l1: bool,
    ref1: usize,
    mv1: [i16; 2],
}

#[inline]
fn col_b4_idx(
    state: &PictureState,
    bx: usize,
    by: usize,
    dx: usize,
    dy: usize,
    direct_8x8: bool,
) -> usize {
    let col_dx = if direct_8x8 { (dx / 2) * 3 } else { dx };
    let col_dy = if direct_8x8 { (dy / 2) * 3 } else { dy };
    state.b4_idx(bx + col_dx, by + col_dy)
}

/// Derive the motion of all sixteen 4x4 blocks of a direct macroblock (Clause 8.4.1.2).
pub(super) fn derive_direct_blocks(
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    state: &PictureState,
) -> Result<[DirectBlk; 16]> {
    let &col_dpb_idx = ctx.ref_l1.first().ok_or(Error::InvalidState {
        operation: "derive_direct_blocks",
        reason: "RefPicList1 is empty",
    })?;
    let col_pic = ctx.dpb.get(col_dpb_idx).ok_or(Error::InvalidState {
        operation: "derive_direct_blocks",
        reason: "missing collocated L1 picture in DPB",
    })?;

    let bx = mb_x * 4;
    let by = mb_y * 4;
    let mut blocks = [DirectBlk {
        use_l0: false,
        ref0: 0,
        mv0: [0, 0],
        use_l1: false,
        ref1: 0,
        mv1: [0, 0],
    }; 16];

    if ctx.sh.direct_spatial_mv_pred_flag {
        // Spatial direct (ITU-T H.264 Clause 8.4.1.2.2).
        let a = b4_avail_a(state, bx, by, ctx.first_mb);
        let b = b4_avail_b(state, bx, by, ctx.first_mb);
        let c = b4_avail_c_or_d(state, bx, by, 4, ctx.first_mb);
        let ref_idx_l0 = min_non_neg([a, b, c].map(|o| o.map_or(-1, |i| state.ref_idx_l0[i])));
        let ref_idx_l1 = min_non_neg([a, b, c].map(|o| o.map_or(-1, |i| state.ref_idx_l1[i])));

        if ref_idx_l0 < 0 && ref_idx_l1 < 0 {
            return Ok([DirectBlk {
                use_l0: true,
                use_l1: true,
                ..blocks[0]
            }; 16]);
        }

        let use_l0 = ref_idx_l0 >= 0;
        let use_l1 = ref_idx_l1 >= 0;
        let r0_i = ref_idx_l0.max(0) as usize;
        let r1_i = ref_idx_l1.max(0) as usize;
        let mvp0 = if use_l0 {
            mvp_partition_list(
                state,
                &state.mv_l0,
                &state.ref_idx_l0,
                bx,
                by,
                4,
                ref_idx_l0,
                0,
                0,
                ctx.first_mb,
            )
        } else {
            [0, 0]
        };
        let mvp1 = if use_l1 {
            mvp_partition_list(
                state,
                &state.mv_l1,
                &state.ref_idx_l1,
                bx,
                by,
                4,
                ref_idx_l1,
                0,
                0,
                ctx.first_mb,
            )
        } else {
            [0, 0]
        };
        let col_short_term = col_pic.ref_status == RefStatus::ShortTerm;

        for dy in 0..4usize {
            for dx in 0..4usize {
                let col_idx = col_b4_idx(state, bx, by, dx, dy, ctx.direct_8x8_inference_flag);
                let col_zero = if col_short_term {
                    let ri0 = col_pic.ref_idx_l0.get(col_idx).copied().unwrap_or(-1);
                    if ri0 >= 0 {
                        let mv = col_pic.mv_l0.get(col_idx).copied().unwrap_or([0, 0]);
                        ri0 == 0 && mv[0].abs() <= 1 && mv[1].abs() <= 1
                    } else {
                        let ri1 = col_pic.ref_idx_l1.get(col_idx).copied().unwrap_or(-1);
                        if ri1 >= 0 {
                            let mv = col_pic.mv_l1.get(col_idx).copied().unwrap_or([0, 0]);
                            ri1 == 0 && mv[0].abs() <= 1 && mv[1].abs() <= 1
                        } else {
                            false
                        }
                    }
                } else {
                    false
                };
                let mv0 = if !use_l0 || (ref_idx_l0 == 0 && col_zero) {
                    [0, 0]
                } else {
                    mvp0
                };
                let mv1 = if !use_l1 || (ref_idx_l1 == 0 && col_zero) {
                    [0, 0]
                } else {
                    mvp1
                };
                blocks[dy * 4 + dx] = DirectBlk {
                    use_l0,
                    ref0: r0_i,
                    mv0,
                    use_l1,
                    ref1: r1_i,
                    mv1,
                };
            }
        }
    } else {
        // Temporal direct (ITU-T H.264 Clause 8.4.1.2.3).
        for dy in 0..4usize {
            for dx in 0..4usize {
                let col_idx = col_b4_idx(state, bx, by, dx, dy, ctx.direct_8x8_inference_flag);
                let (mv_col, ref_poc_col) =
                    if col_pic.ref_idx_l0.get(col_idx).copied().unwrap_or(-1) >= 0 {
                        (
                            col_pic.mv_l0.get(col_idx).copied().unwrap_or([0, 0]),
                            col_pic.ref_poc_l0.get(col_idx).copied().flatten(),
                        )
                    } else if col_pic.ref_idx_l1.get(col_idx).copied().unwrap_or(-1) >= 0 {
                        (
                            col_pic.mv_l1.get(col_idx).copied().unwrap_or([0, 0]),
                            col_pic.ref_poc_l1.get(col_idx).copied().flatten(),
                        )
                    } else {
                        ([0, 0], None)
                    };

                let (r0_i, mv0, mv1) = if let Some(poc_col) = ref_poc_col {
                    let r0_i = ctx
                        .ref_l0
                        .iter()
                        .position(|&dpb_i| ctx.dpb.get(dpb_i).is_some_and(|p| p.poc == poc_col))
                        .unwrap_or(0);
                    let &dpb0 = ctx.ref_l0.get(r0_i).ok_or(Error::InvalidState {
                        operation: "derive_direct_blocks",
                        reason: "RefPicList0 is empty",
                    })?;
                    let pic0 = ctx.dpb.get(dpb0).ok_or(Error::InvalidState {
                        operation: "derive_direct_blocks",
                        reason: "missing L0 reference picture in DPB",
                    })?;
                    if pic0.ref_status != RefStatus::ShortTerm
                        || col_pic.ref_status != RefStatus::ShortTerm
                    {
                        (r0_i, mv_col, [0, 0])
                    } else {
                        let td = (col_pic.poc.saturating_sub(pic0.poc)).clamp(-128, 127);
                        if td == 0 {
                            (r0_i, mv_col, [0, 0])
                        } else {
                            let tb = (state.cur_poc.saturating_sub(pic0.poc)).clamp(-128, 127);
                            let tx = (16384 + (td.abs() >> 1)) / td;
                            let dist_scale = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
                            let mv0 = [
                                ((dist_scale * i32::from(mv_col[0]) + 128) >> 8) as i16,
                                ((dist_scale * i32::from(mv_col[1]) + 128) >> 8) as i16,
                            ];
                            let mv1 = [
                                mv0[0].wrapping_sub(mv_col[0]),
                                mv0[1].wrapping_sub(mv_col[1]),
                            ];
                            (r0_i, mv0, mv1)
                        }
                    }
                } else {
                    (0, [0, 0], [0, 0])
                };

                blocks[dy * 4 + dx] = DirectBlk {
                    use_l0: true,
                    ref0: r0_i,
                    mv0,
                    use_l1: true,
                    ref1: 0,
                    mv1,
                };
            }
        }
    }

    Ok(blocks)
}

/// Predict and store the direct blocks inside one rectangle, as one block when all agree.
#[allow(clippy::too_many_arguments)]
pub(super) fn mc_direct_rect(
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    blocks: &[DirectBlk; 16],
    ox: usize,
    oy: usize,
    size: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let at = |x: usize, y: usize| blocks[(y / 4) * 4 + x / 4];
    let first = at(ox, oy);
    let uniform = (oy..oy + size)
        .step_by(4)
        .all(|y| (ox..ox + size).step_by(4).all(|x| at(x, y) == first));
    let step = if uniform { size } else { 4 };
    for y in (oy..oy + size).step_by(step) {
        for x in (ox..ox + size).step_by(step) {
            let b = at(x, y);
            mc_b_partition(
                ctx,
                mb_x,
                mb_y,
                x,
                y,
                step,
                step,
                b.use_l0,
                b.ref0,
                b.mv0,
                [0, 0],
                b.use_l1,
                b.ref1,
                b.mv1,
                [0, 0],
                true,
                frame,
                state,
            )?;
        }
    }
    Ok(())
}

/// Derive, predict, and store a `B_Skip` or `B_Direct_16x16` macroblock.
pub(crate) fn mc_direct_mb(
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    let blocks = derive_direct_blocks(ctx, mb_x, mb_y, state)?;
    mc_direct_rect(ctx, mb_x, mb_y, &blocks, 0, 0, 16, frame, state)
}
