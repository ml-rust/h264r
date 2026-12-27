use h264r_common::frame::FrameBuf;
use h264r_common::intra::IntraChromaMode;
use h264r_common::intra::chroma::{IntraChromaRef, predict_chroma_8x8};
use h264r_common::intra::pred4::Intra4x4Ref;
use h264r_common::intra::pred8::Intra8x8Ref;
use h264r_common::intra::pred16::Intra16x16Ref;
use h264r_common::params::{Pps, ScalingLists};
use h264r_common::tables::scan::chroma_qp;
use h264r_common::transform::dct4::{add_residual_4x4, inverse_4x4};
use h264r_common::transform::hadamard::hadamard_2x2;
use h264r_common::transform::quant::{dequant_4x4, dequant_chroma_dc_2x2};

use super::{IntraNeighbors, PictureState};
use crate::cabac_mb::{b4_avail_a, b4_avail_b};

pub(crate) fn write_intra_chroma_pred(
    frame: &mut FrameBuf,
    mb_x: usize,
    mb_y: usize,
    chroma_mode: IntraChromaMode,
    near: IntraNeighbors,
) {
    let c_stride = frame.c_stride();
    let cx = mb_x * 8;
    let cy = mb_y * 8;

    let ref_u = gather_intra_chroma_ref(&frame.u, c_stride, cx, cy, near);
    let mut pred_u = [0u8; 64];
    predict_chroma_8x8(chroma_mode, &ref_u, &mut pred_u, 8);
    for row in 0..8 {
        frame.u[(cy + row) * c_stride + cx..(cy + row) * c_stride + cx + 8]
            .copy_from_slice(&pred_u[row * 8..row * 8 + 8]);
    }

    let ref_v = gather_intra_chroma_ref(&frame.v, c_stride, cx, cy, near);
    let mut pred_v = [0u8; 64];
    predict_chroma_8x8(chroma_mode, &ref_v, &mut pred_v, 8);
    for row in 0..8 {
        frame.v[(cy + row) * c_stride + cx..(cy + row) * c_stride + cx + 8]
            .copy_from_slice(&pred_v[row * 8..row * 8 + 8]);
    }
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

pub(crate) fn most_probable_mode(state: &PictureState, bx: usize, by: usize) -> u8 {
    let first = state.slice_first_mb;
    let (Some(left), Some(top)) = (
        b4_avail_a(state, bx, by, first),
        b4_avail_b(state, bx, by, first),
    ) else {
        return 2; // DC
    };
    if state.constrained_intra {
        let left_mb = (by / 4) * state.mb_w + (bx - 1) / 4;
        let top_mb = (by - 1) / 4 * state.mb_w + bx / 4;
        if !state.mb_is_intra[left_mb] || !state.mb_is_intra[top_mb] {
            return 2;
        }
    }
    state.intra_4x4_mode[left].min(state.intra_4x4_mode[top])
}

/// Availability of the left, top, and top-left samples of a block inside a macroblock.
fn block_neighbors(px: usize, py: usize, near: IntraNeighbors) -> (bool, bool, bool) {
    let (inner_x, inner_y) = (!px.is_multiple_of(16), !py.is_multiple_of(16));
    let left = inner_x || near.left;
    let top = inner_y || near.top;
    let top_left = match (inner_x, inner_y) {
        (true, true) => true,
        (true, false) => near.top,
        (false, true) => near.left,
        (false, false) => near.top_left,
    };
    (left, top, top_left)
}

pub(crate) fn gather_intra_4x4_ref(
    y: &[u8],
    stride: usize,
    px: usize,
    py: usize,
    blk_idx: usize,
    near: IntraNeighbors,
) -> Intra4x4Ref {
    let (has_left, has_top, has_top_left) = block_neighbors(px, py, near);
    let mut top = [128u8; 8];
    let mut left = [128u8; 4];

    if has_top {
        let tr_avail = if !py.is_multiple_of(16) {
            !matches!(blk_idx, 3 | 7 | 11 | 13 | 15)
        } else if px % 16 == 12 {
            near.top_right
        } else {
            true
        };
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
    let top_left = if has_top_left {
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
    px: usize,
    py: usize,
    near: IntraNeighbors,
) -> Intra8x8Ref {
    let (has_left, has_top, has_top_left) = block_neighbors(px, py, near);
    let mut top = [128u8; 16];
    let mut left = [128u8; 8];
    if has_top {
        for (i, slot) in top.iter_mut().take(8).enumerate() {
            *slot = y[(py - 1) * stride + px + i];
        }
        let tr_avail = if px.is_multiple_of(16) {
            true
        } else {
            py.is_multiple_of(16) && near.top_right
        };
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
    near: IntraNeighbors,
) -> Intra16x16Ref {
    let (has_left, has_top, has_top_left) = (near.left, near.top, near.top_left);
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
    let top_left = if has_top_left {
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
    near: IntraNeighbors,
) -> IntraChromaRef {
    let (has_left, has_top, has_top_left) = (near.left, near.top, near.top_left);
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
    let top_left = if has_top_left {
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
