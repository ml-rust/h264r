use h264r_common::deblock::{EdgeFilter, compute_bs};
use h264r_common::frame::FrameBuf;
use h264r_common::tables::scan::chroma_qp;

use super::PictureState;

/// Apply ITU-T H.264 Clause 8.7 in-loop deblocking across the decoded picture.
///
/// Each macroblock uses the parameters of its own slice.
pub fn deblock_picture(frame: &mut FrameBuf, state: &PictureState) {
    for mb_y in 0..state.mb_h {
        for mb_x in 0..state.mb_w {
            for vertical in [true, false] {
                deblock_mb_edges(frame, state, mb_x, mb_y, vertical);
            }
        }
    }
}

/// Filter the four vertical or horizontal edges of one macroblock.
fn deblock_mb_edges(
    frame: &mut FrameBuf,
    state: &PictureState,
    mb_x: usize,
    mb_y: usize,
    vertical: bool,
) {
    let (y_stride, c_stride) = (frame.y_stride(), frame.c_stride());
    let mb_addr = mb_y * state.mb_w + mb_x;
    let slice_number = state.mb_slice[mb_addr];
    let Some(&slice) = state.slices.get(slice_number as usize) else {
        return;
    };
    if slice.disable_idc == 1 {
        return;
    }
    // Distance to the neighbor before the first edge, in macroblocks and in 4x4 blocks.
    let (at_picture_edge, mb_step, b4_step) = if vertical {
        (mb_x == 0, 1, 1)
    } else {
        (mb_y == 0, state.mb_w, state.mb_w * 4)
    };
    let first_b4 = state.b4_idx(mb_x * 4, mb_y * 4);
    let along = if vertical { state.mb_w * 4 } else { 1 };
    let qp_q = state.mb_qp[mb_addr];
    for edge in 0..4usize {
        if (edge & 1) != 0 && state.mb_transform_8x8[mb_addr] {
            continue;
        }
        let is_mb_edge = edge == 0;
        // `2` keeps the filter inside the slice.
        if is_mb_edge
            && (at_picture_edge
                || (slice.disable_idc == 2 && state.mb_slice[mb_addr - mb_step] != slice_number))
        {
            continue;
        }
        let mut bs = [0; 4];
        for (part, bs) in bs.iter_mut().enumerate() {
            let q = first_b4 + edge * b4_step + part * along;
            let (p, q) = (&state.deblock_info[q - b4_step], &state.deblock_info[q]);
            *bs = compute_bs(p, q, is_mb_edge);
        }
        if bs == [0; 4] {
            continue;
        }
        let qp_p = if is_mb_edge {
            state.mb_qp[mb_addr - mb_step]
        } else {
            qp_q
        };
        let filter = |qp_av| EdgeFilter::new(bs, qp_av, slice.alpha_offset, slice.beta_offset);
        let shift = |side: usize| {
            if vertical {
                (edge * side, 0)
            } else {
                (0, edge * side)
            }
        };
        if let Some(filter) = filter((qp_p + qp_q + 1) >> 1) {
            let (dx, dy) = shift(4);
            let (x, y) = (mb_x * 16 + dx, mb_y * 16 + dy);
            if vertical {
                filter.luma_v(&mut frame.y, y_stride, x, y);
            } else {
                filter.luma_h(&mut frame.y, y_stride, x, y);
            }
        }
        if (edge & 1) != 0 {
            continue;
        }
        let (dx, dy) = shift(2);
        let (x, y) = (mb_x * 8 + dx, mb_y * 8 + dy);
        for (plane, offset) in [
            (&mut frame.u, slice.cb_qp_offset),
            (&mut frame.v, slice.cr_qp_offset),
        ] {
            let qp_av = (chroma_qp(qp_p, offset) + chroma_qp(qp_q, offset) + 1) >> 1;
            match filter(qp_av) {
                Some(filter) if vertical => filter.chroma_v(plane, c_stride, x, y),
                Some(filter) => filter.chroma_h(plane, c_stride, x, y),
                None => {}
            }
        }
    }
}
