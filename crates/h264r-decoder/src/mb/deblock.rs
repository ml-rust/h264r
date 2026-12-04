use h264r_common::deblock::{
    compute_bs, deblock_chroma_edge_h, deblock_chroma_edge_v, deblock_luma_edge_h,
    deblock_luma_edge_v,
};
use h264r_common::frame::FrameBuf;
use h264r_common::params::Pps;
use h264r_common::tables::scan::chroma_qp;

use crate::slice::SliceHeader;

use super::PictureState;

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
