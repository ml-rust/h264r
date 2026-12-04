use h264r_common::bits::BitReader;
use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;
use h264r_common::inter::{avg_pred, mc_chroma, mc_luma};
use h264r_common::params::{Pps, ScalingLists};
use h264r_common::tables::cavlc::CBP_INTER_420;
use h264r_common::tables::scan::{BLOCK_4X4_XY, ZIGZAG_4X4};
use h264r_common::transform::dct4::{add_residual_4x4, inverse_4x4};
use h264r_common::transform::quant::dequant_4x4;

use crate::cavlc::decode_cavlc_block;
use crate::dpb::Dpb;
use crate::slice::SliceHeader;

use super::PictureState;
use super::cavlc::{apply_qp_delta, decode_chroma_residual_cavlc};
use super::inter_mc::{decode_skip_mb, mc_p_partition};

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_inter_residual_cavlc(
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
pub(super) fn decode_p_mb_cavlc(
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
pub(super) fn decode_b_mb_cavlc(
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
