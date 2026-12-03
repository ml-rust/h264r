//! Stateful deterministic H.264/AVC encoder (`Encoder`).

use std::collections::VecDeque;

use h264r_common::bits::BitWriter;
use h264r_common::deblock::{
    BlockDeblockInfo, compute_bs, deblock_chroma_edge_h, deblock_chroma_edge_v,
    deblock_luma_edge_h, deblock_luma_edge_v,
};
use h264r_common::error::{Error, Result};
use h264r_common::frame::{FrameBuf, FrameView};
use h264r_common::inter::{mc_chroma, mc_luma};
use h264r_common::intra::chroma::{IntraChromaRef, predict_chroma_8x8};
use h264r_common::intra::pred16::{Intra16x16Ref, predict_16x16};
use h264r_common::intra::{Intra16x16Mode, IntraChromaMode};
use h264r_common::nal::annexb::{write_annexb, write_length_prefixed};
use h264r_common::nal::avcc::AvccConfig;
use h264r_common::nal::{NalHeader, NalUnit, NalUnitType};
use h264r_common::params::sps::CropRect;
use h264r_common::params::{Pps, Profile, ScalingLists, Sps, Vui};
use h264r_common::tables::cavlc::CBP_INTER_420;
use h264r_common::tables::scan::{BLOCK_4X4_XY, FLAT_SCALING_4X4, ZIGZAG_4X4, chroma_qp};
use h264r_common::transform::dct4::{add_residual_4x4, forward_4x4, inverse_4x4};
use h264r_common::transform::hadamard::{forward_hadamard_4x4, hadamard_2x2, inverse_hadamard_4x4};
use h264r_common::transform::quant::{
    dequant_4x4, dequant_chroma_dc_2x2, dequant_luma_dc_4x4, quant_4x4, quant_chroma_dc_2x2,
    quant_luma_dc_4x4,
};

use crate::cavlc_write::encode_cavlc_block;
use crate::config::{EncoderConfig, Packet};
use crate::cost::{satd_8x8, satd_16x16};
use crate::me::search_16x16;
use crate::rate_control::RateController;

/// Deterministic pure-Rust H.264/AVC encoder.
#[derive(Debug)]
pub struct Encoder {
    config: EncoderConfig,
    sps: Sps,
    pps: Pps,
    sps_nal: Vec<u8>,
    pps_nal: Vec<u8>,
    rc: RateController,
    frame_index: u64,
    frame_num: u32,
    idr_pic_id: u32,
    force_keyframe: bool,
    ref_frame: Option<FrameBuf>,
    last_recon: Option<FrameBuf>,
    packets: VecDeque<Packet>,
}

impl Encoder {
    /// Create and validate a new encoder for `config`.
    pub fn new(config: EncoderConfig) -> Result<Self> {
        config.validate()?;
        let (profile_idc, constraint_flags) = config.profile.to_idc_and_flags();
        let width_in_mbs = config.width.div_ceil(16);
        let height_in_mbs = config.height.div_ceil(16);
        let coded_w = width_in_mbs * 16;
        let coded_h = height_in_mbs * 16;
        let crop = CropRect {
            left: 0,
            right: coded_w - config.width,
            top: 0,
            bottom: coded_h - config.height,
        };
        let vui = Vui::from_color_and_timing(
            config.color,
            Some((config.fps_den, config.fps_num.saturating_mul(2), true)),
            Some((
                u32::from(config.b_frames),
                u32::from(config.num_refs).max(2),
            )),
        );
        let sps = Sps {
            profile_idc,
            constraint_flags,
            level_idc: config.level_idc(),
            id: 0,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 2,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: config.num_refs,
            gaps_in_frame_num_allowed: false,
            width_in_mbs,
            height_in_mbs,
            direct_8x8_inference_flag: true,
            crop,
            scaling_matrix_present: false,
            scaling_lists: ScalingLists::flat(),
            vui: Some(vui),
        };
        let pps = Pps {
            id: 0,
            sps_id: 0,
            entropy_coding_mode_flag: matches!(config.profile, Profile::Main | Profile::High),
            pic_order_present_flag: false,
            num_ref_idx_l0_default_active_minus1: 0,
            num_ref_idx_l1_default_active_minus1: 0,
            weighted_pred_flag: false,
            weighted_bipred_idc: 0,
            pic_init_qp_minus26: 0,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: 0,
            deblocking_filter_control_present_flag: true,
            constrained_intra_pred_flag: false,
            redundant_pic_cnt_present_flag: false,
            transform_8x8_mode_flag: false,
            second_chroma_qp_index_offset: 0,
            scaling_lists: None,
        };

        let sps_nal = NalUnit {
            header: NalHeader {
                nal_ref_idc: 3,
                nal_unit_type: NalUnitType::Sps,
            },
            rbsp: sps.write_rbsp(),
        }
        .to_raw_bytes();
        let pps_nal = NalUnit {
            header: NalHeader {
                nal_ref_idc: 3,
                nal_unit_type: NalUnitType::Pps,
            },
            rbsp: pps.write_rbsp(),
        }
        .to_raw_bytes();

        let rc = RateController::new(config.rate_control, config.fps_num, config.fps_den);
        Ok(Self {
            config,
            sps,
            pps,
            sps_nal,
            pps_nal,
            rc,
            frame_index: 0,
            frame_num: 0,
            idr_pic_id: 0,
            force_keyframe: false,
            ref_frame: None,
            last_recon: None,
            packets: VecDeque::new(),
        })
    }

    /// Build the ISO/IEC 14496-15 `avcC` (`AVCDecoderConfigurationRecord`) for this stream.
    pub fn config_record(&self) -> Result<Vec<u8>> {
        let cfg = AvccConfig {
            profile_idc: self.sps.profile_idc,
            profile_compatibility: self.sps.constraint_flags,
            level_idc: self.sps.level_idc,
            length_size: 4,
            sps_nals: vec![self.sps_nal.clone()],
            pps_nals: vec![self.pps_nal.clone()],
        };
        cfg.write()
    }

    /// Force the next submitted frame to be coded as an IDR keyframe.
    pub fn request_keyframe(&mut self) {
        self.force_keyframe = true;
    }

    /// Return the encoder's own last in-loop reconstructed frame (for round-trip checks).
    #[must_use]
    pub fn last_reconstructed_frame(&self) -> Option<&FrameBuf> {
        self.last_recon.as_ref()
    }

    /// Submit one borrowed frame (`NV12` or `I420`) with presentation timestamp `pts`.
    pub fn send(&mut self, frame: FrameView<'_>, pts: i64) -> Result<()> {
        if frame.width() != self.config.width || frame.height() != self.config.height {
            return Err(Error::InvalidFrame {
                field: "dimensions",
                value: frame.width() as usize,
                reason: "frame dimensions do not match EncoderConfig",
            });
        }
        let src = FrameBuf::from_view(frame, self.config.color, pts)?;
        let is_idr = self.frame_index == 0
            || self.force_keyframe
            || self
                .frame_index
                .is_multiple_of(u64::from(self.config.gop_length))
            || self.ref_frame.is_none();
        self.force_keyframe = false;

        if is_idr {
            self.frame_num = 0;
        }
        let poc_lsb = (self.frame_num * 2) % self.sps.max_pic_order_cnt_lsb();

        // Estimate frame SATD complexity for CRF/ABR QP selection.
        let frame_satd = estimate_frame_satd(&src, self.ref_frame.as_ref());
        let qp = self.rc.choose_qp(frame_satd, is_idr);

        let mut recon = FrameBuf::new(
            self.config.width,
            self.config.height,
            self.config.color,
            pts,
        )?;
        let slice_nal = if is_idr {
            let nal = encode_i_slice(&src, &mut recon, &self.sps, &self.pps, self.idr_pic_id, qp);
            self.idr_pic_id = (self.idr_pic_id + 1) & 1;
            nal
        } else {
            let ref_pic = self.ref_frame.as_ref().ok_or(Error::InvalidState {
                operation: "encode_p_slice",
                reason: "missing reference frame",
            })?;
            encode_p_slice(
                &src,
                ref_pic,
                &mut recon,
                &self.sps,
                &self.pps,
                self.frame_num,
                poc_lsb,
                qp,
                self.config.threads,
            )
        };

        let mut nals: Vec<&[u8]> = Vec::with_capacity(3);
        if is_idr && self.config.annexb {
            nals.push(&self.sps_nal);
            nals.push(&self.pps_nal);
        }
        nals.push(&slice_nal);

        let data = if self.config.annexb {
            write_annexb(&nals)
        } else {
            write_length_prefixed(&nals, 4)?
        };

        self.rc.update(data.len() * 8);
        self.frame_index += 1;
        self.frame_num = (self.frame_num + 1) % self.sps.max_frame_num();
        self.ref_frame = Some(recon.clone());
        self.last_recon = Some(recon);

        self.packets.push_back(Packet {
            data,
            pts,
            dts: pts,
            is_keyframe: is_idr,
            qp,
        });
        Ok(())
    }

    /// Receive the next encoded packet, if available.
    pub fn receive(&mut self) -> Option<Packet> {
        self.packets.pop_front()
    }

    /// Flush any lookahead frames (no-op when `b_frames == 0`).
    pub fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

fn estimate_frame_satd(src: &FrameBuf, prev: Option<&FrameBuf>) -> u64 {
    let mb_w = src.coded_width / 16;
    let mb_h = src.coded_height / 16;
    let mut total = 0u64;
    let flat = [128u8; 256];
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let off = mb_y * 16 * src.y_stride() + mb_x * 16;
            let cost = if let Some(p) = prev {
                satd_16x16(&src.y[off..], src.y_stride(), &p.y[off..], p.y_stride())
            } else {
                satd_16x16(&src.y[off..], src.y_stride(), &flat, 16)
            };
            total += u64::from(cost);
        }
    }
    total
}

pub(crate) struct EncState {
    pub(crate) mb_w: usize,
    pub(crate) mb_h: usize,
    pub(crate) nz_luma: Vec<u8>,
    pub(crate) nz_cb: Vec<u8>,
    pub(crate) nz_cr: Vec<u8>,
    pub(crate) deblock_info: Vec<BlockDeblockInfo>,
    pub(crate) mv_l0: Vec<[i16; 2]>,
    pub(crate) ref_idx_l0: Vec<i8>,
    pub(crate) mb_skip: Vec<bool>,
    pub(crate) mb_is_intra: Vec<bool>,
    pub(crate) mb_is_i_nxn: Vec<bool>,
    pub(crate) intra_chroma_mode: Vec<u8>,
    pub(crate) mb_cbp: Vec<u8>,
    pub(crate) mvd_l0: Vec<[i16; 2]>,
    pub(crate) cbf_luma_dc: Vec<bool>,
    pub(crate) cbf_luma_ac: Vec<bool>,
    pub(crate) cbf_cb_dc: Vec<bool>,
    pub(crate) cbf_cr_dc: Vec<bool>,
    pub(crate) cbf_cb_ac: Vec<bool>,
    pub(crate) cbf_cr_ac: Vec<bool>,
    pub(crate) prev_qp_delta_nz: bool,
}

impl EncState {
    pub(crate) fn new(mb_w: usize, mb_h: usize) -> Self {
        let total_mbs = mb_w * mb_h;
        let b4 = (mb_w * 4) * (mb_h * 4);
        let bc = (mb_w * 2) * (mb_h * 2);
        Self {
            mb_w,
            mb_h,
            nz_luma: vec![0; b4],
            nz_cb: vec![0; bc],
            nz_cr: vec![0; bc],
            deblock_info: vec![BlockDeblockInfo::default(); b4],
            mv_l0: vec![[0, 0]; b4],
            ref_idx_l0: vec![-1; b4],
            mb_skip: vec![false; total_mbs],
            mb_is_intra: vec![false; total_mbs],
            mb_is_i_nxn: vec![false; total_mbs],
            intra_chroma_mode: vec![0; total_mbs],
            mb_cbp: vec![0; total_mbs],
            mvd_l0: vec![[0, 0]; b4],
            cbf_luma_dc: vec![false; total_mbs],
            cbf_luma_ac: vec![false; b4],
            cbf_cb_dc: vec![false; total_mbs],
            cbf_cr_dc: vec![false; total_mbs],
            cbf_cb_ac: vec![false; bc],
            cbf_cr_ac: vec![false; bc],
            prev_qp_delta_nz: false,
        }
    }

    #[inline]
    pub(crate) fn b4_idx(&self, bx: usize, by: usize) -> usize {
        by * (self.mb_w * 4) + bx
    }

    #[inline]
    pub(crate) fn bc_idx(&self, bx: usize, by: usize) -> usize {
        by * (self.mb_w * 2) + bx
    }

    fn luma_nc(&self, bx: usize, by: usize) -> i8 {
        let left = if bx > 0 {
            Some(self.nz_luma[self.b4_idx(bx - 1, by)])
        } else {
            None
        };
        let top = if by > 0 {
            Some(self.nz_luma[self.b4_idx(bx, by - 1)])
        } else {
            None
        };
        match (left, top) {
            (Some(a), Some(b)) => ((u16::from(a) + u16::from(b) + 1) >> 1) as i8,
            (Some(a), None) => a as i8,
            (None, Some(b)) => b as i8,
            (None, None) => 0,
        }
    }

    fn chroma_nc(&self, is_cr: bool, bx: usize, by: usize) -> i8 {
        let arr = if is_cr { &self.nz_cr } else { &self.nz_cb };
        let left = if bx > 0 {
            Some(arr[self.bc_idx(bx - 1, by)])
        } else {
            None
        };
        let top = if by > 0 {
            Some(arr[self.bc_idx(bx, by - 1)])
        } else {
            None
        };
        match (left, top) {
            (Some(a), Some(b)) => ((u16::from(a) + u16::from(b) + 1) >> 1) as i8,
            (Some(a), None) => a as i8,
            (None, Some(b)) => b as i8,
            (None, None) => 0,
        }
    }

    pub(crate) fn mvp_16x16(&self, mb_x: usize, mb_y: usize) -> [i16; 2] {
        let bx = mb_x * 4;
        let by = mb_y * 4;
        let a = if bx > 0 {
            let idx = self.b4_idx(bx - 1, by);
            Some((self.mv_l0[idx], self.ref_idx_l0[idx]))
        } else {
            None
        };
        let b = if by > 0 {
            let idx = self.b4_idx(bx, by - 1);
            Some((self.mv_l0[idx], self.ref_idx_l0[idx]))
        } else {
            None
        };
        let c = if by > 0 && bx + 4 < self.mb_w * 4 {
            let idx = self.b4_idx(bx + 4, by - 1);
            Some((self.mv_l0[idx], self.ref_idx_l0[idx]))
        } else if by > 0 && bx > 0 {
            let idx = self.b4_idx(bx - 1, by - 1);
            Some((self.mv_l0[idx], self.ref_idx_l0[idx]))
        } else {
            None
        };
        let mut matches = [None; 3];
        let mut match_count = 0usize;
        for n in [a, b, c].into_iter().flatten() {
            if n.1 == 0 {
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
        let va = a.map_or([0, 0], |x| x.0);
        let vb = b.map_or([0, 0], |x| x.0);
        let vc = c.map_or([0, 0], |x| x.0);
        [
            va[0].max(vb[0]).min(vc[0].max(va[0].min(vb[0]))),
            va[1].max(vb[1]).min(vc[1].max(va[1].min(vb[1]))),
        ]
    }
}

pub(crate) fn write_i_slice_header(
    w: &mut BitWriter,
    sps: &Sps,
    pps: &Pps,
    idr_pic_id: u32,
    qp: u8,
) {
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(2); // slice_type = I
    w.write_ue(u32::from(pps.id));
    w.write_bits(0, sps.log2_max_frame_num_minus4 + 4); // frame_num = 0
    w.write_ue(idr_pic_id);
    w.write_bits(0, sps.log2_max_pic_order_cnt_lsb_minus4 + 4); // poc_lsb = 0
    w.write_bit(false); // no_output_of_prior_pics_flag
    w.write_bit(false); // long_term_reference_flag
    w.write_se(i32::from(qp) - 26 - i32::from(pps.pic_init_qp_minus26)); // slice_qp_delta
    w.write_ue(0); // disable_deblocking_filter_idc = 0
    w.write_se(0); // slice_alpha_c0_offset_div2
    w.write_se(0); // slice_beta_offset_div2
}

pub(crate) fn write_p_slice_header(
    w: &mut BitWriter,
    sps: &Sps,
    pps: &Pps,
    frame_num: u32,
    poc_lsb: u32,
    qp: u8,
) {
    w.write_ue(0); // first_mb_in_slice
    w.write_ue(0); // slice_type = P
    w.write_ue(u32::from(pps.id));
    w.write_bits(frame_num, sps.log2_max_frame_num_minus4 + 4);
    w.write_bits(poc_lsb, sps.log2_max_pic_order_cnt_lsb_minus4 + 4);
    w.write_bit(false); // num_ref_idx_active_override_flag
    w.write_bit(false); // ref_pic_list_modification_flag_l0
    w.write_bit(false); // adaptive_ref_pic_marking_mode_flag (sliding window)
    if pps.entropy_coding_mode_flag {
        w.write_ue(0); // cabac_init_idc = 0
    }
    w.write_se(i32::from(qp) - 26 - i32::from(pps.pic_init_qp_minus26));
    w.write_ue(0); // disable_deblocking_filter_idc = 0
    w.write_se(0);
    w.write_se(0);
}

fn encode_i_slice(
    src: &FrameBuf,
    recon: &mut FrameBuf,
    sps: &Sps,
    pps: &Pps,
    idr_pic_id: u32,
    qp: u8,
) -> Vec<u8> {
    if pps.entropy_coding_mode_flag {
        return crate::cabac_mb::encode_i_slice_cabac(src, recon, sps, pps, idr_pic_id, qp);
    }
    let mb_w = sps.width_in_mbs as usize;
    let mb_h = sps.height_in_mbs as usize;
    let mut state = EncState::new(mb_w, mb_h);
    let mut w = BitWriter::with_capacity(mb_w * mb_h * 32);

    write_i_slice_header(&mut w, sps, pps, idr_pic_id, qp);

    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            encode_intra_16x16_mb(&mut w, src, recon, &mut state, mb_x, mb_y, qp, 0);
        }
    }

    w.write_rbsp_trailing_bits();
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

#[allow(clippy::too_many_arguments)]
fn encode_p_slice(
    src: &FrameBuf,
    ref_pic: &FrameBuf,
    recon: &mut FrameBuf,
    sps: &Sps,
    pps: &Pps,
    frame_num: u32,
    poc_lsb: u32,
    qp: u8,
    threads: usize,
) -> Vec<u8> {
    if pps.entropy_coding_mode_flag {
        return crate::cabac_mb::encode_p_slice_cabac(
            src, ref_pic, recon, sps, pps, frame_num, poc_lsb, qp, threads,
        );
    }
    let mb_w = sps.width_in_mbs as usize;
    let mb_h = sps.height_in_mbs as usize;
    let mut state = EncState::new(mb_w, mb_h);

    // Pre-compute deterministic per-MB motion vectors (parallelized by row when `threading` enabled).
    // Uses zero-MVP initial search per MB so results are strictly independent of thread count!
    let pre_mvs: Vec<[i16; 2]> = compute_deterministic_mvs(src, ref_pic, mb_w, mb_h, qp, threads);

    let mut w = BitWriter::with_capacity(mb_w * mb_h * 24);
    write_p_slice_header(&mut w, sps, pps, frame_num, poc_lsb, qp);

    let mut skip_run = 0u32;

    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let mb_idx = mb_y * mb_w + mb_x;
            let qp_c = chroma_qp(qp, 0);
            let prep = prepare_p_mb(src, ref_pic, &state, mb_x, mb_y, pre_mvs[mb_idx], qp, qp_c);

            // Check P_Skip eligibility: zero residual and MV equals P_Skip MV.
            if prep.cbp_luma == 0 && prep.chroma.4 == 0 && prep.mv == prep.skip_mv {
                skip_run += 1;
                recon_p_skip_mb(recon, &mut state, mb_x, mb_y, &prep);
                continue;
            }

            // Emit accumulated skip_run, then P_L0_16x16 (mb_type = 0).
            w.write_ue(skip_run);
            skip_run = 0;
            w.write_ue(0); // P_L0_16x16
            w.write_se(i32::from(prep.mv[0].wrapping_sub(prep.mvp[0])));
            w.write_se(i32::from(prep.mv[1].wrapping_sub(prep.mvp[1])));

            let cbp = (prep.chroma.4 << 4) | prep.cbp_luma;
            let cbp_code = CBP_INTER_420.iter().position(|&x| x == cbp).unwrap_or(0) as u32;
            w.write_ue(cbp_code);
            if cbp != 0 {
                w.write_se(0); // mb_qp_delta = 0
            }

            let mut tc_luma = [0u8; 16];
            for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
                let bx = mb_x * 4 + usize::from(ox / 4);
                let by = mb_y * 4 + usize::from(oy / 4);
                let idx = state.b4_idx(bx, by);
                let blk8 = blk_idx / 4;
                let mut tc = 0u8;
                if (prep.cbp_luma & (1 << blk8)) != 0 {
                    let nc = state.luma_nc(bx, by);
                    let mut scan = [0i32; 16];
                    for (k, slot) in scan.iter_mut().enumerate() {
                        *slot = prep.luma_q[blk_idx][usize::from(ZIGZAG_4X4[k])];
                    }
                    tc = encode_cavlc_block(&mut w, nc, 16, &scan);
                }
                state.nz_luma[idx] = tc;
                tc_luma[blk_idx] = tc;
            }
            recon_p_16x16_luma(recon, &mut state, mb_x, mb_y, qp, &prep, &tc_luma);

            write_and_recon_chroma(
                &mut w,
                recon,
                &mut state,
                mb_x,
                mb_y,
                qp_c,
                prep.chroma.4,
                &prep.chroma.0,
                &prep.chroma.1,
                &prep.chroma.2,
                &prep.chroma.3,
            );
        }
    }

    if skip_run > 0 {
        w.write_ue(skip_run);
    }
    w.write_rbsp_trailing_bits();
    deblock_recon(recon, &state, pps, qp);

    NalUnit {
        header: NalHeader {
            nal_ref_idc: 2,
            nal_unit_type: NalUnitType::SliceNonIdr,
        },
        rbsp: w.into_bytes(),
    }
    .to_raw_bytes()
}

pub(crate) fn compute_deterministic_mvs(
    src: &FrameBuf,
    ref_pic: &FrameBuf,
    mb_w: usize,
    mb_h: usize,
    qp: u8,
    threads: usize,
) -> Vec<[i16; 2]> {
    #[cfg(feature = "threading")]
    if threads > 1 {
        use rayon::prelude::*;
        let rows: Vec<Vec<[i16; 2]>> = (0..mb_h)
            .into_par_iter()
            .map(|mb_y| {
                (0..mb_w)
                    .map(|mb_x| search_16x16(src, ref_pic, mb_x, mb_y, [0, 0], qp).mv)
                    .collect()
            })
            .collect();
        return rows.into_iter().flatten().collect();
    }
    let _ = threads;
    let mut mvs = Vec::with_capacity(mb_w * mb_h);
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            mvs.push(search_16x16(src, ref_pic, mb_x, mb_y, [0, 0], qp).mv);
        }
    }
    mvs
}

fn p_skip_mv(state: &EncState, mb_x: usize, mb_y: usize, mvp: [i16; 2]) -> [i16; 2] {
    let bx = mb_x * 4;
    let by = mb_y * 4;
    let zero_a = bx == 0 || {
        let i = state.b4_idx(bx - 1, by);
        state.ref_idx_l0[i] == 0 && state.mv_l0[i] == [0, 0]
    };
    let zero_b = by == 0 || {
        let i = state.b4_idx(bx, by - 1);
        state.ref_idx_l0[i] == 0 && state.mv_l0[i] == [0, 0]
    };
    if zero_a || zero_b { [0, 0] } else { mvp }
}

pub(crate) struct Intra16x16Prep {
    pub(crate) pred_mode: Intra16x16Mode,
    pub(crate) chroma_mode: IntraChromaMode,
    pub(crate) pred_y: [u8; 256],
    pub(crate) pred_u: [u8; 64],
    pub(crate) pred_v: [u8; 64],
    pub(crate) dc_q: [i32; 16],
    pub(crate) ac_q: [[i32; 16]; 16],
    pub(crate) has_luma_ac: bool,
    pub(crate) chroma: ChromaQuant,
}

pub(crate) struct InterPPrep {
    pub(crate) mv: [i16; 2],
    pub(crate) mvp: [i16; 2],
    pub(crate) skip_mv: [i16; 2],
    pub(crate) pred_y: [u8; 256],
    pub(crate) pred_u: [u8; 64],
    pub(crate) pred_v: [u8; 64],
    pub(crate) luma_q: [[i32; 16]; 16],
    pub(crate) cbp_luma: u8,
    pub(crate) chroma: ChromaQuant,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_p_mb(
    src: &FrameBuf,
    ref_pic: &FrameBuf,
    state: &EncState,
    mb_x: usize,
    mb_y: usize,
    mv: [i16; 2],
    qp: u8,
    qp_c: u8,
) -> InterPPrep {
    let mvp = state.mvp_16x16(mb_x, mb_y);
    let y_stride = src.y_stride();
    let mut pred_y = [0u8; 256];
    let mut pred_u = [0u8; 64];
    let mut pred_v = [0u8; 64];
    mc_luma(
        &ref_pic.y,
        ref_pic.y_stride(),
        ref_pic.coded_width,
        ref_pic.coded_height,
        (mb_x * 16) as i32 * 4 + i32::from(mv[0]),
        (mb_y * 16) as i32 * 4 + i32::from(mv[1]),
        16,
        16,
        &mut pred_y,
        16,
    );
    mc_chroma(
        &ref_pic.u,
        ref_pic.c_stride(),
        ref_pic.coded_width / 2,
        ref_pic.coded_height / 2,
        (mb_x * 8) as i32 * 8 + i32::from(mv[0]),
        (mb_y * 8) as i32 * 8 + i32::from(mv[1]),
        8,
        8,
        &mut pred_u,
        8,
    );
    mc_chroma(
        &ref_pic.v,
        ref_pic.c_stride(),
        ref_pic.coded_width / 2,
        ref_pic.coded_height / 2,
        (mb_x * 8) as i32 * 8 + i32::from(mv[0]),
        (mb_y * 8) as i32 * 8 + i32::from(mv[1]),
        8,
        8,
        &mut pred_v,
        8,
    );

    let mut luma_q = [[0i32; 16]; 16];
    let mut cbp_luma = 0u8;
    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let mut diff = [0i16; 16];
        for r in 0..4 {
            for c in 0..4 {
                let s = src.y[(mb_y * 16 + usize::from(oy) + r) * y_stride
                    + mb_x * 16
                    + usize::from(ox)
                    + c];
                let p = pred_y[(usize::from(oy) + r) * 16 + usize::from(ox) + c];
                diff[r * 4 + c] = i16::from(s) - i16::from(p);
            }
        }
        let fwd = forward_4x4(&diff);
        let q = quant_4x4(&fwd, qp, false, &FLAT_SCALING_4X4);
        if q.iter().any(|&v| v != 0) {
            cbp_luma |= 1 << (blk_idx / 4);
        }
        luma_q[blk_idx] = q;
    }
    let chroma = quant_chroma_mb(src, &pred_u, &pred_v, mb_x, mb_y, qp_c, false);
    let skip_mv = p_skip_mv(state, mb_x, mb_y, mvp);
    InterPPrep {
        mv,
        mvp,
        skip_mv,
        pred_y,
        pred_u,
        pred_v,
        luma_q,
        cbp_luma,
        chroma,
    }
}

pub(crate) fn recon_p_skip_mb(
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    prep: &InterPPrep,
) {
    let y_stride = recon.y_stride();
    let c_stride = recon.c_stride();
    let mb_addr = mb_y * state.mb_w + mb_x;
    for row in 0..16 {
        let off = (mb_y * 16 + row) * y_stride + mb_x * 16;
        recon.y[off..off + 16].copy_from_slice(&prep.pred_y[row * 16..row * 16 + 16]);
    }
    for row in 0..8 {
        let off = (mb_y * 8 + row) * c_stride + mb_x * 8;
        recon.u[off..off + 8].copy_from_slice(&prep.pred_u[row * 8..row * 8 + 8]);
        recon.v[off..off + 8].copy_from_slice(&prep.pred_v[row * 8..row * 8 + 8]);
    }
    state.mb_skip[mb_addr] = true;
    state.mb_is_intra[mb_addr] = false;
    state.mb_is_i_nxn[mb_addr] = false;
    state.mb_cbp[mb_addr] = 0;
    state.cbf_luma_dc[mb_addr] = false;
    state.cbf_cb_dc[mb_addr] = false;
    state.cbf_cr_dc[mb_addr] = false;
    state.prev_qp_delta_nz = false;
    for dy in 0..4 {
        for dx in 0..4 {
            let idx = state.b4_idx(mb_x * 4 + dx, mb_y * 4 + dy);
            state.nz_luma[idx] = 0;
            state.cbf_luma_ac[idx] = false;
            state.mv_l0[idx] = prep.skip_mv;
            state.mvd_l0[idx] = [0, 0];
            state.ref_idx_l0[idx] = 0;
            state.deblock_info[idx] = BlockDeblockInfo {
                is_intra: false,
                has_nz_coeff: false,
                ref_poc: [Some(0), None],
                mv: [prep.skip_mv, [0, 0]],
            };
        }
    }
    for dy in 0..2 {
        for dx in 0..2 {
            let bc = state.bc_idx(mb_x * 2 + dx, mb_y * 2 + dy);
            state.nz_cb[bc] = 0;
            state.nz_cr[bc] = 0;
            state.cbf_cb_ac[bc] = false;
            state.cbf_cr_ac[bc] = false;
        }
    }
}

pub(crate) fn recon_p_16x16_luma(
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp: u8,
    prep: &InterPPrep,
    tc_luma: &[u8; 16],
) {
    let y_stride = recon.y_stride();
    let c_stride = recon.c_stride();
    for row in 0..16 {
        let off = (mb_y * 16 + row) * y_stride + mb_x * 16;
        recon.y[off..off + 16].copy_from_slice(&prep.pred_y[row * 16..row * 16 + 16]);
    }
    for row in 0..8 {
        let off = (mb_y * 8 + row) * c_stride + mb_x * 8;
        recon.u[off..off + 8].copy_from_slice(&prep.pred_u[row * 8..row * 8 + 8]);
        recon.v[off..off + 8].copy_from_slice(&prep.pred_v[row * 8..row * 8 + 8]);
    }
    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let bx = mb_x * 4 + usize::from(ox / 4);
        let by = mb_y * 4 + usize::from(oy / 4);
        let idx = state.b4_idx(bx, by);
        let tc = tc_luma[blk_idx];
        let blk8 = blk_idx / 4;
        if (prep.cbp_luma & (1 << blk8)) != 0 && tc > 0 {
            let dq = dequant_4x4(&prep.luma_q[blk_idx], qp, &FLAT_SCALING_4X4);
            let res = inverse_4x4(&dq);
            let px = mb_x * 16 + usize::from(ox);
            let py = mb_y * 16 + usize::from(oy);
            add_residual_4x4(&mut recon.y[py * y_stride + px..], y_stride, &res);
        }
        state.nz_luma[idx] = tc;
        state.mv_l0[idx] = prep.mv;
        state.ref_idx_l0[idx] = 0;
        state.deblock_info[idx] = BlockDeblockInfo {
            is_intra: false,
            has_nz_coeff: tc > 0,
            ref_poc: [Some(0), None],
            mv: [prep.mv, [0, 0]],
        };
    }
}

pub(crate) fn prepare_intra_16x16_mb(
    src: &FrameBuf,
    recon: &FrameBuf,
    mb_x: usize,
    mb_y: usize,
    qp: u8,
    qp_c: u8,
) -> Intra16x16Prep {
    let y_stride = recon.y_stride();
    let c_stride = recon.c_stride();
    let px = mb_x * 16;
    let py = mb_y * 16;

    // Pick best Intra_16x16 mode by SATD.
    let ref16 = gather_intra_16x16_ref(&recon.y, y_stride, px, py);
    let mut best_mode = Intra16x16Mode::Dc;
    let mut best_pred = [0u8; 256];
    let mut best_satd = u32::MAX;
    for mode in [
        Intra16x16Mode::Dc,
        Intra16x16Mode::Vertical,
        Intra16x16Mode::Horizontal,
        Intra16x16Mode::Plane,
    ] {
        if (mode == Intra16x16Mode::Vertical && !ref16.has_top)
            || (mode == Intra16x16Mode::Horizontal && !ref16.has_left)
            || (mode == Intra16x16Mode::Plane && (!ref16.has_top || !ref16.has_left))
        {
            continue;
        }
        let mut pred = [0u8; 256];
        predict_16x16(mode, &ref16, &mut pred, 16);
        let cost = satd_16x16(&src.y[py * y_stride + px..], y_stride, &pred, 16);
        if cost < best_satd {
            best_satd = cost;
            best_mode = mode;
            best_pred = pred;
        }
    }

    // Pick best Intra_Chroma mode by SATD.
    let cx = mb_x * 8;
    let cy = mb_y * 8;
    let ref_u = gather_intra_chroma_ref(&recon.u, c_stride, cx, cy);
    let ref_v = gather_intra_chroma_ref(&recon.v, c_stride, cx, cy);
    let mut best_cmode = IntraChromaMode::Dc;
    let mut best_pu = [0u8; 64];
    let mut best_pv = [0u8; 64];
    let mut best_csatd = u32::MAX;
    for cmode in [
        IntraChromaMode::Dc,
        IntraChromaMode::Horizontal,
        IntraChromaMode::Vertical,
        IntraChromaMode::Plane,
    ] {
        if (cmode == IntraChromaMode::Vertical && !ref_u.has_top)
            || (cmode == IntraChromaMode::Horizontal && !ref_u.has_left)
            || (cmode == IntraChromaMode::Plane && (!ref_u.has_top || !ref_u.has_left))
        {
            continue;
        }
        let mut pu = [0u8; 64];
        let mut pv = [0u8; 64];
        predict_chroma_8x8(cmode, &ref_u, &mut pu, 8);
        predict_chroma_8x8(cmode, &ref_v, &mut pv, 8);
        let cost = satd_8x8(&src.u[cy * c_stride + cx..], c_stride, &pu, 8)
            + satd_8x8(&src.v[cy * c_stride + cx..], c_stride, &pv, 8);
        if cost < best_csatd {
            best_csatd = cost;
            best_cmode = cmode;
            best_pu = pu;
            best_pv = pv;
        }
    }

    // Forward 4x4 transforms for 16 luma blocks, extracting DC for 4x4 Hadamard.
    let mut dc_in = [0i32; 16];
    let mut ac_q = [[0i32; 16]; 16];
    let mut has_luma_ac = false;
    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let mut diff = [0i16; 16];
        for r in 0..4 {
            for c in 0..4 {
                let s = src.y[(py + usize::from(oy) + r) * y_stride + px + usize::from(ox) + c];
                let p = best_pred[(usize::from(oy) + r) * 16 + usize::from(ox) + c];
                diff[r * 4 + c] = i16::from(s) - i16::from(p);
            }
        }
        let fwd = forward_4x4(&diff);
        let dc_pos = usize::from(oy / 4) * 4 + usize::from(ox / 4);
        dc_in[dc_pos] = fwd[0];
        let mut q = quant_4x4(&fwd, qp, true, &FLAT_SCALING_4X4);
        q[0] = 0;
        if q.iter().any(|&v| v != 0) {
            has_luma_ac = true;
        }
        ac_q[blk_idx] = q;
    }

    let dc_had = forward_hadamard_4x4(&dc_in);
    let dc_q = quant_luma_dc_4x4(&dc_had, qp, 16);
    let chroma = quant_chroma_mb(src, &best_pu, &best_pv, mb_x, mb_y, qp_c, true);
    Intra16x16Prep {
        pred_mode: best_mode,
        chroma_mode: best_cmode,
        pred_y: best_pred,
        pred_u: best_pu,
        pred_v: best_pv,
        dc_q,
        ac_q,
        has_luma_ac,
        chroma,
    }
}

pub(crate) fn recon_intra_16x16_luma(
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp: u8,
    prep: &Intra16x16Prep,
    tc_ac: &[u8; 16],
) {
    let y_stride = recon.y_stride();
    let c_stride = recon.c_stride();
    let px = mb_x * 16;
    let py = mb_y * 16;
    let cx = mb_x * 8;
    let cy = mb_y * 8;
    let dc_inv_had = inverse_hadamard_4x4(&prep.dc_q);
    let dc_dq = dequant_luma_dc_4x4(&dc_inv_had, qp, 16);

    for row in 0..16 {
        let off = (py + row) * y_stride + px;
        recon.y[off..off + 16].copy_from_slice(&prep.pred_y[row * 16..row * 16 + 16]);
    }
    for row in 0..8 {
        let off = (cy + row) * c_stride + cx;
        recon.u[off..off + 8].copy_from_slice(&prep.pred_u[row * 8..row * 8 + 8]);
        recon.v[off..off + 8].copy_from_slice(&prep.pred_v[row * 8..row * 8 + 8]);
    }

    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let bx = mb_x * 4 + usize::from(ox / 4);
        let by = mb_y * 4 + usize::from(oy / 4);
        let dc_pos = usize::from(oy / 4) * 4 + usize::from(ox / 4);
        let tc = tc_ac[blk_idx];
        let idx = state.b4_idx(bx, by);
        state.nz_luma[idx] = tc;
        state.deblock_info[idx] = BlockDeblockInfo {
            is_intra: true,
            has_nz_coeff: tc > 0 || dc_dq[dc_pos] != 0,
            ref_poc: [None, None],
            mv: [[0, 0], [0, 0]],
        };
        state.ref_idx_l0[idx] = -1;
        state.mv_l0[idx] = [0, 0];

        let mut dq = dequant_4x4(&prep.ac_q[blk_idx], qp, &FLAT_SCALING_4X4);
        dq[0] = dc_dq[dc_pos];
        let res = inverse_4x4(&dq);
        add_residual_4x4(
            &mut recon.y[(py + usize::from(oy)) * y_stride + px + usize::from(ox)..],
            y_stride,
            &res,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_intra_16x16_mb(
    w: &mut BitWriter,
    src: &FrameBuf,
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp: u8,
    mb_type_offset: u32,
) {
    let qp_c = chroma_qp(qp, 0);
    let prep = prepare_intra_16x16_mb(src, recon, mb_x, mb_y, qp, qp_c);
    let cbp_chroma = prep.chroma.4;

    // Emit Intra_16x16 mb_type, chroma mode, and qp_delta = 0.
    let mb_type = 1
        + u32::from(prep.pred_mode as u8)
        + 4 * u32::from(cbp_chroma)
        + if prep.has_luma_ac { 12 } else { 0 };
    w.write_ue(mb_type_offset + mb_type);
    w.write_ue(u32::from(prep.chroma_mode as u8));
    w.write_se(0); // mb_qp_delta = 0

    // Write 4x4 Luma DC CAVLC.
    let nc_dc = state.luma_nc(mb_x * 4, mb_y * 4);
    let mut dc_scan = [0i32; 16];
    for (k, slot) in dc_scan.iter_mut().enumerate() {
        *slot = prep.dc_q[usize::from(ZIGZAG_4X4[k])];
    }
    let _ = encode_cavlc_block(w, nc_dc, 16, &dc_scan);

    let mut tc_ac = [0u8; 16];
    for (blk_idx, &(ox, oy)) in BLOCK_4X4_XY.iter().enumerate() {
        let bx = mb_x * 4 + usize::from(ox / 4);
        let by = mb_y * 4 + usize::from(oy / 4);
        let mut tc = 0u8;
        if prep.has_luma_ac {
            let nc = state.luma_nc(bx, by);
            let mut ac_scan = [0i32; 15];
            for (k, slot) in ac_scan.iter_mut().enumerate() {
                *slot = prep.ac_q[blk_idx][usize::from(ZIGZAG_4X4[k + 1])];
            }
            tc = encode_cavlc_block(w, nc, 15, &ac_scan);
        }
        let idx = state.b4_idx(bx, by);
        state.nz_luma[idx] = tc;
        tc_ac[blk_idx] = tc;
    }

    recon_intra_16x16_luma(recon, state, mb_x, mb_y, qp, &prep, &tc_ac);
    write_and_recon_chroma(
        w,
        recon,
        state,
        mb_x,
        mb_y,
        qp_c,
        cbp_chroma,
        &prep.chroma.0,
        &prep.chroma.1,
        &prep.chroma.2,
        &prep.chroma.3,
    );
}

pub(crate) type ChromaQuant = ([i32; 4], [[i32; 16]; 4], [i32; 4], [[i32; 16]; 4], u8);

fn quant_chroma_mb(
    src: &FrameBuf,
    pred_u: &[u8; 64],
    pred_v: &[u8; 64],
    mb_x: usize,
    mb_y: usize,
    qp_c: u8,
    is_intra: bool,
) -> ChromaQuant {
    let c_stride = src.c_stride();
    let cx = mb_x * 8;
    let cy = mb_y * 8;
    let mut u_dc = [0i32; 4];
    let mut v_dc = [0i32; 4];
    let mut u_ac = [[0i32; 16]; 4];
    let mut v_ac = [[0i32; 16]; 4];
    let mut has_ac = false;

    for blk in 0..4usize {
        let ox = (blk & 1) * 4;
        let oy = (blk >> 1) * 4;
        let mut du = [0i16; 16];
        let mut dv = [0i16; 16];
        for r in 0..4 {
            for c in 0..4 {
                du[r * 4 + c] = i16::from(src.u[(cy + oy + r) * c_stride + cx + ox + c])
                    - i16::from(pred_u[(oy + r) * 8 + ox + c]);
                dv[r * 4 + c] = i16::from(src.v[(cy + oy + r) * c_stride + cx + ox + c])
                    - i16::from(pred_v[(oy + r) * 8 + ox + c]);
            }
        }
        let fu = forward_4x4(&du);
        let fv = forward_4x4(&dv);
        u_dc[blk] = fu[0];
        v_dc[blk] = fv[0];
        let mut qu = quant_4x4(&fu, qp_c, is_intra, &FLAT_SCALING_4X4);
        let mut qv = quant_4x4(&fv, qp_c, is_intra, &FLAT_SCALING_4X4);
        qu[0] = 0;
        qv[0] = 0;
        if qu.iter().any(|&x| x != 0) || qv.iter().any(|&x| x != 0) {
            has_ac = true;
        }
        u_ac[blk] = qu;
        v_ac[blk] = qv;
    }

    let u_dc_q = quant_chroma_dc_2x2(&hadamard_2x2(&u_dc), qp_c, is_intra, 16);
    let v_dc_q = quant_chroma_dc_2x2(&hadamard_2x2(&v_dc), qp_c, is_intra, 16);
    let has_dc = u_dc_q.iter().any(|&x| x != 0) || v_dc_q.iter().any(|&x| x != 0);
    let cbp_chroma = if has_ac {
        2
    } else if has_dc {
        1
    } else {
        0
    };
    (u_dc_q, u_ac, v_dc_q, v_ac, cbp_chroma)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn recon_chroma_blocks(
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp_c: u8,
    cbp_chroma: u8,
    u_dc_q: &[i32; 4],
    u_ac_q: &[[i32; 16]; 4],
    v_dc_q: &[i32; 4],
    v_ac_q: &[[i32; 16]; 4],
    tc_u: &[u8; 4],
    tc_v: &[u8; 4],
) {
    if cbp_chroma == 0 {
        for blk in 0..4usize {
            let bc = state.bc_idx(mb_x * 2 + (blk & 1), mb_y * 2 + (blk >> 1));
            state.nz_cb[bc] = 0;
            state.nz_cr[bc] = 0;
        }
        return;
    }

    let c_stride = recon.c_stride();
    let u_dc_dq = dequant_chroma_dc_2x2(&hadamard_2x2(u_dc_q), qp_c, 16);
    let v_dc_dq = dequant_chroma_dc_2x2(&hadamard_2x2(v_dc_q), qp_c, 16);

    for is_cr in [false, true] {
        let dc_dq = if is_cr { &v_dc_dq } else { &u_dc_dq };
        let ac_q = if is_cr { v_ac_q } else { u_ac_q };
        let tc_arr = if is_cr { tc_v } else { tc_u };
        for (blk, &dc_val) in dc_dq.iter().enumerate() {
            let bx = mb_x * 2 + (blk & 1);
            let by = mb_y * 2 + (blk >> 1);
            let tc = tc_arr[blk];
            let bc = state.bc_idx(bx, by);
            if is_cr {
                state.nz_cr[bc] = tc;
            } else {
                state.nz_cb[bc] = tc;
            }
            if tc > 0 || dc_val != 0 {
                let mut dq = dequant_4x4(&ac_q[blk], qp_c, &FLAT_SCALING_4X4);
                dq[0] = dc_val;
                let res = inverse_4x4(&dq);
                let px = bx * 4;
                let py = by * 4;
                let plane = if is_cr { &mut recon.v } else { &mut recon.u };
                add_residual_4x4(&mut plane[py * c_stride + px..], c_stride, &res);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_and_recon_chroma(
    w: &mut BitWriter,
    recon: &mut FrameBuf,
    state: &mut EncState,
    mb_x: usize,
    mb_y: usize,
    qp_c: u8,
    cbp_chroma: u8,
    u_dc_q: &[i32; 4],
    u_ac_q: &[[i32; 16]; 4],
    v_dc_q: &[i32; 4],
    v_ac_q: &[[i32; 16]; 4],
) {
    let mut tc_u = [0u8; 4];
    let mut tc_v = [0u8; 4];
    if cbp_chroma != 0 {
        let _ = encode_cavlc_block(w, -1, 4, u_dc_q);
        let _ = encode_cavlc_block(w, -1, 4, v_dc_q);
        if cbp_chroma == 2 {
            for is_cr in [false, true] {
                let ac_q = if is_cr { v_ac_q } else { u_ac_q };
                let tc_arr = if is_cr { &mut tc_v } else { &mut tc_u };
                for (blk, ac_block) in ac_q.iter().enumerate() {
                    let bx = mb_x * 2 + (blk & 1);
                    let by = mb_y * 2 + (blk >> 1);
                    let nc = state.chroma_nc(is_cr, bx, by);
                    let mut ac_scan = [0i32; 15];
                    for (k, slot) in ac_scan.iter_mut().enumerate() {
                        *slot = ac_block[usize::from(ZIGZAG_4X4[k + 1])];
                    }
                    let tc = encode_cavlc_block(w, nc, 15, &ac_scan);
                    tc_arr[blk] = tc;
                    let bc = state.bc_idx(bx, by);
                    if is_cr {
                        state.nz_cr[bc] = tc;
                    } else {
                        state.nz_cb[bc] = tc;
                    }
                }
            }
        }
    }
    recon_chroma_blocks(
        recon, state, mb_x, mb_y, qp_c, cbp_chroma, u_dc_q, u_ac_q, v_dc_q, v_ac_q, &tc_u, &tc_v,
    );
}

pub(crate) fn deblock_recon(frame: &mut FrameBuf, state: &EncState, pps: &Pps, qp: u8) {
    let y_stride = frame.y_stride();
    let c_stride = frame.c_stride();
    let qp_cb = chroma_qp(qp, pps.chroma_qp_index_offset);
    let qp_cr = chroma_qp(qp, pps.second_chroma_qp_index_offset);

    for mb_y in 0..state.mb_h {
        for mb_x in 0..state.mb_w {
            for ex in 0..4usize {
                let bx = mb_x * 4 + ex;
                if bx == 0 {
                    continue;
                }
                let is_mb_edge = ex == 0;
                for ey in 0..4usize {
                    let by = mb_y * 4 + ey;
                    let bs = compute_bs(
                        &state.deblock_info[state.b4_idx(bx - 1, by)],
                        &state.deblock_info[state.b4_idx(bx, by)],
                        is_mb_edge,
                    );
                    deblock_luma_edge_v(&mut frame.y, y_stride, bx * 4, by * 4, bs, qp, 0, 0);
                    if (ex & 1) == 0 {
                        deblock_chroma_edge_v(
                            &mut frame.u,
                            c_stride,
                            bx * 2,
                            by * 2,
                            bs,
                            qp_cb,
                            0,
                            0,
                        );
                        deblock_chroma_edge_v(
                            &mut frame.v,
                            c_stride,
                            bx * 2,
                            by * 2,
                            bs,
                            qp_cr,
                            0,
                            0,
                        );
                    }
                }
            }
            for ey in 0..4usize {
                let by = mb_y * 4 + ey;
                if by == 0 {
                    continue;
                }
                let is_mb_edge = ey == 0;
                for ex in 0..4usize {
                    let bx = mb_x * 4 + ex;
                    let bs = compute_bs(
                        &state.deblock_info[state.b4_idx(bx, by - 1)],
                        &state.deblock_info[state.b4_idx(bx, by)],
                        is_mb_edge,
                    );
                    deblock_luma_edge_h(&mut frame.y, y_stride, bx * 4, by * 4, bs, qp, 0, 0);
                    if (ey & 1) == 0 {
                        deblock_chroma_edge_h(
                            &mut frame.u,
                            c_stride,
                            bx * 2,
                            by * 2,
                            bs,
                            qp_cb,
                            0,
                            0,
                        );
                        deblock_chroma_edge_h(
                            &mut frame.v,
                            c_stride,
                            bx * 2,
                            by * 2,
                            bs,
                            qp_cr,
                            0,
                            0,
                        );
                    }
                }
            }
        }
    }
}

fn gather_intra_16x16_ref(y: &[u8], stride: usize, px: usize, py: usize) -> Intra16x16Ref {
    let has_top = py > 0;
    let has_left = px > 0;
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
    let top_left = if has_top && has_left {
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

fn gather_intra_chroma_ref(c: &[u8], stride: usize, cx: usize, cy: usize) -> IntraChromaRef {
    let has_top = cy > 0;
    let has_left = cx > 0;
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
    let top_left = if has_top && has_left {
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
