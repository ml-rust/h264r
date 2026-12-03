//! Stateful deterministic H.264/AVC encoder (`Encoder`).

use std::collections::VecDeque;

use h264r_common::bits::BitWriter;
use h264r_common::deblock::BlockDeblockInfo;
use h264r_common::error::{Error, Result};
use h264r_common::frame::{FrameBuf, FrameView};
use h264r_common::nal::annexb::{write_annexb, write_length_prefixed};
use h264r_common::nal::avcc::AvccConfig;
use h264r_common::nal::{NalHeader, NalUnit, NalUnitType};
use h264r_common::params::sps::CropRect;
use h264r_common::params::{Pps, Profile, ScalingLists, Sps, Vui};
use h264r_common::tables::cavlc::CBP_INTER_420;
use h264r_common::tables::scan::chroma_qp;

use crate::config::{EncoderConfig, Packet};
use crate::cost::satd_16x16;
use crate::intra4x4::prepare_intra_4x4_mb;
use crate::mb::{
    deblock_recon, encode_intra_4x4_mb, encode_intra_16x16_mb, encode_luma_4x4_blocks_cavlc,
    prepare_intra_16x16_mb, prepare_p_mb, recon_p_16x16_luma, recon_p_skip_mb,
    write_and_recon_chroma,
};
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
        self.ref_frame.as_ref()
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
        self.ref_frame = Some(recon);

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
    pub(crate) intra_4x4_mode: Vec<u8>,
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
            intra_4x4_mode: vec![2; b4],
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

    pub(crate) fn luma_nc(&self, bx: usize, by: usize) -> i8 {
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

    pub(crate) fn chroma_nc(&self, is_cr: bool, bx: usize, by: usize) -> i8 {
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

    let qp_c = chroma_qp(qp, 0);
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let i16x16 = prepare_intra_16x16_mb(src, recon, mb_x, mb_y, qp, qp_c);
            let i4x4 = prepare_intra_4x4_mb(src, recon, &state, mb_x, mb_y, qp);
            if i4x4.total_cost < i16x16.luma_satd {
                encode_intra_4x4_mb(
                    &mut w, recon, &mut state, mb_x, mb_y, qp_c, &i4x4, &i16x16, 0,
                );
            } else {
                encode_intra_16x16_mb(&mut w, recon, &mut state, mb_x, mb_y, qp, qp_c, &i16x16, 0);
            }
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
    let qp_c = chroma_qp(qp, 0);

    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let mb_idx = mb_y * mb_w + mb_x;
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

            let tc_luma = encode_luma_4x4_blocks_cavlc(
                &mut w,
                &mut state,
                mb_x,
                mb_y,
                prep.cbp_luma,
                &prep.luma_q,
            );
            recon_p_16x16_luma(recon, &mut state, mb_x, mb_y, qp, &prep, &tc_luma);

            write_and_recon_chroma(&mut w, recon, &mut state, mb_x, mb_y, qp_c, &prep.chroma);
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
    if threads > 1 && mb_w > 0 {
        use rayon::prelude::*;
        let mut mvs = vec![[0i16; 2]; mb_w * mb_h];
        mvs.par_chunks_mut(mb_w)
            .enumerate()
            .for_each(|(mb_y, row)| {
                for (mb_x, slot) in row.iter_mut().enumerate() {
                    *slot = search_16x16(src, ref_pic, mb_x, mb_y, [0, 0], qp).mv;
                }
            });
        return mvs;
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
