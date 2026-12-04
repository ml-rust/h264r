#![no_main]
#![forbid(unsafe_code)]

use h264r_common::bits::BitReader;
use h264r_common::frame::{ColorFacts, FrameBuf};
use h264r_common::nal::NalUnit;
use h264r_common::params::sps::CropRect;
use h264r_common::params::{Pps, ScalingLists, Sps};
use h264r_decoder::SliceHeader;
use h264r_decoder::cabac::CabacDecoder;
use h264r_decoder::cabac_mb::decode_cabac_slice;
use h264r_decoder::dpb::Dpb;
use h264r_decoder::mb::{PictureState, decode_cavlc_slice};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Some((&flags, nal_bytes)) = data.split_first() else {
        return;
    };
    let use_cabac = (flags & 1) != 0;

    let sps = Sps {
        profile_idc: if use_cabac { 100 } else { 66 },
        constraint_flags: if use_cabac { 0 } else { 0xC0 },
        level_idc: 31,
        id: 0,
        log2_max_frame_num_minus4: 0,
        pic_order_cnt_type: 0,
        log2_max_pic_order_cnt_lsb_minus4: 2,
        delta_pic_order_always_zero_flag: false,
        offset_for_non_ref_pic: 0,
        offset_for_top_to_bottom_field: 0,
        offset_for_ref_frame: Vec::new(),
        max_num_ref_frames: 1,
        gaps_in_frame_num_allowed: false,
        width_in_mbs: 2,
        height_in_mbs: 2,
        direct_8x8_inference_flag: true,
        crop: CropRect::default(),
        scaling_matrix_present: false,
        scaling_lists: ScalingLists::flat(),
        vui: None,
    };
    let pps = Pps {
        id: 0,
        sps_id: 0,
        entropy_coding_mode_flag: use_cabac,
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

    let Ok(nal) = NalUnit::parse(nal_bytes) else {
        return;
    };
    let mut r = BitReader::new(&nal.rbsp);
    let Ok(sh) = SliceHeader::parse(&mut r, nal.header, &sps, &pps) else {
        return;
    };

    let dpb = Dpb::new();
    let ref_l0 = Vec::new();
    let ref_l1 = Vec::new();
    let Ok(mut frame) = FrameBuf::new(
        sps.display_width(),
        sps.display_height(),
        ColorFacts::UNSPECIFIED,
        0,
    ) else {
        return;
    };
    let mut state = PictureState::new(
        sps.width_in_mbs as usize,
        sps.height_in_mbs as usize,
        sh.slice_qp_y,
    );

    if pps.entropy_coding_mode_flag {
        if r.align_to_byte("cabac_alignment_one_bit").is_err() {
            return;
        }
        let Ok(bytes) = r.remaining_aligned_bytes("cabac_slice_data") else {
            return;
        };
        let Ok(mut cabac) = CabacDecoder::new(
            bytes,
            sh.slice_type.to_code() as u8,
            sh.cabac_init_idc,
            sh.slice_qp_y,
        ) else {
            return;
        };
        let _ = decode_cabac_slice(
            &mut cabac, &sps, &pps, &sh, &dpb, &ref_l0, &ref_l1, &mut frame, &mut state,
        );
    } else {
        let _ = decode_cavlc_slice(
            &mut r, &sps, &pps, &sh, &dpb, &ref_l0, &ref_l1, &mut frame, &mut state,
        );
    }
});
