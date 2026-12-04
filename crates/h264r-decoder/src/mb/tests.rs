use h264r_common::bits::{BitReader, BitWriter};
use h264r_common::frame::{ColorFacts, FrameBuf};
use h264r_common::inter::apply_uni_weight;
use h264r_common::params::sps::CropRect;
use h264r_common::params::{Pps, ScalingLists, Sps};

use crate::dpb::{Dpb, DpbPicture, RefStatus};
use crate::slice::{SliceHeader, SliceType};

use super::{PictureState, decode_cavlc_slice};

#[test]
fn cavlc_p_8x8_sub_partitions_decode_mvds_and_reconstruct() {
    let sps = Sps {
        profile_idc: 66,
        constraint_flags: 0xC0,
        level_idc: 20,
        id: 0,
        log2_max_frame_num_minus4: 0,
        pic_order_cnt_type: 2,
        log2_max_pic_order_cnt_lsb_minus4: 0,
        delta_pic_order_always_zero_flag: false,
        offset_for_non_ref_pic: 0,
        offset_for_top_to_bottom_field: 0,
        offset_for_ref_frame: Vec::new(),
        max_num_ref_frames: 1,
        gaps_in_frame_num_allowed: false,
        width_in_mbs: 1,
        height_in_mbs: 1,
        direct_8x8_inference_flag: true,
        crop: CropRect::default(),
        scaling_matrix_present: false,
        scaling_lists: ScalingLists::flat(),
        vui: None,
    };
    let pps = Pps {
        id: 0,
        sps_id: 0,
        entropy_coding_mode_flag: false,
        pic_order_present_flag: false,
        num_ref_idx_l0_default_active_minus1: 0,
        num_ref_idx_l1_default_active_minus1: 0,
        weighted_pred_flag: false,
        weighted_bipred_idc: 0,
        pic_init_qp_minus26: 0,
        pic_init_qs_minus26: 0,
        chroma_qp_index_offset: 0,
        deblocking_filter_control_present_flag: false,
        constrained_intra_pred_flag: false,
        redundant_pic_cnt_present_flag: false,
        transform_8x8_mode_flag: false,
        second_chroma_qp_index_offset: 0,
        scaling_lists: None,
    };

    let mut ref_frame = FrameBuf::new(16, 16, ColorFacts::UNSPECIFIED, 0).unwrap();
    for r in 0..16usize {
        for c in 0..16usize {
            ref_frame.y[r * 16 + c] = (r * 16 + c) as u8;
        }
    }
    ref_frame.u.fill(128);
    ref_frame.v.fill(128);

    let idr_sh = SliceHeader {
        first_mb_in_slice: 0,
        slice_type: SliceType::I,
        pps_id: 0,
        frame_num: 0,
        is_idr: true,
        idr_pic_id: 0,
        pic_order_cnt_lsb: 0,
        delta_pic_order_cnt_bottom: 0,
        delta_pic_order_cnt: [0, 0],
        direct_spatial_mv_pred_flag: false,
        num_ref_idx_l0_active: 1,
        num_ref_idx_l1_active: 1,
        ref_pic_list_mod_l0: Vec::new(),
        ref_pic_list_mod_l1: Vec::new(),
        pred_weight_table: None,
        no_output_of_prior_pics_flag: false,
        long_term_reference_flag: false,
        mmco_ops: Vec::new(),
        cabac_init_idc: 0,
        slice_qp_y: 26,
        disable_deblocking_filter_idc: 1,
        slice_alpha_c0_offset: 0,
        slice_beta_offset: 0,
        nal_ref_idc: 3,
    };
    let mut dpb = Dpb::new();
    dpb.insert_picture(
        &sps,
        &idr_sh,
        DpbPicture {
            frame: ref_frame.clone(),
            poc: 0,
            frame_num: 0,
            frame_num_wrap: 0,
            ref_status: RefStatus::ShortTerm,
            needed_for_output: false,
            mv_l0: vec![[0, 0]; 16],
            ref_idx_l0: vec![-1; 16],
            ref_poc_l0: vec![None; 16],
            mv_l1: vec![[0, 0]; 16],
            ref_idx_l1: vec![-1; 16],
            ref_poc_l1: vec![None; 16],
        },
    )
    .unwrap();

    let p_sh = SliceHeader {
        slice_type: SliceType::P,
        frame_num: 1,
        is_idr: false,
        ..idr_sh
    };
    let ref_l0 = dpb.build_ref_list_l0(&sps, &p_sh, 2);

    // Encode 1 MB: mb_skip_run=0, mb_type=3 (P_8x8), sub_mb_types=[0, 1, 2, 3] (8x8, 8x4, 4x8, 4x4).
    let mvds: &[(i32, i32)] = &[
        (4, 0),   // part 0 (8x8): mvp=(0,0) -> mv=(4,0)
        (4, 4),   // part 1 sub 0 (8x4): mvp=(4,0) -> mv=(8,4)
        (0, 4),   // part 1 sub 1 (8x4): mvp=(4,0) -> mv=(4,4)
        (-4, 8),  // part 2 sub 0 (4x8): mvp=(4,0) -> mv=(0,8)
        (4, -4),  // part 2 sub 1 (4x8): mvp=(4,4) -> mv=(8,0)
        (-4, 0),  // part 3 sub 0 (4x4): mvp=(4,4) -> mv=(0,4)
        (0, 4),   // part 3 sub 1 (4x4): mvp=(4,4) -> mv=(4,8)
        (-4, -4), // part 3 sub 2 (4x4): mvp=(4,4) -> mv=(0,0)
        (4, -4),  // part 3 sub 3 (4x4): mvp=(0,4) -> mv=(4,0)
    ];
    let mut bw = BitWriter::new();
    bw.write_ue(0); // mb_skip_run = 0
    bw.write_ue(3); // mb_type = P_8x8
    for sub in [0u32, 1, 2, 3] {
        bw.write_ue(sub);
    }
    for &(dx, dy) in mvds {
        bw.write_se(dx);
        bw.write_se(dy);
    }
    bw.write_ue(0); // coded_block_pattern = 0
    bw.write_rbsp_trailing_bits();
    let bytes = bw.into_bytes();

    let mut frame = FrameBuf::new(16, 16, ColorFacts::UNSPECIFIED, 1).unwrap();
    let mut state = PictureState::new(1, 1, 26);
    let mut r = BitReader::new(&bytes);
    decode_cavlc_slice(
        &mut r,
        &sps,
        &pps,
        &p_sh,
        &dpb,
        &ref_l0,
        &[],
        &mut frame,
        &mut state,
    )
    .unwrap();
    assert!(
        !r.more_rbsp_data(),
        "all 9 sub-partition MVDs and CBP must be consumed cleanly"
    );

    let expected_mvs: [[i16; 2]; 16] = [
        // row 0: part 0 (8x8), part 1 sub 0 (8x4)
        [4, 0],
        [4, 0],
        [8, 4],
        [8, 4],
        // row 1: part 0 (8x8), part 1 sub 1 (8x4)
        [4, 0],
        [4, 0],
        [4, 4],
        [4, 4],
        // row 2: part 2 sub 0 (4x8), part 2 sub 1 (4x8), part 3 sub 0/1 (4x4)
        [0, 8],
        [8, 0],
        [0, 4],
        [4, 8],
        // row 3: part 2 sub 0 (4x8), part 2 sub 1 (4x8), part 3 sub 2/3 (4x4)
        [0, 8],
        [8, 0],
        [0, 0],
        [4, 0],
    ];
    assert_eq!(state.mv_l0, expected_mvs);

    for y in 0..16usize {
        for x in 0..16usize {
            let mv = expected_mvs[(y / 4) * 4 + (x / 4)];
            let rx = (x as i32 + i32::from(mv[0]) / 4).clamp(0, 15) as usize;
            let ry = (y as i32 + i32::from(mv[1]) / 4).clamp(0, 15) as usize;
            assert_eq!(
                frame.y[y * 16 + x],
                ref_frame.y[ry * 16 + rx],
                "luma mismatch at ({x}, {y}) with mv={mv:?}"
            );
        }
    }
}

#[test]
fn p_slice_weighted_pred_applies_to_p_16x16_and_p_skip() {
    use h264r_common::inter::WeightParam;

    use crate::slice::PredWeightTable;

    let sps = Sps {
        profile_idc: 77,
        constraint_flags: 0x40,
        level_idc: 20,
        id: 0,
        log2_max_frame_num_minus4: 0,
        pic_order_cnt_type: 2,
        log2_max_pic_order_cnt_lsb_minus4: 0,
        delta_pic_order_always_zero_flag: false,
        offset_for_non_ref_pic: 0,
        offset_for_top_to_bottom_field: 0,
        offset_for_ref_frame: Vec::new(),
        max_num_ref_frames: 1,
        gaps_in_frame_num_allowed: false,
        width_in_mbs: 2,
        height_in_mbs: 1,
        direct_8x8_inference_flag: true,
        crop: CropRect::default(),
        scaling_matrix_present: false,
        scaling_lists: ScalingLists::flat(),
        vui: None,
    };
    let pps = Pps {
        id: 0,
        sps_id: 0,
        entropy_coding_mode_flag: false,
        pic_order_present_flag: false,
        num_ref_idx_l0_default_active_minus1: 0,
        num_ref_idx_l1_default_active_minus1: 0,
        weighted_pred_flag: true,
        weighted_bipred_idc: 0,
        pic_init_qp_minus26: 0,
        pic_init_qs_minus26: 0,
        chroma_qp_index_offset: 0,
        deblocking_filter_control_present_flag: false,
        constrained_intra_pred_flag: false,
        redundant_pic_cnt_present_flag: false,
        transform_8x8_mode_flag: false,
        second_chroma_qp_index_offset: 0,
        scaling_lists: None,
    };

    let mut ref_frame = FrameBuf::new(32, 16, ColorFacts::UNSPECIFIED, 0).unwrap();
    for r in 0..16usize {
        for c in 0..32usize {
            ref_frame.y[r * 32 + c] = ((r * 7 + c * 5 + 20) % 200) as u8;
        }
    }
    for r in 0..8usize {
        for c in 0..16usize {
            ref_frame.u[r * 16 + c] = ((r * 9 + c * 6 + 40) % 180) as u8;
            ref_frame.v[r * 16 + c] = ((r * 5 + c * 11 + 30) % 180) as u8;
        }
    }

    let idr_sh = SliceHeader {
        first_mb_in_slice: 0,
        slice_type: SliceType::I,
        pps_id: 0,
        frame_num: 0,
        is_idr: true,
        idr_pic_id: 0,
        pic_order_cnt_lsb: 0,
        delta_pic_order_cnt_bottom: 0,
        delta_pic_order_cnt: [0, 0],
        direct_spatial_mv_pred_flag: false,
        num_ref_idx_l0_active: 1,
        num_ref_idx_l1_active: 1,
        ref_pic_list_mod_l0: Vec::new(),
        ref_pic_list_mod_l1: Vec::new(),
        pred_weight_table: None,
        no_output_of_prior_pics_flag: false,
        long_term_reference_flag: false,
        mmco_ops: Vec::new(),
        cabac_init_idc: 0,
        slice_qp_y: 26,
        disable_deblocking_filter_idc: 1,
        slice_alpha_c0_offset: 0,
        slice_beta_offset: 0,
        nal_ref_idc: 3,
    };
    let mut dpb = Dpb::new();
    dpb.insert_picture(
        &sps,
        &idr_sh,
        DpbPicture {
            frame: ref_frame.clone(),
            poc: 0,
            frame_num: 0,
            frame_num_wrap: 0,
            ref_status: RefStatus::ShortTerm,
            needed_for_output: false,
            mv_l0: vec![[0, 0]; 32],
            ref_idx_l0: vec![-1; 32],
            ref_poc_l0: vec![None; 32],
            mv_l1: vec![[0, 0]; 32],
            ref_idx_l1: vec![-1; 32],
            ref_poc_l1: vec![None; 32],
        },
    )
    .unwrap();

    let wy = WeightParam {
        weight: 48,
        offset: 10,
    };
    let wu = WeightParam {
        weight: 20,
        offset: -5,
    };
    let wv = WeightParam {
        weight: 12,
        offset: 7,
    };
    let p_sh = SliceHeader {
        slice_type: SliceType::P,
        frame_num: 1,
        is_idr: false,
        pred_weight_table: Some(PredWeightTable {
            luma_log2_wd: 5,
            chroma_log2_wd: 4,
            l0: vec![(wy, wu, wv)],
            l1: Vec::new(),
        }),
        ..idr_sh
    };
    let ref_l0 = dpb.build_ref_list_l0(&sps, &p_sh, 2);

    // MB 0: P_L0_16x16 with mvd=(0,0) and cbp=0; MB 1: P_Skip.
    let mut bw = BitWriter::new();
    bw.write_ue(0); // mb_skip_run = 0
    bw.write_ue(0); // mb_type = P_L0_16x16
    bw.write_se(0); // mvd_l0_x = 0
    bw.write_se(0); // mvd_l0_y = 0
    bw.write_ue(0); // coded_block_pattern = 0
    bw.write_ue(1); // mb_skip_run = 1 (MB 1 is P_Skip)
    bw.write_rbsp_trailing_bits();
    let bytes = bw.into_bytes();

    let mut frame = FrameBuf::new(32, 16, ColorFacts::UNSPECIFIED, 1).unwrap();
    let mut state = PictureState::new(2, 1, 26);
    let mut r = BitReader::new(&bytes);
    decode_cavlc_slice(
        &mut r,
        &sps,
        &pps,
        &p_sh,
        &dpb,
        &ref_l0,
        &[],
        &mut frame,
        &mut state,
    )
    .unwrap();

    let mut exp_y = vec![0u8; 32 * 16];
    let mut exp_u = vec![0u8; 16 * 8];
    let mut exp_v = vec![0u8; 16 * 8];
    apply_uni_weight(&ref_frame.y, 32, 32, 16, 5, wy, &mut exp_y, 32);
    apply_uni_weight(&ref_frame.u, 16, 16, 8, 4, wu, &mut exp_u, 16);
    apply_uni_weight(&ref_frame.v, 16, 16, 8, 4, wv, &mut exp_v, 16);
    assert_eq!(frame.y, exp_y, "weighted P luma mismatch");
    assert_eq!(frame.u, exp_u, "weighted P Cb mismatch");
    assert_eq!(frame.v, exp_v, "weighted P Cr mismatch");
}
