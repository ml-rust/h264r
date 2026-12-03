//! Slice header parsing and validation (ITU-T H.264 Clause 7.3.3).

use h264r_common::bits::BitReader;
use h264r_common::error::{Error, Result};
use h264r_common::inter::WeightParam;
use h264r_common::nal::{NalHeader, NalUnitType};
use h264r_common::params::{Pps, Sps};

/// Supported slice types (SP and SI slices are explicitly refused).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceType {
    /// P slice (unidirectional inter + intra).
    P,
    /// B slice (bidirectional inter + intra).
    B,
    /// I slice (intra only).
    I,
}

impl SliceType {
    /// Parse `slice_type` (0..=9, where 5..=9 mirror 0..=4).
    pub fn from_code(code: u32) -> Result<Self> {
        match code % 5 {
            0 if code <= 9 => Ok(Self::P),
            1 if code <= 9 => Ok(Self::B),
            2 if code <= 9 => Ok(Self::I),
            3 | 4 if code <= 9 => Err(Error::Unsupported {
                feature: "slice_type",
                value: i64::from(code),
                reason: "SP and SI slices are refused",
            }),
            _ => Err(Error::InvalidValue {
                field: "slice_type",
                value: i64::from(code),
                reason: "must be in 0..=9",
            }),
        }
    }

    /// Encode to canonical H.264 `slice_type` code (`P=0, B=1, I=2`).
    #[must_use]
    pub const fn to_code(self) -> u32 {
        match self {
            Self::P => 0,
            Self::B => 1,
            Self::I => 2,
        }
    }
}

/// Reference picture list modification command (Clause 7.3.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefPicListMod {
    /// `modification_of_pic_nums_idc == 0`: subtract `abs_diff_pic_num_minus1 + 1`.
    SubShortTerm(u32),
    /// `modification_of_pic_nums_idc == 1`: add `abs_diff_pic_num_minus1 + 1`.
    AddShortTerm(u32),
    /// `modification_of_pic_nums_idc == 2`: long-term picture number.
    LongTerm(u32),
}

/// Memory Management Control Operation (MMCO, Clause 7.3.3.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmcoOp {
    /// Op 1: mark short-term reference picture as unused for reference.
    UnmarkShortTerm {
        /// `difference_of_pic_nums_minus1`.
        diff_minus1: u32,
    },
    /// Op 2: mark long-term reference picture as unused for reference.
    UnmarkLongTerm {
        /// `long_term_pic_num`.
        long_term_pic_num: u32,
    },
    /// Op 3: assign a `long_term_frame_idx` to a short-term reference picture.
    AssignLongTerm {
        /// `difference_of_pic_nums_minus1`.
        diff_minus1: u32,
        /// `long_term_frame_idx`.
        long_term_frame_idx: u32,
    },
    /// Op 4: set `max_long_term_frame_idx_plus1`.
    SetMaxLongTerm {
        /// `max_long_term_frame_idx_plus1`.
        max_plus1: u32,
    },
    /// Op 5: mark all reference pictures as unused for reference and reset POC/frame_num.
    ResetAll,
    /// Op 6: assign `long_term_frame_idx` to the current picture.
    MarkCurrentLongTerm {
        /// `long_term_frame_idx`.
        long_term_frame_idx: u32,
    },
}

/// Explicit weighted prediction table for one slice (Clause 7.3.3.2).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PredWeightTable {
    /// `luma_log2_weight_denom` (0..=7).
    pub luma_log2_wd: u8,
    /// `chroma_log2_weight_denom` (0..=7).
    pub chroma_log2_wd: u8,
    /// L0 weights: `(luma, cb, cr)`.
    pub l0: Vec<(WeightParam, WeightParam, WeightParam)>,
    /// L1 weights: `(luma, cb, cr)`.
    pub l1: Vec<(WeightParam, WeightParam, WeightParam)>,
}

/// Parsed H.264 slice header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SliceHeader {
    /// `first_mb_in_slice`.
    pub first_mb_in_slice: u32,
    /// Slice type (I, P, or B).
    pub slice_type: SliceType,
    /// Referenced PPS id.
    pub pps_id: u8,
    /// `frame_num`.
    pub frame_num: u32,
    /// Whether this is an IDR picture (`nal_unit_type == 5`).
    pub is_idr: bool,
    /// `idr_pic_id` (for IDR slices).
    pub idr_pic_id: u32,
    /// `pic_order_cnt_lsb` (POC type 0).
    pub pic_order_cnt_lsb: u32,
    /// `delta_pic_order_cnt_bottom` (POC type 0).
    pub delta_pic_order_cnt_bottom: i32,
    /// `delta_pic_order_cnt[0..2]` (POC type 1).
    pub delta_pic_order_cnt: [i32; 2],
    /// `direct_spatial_mv_pred_flag` (B slices).
    pub direct_spatial_mv_pred_flag: bool,
    /// Active L0 reference count (`num_ref_idx_l0_active_minus1 + 1`).
    pub num_ref_idx_l0_active: u8,
    /// Active L1 reference count (`num_ref_idx_l1_active_minus1 + 1`).
    pub num_ref_idx_l1_active: u8,
    /// Reference list 0 modification commands.
    pub ref_pic_list_mod_l0: Vec<RefPicListMod>,
    /// Reference list 1 modification commands.
    pub ref_pic_list_mod_l1: Vec<RefPicListMod>,
    /// Optional explicit weighted prediction table.
    pub pred_weight_table: Option<PredWeightTable>,
    /// IDR: `no_output_of_prior_pics_flag`.
    pub no_output_of_prior_pics_flag: bool,
    /// IDR: `long_term_reference_flag`.
    pub long_term_reference_flag: bool,
    /// Non-IDR reference: `adaptive_ref_pic_marking_mode_flag` + MMCO list.
    pub mmco_ops: Vec<MmcoOp>,
    /// `cabac_init_idc` (0..=2).
    pub cabac_init_idc: u8,
    /// Effective `SliceQPY` (0..=51).
    pub slice_qp_y: u8,
    /// `disable_deblocking_filter_idc` (0, 1, or 2).
    pub disable_deblocking_filter_idc: u8,
    /// `slice_alpha_c0_offset_div2 * 2` (-12..=12).
    pub slice_alpha_c0_offset: i8,
    /// `slice_beta_offset_div2 * 2` (-12..=12).
    pub slice_beta_offset: i8,
    /// `nal_ref_idc` from the NAL header.
    pub nal_ref_idc: u8,
}

impl SliceHeader {
    /// Parse a slice header from `r`, leaving `r` positioned at the start of slice data.
    pub fn parse(
        r: &mut BitReader<'_>,
        nal_header: NalHeader,
        sps: &Sps,
        pps: &Pps,
    ) -> Result<Self> {
        let is_idr = nal_header.nal_unit_type == NalUnitType::SliceIdr;
        let first_mb_in_slice = r.read_ue("first_mb_in_slice")?;
        let total_mbs = sps.width_in_mbs.saturating_mul(sps.height_in_mbs);
        if first_mb_in_slice >= total_mbs {
            return Err(Error::InvalidValue {
                field: "first_mb_in_slice",
                value: i64::from(first_mb_in_slice),
                reason: "exceeds total macroblocks in picture",
            });
        }

        let slice_type_code = r.read_ue("slice_type")?;
        let slice_type = SliceType::from_code(slice_type_code)?;

        let pps_id_u32 = r.read_ue("pic_parameter_set_id")?;
        if pps_id_u32 != u32::from(pps.id) {
            return Err(Error::InvalidValue {
                field: "pic_parameter_set_id",
                value: i64::from(pps_id_u32),
                reason: "does not match resolved PPS",
            });
        }

        let frame_num_bits = sps.log2_max_frame_num_minus4 + 4;
        let frame_num = r.read_bits(frame_num_bits, "frame_num")?;

        let idr_pic_id = if is_idr {
            r.read_ue("idr_pic_id")?
        } else {
            0
        };

        let mut pic_order_cnt_lsb = 0u32;
        let mut delta_pic_order_cnt_bottom = 0i32;
        let mut delta_pic_order_cnt = [0i32; 2];

        if sps.pic_order_cnt_type == 0 {
            let poc_bits = sps.log2_max_pic_order_cnt_lsb_minus4 + 4;
            pic_order_cnt_lsb = r.read_bits(poc_bits, "pic_order_cnt_lsb")?;
            if pps.pic_order_present_flag {
                delta_pic_order_cnt_bottom = r.read_se("delta_pic_order_cnt_bottom")?;
            }
        } else if sps.pic_order_cnt_type == 1 && !sps.delta_pic_order_always_zero_flag {
            delta_pic_order_cnt[0] = r.read_se("delta_pic_order_cnt[0]")?;
            if pps.pic_order_present_flag {
                delta_pic_order_cnt[1] = r.read_se("delta_pic_order_cnt[1]")?;
            }
        }

        if pps.redundant_pic_cnt_present_flag {
            let red = r.read_ue("redundant_pic_cnt")?;
            if red != 0 {
                return Err(Error::Unsupported {
                    feature: "redundant_pic_cnt",
                    value: i64::from(red),
                    reason: "redundant slices are refused",
                });
            }
        }

        let direct_spatial_mv_pred_flag = if slice_type == SliceType::B {
            r.read_bit("direct_spatial_mv_pred_flag")?
        } else {
            true
        };

        let mut num_ref_idx_l0_active = pps.num_ref_idx_l0_default_active_minus1 + 1;
        let mut num_ref_idx_l1_active = pps.num_ref_idx_l1_default_active_minus1 + 1;

        if matches!(slice_type, SliceType::P | SliceType::B)
            && r.read_bit("num_ref_idx_active_override_flag")?
        {
            let l0 = r.read_ue("num_ref_idx_l0_active_minus1")?;
            if l0 > 31 {
                return Err(Error::InvalidValue {
                    field: "num_ref_idx_l0_active_minus1",
                    value: i64::from(l0),
                    reason: "must be in 0..=31",
                });
            }
            num_ref_idx_l0_active = (l0 + 1) as u8;
            if slice_type == SliceType::B {
                let l1 = r.read_ue("num_ref_idx_l1_active_minus1")?;
                if l1 > 31 {
                    return Err(Error::InvalidValue {
                        field: "num_ref_idx_l1_active_minus1",
                        value: i64::from(l1),
                        reason: "must be in 0..=31",
                    });
                }
                num_ref_idx_l1_active = (l1 + 1) as u8;
            }
        }

        // Reference picture list modification.
        let mut ref_pic_list_mod_l0 = Vec::new();
        let mut ref_pic_list_mod_l1 = Vec::new();
        if matches!(slice_type, SliceType::P | SliceType::B)
            && r.read_bit("ref_pic_list_modification_flag_l0")?
        {
            ref_pic_list_mod_l0 = parse_ref_list_mod(r)?;
        }
        if slice_type == SliceType::B && r.read_bit("ref_pic_list_modification_flag_l1")? {
            ref_pic_list_mod_l1 = parse_ref_list_mod(r)?;
        }

        // Explicit weighted prediction table.
        let pred_weight_table = if (pps.weighted_pred_flag && slice_type == SliceType::P)
            || (pps.weighted_bipred_idc == 1 && slice_type == SliceType::B)
        {
            Some(parse_pred_weight_table(
                r,
                slice_type == SliceType::B,
                num_ref_idx_l0_active,
                num_ref_idx_l1_active,
            )?)
        } else {
            None
        };

        // Decoded reference picture marking.
        let mut no_output_of_prior_pics_flag = false;
        let mut long_term_reference_flag = false;
        let mut mmco_ops = Vec::new();
        if nal_header.nal_ref_idc != 0 {
            if is_idr {
                no_output_of_prior_pics_flag = r.read_bit("no_output_of_prior_pics_flag")?;
                long_term_reference_flag = r.read_bit("long_term_reference_flag")?;
            } else if r.read_bit("adaptive_ref_pic_marking_mode_flag")? {
                mmco_ops = parse_mmco(r)?;
            }
        }

        let cabac_init_idc =
            if pps.entropy_coding_mode_flag && slice_type != SliceType::I {
                let idc = r.read_ue("cabac_init_idc")?;
                if idc > 2 {
                    return Err(Error::InvalidValue {
                        field: "cabac_init_idc",
                        value: i64::from(idc),
                        reason: "must be in 0..=2",
                    });
                }
                idc as u8
            } else {
                0
            };

        let slice_qp_delta = r.read_se("slice_qp_delta")?;
        let slice_qp_i32 = 26 + i32::from(pps.pic_init_qp_minus26) + slice_qp_delta;
        if !(0..=51).contains(&slice_qp_i32) {
            return Err(Error::InvalidValue {
                field: "slice_qp_y",
                value: i64::from(slice_qp_i32),
                reason: "must be in 0..=51",
            });
        }

        let mut disable_deblocking_filter_idc = 0u8;
        let mut slice_alpha_c0_offset = 0i8;
        let mut slice_beta_offset = 0i8;
        if pps.deblocking_filter_control_present_flag {
            let idc = r.read_ue("disable_deblocking_filter_idc")?;
            if idc > 2 {
                return Err(Error::InvalidValue {
                    field: "disable_deblocking_filter_idc",
                    value: i64::from(idc),
                    reason: "must be 0, 1, or 2",
                });
            }
            disable_deblocking_filter_idc = idc as u8;
            if disable_deblocking_filter_idc != 1 {
                let a = r.read_se("slice_alpha_c0_offset_div2")?;
                let b = r.read_se("slice_beta_offset_div2")?;
                if !(-6..=6).contains(&a) || !(-6..=6).contains(&b) {
                    return Err(Error::InvalidValue {
                        field: "slice_deblock_offset",
                        value: i64::from(a.abs().max(b.abs())),
                        reason: "offset_div2 must be in -6..=6",
                    });
                }
                slice_alpha_c0_offset = (a * 2) as i8;
                slice_beta_offset = (b * 2) as i8;
            }
        }

        Ok(Self {
            first_mb_in_slice,
            slice_type,
            pps_id: pps.id,
            frame_num,
            is_idr,
            idr_pic_id,
            pic_order_cnt_lsb,
            delta_pic_order_cnt_bottom,
            delta_pic_order_cnt,
            direct_spatial_mv_pred_flag,
            num_ref_idx_l0_active,
            num_ref_idx_l1_active,
            ref_pic_list_mod_l0,
            ref_pic_list_mod_l1,
            pred_weight_table,
            no_output_of_prior_pics_flag,
            long_term_reference_flag,
            mmco_ops,
            cabac_init_idc,
            slice_qp_y: slice_qp_i32 as u8,
            disable_deblocking_filter_idc,
            slice_alpha_c0_offset,
            slice_beta_offset,
            nal_ref_idc: nal_header.nal_ref_idc,
        })
    }
}

fn parse_ref_list_mod(r: &mut BitReader<'_>) -> Result<Vec<RefPicListMod>> {
    let mut ops = Vec::new();
    for _ in 0..33 {
        let idc = r.read_ue("modification_of_pic_nums_idc")?;
        match idc {
            0 => ops.push(RefPicListMod::SubShortTerm(
                r.read_ue("abs_diff_pic_num_minus1")?,
            )),
            1 => ops.push(RefPicListMod::AddShortTerm(
                r.read_ue("abs_diff_pic_num_minus1")?,
            )),
            2 => ops.push(RefPicListMod::LongTerm(r.read_ue("long_term_pic_num")?)),
            3 => return Ok(ops),
            _ => {
                return Err(Error::InvalidValue {
                    field: "modification_of_pic_nums_idc",
                    value: i64::from(idc),
                    reason: "must be in 0..=3",
                });
            }
        }
    }
    Err(Error::InvalidSyntax {
        field: "ref_pic_list_modification",
        reason: "exceeded 32 modification commands without terminator",
    })
}

fn parse_pred_weight_table(
    r: &mut BitReader<'_>,
    is_b: bool,
    num_l0: u8,
    num_l1: u8,
) -> Result<PredWeightTable> {
    let luma_wd = r.read_ue("luma_log2_weight_denom")?;
    let chroma_wd = r.read_ue("chroma_log2_weight_denom")?;
    if luma_wd > 7 || chroma_wd > 7 {
        return Err(Error::InvalidValue {
            field: "log2_weight_denom",
            value: i64::from(luma_wd.max(chroma_wd)),
            reason: "must be in 0..=7",
        });
    }
    let luma_default = WeightParam {
        weight: 1 << luma_wd,
        offset: 0,
    };
    let chroma_default = WeightParam {
        weight: 1 << chroma_wd,
        offset: 0,
    };

    let parse_list = |r: &mut BitReader<'_>, count: u8| -> Result<Vec<(WeightParam, WeightParam, WeightParam)>> {
        let mut list = Vec::with_capacity(usize::from(count));
        for _ in 0..count {
            let luma = if r.read_bit("luma_weight_flag")? {
                WeightParam {
                    weight: r.read_se("luma_weight")?,
                    offset: r.read_se("luma_offset")?,
                }
            } else {
                luma_default
            };
            let (cb, cr) = if r.read_bit("chroma_weight_flag")? {
                (
                    WeightParam {
                        weight: r.read_se("chroma_weight_cb")?,
                        offset: r.read_se("chroma_offset_cb")?,
                    },
                    WeightParam {
                        weight: r.read_se("chroma_weight_cr")?,
                        offset: r.read_se("chroma_offset_cr")?,
                    },
                )
            } else {
                (chroma_default, chroma_default)
            };
            list.push((luma, cb, cr));
        }
        Ok(list)
    };

    let l0 = parse_list(r, num_l0)?;
    let l1 = if is_b { parse_list(r, num_l1)? } else { Vec::new() };
    Ok(PredWeightTable {
        luma_log2_wd: luma_wd as u8,
        chroma_log2_wd: chroma_wd as u8,
        l0,
        l1,
    })
}

fn parse_mmco(r: &mut BitReader<'_>) -> Result<Vec<MmcoOp>> {
    let mut ops = Vec::new();
    for _ in 0..64 {
        let op = r.read_ue("memory_management_control_operation")?;
        match op {
            0 => return Ok(ops),
            1 => ops.push(MmcoOp::UnmarkShortTerm {
                diff_minus1: r.read_ue("difference_of_pic_nums_minus1")?,
            }),
            2 => ops.push(MmcoOp::UnmarkLongTerm {
                long_term_pic_num: r.read_ue("long_term_pic_num")?,
            }),
            3 => ops.push(MmcoOp::AssignLongTerm {
                diff_minus1: r.read_ue("difference_of_pic_nums_minus1")?,
                long_term_frame_idx: r.read_ue("long_term_frame_idx")?,
            }),
            4 => ops.push(MmcoOp::SetMaxLongTerm {
                max_plus1: r.read_ue("max_long_term_frame_idx_plus1")?,
            }),
            5 => ops.push(MmcoOp::ResetAll),
            6 => ops.push(MmcoOp::MarkCurrentLongTerm {
                long_term_frame_idx: r.read_ue("long_term_frame_idx")?,
            }),
            _ => {
                return Err(Error::InvalidValue {
                    field: "memory_management_control_operation",
                    value: i64::from(op),
                    reason: "must be in 0..=6",
                });
            }
        }
    }
    Err(Error::InvalidSyntax {
        field: "dec_ref_pic_marking",
        reason: "MMCO list exceeded 64 ops without terminator",
    })
}
