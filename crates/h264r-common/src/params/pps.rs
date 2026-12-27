//! Picture Parameter Set (PPS) parsing, validation, and serialization (ITU-T H.264 Clause 7.3.2.2).

use crate::bits::{BitReader, BitWriter};
use crate::error::{Error, Result};
use crate::params::sps::{ScalingLists, Sps, parse_scaling_lists};

/// Parsed or constructed Picture Parameter Set (PPS).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pps {
    /// `pic_parameter_set_id` (0..=255).
    pub id: u8,
    /// Referenced `seq_parameter_set_id` (0..=31).
    pub sps_id: u8,
    /// `entropy_coding_mode_flag` (`false` = CAVLC, `true` = CABAC).
    pub entropy_coding_mode_flag: bool,
    /// `bottom_field_pic_order_in_frame_present_flag`.
    pub pic_order_present_flag: bool,
    /// `num_ref_idx_l0_default_active_minus1` (0..=31).
    pub num_ref_idx_l0_default_active_minus1: u8,
    /// `num_ref_idx_l1_default_active_minus1` (0..=31).
    pub num_ref_idx_l1_default_active_minus1: u8,
    /// `weighted_pred_flag` (for P slices).
    pub weighted_pred_flag: bool,
    /// `weighted_bipred_idc` (0 = default, 1 = explicit, 2 = implicit).
    pub weighted_bipred_idc: u8,
    /// `pic_init_qp_minus26` (-26..=25 for 8-bit).
    pub pic_init_qp_minus26: i8,
    /// `pic_init_qs_minus26` (-26..=25).
    pub pic_init_qs_minus26: i8,
    /// `chroma_qp_index_offset` (-12..=12).
    pub chroma_qp_index_offset: i8,
    /// `deblocking_filter_control_present_flag`.
    pub deblocking_filter_control_present_flag: bool,
    /// `constrained_intra_pred_flag`.
    pub constrained_intra_pred_flag: bool,
    /// `redundant_pic_cnt_present_flag`.
    pub redundant_pic_cnt_present_flag: bool,
    /// High profile: `transform_8x8_mode_flag`.
    pub transform_8x8_mode_flag: bool,
    /// High profile: `second_chroma_qp_index_offset` (-12..=12).
    pub second_chroma_qp_index_offset: i8,
    /// Optional PPS-level scaling lists overriding the SPS.
    pub scaling_lists: Option<ScalingLists>,
}

impl Pps {
    /// Parse a PPS RBSP (excluding NAL header byte).
    ///
    /// If the referenced SPS is already known, pass it so PPS scaling list fallback
    /// rules inherit from the SPS cleanly.
    pub fn parse(rbsp: &[u8], sps: Option<&Sps>) -> Result<Self> {
        let mut r = BitReader::new(rbsp);
        let id_u32 = r.read_ue("pic_parameter_set_id")?;
        if id_u32 > 255 {
            return Err(Error::InvalidValue {
                field: "pic_parameter_set_id",
                value: i64::from(id_u32),
                reason: "must be in 0..=255",
            });
        }
        let sps_id_u32 = r.read_ue("seq_parameter_set_id")?;
        if sps_id_u32 > 31 {
            return Err(Error::InvalidValue {
                field: "seq_parameter_set_id",
                value: i64::from(sps_id_u32),
                reason: "must be in 0..=31",
            });
        }

        let entropy_coding_mode_flag = r.read_bit("entropy_coding_mode_flag")?;
        let pic_order_present_flag = r.read_bit("bottom_field_pic_order_in_frame_present_flag")?;

        let num_slice_groups_minus1 = r.read_ue("num_slice_groups_minus1")?;
        if num_slice_groups_minus1 != 0 {
            return Err(Error::Unsupported {
                feature: "num_slice_groups_minus1",
                value: i64::from(num_slice_groups_minus1),
                reason: "FMO / slice groups are refused",
            });
        }

        let l0 = r.read_ue("num_ref_idx_l0_default_active_minus1")?;
        if l0 > 31 {
            return Err(Error::InvalidValue {
                field: "num_ref_idx_l0_default_active_minus1",
                value: i64::from(l0),
                reason: "must be in 0..=31",
            });
        }
        let l1 = r.read_ue("num_ref_idx_l1_default_active_minus1")?;
        if l1 > 31 {
            return Err(Error::InvalidValue {
                field: "num_ref_idx_l1_default_active_minus1",
                value: i64::from(l1),
                reason: "must be in 0..=31",
            });
        }

        let weighted_pred_flag = r.read_bit("weighted_pred_flag")?;
        let weighted_bipred_idc = r.read_bits(2, "weighted_bipred_idc")? as u8;
        if weighted_bipred_idc > 2 {
            return Err(Error::InvalidValue {
                field: "weighted_bipred_idc",
                value: i64::from(weighted_bipred_idc),
                reason: "must be 0, 1, or 2",
            });
        }

        let pic_init_qp_minus26 = r.read_se("pic_init_qp_minus26")?;
        if !(-26..=25).contains(&pic_init_qp_minus26) {
            return Err(Error::InvalidValue {
                field: "pic_init_qp_minus26",
                value: i64::from(pic_init_qp_minus26),
                reason: "must be in -26..=25 for 8-bit",
            });
        }
        let pic_init_qs_minus26 = r.read_se("pic_init_qs_minus26")?;
        if !(-26..=25).contains(&pic_init_qs_minus26) {
            return Err(Error::InvalidValue {
                field: "pic_init_qs_minus26",
                value: i64::from(pic_init_qs_minus26),
                reason: "must be in -26..=25",
            });
        }
        let chroma_qp_index_offset = r.read_se("chroma_qp_index_offset")?;
        if !(-12..=12).contains(&chroma_qp_index_offset) {
            return Err(Error::InvalidValue {
                field: "chroma_qp_index_offset",
                value: i64::from(chroma_qp_index_offset),
                reason: "must be in -12..=12",
            });
        }

        let deblocking_filter_control_present_flag =
            r.read_bit("deblocking_filter_control_present_flag")?;
        let constrained_intra_pred_flag = r.read_bit("constrained_intra_pred_flag")?;
        let redundant_pic_cnt_present_flag = r.read_bit("redundant_pic_cnt_present_flag")?;

        let mut transform_8x8_mode_flag = false;
        let mut second_chroma_qp_index_offset = chroma_qp_index_offset as i8;
        let mut scaling_lists = None;

        if r.more_rbsp_data() {
            transform_8x8_mode_flag = r.read_bit("transform_8x8_mode_flag")?;
            let pic_scaling_matrix_present = r.read_bit("pic_scaling_matrix_present_flag")?;
            if pic_scaling_matrix_present {
                // Without SPS lists the fallback is the default matrix, not the flat one.
                let sps_lists = sps
                    .filter(|s| s.scaling_matrix_present)
                    .map(|s| &s.scaling_lists);
                scaling_lists = Some(parse_scaling_lists(
                    &mut r,
                    transform_8x8_mode_flag,
                    sps_lists,
                )?);
            }
            let second_off = r.read_se("second_chroma_qp_index_offset")?;
            if !(-12..=12).contains(&second_off) {
                return Err(Error::InvalidValue {
                    field: "second_chroma_qp_index_offset",
                    value: i64::from(second_off),
                    reason: "must be in -12..=12",
                });
            }
            second_chroma_qp_index_offset = second_off as i8;
        }

        Ok(Self {
            id: id_u32 as u8,
            sps_id: sps_id_u32 as u8,
            entropy_coding_mode_flag,
            pic_order_present_flag,
            num_ref_idx_l0_default_active_minus1: l0 as u8,
            num_ref_idx_l1_default_active_minus1: l1 as u8,
            weighted_pred_flag,
            weighted_bipred_idc,
            pic_init_qp_minus26: pic_init_qp_minus26 as i8,
            pic_init_qs_minus26: pic_init_qs_minus26 as i8,
            chroma_qp_index_offset: chroma_qp_index_offset as i8,
            deblocking_filter_control_present_flag,
            constrained_intra_pred_flag,
            redundant_pic_cnt_present_flag,
            transform_8x8_mode_flag,
            second_chroma_qp_index_offset,
            scaling_lists,
        })
    }

    /// Serialize this PPS to an RBSP byte vector (excluding NAL header byte).
    #[must_use]
    pub fn write_rbsp(&self) -> Vec<u8> {
        let mut w = BitWriter::with_capacity(32);
        w.write_ue(u32::from(self.id));
        w.write_ue(u32::from(self.sps_id));
        w.write_bit(self.entropy_coding_mode_flag);
        w.write_bit(self.pic_order_present_flag);
        w.write_ue(0); // num_slice_groups_minus1 = 0
        w.write_ue(u32::from(self.num_ref_idx_l0_default_active_minus1));
        w.write_ue(u32::from(self.num_ref_idx_l1_default_active_minus1));
        w.write_bit(self.weighted_pred_flag);
        w.write_bits(u32::from(self.weighted_bipred_idc & 0x03), 2);
        w.write_se(i32::from(self.pic_init_qp_minus26));
        w.write_se(i32::from(self.pic_init_qs_minus26));
        w.write_se(i32::from(self.chroma_qp_index_offset));
        w.write_bit(self.deblocking_filter_control_present_flag);
        w.write_bit(self.constrained_intra_pred_flag);
        w.write_bit(self.redundant_pic_cnt_present_flag);

        if self.transform_8x8_mode_flag
            || self.second_chroma_qp_index_offset != self.chroma_qp_index_offset
        {
            w.write_bit(self.transform_8x8_mode_flag);
            w.write_bit(false); // pic_scaling_matrix_present_flag
            w.write_se(i32::from(self.second_chroma_qp_index_offset));
        }

        w.write_rbsp_trailing_bits();
        w.into_bytes()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_pps_high() {
        let pps = Pps {
            id: 0,
            sps_id: 0,
            entropy_coding_mode_flag: true,
            pic_order_present_flag: false,
            num_ref_idx_l0_default_active_minus1: 2,
            num_ref_idx_l1_default_active_minus1: 1,
            weighted_pred_flag: false,
            weighted_bipred_idc: 2,
            pic_init_qp_minus26: -3,
            pic_init_qs_minus26: 0,
            chroma_qp_index_offset: -2,
            deblocking_filter_control_present_flag: true,
            constrained_intra_pred_flag: false,
            redundant_pic_cnt_present_flag: false,
            transform_8x8_mode_flag: true,
            second_chroma_qp_index_offset: -2,
            scaling_lists: None,
        };
        let rbsp = pps.write_rbsp();
        let parsed = Pps::parse(&rbsp, None).unwrap();
        assert_eq!(parsed, pps);
    }
}
