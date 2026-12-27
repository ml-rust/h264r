//! Sequence Parameter Set (SPS) parsing, validation, and serialization (ITU-T H.264 Clause 7.3.2.1.1).

use crate::bits::{BitReader, BitWriter};
use crate::error::{Error, Result};
use crate::frame::ColorFacts;
use crate::params::Vui;
use crate::tables::scan::{
    DEFAULT_SCALING_4X4_INTER, DEFAULT_SCALING_4X4_INTRA, DEFAULT_SCALING_8X8_INTER,
    DEFAULT_SCALING_8X8_INTRA, FLAT_SCALING_4X4, FLAT_SCALING_8X8, ZIGZAG_4X4, ZIGZAG_8X8,
};

/// Supported H.264 profiles in `h264r`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// Constrained Baseline (`profile_idc = 66`, `constraint_set1_flag = 1`).
    ConstrainedBaseline,
    /// Baseline (`profile_idc = 66`).
    Baseline,
    /// Main (`profile_idc = 77`).
    Main,
    /// High (`profile_idc = 100`).
    High,
}

impl Profile {
    /// Return `(profile_idc, constraint_flags)` for serialization.
    #[must_use]
    pub const fn to_idc_and_flags(self) -> (u8, u8) {
        match self {
            Self::ConstrainedBaseline => (66, 0xC0), // constraint_set0 + constraint_set1
            Self::Baseline => (66, 0x80),
            Self::Main => (77, 0x40),
            Self::High => (100, 0x00),
        }
    }

    /// Classify from `(profile_idc, constraint_flags)` or return a named refusal.
    pub fn from_idc(profile_idc: u8, constraint_flags: u8) -> Result<Self> {
        match profile_idc {
            66 => {
                if (constraint_flags & 0x40) != 0 {
                    Ok(Self::ConstrainedBaseline)
                } else {
                    Ok(Self::Baseline)
                }
            }
            77 => Ok(Self::Main),
            100 => Ok(Self::High),
            other => Err(Error::Unsupported {
                feature: "profile_idc",
                value: i64::from(other),
                reason: "only Constrained Baseline (66), Main (77), and High (100) are supported",
            }),
        }
    }
}

/// 4x4 and 8x8 quantization scaling lists (raster scan order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingLists {
    /// Six 4x4 scaling lists (0..3 intra Y/Cb/Cr, 3..6 inter Y/Cb/Cr).
    pub scaling_4x4: [[u8; 16]; 6],
    /// Two 8x8 scaling lists (0 = intra Y, 1 = inter Y).
    pub scaling_8x8: [[u8; 64]; 2],
}

impl ScalingLists {
    /// Flat (all-16) scaling lists, used when `seq_scaling_matrix_present_flag == 0`.
    #[must_use]
    pub const fn flat() -> Self {
        Self {
            scaling_4x4: [FLAT_SCALING_4X4; 6],
            scaling_8x8: [FLAT_SCALING_8X8; 2],
        }
    }

    /// Default High-profile scaling lists (ITU-T H.264 Table 7-3 / 7-4).
    #[must_use]
    pub const fn default_high() -> Self {
        Self {
            scaling_4x4: [
                DEFAULT_SCALING_4X4_INTRA,
                DEFAULT_SCALING_4X4_INTRA,
                DEFAULT_SCALING_4X4_INTRA,
                DEFAULT_SCALING_4X4_INTER,
                DEFAULT_SCALING_4X4_INTER,
                DEFAULT_SCALING_4X4_INTER,
            ],
            scaling_8x8: [DEFAULT_SCALING_8X8_INTRA, DEFAULT_SCALING_8X8_INTER],
        }
    }
}

impl Default for ScalingLists {
    fn default() -> Self {
        Self::flat()
    }
}

/// Frame cropping rectangle in luma sample units (ITU-T H.264 Clause 7.4.2.1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CropRect {
    /// Left crop in luma samples.
    pub left: u32,
    /// Right crop in luma samples.
    pub right: u32,
    /// Top crop in luma samples.
    pub top: u32,
    /// Bottom crop in luma samples.
    pub bottom: u32,
}

/// Parsed or constructed Sequence Parameter Set (SPS).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sps {
    /// Profile identifier (`66`, `77`, `100`).
    pub profile_idc: u8,
    /// Constraint flags byte (`constraint_set0..5_flag` in bits 7..2).
    pub constraint_flags: u8,
    /// Level identifier (e.g., 31 = 3.1, 40 = 4.0, 51 = 5.1).
    pub level_idc: u8,
    /// `seq_parameter_set_id` (0..=31).
    pub id: u8,
    /// `log2_max_frame_num_minus4` (0..=12).
    pub log2_max_frame_num_minus4: u8,
    /// `pic_order_cnt_type` (0, 1, or 2).
    pub pic_order_cnt_type: u8,
    /// `log2_max_pic_order_cnt_lsb_minus4` (0..=12, used when POC type == 0).
    pub log2_max_pic_order_cnt_lsb_minus4: u8,
    /// `delta_pic_order_always_zero_flag` (POC type == 1).
    pub delta_pic_order_always_zero_flag: bool,
    /// `offset_for_non_ref_pic` (POC type == 1).
    pub offset_for_non_ref_pic: i32,
    /// `offset_for_top_to_bottom_field` (POC type == 1).
    pub offset_for_top_to_bottom_field: i32,
    /// `offset_for_ref_frame` table (POC type == 1).
    pub offset_for_ref_frame: Vec<i32>,
    /// `max_num_ref_frames` (0..=16).
    pub max_num_ref_frames: u8,
    /// `gaps_in_frame_num_value_allowed_flag`.
    pub gaps_in_frame_num_allowed: bool,
    /// Picture width in macroblocks (`pic_width_in_mbs_minus1 + 1`).
    pub width_in_mbs: u32,
    /// Picture height in macroblocks (`pic_height_in_map_units_minus1 + 1`).
    pub height_in_mbs: u32,
    /// `direct_8x8_inference_flag`.
    pub direct_8x8_inference_flag: bool,
    /// Frame cropping rectangle (already multiplied by `CropUnitX=2, CropUnitY=2` for 4:2:0).
    pub crop: CropRect,
    /// `seq_scaling_matrix_present_flag`.
    pub scaling_matrix_present: bool,
    /// Effective SPS scaling lists.
    pub scaling_lists: ScalingLists,
    /// Optional VUI parameters.
    pub vui: Option<Vui>,
}

impl Sps {
    /// Coded picture width in luma samples (multiple of 16).
    #[must_use]
    pub const fn coded_width(&self) -> u32 {
        self.width_in_mbs * 16
    }

    /// Coded picture height in luma samples (multiple of 16).
    #[must_use]
    pub const fn coded_height(&self) -> u32 {
        self.height_in_mbs * 16
    }

    /// Cropped display width in luma samples.
    #[must_use]
    pub const fn display_width(&self) -> u32 {
        self.coded_width()
            .saturating_sub(self.crop.left)
            .saturating_sub(self.crop.right)
    }

    /// Cropped display height in luma samples.
    #[must_use]
    pub const fn display_height(&self) -> u32 {
        self.coded_height()
            .saturating_sub(self.crop.top)
            .saturating_sub(self.crop.bottom)
    }

    /// `MaxFrameNum = 1 << (log2_max_frame_num_minus4 + 4)`.
    #[must_use]
    pub const fn max_frame_num(&self) -> u32 {
        1u32 << (self.log2_max_frame_num_minus4 + 4)
    }

    /// `MaxPicOrderCntLsb = 1 << (log2_max_pic_order_cnt_lsb_minus4 + 4)`.
    #[must_use]
    pub const fn max_pic_order_cnt_lsb(&self) -> u32 {
        1u32 << (self.log2_max_pic_order_cnt_lsb_minus4 + 4)
    }

    /// Extract [`ColorFacts`] from VUI, or [`ColorFacts::UNSPECIFIED`].
    #[must_use]
    pub fn color_facts(&self) -> ColorFacts {
        self.vui
            .as_ref()
            .map_or(ColorFacts::UNSPECIFIED, Vui::color_facts)
    }

    /// Parse an SPS RBSP (excluding NAL header byte).
    pub fn parse(rbsp: &[u8]) -> Result<Self> {
        let mut r = BitReader::new(rbsp);
        let profile_idc = r.read_bits(8, "profile_idc")? as u8;
        let constraint_flags = r.read_bits(8, "constraint_flags")? as u8;
        let _ = Profile::from_idc(profile_idc, constraint_flags)?;
        let level_idc = r.read_bits(8, "level_idc")? as u8;

        let id_u32 = r.read_ue("seq_parameter_set_id")?;
        if id_u32 > 31 {
            return Err(Error::InvalidValue {
                field: "seq_parameter_set_id",
                value: i64::from(id_u32),
                reason: "must be in 0..=31",
            });
        }
        let id = id_u32 as u8;

        let mut scaling_matrix_present = false;
        let mut scaling_lists = ScalingLists::flat();

        if profile_idc == 100 {
            let chroma_format_idc = r.read_ue("chroma_format_idc")?;
            if chroma_format_idc != 1 {
                return Err(Error::Unsupported {
                    feature: "chroma_format_idc",
                    value: i64::from(chroma_format_idc),
                    reason: "only 4:2:0 (chroma_format_idc = 1) is supported",
                });
            }
            let bd_luma = r.read_ue("bit_depth_luma_minus8")?;
            if bd_luma != 0 {
                return Err(Error::Unsupported {
                    feature: "bit_depth_luma_minus8",
                    value: i64::from(bd_luma),
                    reason: "only 8-bit luma is supported",
                });
            }
            let bd_chroma = r.read_ue("bit_depth_chroma_minus8")?;
            if bd_chroma != 0 {
                return Err(Error::Unsupported {
                    feature: "bit_depth_chroma_minus8",
                    value: i64::from(bd_chroma),
                    reason: "only 8-bit chroma is supported",
                });
            }
            let qpprime_y_zero_transform_bypass =
                r.read_bit("qpprime_y_zero_transform_bypass_flag")?;
            if qpprime_y_zero_transform_bypass {
                return Err(Error::Unsupported {
                    feature: "qpprime_y_zero_transform_bypass_flag",
                    value: 1,
                    reason: "lossless transform bypass is not supported",
                });
            }
            scaling_matrix_present = r.read_bit("seq_scaling_matrix_present_flag")?;
            if scaling_matrix_present {
                scaling_lists = parse_scaling_lists(&mut r, true, None)?;
            }
        }

        let log2_max_frame_num_minus4 = r.read_ue("log2_max_frame_num_minus4")?;
        if log2_max_frame_num_minus4 > 12 {
            return Err(Error::InvalidValue {
                field: "log2_max_frame_num_minus4",
                value: i64::from(log2_max_frame_num_minus4),
                reason: "must be in 0..=12",
            });
        }

        let pic_order_cnt_type = r.read_ue("pic_order_cnt_type")?;
        if pic_order_cnt_type > 2 {
            return Err(Error::InvalidValue {
                field: "pic_order_cnt_type",
                value: i64::from(pic_order_cnt_type),
                reason: "must be 0, 1, or 2",
            });
        }

        let mut log2_max_pic_order_cnt_lsb_minus4 = 0u8;
        let mut delta_pic_order_always_zero_flag = false;
        let mut offset_for_non_ref_pic = 0i32;
        let mut offset_for_top_to_bottom_field = 0i32;
        let mut offset_for_ref_frame = Vec::new();

        if pic_order_cnt_type == 0 {
            let v = r.read_ue("log2_max_pic_order_cnt_lsb_minus4")?;
            if v > 12 {
                return Err(Error::InvalidValue {
                    field: "log2_max_pic_order_cnt_lsb_minus4",
                    value: i64::from(v),
                    reason: "must be in 0..=12",
                });
            }
            log2_max_pic_order_cnt_lsb_minus4 = v as u8;
        } else if pic_order_cnt_type == 1 {
            delta_pic_order_always_zero_flag = r.read_bit("delta_pic_order_always_zero_flag")?;
            offset_for_non_ref_pic = r.read_se("offset_for_non_ref_pic")?;
            offset_for_top_to_bottom_field = r.read_se("offset_for_top_to_bottom_field")?;
            let num_ref_in_cycle = r.read_ue("num_ref_frames_in_pic_order_cnt_cycle")?;
            if num_ref_in_cycle > 255 {
                return Err(Error::InvalidValue {
                    field: "num_ref_frames_in_pic_order_cnt_cycle",
                    value: i64::from(num_ref_in_cycle),
                    reason: "must be in 0..=255",
                });
            }
            offset_for_ref_frame = Vec::with_capacity(num_ref_in_cycle as usize);
            for _ in 0..num_ref_in_cycle {
                offset_for_ref_frame.push(r.read_se("offset_for_ref_frame")?);
            }
        }

        let max_num_ref_frames = r.read_ue("max_num_ref_frames")?;
        if max_num_ref_frames > 16 {
            return Err(Error::InvalidValue {
                field: "max_num_ref_frames",
                value: i64::from(max_num_ref_frames),
                reason: "must be in 0..=16",
            });
        }
        let gaps_in_frame_num_allowed = r.read_bit("gaps_in_frame_num_value_allowed_flag")?;

        let width_mbs_m1 = r.read_ue("pic_width_in_mbs_minus1")?;
        let height_map_m1 = r.read_ue("pic_height_in_map_units_minus1")?;
        if width_mbs_m1 > 1023 || height_map_m1 > 1023 {
            return Err(Error::InvalidValue {
                field: "pic_size_in_mbs",
                value: i64::from(width_mbs_m1.max(height_map_m1)),
                reason: "exceeds 16384x16384 dimension bound",
            });
        }

        let frame_mbs_only_flag = r.read_bit("frame_mbs_only_flag")?;
        if !frame_mbs_only_flag {
            return Err(Error::Unsupported {
                feature: "frame_mbs_only_flag",
                value: 0,
                reason: "interlaced and MBAFF video are refused; progressive only",
            });
        }

        let direct_8x8_inference_flag = r.read_bit("direct_8x8_inference_flag")?;

        let crop = if r.read_bit("frame_cropping_flag")? {
            let left = r.read_ue("frame_crop_left_offset")?.saturating_mul(2);
            let right = r.read_ue("frame_crop_right_offset")?.saturating_mul(2);
            let top = r.read_ue("frame_crop_top_offset")?.saturating_mul(2);
            let bottom = r.read_ue("frame_crop_bottom_offset")?.saturating_mul(2);
            let coded_w = (width_mbs_m1 + 1) * 16;
            let coded_h = (height_map_m1 + 1) * 16;
            if left.saturating_add(right) >= coded_w || top.saturating_add(bottom) >= coded_h {
                return Err(Error::InvalidValue {
                    field: "frame_crop",
                    value: i64::from(left) + i64::from(right) + i64::from(top) + i64::from(bottom),
                    reason: "crop exceeds coded frame dimensions",
                });
            }
            CropRect {
                left,
                right,
                top,
                bottom,
            }
        } else {
            CropRect::default()
        };

        let vui = if r.read_bit("vui_parameters_present_flag")? {
            Some(Vui::parse(&mut r)?)
        } else {
            None
        };

        Ok(Self {
            profile_idc,
            constraint_flags,
            level_idc,
            id,
            log2_max_frame_num_minus4: log2_max_frame_num_minus4 as u8,
            pic_order_cnt_type: pic_order_cnt_type as u8,
            log2_max_pic_order_cnt_lsb_minus4,
            delta_pic_order_always_zero_flag,
            offset_for_non_ref_pic,
            offset_for_top_to_bottom_field,
            offset_for_ref_frame,
            max_num_ref_frames: max_num_ref_frames as u8,
            gaps_in_frame_num_allowed,
            width_in_mbs: width_mbs_m1 + 1,
            height_in_mbs: height_map_m1 + 1,
            direct_8x8_inference_flag,
            crop,
            scaling_matrix_present,
            scaling_lists,
            vui,
        })
    }

    /// Serialize this SPS to an RBSP byte vector (excluding NAL header byte).
    #[must_use]
    pub fn write_rbsp(&self) -> Vec<u8> {
        let mut w = BitWriter::with_capacity(64);
        w.write_bits(u32::from(self.profile_idc), 8);
        w.write_bits(u32::from(self.constraint_flags), 8);
        w.write_bits(u32::from(self.level_idc), 8);
        w.write_ue(u32::from(self.id));

        if self.profile_idc == 100 {
            w.write_ue(1); // chroma_format_idc = 4:2:0
            w.write_ue(0); // bit_depth_luma_minus8
            w.write_ue(0); // bit_depth_chroma_minus8
            w.write_bit(false); // qpprime_y_zero_transform_bypass_flag
            w.write_bit(false); // seq_scaling_matrix_present_flag (flat lists)
        }

        w.write_ue(u32::from(self.log2_max_frame_num_minus4));
        w.write_ue(u32::from(self.pic_order_cnt_type));
        if self.pic_order_cnt_type == 0 {
            w.write_ue(u32::from(self.log2_max_pic_order_cnt_lsb_minus4));
        } else if self.pic_order_cnt_type == 1 {
            w.write_bit(self.delta_pic_order_always_zero_flag);
            w.write_se(self.offset_for_non_ref_pic);
            w.write_se(self.offset_for_top_to_bottom_field);
            w.write_ue(self.offset_for_ref_frame.len() as u32);
            for &off in &self.offset_for_ref_frame {
                w.write_se(off);
            }
        }

        w.write_ue(u32::from(self.max_num_ref_frames));
        w.write_bit(self.gaps_in_frame_num_allowed);
        w.write_ue(self.width_in_mbs.saturating_sub(1));
        w.write_ue(self.height_in_mbs.saturating_sub(1));
        w.write_bit(true); // frame_mbs_only_flag = 1 (progressive)
        w.write_bit(self.direct_8x8_inference_flag);

        let has_crop = self.crop.left != 0
            || self.crop.right != 0
            || self.crop.top != 0
            || self.crop.bottom != 0;
        w.write_bit(has_crop);
        if has_crop {
            w.write_ue(self.crop.left / 2);
            w.write_ue(self.crop.right / 2);
            w.write_ue(self.crop.top / 2);
            w.write_ue(self.crop.bottom / 2);
        }

        if let Some(ref vui) = self.vui {
            w.write_bit(true);
            vui.write(&mut w);
        } else {
            w.write_bit(false);
        }

        w.write_rbsp_trailing_bits();
        w.into_bytes()
    }
}

/// Parse SPS or PPS scaling list matrices (ITU-T H.264 Clause 7.3.2.1.1.1).
pub(crate) fn parse_scaling_lists(
    r: &mut BitReader<'_>,
    has_8x8: bool,
    sps_fallback: Option<&ScalingLists>,
) -> Result<ScalingLists> {
    let mut lists = sps_fallback.cloned().unwrap_or_else(ScalingLists::flat);
    let count = if has_8x8 { 8 } else { 6 };

    for i in 0..count {
        let present = r.read_bit("scaling_list_present_flag")?;
        if i < 6 {
            if !present {
                lists.scaling_4x4[i] = fallback_4x4(i, &lists.scaling_4x4, sps_fallback);
            } else {
                let (parsed, use_default) = parse_scaling_list_4x4(r)?;
                if use_default {
                    lists.scaling_4x4[i] = if i < 3 {
                        DEFAULT_SCALING_4X4_INTRA
                    } else {
                        DEFAULT_SCALING_4X4_INTER
                    };
                } else {
                    lists.scaling_4x4[i] = parsed;
                }
            }
        } else {
            let idx = i - 6;
            if !present {
                lists.scaling_8x8[idx] = fallback_8x8(idx, sps_fallback);
            } else {
                let (parsed, use_default) = parse_scaling_list_8x8(r)?;
                if use_default {
                    lists.scaling_8x8[idx] = if idx == 0 {
                        DEFAULT_SCALING_8X8_INTRA
                    } else {
                        DEFAULT_SCALING_8X8_INTER
                    };
                } else {
                    lists.scaling_8x8[idx] = parsed;
                }
            }
        }
    }
    Ok(lists)
}

fn fallback_4x4(i: usize, cur: &[[u8; 16]; 6], sps_fallback: Option<&ScalingLists>) -> [u8; 16] {
    match i {
        0 => sps_fallback.map_or(DEFAULT_SCALING_4X4_INTRA, |s| s.scaling_4x4[0]),
        3 => sps_fallback.map_or(DEFAULT_SCALING_4X4_INTER, |s| s.scaling_4x4[3]),
        1 | 2 | 4 | 5 => cur[i - 1],
        _ => FLAT_SCALING_4X4,
    }
}

fn fallback_8x8(idx: usize, sps_fallback: Option<&ScalingLists>) -> [u8; 64] {
    match idx {
        0 => sps_fallback.map_or(DEFAULT_SCALING_8X8_INTRA, |s| s.scaling_8x8[0]),
        _ => sps_fallback.map_or(DEFAULT_SCALING_8X8_INTER, |s| s.scaling_8x8[1]),
    }
}

fn parse_scaling_list_4x4(r: &mut BitReader<'_>) -> Result<([u8; 16], bool)> {
    let mut out = [0u8; 16];
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    let mut use_default = false;
    for j in 0..16 {
        if next_scale != 0 {
            let delta = r.read_se("delta_scale")?;
            if !(-128..=127).contains(&delta) {
                return Err(Error::InvalidValue {
                    field: "delta_scale",
                    value: i64::from(delta),
                    reason: "must be in -128..=127",
                });
            }
            next_scale = (last_scale + delta + 256) % 256;
            use_default = j == 0 && next_scale == 0;
        }
        let val = if next_scale == 0 {
            last_scale
        } else {
            next_scale
        };
        out[usize::from(ZIGZAG_4X4[j])] = val as u8;
        last_scale = val;
    }
    Ok((out, use_default))
}

fn parse_scaling_list_8x8(r: &mut BitReader<'_>) -> Result<([u8; 64], bool)> {
    let mut out = [0u8; 64];
    let mut last_scale = 8i32;
    let mut next_scale = 8i32;
    let mut use_default = false;
    for j in 0..64 {
        if next_scale != 0 {
            let delta = r.read_se("delta_scale")?;
            if !(-128..=127).contains(&delta) {
                return Err(Error::InvalidValue {
                    field: "delta_scale",
                    value: i64::from(delta),
                    reason: "must be in -128..=127",
                });
            }
            next_scale = (last_scale + delta + 256) % 256;
            use_default = j == 0 && next_scale == 0;
        }
        let val = if next_scale == 0 {
            last_scale
        } else {
            next_scale
        };
        out[usize::from(ZIGZAG_8X8[j])] = val as u8;
        last_scale = val;
    }
    Ok((out, use_default))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_sps_high_with_vui() {
        let sps = Sps {
            profile_idc: 100,
            constraint_flags: 0,
            level_idc: 40,
            id: 0,
            log2_max_frame_num_minus4: 0,
            pic_order_cnt_type: 0,
            log2_max_pic_order_cnt_lsb_minus4: 2,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 4,
            gaps_in_frame_num_allowed: false,
            width_in_mbs: 40,
            height_in_mbs: 23,
            direct_8x8_inference_flag: true,
            crop: CropRect {
                left: 0,
                right: 0,
                top: 0,
                bottom: 8,
            },
            scaling_matrix_present: false,
            scaling_lists: ScalingLists::flat(),
            vui: Some(Vui::from_color_and_timing(
                ColorFacts::BT709,
                Some((1, 60, true)),
                Some((2, 4)),
            )),
        };
        let rbsp = sps.write_rbsp();
        let parsed = Sps::parse(&rbsp).unwrap();
        assert_eq!(parsed, sps);
        assert_eq!(parsed.display_width(), 640);
        assert_eq!(parsed.display_height(), 360);
        assert_eq!(parsed.color_facts(), ColorFacts::BT709);
    }
}
