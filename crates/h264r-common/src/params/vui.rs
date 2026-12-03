//! Video Usability Information (VUI) parameters (ITU-T H.264 Annex E).

use crate::bits::{BitReader, BitWriter};
use crate::error::Result;
use crate::frame::{ChromaLocation, ColorFacts};

/// Parsed or constructed H.264 VUI parameters.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Vui {
    /// Sample aspect ratio `(width, height)`, if signalled.
    pub sar: Option<(u16, u16)>,
    /// Video signal type present flag.
    pub video_signal_type_present: bool,
    /// Video format (5 = unspecified).
    pub video_format: u8,
    /// Full range flag (`true` = 0..=255, `false` = 16..=235).
    pub video_full_range_flag: bool,
    /// Colour description present flag.
    pub colour_description_present: bool,
    /// Colour primaries (ITU-T H.273).
    pub colour_primaries: u8,
    /// Transfer characteristics (ITU-T H.273).
    pub transfer_characteristics: u8,
    /// Matrix coefficients (ITU-T H.273).
    pub matrix_coefficients: u8,
    /// Chroma sample location for top/bottom fields.
    pub chroma_loc: Option<(u32, u32)>,
    /// Timing info: `(num_units_in_tick, time_scale, fixed_frame_rate_flag)`.
    pub timing_info: Option<(u32, u32, bool)>,
    /// Bitstream restriction: `(max_num_reorder_frames, max_dec_frame_buffering)`.
    pub bitstream_restriction: Option<(u32, u32)>,
}

impl Vui {
    /// Build a VUI carrying the given [`ColorFacts`] and optional timing `(num_units_in_tick, time_scale)`.
    #[must_use]
    pub fn from_color_and_timing(
        color: ColorFacts,
        timing: Option<(u32, u32, bool)>,
        bitstream_restriction: Option<(u32, u32)>,
    ) -> Self {
        let chroma_loc = color.chroma_location.to_vui().map(|c| (c, c));
        Self {
            sar: Some((1, 1)),
            video_signal_type_present: true,
            video_format: 5,
            video_full_range_flag: color.full_range,
            colour_description_present: true,
            colour_primaries: color.primaries,
            transfer_characteristics: color.transfer,
            matrix_coefficients: color.matrix,
            chroma_loc,
            timing_info: timing,
            bitstream_restriction,
        }
    }

    /// Extract [`ColorFacts`] from this VUI.
    #[must_use]
    pub fn color_facts(&self) -> ColorFacts {
        let chroma_location = self
            .chroma_loc
            .map_or(ChromaLocation::Unspecified, |(top, _)| {
                ChromaLocation::from_vui(top)
            });
        if self.colour_description_present {
            ColorFacts {
                primaries: self.colour_primaries,
                transfer: self.transfer_characteristics,
                matrix: self.matrix_coefficients,
                full_range: self.video_full_range_flag,
                chroma_location,
            }
        } else {
            ColorFacts {
                full_range: self.video_full_range_flag,
                chroma_location,
                ..ColorFacts::UNSPECIFIED
            }
        }
    }

    /// Parse `vui_parameters()` from a [`BitReader`].
    pub fn parse(r: &mut BitReader<'_>) -> Result<Self> {
        let mut vui = Self {
            video_format: 5,
            colour_primaries: 2,
            transfer_characteristics: 2,
            matrix_coefficients: 2,
            ..Self::default()
        };

        if r.read_bit("aspect_ratio_info_present_flag")? {
            let idc = r.read_bits(8, "aspect_ratio_idc")? as u8;
            vui.sar = match idc {
                0 => None,
                1 => Some((1, 1)),
                2 => Some((12, 11)),
                3 => Some((10, 11)),
                4 => Some((16, 11)),
                5 => Some((40, 33)),
                6 => Some((24, 11)),
                7 => Some((20, 11)),
                8 => Some((32, 11)),
                9 => Some((80, 33)),
                10 => Some((18, 11)),
                11 => Some((15, 11)),
                12 => Some((64, 33)),
                13 => Some((160, 99)),
                14 => Some((4, 3)),
                15 => Some((3, 2)),
                16 => Some((2, 1)),
                255 => {
                    let w = r.read_bits(16, "sar_width")? as u16;
                    let h = r.read_bits(16, "sar_height")? as u16;
                    Some((w, h))
                }
                _ => None,
            };
        }

        if r.read_bit("overscan_info_present_flag")? {
            let _ = r.read_bit("overscan_appropriate_flag")?;
        }

        if r.read_bit("video_signal_type_present_flag")? {
            vui.video_signal_type_present = true;
            vui.video_format = r.read_bits(3, "video_format")? as u8;
            vui.video_full_range_flag = r.read_bit("video_full_range_flag")?;
            if r.read_bit("colour_description_present_flag")? {
                vui.colour_description_present = true;
                vui.colour_primaries = r.read_bits(8, "colour_primaries")? as u8;
                vui.transfer_characteristics = r.read_bits(8, "transfer_characteristics")? as u8;
                vui.matrix_coefficients = r.read_bits(8, "matrix_coefficients")? as u8;
            }
        }

        if r.read_bit("chroma_loc_info_present_flag")? {
            let top = r.read_ue("chroma_sample_loc_type_top_field")?;
            let bot = r.read_ue("chroma_sample_loc_type_bottom_field")?;
            vui.chroma_loc = Some((top, bot));
        }

        if r.read_bit("timing_info_present_flag")? {
            let num_units = r.read_bits(32, "num_units_in_tick")?;
            let time_scale = r.read_bits(32, "time_scale")?;
            let fixed = r.read_bit("fixed_frame_rate_flag")?;
            vui.timing_info = Some((num_units, time_scale, fixed));
        }

        let nal_hrd = r.read_bit("nal_hrd_parameters_present_flag")?;
        if nal_hrd {
            skip_hrd_parameters(r)?;
        }
        let vcl_hrd = r.read_bit("vcl_hrd_parameters_present_flag")?;
        if vcl_hrd {
            skip_hrd_parameters(r)?;
        }
        if nal_hrd || vcl_hrd {
            let _ = r.read_bit("low_delay_hrd_flag")?;
        }
        let _ = r.read_bit("pic_struct_present_flag")?;

        if r.read_bit("bitstream_restriction_flag")? {
            let _ = r.read_bit("motion_vectors_over_pic_boundaries_flag")?;
            let _ = r.read_ue("max_bytes_per_pic_denom")?;
            let _ = r.read_ue("max_bits_per_mb_denom")?;
            let _ = r.read_ue("log2_max_mv_length_horizontal")?;
            let _ = r.read_ue("log2_max_mv_length_vertical")?;
            let max_reorder = r.read_ue("max_num_reorder_frames")?;
            let max_buffering = r.read_ue("max_dec_frame_buffering")?;
            vui.bitstream_restriction = Some((max_reorder, max_buffering));
        }

        Ok(vui)
    }

    /// Write `vui_parameters()` to a [`BitWriter`].
    pub fn write(&self, w: &mut BitWriter) {
        if let Some((sw, sh)) = self.sar {
            w.write_bit(true);
            if sw == 1 && sh == 1 {
                w.write_bits(1, 8);
            } else {
                w.write_bits(255, 8);
                w.write_bits(u32::from(sw), 16);
                w.write_bits(u32::from(sh), 16);
            }
        } else {
            w.write_bit(false);
        }

        w.write_bit(false); // overscan_info_present_flag

        if self.video_signal_type_present {
            w.write_bit(true);
            w.write_bits(u32::from(self.video_format & 0x07), 3);
            w.write_bit(self.video_full_range_flag);
            if self.colour_description_present {
                w.write_bit(true);
                w.write_bits(u32::from(self.colour_primaries), 8);
                w.write_bits(u32::from(self.transfer_characteristics), 8);
                w.write_bits(u32::from(self.matrix_coefficients), 8);
            } else {
                w.write_bit(false);
            }
        } else {
            w.write_bit(false);
        }

        if let Some((top, bot)) = self.chroma_loc {
            w.write_bit(true);
            w.write_ue(top);
            w.write_ue(bot);
        } else {
            w.write_bit(false);
        }

        if let Some((num_units, time_scale, fixed)) = self.timing_info {
            w.write_bit(true);
            w.write_bits(num_units, 32);
            w.write_bits(time_scale, 32);
            w.write_bit(fixed);
        } else {
            w.write_bit(false);
        }

        w.write_bit(false); // nal_hrd_parameters_present_flag
        w.write_bit(false); // vcl_hrd_parameters_present_flag
        w.write_bit(false); // pic_struct_present_flag

        if let Some((max_reorder, max_buffering)) = self.bitstream_restriction {
            w.write_bit(true);
            w.write_bit(true); // motion_vectors_over_pic_boundaries_flag
            w.write_ue(0); // max_bytes_per_pic_denom
            w.write_ue(0); // max_bits_per_mb_denom
            w.write_ue(11); // log2_max_mv_length_horizontal
            w.write_ue(11); // log2_max_mv_length_vertical
            w.write_ue(max_reorder);
            w.write_ue(max_buffering);
        } else {
            w.write_bit(false);
        }
    }
}

fn skip_hrd_parameters(r: &mut BitReader<'_>) -> Result<()> {
    let cpb_cnt_minus1 = r.read_ue("cpb_cnt_minus1")?;
    if cpb_cnt_minus1 > 31 {
        return Err(crate::error::Error::InvalidValue {
            field: "cpb_cnt_minus1",
            value: i64::from(cpb_cnt_minus1),
            reason: "must be in 0..=31",
        });
    }
    let _ = r.read_bits(4, "bit_rate_scale")?;
    let _ = r.read_bits(4, "cpb_size_scale")?;
    for _ in 0..=cpb_cnt_minus1 {
        let _ = r.read_ue("bit_rate_value_minus1")?;
        let _ = r.read_ue("cpb_size_value_minus1")?;
        let _ = r.read_bit("cbr_flag")?;
    }
    let _ = r.read_bits(5, "initial_cpb_removal_delay_length_minus1")?;
    let _ = r.read_bits(5, "cpb_removal_delay_length_minus1")?;
    let _ = r.read_bits(5, "dpb_output_delay_length_minus1")?;
    let _ = r.read_bits(5, "time_offset_length")?;
    Ok(())
}
