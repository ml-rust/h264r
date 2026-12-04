//! Stateful H.264/AVC decoder (`Decoder`) accepting Annex B or `avcC` length-prefixed packets.

use std::collections::BTreeMap;

use h264r_common::bits::BitReader;
use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;
use h264r_common::nal::annexb::{split_annexb, split_length_prefixed};
use h264r_common::nal::avcc::AvccConfig;
use h264r_common::nal::{NalUnit, NalUnitType};
use h264r_common::params::{Pps, Sps};

use crate::cabac::CabacDecoder;
use crate::cabac_mb::decode_cabac_slice;
use crate::dpb::{Dpb, DpbPicture, RefStatus};
use crate::mb::{PictureState, deblock_picture, decode_cavlc_slice};
use crate::slice::{SliceHeader, SliceType};

/// Stateful progressive 4:2:0 8-bit H.264/AVC decoder.
///
/// Uses `BTreeMap` (never `HashMap`) for deterministic state ordering.
#[derive(Debug)]
pub struct Decoder {
    sps_map: BTreeMap<u8, Sps>,
    pps_map: BTreeMap<u8, Pps>,
    length_size: Option<u8>,
    dpb: Dpb,
    next_pts: i64,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// Create a new Annex B decoder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sps_map: BTreeMap::new(),
            pps_map: BTreeMap::new(),
            length_size: None,
            dpb: Dpb::new(),
            next_pts: 0,
        }
    }

    /// Create a decoder pre-configured from an `avcC` (`AVCDecoderConfigurationRecord`) blob.
    ///
    /// Packets passed to [`send`](Self::send) are parsed as length-prefixed NAL units.
    pub fn from_avcc(avcc_bytes: &[u8]) -> Result<Self> {
        let cfg = AvccConfig::parse(avcc_bytes)?;
        let mut dec = Self::new();
        dec.length_size = Some(cfg.length_size);
        for raw_sps in &cfg.sps_nals {
            dec.process_nal(raw_sps)?;
        }
        for raw_pps in &cfg.pps_nals {
            dec.process_nal(raw_pps)?;
        }
        Ok(dec)
    }

    /// Feed one packet (Annex B byte stream, or length-prefixed if opened via [`from_avcc`](Self::from_avcc)).
    pub fn send(&mut self, packet: &[u8]) -> Result<()> {
        let nals = if let Some(ls) = self.length_size {
            split_length_prefixed(packet, ls)?
        } else {
            split_annexb(packet)
        };
        for raw_nal in nals {
            self.process_nal(raw_nal)?;
        }
        Ok(())
    }

    /// Receive the next decoded frame in display order, if available.
    pub fn receive(&mut self) -> Option<FrameBuf> {
        self.dpb.pop_output()
    }

    /// Flush all buffered pictures in display order.
    pub fn flush(&mut self) {
        self.dpb.flush_to_output();
    }

    fn process_nal(&mut self, raw_nal: &[u8]) -> Result<()> {
        let nal = NalUnit::parse(raw_nal)?;
        match nal.header.nal_unit_type {
            NalUnitType::Sps => {
                let sps = Sps::parse(&nal.rbsp)?;
                self.sps_map.insert(sps.id, sps);
            }
            NalUnitType::Pps => {
                // Peek sps_id first to pass SPS fallback for scaling lists.
                let sps_id = peek_pps_sps_id(&nal.rbsp)?;
                let sps = self.sps_map.get(&sps_id);
                let pps = Pps::parse(&nal.rbsp, sps)?;
                self.pps_map.insert(pps.id, pps);
            }
            NalUnitType::SliceDataPartitionA
            | NalUnitType::SliceDataPartitionB
            | NalUnitType::SliceDataPartitionC => {
                return Err(Error::Unsupported {
                    feature: "slice_data_partition",
                    value: i64::from(nal.header.nal_unit_type.to_u8()),
                    reason: "data partitioning is refused",
                });
            }
            NalUnitType::SliceIdr | NalUnitType::SliceNonIdr => {
                self.decode_slice(&nal)?;
            }
            NalUnitType::Sei
            | NalUnitType::Aud
            | NalUnitType::EndOfSeq
            | NalUnitType::EndOfStream
            | NalUnitType::Filler
            | NalUnitType::Prefix
            | NalUnitType::SpsExt
            | NalUnitType::SubsetSps
            | NalUnitType::Other(_) => {}
        }
        Ok(())
    }

    fn decode_slice(&mut self, nal: &NalUnit) -> Result<()> {
        let pps_id = peek_slice_pps_id(&nal.rbsp)?;
        let pps = self
            .pps_map
            .get(&pps_id)
            .ok_or(Error::MissingParameterSet {
                kind: "PPS",
                id: pps_id,
            })?;
        let sps = self
            .sps_map
            .get(&pps.sps_id)
            .ok_or(Error::MissingParameterSet {
                kind: "SPS",
                id: pps.sps_id,
            })?;

        let mut r = BitReader::new(&nal.rbsp);
        let sh = SliceHeader::parse(&mut r, nal.header, sps, pps)?;
        if sh.first_mb_in_slice > 0 {
            return Err(Error::Unsupported {
                feature: "first_mb_in_slice",
                value: i64::from(sh.first_mb_in_slice),
                reason: "multi-slice pictures are refused",
            });
        }

        let cur_poc = self.dpb.compute_poc(sps, &sh);
        let ref_l0 = if matches!(sh.slice_type, SliceType::P | SliceType::B) {
            self.dpb.build_ref_list_l0(sps, &sh, cur_poc)
        } else {
            Vec::new()
        };
        let ref_l1 = if sh.slice_type == SliceType::B {
            self.dpb.build_ref_list_l1(sps, &sh, cur_poc, &ref_l0)
        } else {
            Vec::new()
        };

        let mut frame = FrameBuf::new(
            sps.display_width(),
            sps.display_height(),
            sps.color_facts(),
            self.next_pts,
        )?;
        self.next_pts += 1;
        let mut state = PictureState::new(
            sps.width_in_mbs as usize,
            sps.height_in_mbs as usize,
            sh.slice_qp_y,
        );
        state.cur_poc = cur_poc;

        if pps.entropy_coding_mode_flag {
            // Byte-align before CABAC slice data (consumes cabac_alignment_one_bit padding).
            r.align_to_byte("cabac_alignment_one_bit")?;
            let bytes = r.remaining_aligned_bytes("cabac_slice_data")?;
            let mut cabac = CabacDecoder::new(
                bytes,
                sh.slice_type.to_code() as u8,
                sh.cabac_init_idc,
                sh.slice_qp_y,
            )?;
            decode_cabac_slice(
                &mut cabac, sps, pps, &sh, &self.dpb, &ref_l0, &ref_l1, &mut frame, &mut state,
            )?;
        } else {
            decode_cavlc_slice(
                &mut r, sps, pps, &sh, &self.dpb, &ref_l0, &ref_l1, &mut frame, &mut state,
            )?;
        }
        deblock_picture(&mut frame, &state, pps, &sh);

        let dpb_pic = DpbPicture {
            frame,
            poc: cur_poc,
            frame_num: sh.frame_num,
            frame_num_wrap: sh.frame_num as i32,
            ref_status: RefStatus::Unused,
            needed_for_output: true,
            mv_l0: state.mv_l0,
            ref_idx_l0: state.ref_idx_l0,
            ref_poc_l0: state.ref_poc_l0,
            mv_l1: state.mv_l1,
            ref_idx_l1: state.ref_idx_l1,
            ref_poc_l1: state.ref_poc_l1,
        };
        self.dpb.insert_picture(sps, &sh, dpb_pic)?;
        Ok(())
    }
}

fn peek_pps_sps_id(rbsp: &[u8]) -> Result<u8> {
    let mut r = BitReader::new(rbsp);
    let _ = r.read_ue("pic_parameter_set_id")?;
    let sps_id = r.read_ue("seq_parameter_set_id")?;
    if sps_id > 31 {
        return Err(Error::InvalidValue {
            field: "seq_parameter_set_id",
            value: i64::from(sps_id),
            reason: "must be in 0..=31",
        });
    }
    Ok(sps_id as u8)
}

fn peek_slice_pps_id(rbsp: &[u8]) -> Result<u8> {
    let mut r = BitReader::new(rbsp);
    let _ = r.read_ue("first_mb_in_slice")?;
    let _ = r.read_ue("slice_type")?;
    let pps_id = r.read_ue("pic_parameter_set_id")?;
    if pps_id > 255 {
        return Err(Error::InvalidValue {
            field: "pic_parameter_set_id",
            value: i64::from(pps_id),
            reason: "must be in 0..=255",
        });
    }
    Ok(pps_id as u8)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use h264r_common::bits::BitWriter;
    use h264r_common::nal::NalHeader;
    use h264r_common::params::ScalingLists;
    use h264r_common::params::sps::CropRect;

    #[test]
    fn refuses_multi_slice_picture() {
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

        let mut sw = BitWriter::new();
        sw.write_ue(1); // first_mb_in_slice = 1
        sw.write_ue(2); // slice_type = I
        sw.write_ue(0); // pic_parameter_set_id
        sw.write_bits(0, 4); // frame_num
        sw.write_ue(0); // idr_pic_id
        sw.write_bit(false); // no_output_of_prior_pics_flag
        sw.write_bit(false); // long_term_reference_flag
        sw.write_se(0); // slice_qp_delta
        sw.write_rbsp_trailing_bits();

        let sps_nal = NalUnit {
            header: NalHeader {
                nal_ref_idc: 3,
                nal_unit_type: NalUnitType::Sps,
            },
            rbsp: sps.write_rbsp(),
        };
        let pps_nal = NalUnit {
            header: NalHeader {
                nal_ref_idc: 3,
                nal_unit_type: NalUnitType::Pps,
            },
            rbsp: pps.write_rbsp(),
        };
        let slice_nal = NalUnit {
            header: NalHeader {
                nal_ref_idc: 3,
                nal_unit_type: NalUnitType::SliceIdr,
            },
            rbsp: sw.into_bytes(),
        };

        let mut stream = Vec::new();
        for nal in [&sps_nal, &pps_nal, &slice_nal] {
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(&nal.to_raw_bytes());
        }

        let mut dec = Decoder::new();
        let err = dec.send(&stream).unwrap_err();
        assert!(
            matches!(
                err,
                Error::Unsupported {
                    feature: "first_mb_in_slice",
                    value: 1,
                    ..
                }
            ),
            "expected Unsupported first_mb_in_slice=1, got {err:?}"
        );
    }
}
