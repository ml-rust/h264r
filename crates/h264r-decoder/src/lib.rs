//! Pure-Rust progressive 4:2:0 8-bit H.264/AVC decoder.
//!
//! Supports Constrained Baseline, Main, and High profiles. Out-of-scope
//! stream features (interlaced, MBAFF, 4:2:2/4:4:4, >8-bit, FMO, data
//! partitioning, SP/SI slices) return typed refusal errors.

#![forbid(unsafe_code)]

mod b_motion;
pub mod cabac;
pub mod cabac_b;
pub mod cabac_mb;
pub mod cavlc;
pub mod decoder;
pub mod dpb;
pub mod mb;
pub mod slice;

pub use decoder::Decoder;
pub use slice::{SliceHeader, SliceType};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use h264r_common::bits::BitWriter;
    use h264r_common::error::Error;
    use h264r_common::nal::annexb::write_annexb;
    use h264r_common::nal::{NalHeader, NalUnit, NalUnitType};

    #[test]
    fn refuses_data_partitioning_nal() {
        let nal = NalUnit {
            header: NalHeader {
                nal_ref_idc: 2,
                nal_unit_type: NalUnitType::SliceDataPartitionA,
            },
            rbsp: vec![0x80],
        };
        let stream = write_annexb(&[nal.to_raw_bytes()]);
        let mut dec = Decoder::new();
        let err = dec.send(&stream).unwrap_err();
        assert!(matches!(
            err,
            Error::Unsupported {
                feature: "slice_data_partition",
                ..
            }
        ));
    }

    #[test]
    fn refuses_interlaced_sps() {
        let mut w = BitWriter::new();
        w.write_bits(66, 8); // Baseline
        w.write_bits(0xC0, 8);
        w.write_bits(31, 8);
        w.write_ue(0); // sps_id
        w.write_ue(0); // log2_max_frame_num_minus4
        w.write_ue(2); // poc_type = 2
        w.write_ue(1); // max_num_ref_frames
        w.write_bit(false);
        w.write_ue(0); // width = 1 MB
        w.write_ue(0); // height = 1 MB
        w.write_bit(false); // frame_mbs_only_flag = 0 (interlaced!)
        w.write_rbsp_trailing_bits();

        let nal = NalUnit {
            header: NalHeader {
                nal_ref_idc: 3,
                nal_unit_type: NalUnitType::Sps,
            },
            rbsp: w.into_bytes(),
        };
        let stream = write_annexb(&[nal.to_raw_bytes()]);
        let mut dec = Decoder::new();
        let err = dec.send(&stream).unwrap_err();
        assert!(matches!(
            err,
            Error::Unsupported {
                feature: "frame_mbs_only_flag",
                value: 0,
                ..
            }
        ));
    }

    #[test]
    fn refuses_high10_profile() {
        let mut w = BitWriter::new();
        w.write_bits(110, 8); // High 10
        w.write_bits(0, 8);
        w.write_bits(40, 8);
        w.write_ue(0);
        w.write_rbsp_trailing_bits();

        let nal = NalUnit {
            header: NalHeader {
                nal_ref_idc: 3,
                nal_unit_type: NalUnitType::Sps,
            },
            rbsp: w.into_bytes(),
        };
        let stream = write_annexb(&[nal.to_raw_bytes()]);
        let mut dec = Decoder::new();
        let err = dec.send(&stream).unwrap_err();
        assert!(matches!(
            err,
            Error::Unsupported {
                feature: "profile_idc",
                value: 110,
                ..
            }
        ));
    }
}
