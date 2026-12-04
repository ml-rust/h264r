//! ISO/IEC 14496-15 `AVCDecoderConfigurationRecord` (`avcC`) parse and build.

use crate::error::{Error, Result};

/// Parsed `AVCDecoderConfigurationRecord` (`avcC`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AvccConfig {
    /// `AVCProfileIndication` (e.g. 66 = Baseline, 77 = Main, 100 = High).
    pub profile_idc: u8,
    /// `profile_compatibility` byte (constraint flags).
    pub profile_compatibility: u8,
    /// `AVCLevelIndication` (e.g. 31 = Level 3.1, 40 = Level 4.0).
    pub level_idc: u8,
    /// NAL length prefix size in bytes (1..=4, typically 4).
    pub length_size: u8,
    /// Raw SPS NAL units (including 1-byte NAL header).
    pub sps_nals: Vec<Vec<u8>>,
    /// Raw PPS NAL units (including 1-byte NAL header).
    pub pps_nals: Vec<Vec<u8>>,
}

impl AvccConfig {
    /// Parse an `avcC` configuration record.
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 7 {
            return Err(Error::UnexpectedEof { field: "avcC" });
        }
        let version = data[0];
        if version != 1 {
            return Err(Error::InvalidValue {
                field: "configurationVersion",
                value: i64::from(version),
                reason: "must be 1",
            });
        }
        let profile_idc = data[1];
        let profile_compatibility = data[2];
        let level_idc = data[3];
        let length_size = (data[4] & 0x03) + 1;
        let num_sps = usize::from(data[5] & 0x1F);

        let mut pos = 6usize;
        let mut sps_nals = Vec::with_capacity(num_sps);
        for _ in 0..num_sps {
            if data.len() - pos < 2 {
                return Err(Error::UnexpectedEof {
                    field: "avcC.sps_length",
                });
            }
            let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
            pos += 2;
            if data.len() - pos < len {
                return Err(Error::UnexpectedEof {
                    field: "avcC.sps_nal",
                });
            }
            sps_nals.push(data[pos..pos + len].to_vec());
            pos += len;
        }

        if pos >= data.len() {
            return Err(Error::UnexpectedEof {
                field: "avcC.numOfPictureParameterSets",
            });
        }
        let num_pps = usize::from(data[pos]);
        pos += 1;
        let mut pps_nals = Vec::with_capacity(num_pps);
        for _ in 0..num_pps {
            if data.len() - pos < 2 {
                return Err(Error::UnexpectedEof {
                    field: "avcC.pps_length",
                });
            }
            let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
            pos += 2;
            if data.len() - pos < len {
                return Err(Error::UnexpectedEof {
                    field: "avcC.pps_nal",
                });
            }
            pps_nals.push(data[pos..pos + len].to_vec());
            pos += len;
        }

        if matches!(profile_idc, 100 | 110 | 122 | 144) && pos < data.len() {
            if data.len() - pos < 4 {
                return Err(Error::UnexpectedEof {
                    field: "avcC.high_profile_ext",
                });
            }
            let chroma_format = data[pos] & 0x03;
            if chroma_format != 1 {
                return Err(Error::Unsupported {
                    feature: "avcC.chroma_format",
                    value: i64::from(chroma_format),
                    reason: "only 4:2:0 (chroma_format=1) is supported",
                });
            }
            let bit_depth_luma_minus8 = data[pos + 1] & 0x07;
            if bit_depth_luma_minus8 != 0 {
                return Err(Error::Unsupported {
                    feature: "avcC.bit_depth_luma_minus8",
                    value: i64::from(bit_depth_luma_minus8),
                    reason: "only 8-bit luma is supported",
                });
            }
            let bit_depth_chroma_minus8 = data[pos + 2] & 0x07;
            if bit_depth_chroma_minus8 != 0 {
                return Err(Error::Unsupported {
                    feature: "avcC.bit_depth_chroma_minus8",
                    value: i64::from(bit_depth_chroma_minus8),
                    reason: "only 8-bit chroma is supported",
                });
            }
            let num_sps_ext = usize::from(data[pos + 3]);
            pos += 4;
            for _ in 0..num_sps_ext {
                if data.len() - pos < 2 {
                    return Err(Error::UnexpectedEof {
                        field: "avcC.sps_ext_length",
                    });
                }
                let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
                pos += 2;
                if data.len() - pos < len {
                    return Err(Error::UnexpectedEof {
                        field: "avcC.sps_ext_nal",
                    });
                }
                pos += len;
            }
        }

        Ok(Self {
            profile_idc,
            profile_compatibility,
            level_idc,
            length_size,
            sps_nals,
            pps_nals,
        })
    }

    /// Serialize to an `AVCDecoderConfigurationRecord` (`avcC`) byte vector.
    pub fn write(&self) -> Result<Vec<u8>> {
        if !(1..=4).contains(&self.length_size) {
            return Err(Error::InvalidValue {
                field: "length_size",
                value: i64::from(self.length_size),
                reason: "must be in 1..=4",
            });
        }
        if self.sps_nals.len() > 31 {
            return Err(Error::InvalidValue {
                field: "numOfSequenceParameterSets",
                value: self.sps_nals.len() as i64,
                reason: "must be at most 31",
            });
        }
        if self.pps_nals.len() > 255 {
            return Err(Error::InvalidValue {
                field: "numOfPictureParameterSets",
                value: self.pps_nals.len() as i64,
                reason: "must be at most 255",
            });
        }

        let mut out = Vec::with_capacity(32);
        out.push(1); // configurationVersion
        out.push(self.profile_idc);
        out.push(self.profile_compatibility);
        out.push(self.level_idc);
        out.push(0xFC | ((self.length_size - 1) & 0x03));
        out.push(0xE0 | (self.sps_nals.len() as u8 & 0x1F));

        for sps in &self.sps_nals {
            let len = u16::try_from(sps.len()).map_err(|_| Error::InvalidValue {
                field: "sps_length",
                value: sps.len() as i64,
                reason: "exceeds u16::MAX",
            })?;
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(sps);
        }

        out.push(self.pps_nals.len() as u8);
        for pps in &self.pps_nals {
            let len = u16::try_from(pps.len()).map_err(|_| Error::InvalidValue {
                field: "pps_length",
                value: pps.len() as i64,
                reason: "exceeds u16::MAX",
            })?;
            out.extend_from_slice(&len.to_be_bytes());
            out.extend_from_slice(pps);
        }

        // ISO/IEC 14496-15 High profile extension bytes (chroma 4:2:0, 8-bit).
        if matches!(self.profile_idc, 100 | 110 | 122 | 144) {
            out.push(0xFC | 1); // chroma_format = 1 (4:2:0)
            out.push(0xF8); // bit_depth_luma_minus8 = 0
            out.push(0xF8); // bit_depth_chroma_minus8 = 0
            out.push(0); // numOfSequenceParameterSetExt = 0
        }

        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn sample_high_avcc() -> AvccConfig {
        AvccConfig {
            profile_idc: 100,
            profile_compatibility: 0x00,
            level_idc: 40,
            length_size: 4,
            sps_nals: vec![vec![0x67, 0x64, 0x00, 0x28, 0xAC]],
            pps_nals: vec![vec![0x68, 0xEE, 0x3C, 0x80]],
        }
    }

    #[test]
    fn roundtrip_avcc() {
        let cfg = sample_high_avcc();
        let bytes = cfg.write().unwrap();
        let parsed = AvccConfig::parse(&bytes).unwrap();
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn high_profile_legacy_without_ext_bytes() {
        let cfg = sample_high_avcc();
        let mut bytes = cfg.write().unwrap();
        bytes.truncate(bytes.len() - 4);
        let parsed = AvccConfig::parse(&bytes).unwrap();
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn high_profile_truncated_ext_bytes_errors() {
        let cfg = sample_high_avcc();
        let mut bytes = cfg.write().unwrap();
        bytes.pop();
        assert!(matches!(
            AvccConfig::parse(&bytes),
            Err(Error::UnexpectedEof {
                field: "avcC.high_profile_ext"
            })
        ));
    }

    #[test]
    fn high_profile_unsupported_chroma_or_bit_depth() {
        let cfg = sample_high_avcc();
        let base = cfg.write().unwrap();
        let ext_start = base.len() - 4;

        let mut bad_chroma = base.clone();
        bad_chroma[ext_start] = 0xFC | 2; // 4:2:2
        assert!(matches!(
            AvccConfig::parse(&bad_chroma),
            Err(Error::Unsupported {
                feature: "avcC.chroma_format",
                value: 2,
                ..
            })
        ));

        let mut bad_luma_bd = base.clone();
        bad_luma_bd[ext_start + 1] = 0xF8 | 2; // 10-bit
        assert!(matches!(
            AvccConfig::parse(&bad_luma_bd),
            Err(Error::Unsupported {
                feature: "avcC.bit_depth_luma_minus8",
                value: 2,
                ..
            })
        ));

        let mut bad_chroma_bd = base;
        bad_chroma_bd[ext_start + 2] = 0xF8 | 2; // 10-bit
        assert!(matches!(
            AvccConfig::parse(&bad_chroma_bd),
            Err(Error::Unsupported {
                feature: "avcC.bit_depth_chroma_minus8",
                value: 2,
                ..
            })
        ));
    }

    #[test]
    fn high_profile_sps_ext_nals_parsed_and_bounds_checked() {
        let cfg = sample_high_avcc();
        let mut bytes = cfg.write().unwrap();
        let num_ext_idx = bytes.len() - 1;
        bytes[num_ext_idx] = 1;
        bytes.extend_from_slice(&3u16.to_be_bytes());
        bytes.extend_from_slice(&[0x6D, 0x00, 0x80]);
        assert_eq!(AvccConfig::parse(&bytes).unwrap(), cfg);

        // Truncated SPS-ext payload.
        let mut trunc_nal = bytes.clone();
        trunc_nal.pop();
        assert!(matches!(
            AvccConfig::parse(&trunc_nal),
            Err(Error::UnexpectedEof {
                field: "avcC.sps_ext_nal"
            })
        ));

        // Truncated SPS-ext length.
        let mut trunc_len = bytes;
        trunc_len.truncate(num_ext_idx + 2);
        assert!(matches!(
            AvccConfig::parse(&trunc_len),
            Err(Error::UnexpectedEof {
                field: "avcC.sps_ext_length"
            })
        ));
    }
}
