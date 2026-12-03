//! NAL unit framing, Annex B start-code parsing/writing, length-prefixed conversion, and `avcC`.

pub mod annexb;
pub mod avcc;

use crate::bits::{insert_emulation_prevention, strip_emulation_prevention};
use crate::error::{Error, Result};

/// H.264 NAL unit type (`nal_unit_type`, 5 bits, ITU-T H.264 Table 7-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NalUnitType {
    /// 1: Coded slice of a non-IDR picture.
    SliceNonIdr = 1,
    /// 2: Coded slice data partition A (refused by `h264r`).
    SliceDataPartitionA = 2,
    /// 3: Coded slice data partition B (refused by `h264r`).
    SliceDataPartitionB = 3,
    /// 4: Coded slice data partition C (refused by `h264r`).
    SliceDataPartitionC = 4,
    /// 5: Coded slice of an IDR picture.
    SliceIdr = 5,
    /// 6: Supplemental enhancement information (SEI).
    Sei = 6,
    /// 7: Sequence parameter set (SPS).
    Sps = 7,
    /// 8: Picture parameter set (PPS).
    Pps = 8,
    /// 9: Access unit delimiter (AUD).
    Aud = 9,
    /// 10: End of sequence.
    EndOfSeq = 10,
    /// 11: End of stream.
    EndOfStream = 11,
    /// 12: Filler data.
    Filler = 12,
    /// 13: SPS extension.
    SpsExt = 13,
    /// 14: Prefix NAL unit.
    Prefix = 14,
    /// 15: Subset SPS.
    SubsetSps = 15,
    /// Any other / unspecified type (0, 16..=31).
    Other(u8),
}

impl NalUnitType {
    /// Decode 5-bit `nal_unit_type`.
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0x1F {
            1 => Self::SliceNonIdr,
            2 => Self::SliceDataPartitionA,
            3 => Self::SliceDataPartitionB,
            4 => Self::SliceDataPartitionC,
            5 => Self::SliceIdr,
            6 => Self::Sei,
            7 => Self::Sps,
            8 => Self::Pps,
            9 => Self::Aud,
            10 => Self::EndOfSeq,
            11 => Self::EndOfStream,
            12 => Self::Filler,
            13 => Self::SpsExt,
            14 => Self::Prefix,
            15 => Self::SubsetSps,
            other => Self::Other(other),
        }
    }

    /// Encode to 5-bit `nal_unit_type`.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::SliceNonIdr => 1,
            Self::SliceDataPartitionA => 2,
            Self::SliceDataPartitionB => 3,
            Self::SliceDataPartitionC => 4,
            Self::SliceIdr => 5,
            Self::Sei => 6,
            Self::Sps => 7,
            Self::Pps => 8,
            Self::Aud => 9,
            Self::EndOfSeq => 10,
            Self::EndOfStream => 11,
            Self::Filler => 12,
            Self::SpsExt => 13,
            Self::Prefix => 14,
            Self::SubsetSps => 15,
            Self::Other(v) => v & 0x1F,
        }
    }

    /// Whether this NAL unit type is a VCL (coded slice) NAL unit.
    #[must_use]
    pub const fn is_vcl(self) -> bool {
        matches!(
            self,
            Self::SliceNonIdr
                | Self::SliceDataPartitionA
                | Self::SliceDataPartitionB
                | Self::SliceDataPartitionC
                | Self::SliceIdr
        )
    }
}

/// 1-byte H.264 NAL unit header (`forbidden_zero_bit`, `nal_ref_idc`, `nal_unit_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NalHeader {
    /// Reference priority indicator (0..=3).
    pub nal_ref_idc: u8,
    /// NAL unit type (0..=31).
    pub nal_unit_type: NalUnitType,
}

impl NalHeader {
    /// Parse 1-byte NAL header, rejecting a set `forbidden_zero_bit`.
    pub fn parse(byte: u8) -> Result<Self> {
        if (byte & 0x80) != 0 {
            return Err(Error::InvalidValue {
                field: "forbidden_zero_bit",
                value: 1,
                reason: "must be 0",
            });
        }
        Ok(Self {
            nal_ref_idc: (byte >> 5) & 0x03,
            nal_unit_type: NalUnitType::from_u8(byte & 0x1F),
        })
    }

    /// Serialize to 1-byte NAL header.
    #[must_use]
    pub const fn to_byte(self) -> u8 {
        ((self.nal_ref_idc & 0x03) << 5) | (self.nal_unit_type.to_u8() & 0x1F)
    }
}

/// Parsed NAL unit with header and RBSP body (emulation-prevention bytes stripped).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NalUnit {
    /// NAL header.
    pub header: NalHeader,
    /// Decoded RBSP payload.
    pub rbsp: Vec<u8>,
}

impl NalUnit {
    /// Parse a single raw NAL unit slice (header byte + escaped payload).
    pub fn parse(raw_nal: &[u8]) -> Result<Self> {
        let (&first, body) = raw_nal.split_first().ok_or(Error::UnexpectedEof {
            field: "nal_header",
        })?;
        let header = NalHeader::parse(first)?;
        let rbsp = strip_emulation_prevention(body)?;
        Ok(Self { header, rbsp })
    }

    /// Serialize to raw NAL unit bytes (header byte + emulation-prevention escaped payload).
    #[must_use]
    pub fn to_raw_bytes(&self) -> Vec<u8> {
        let escaped = insert_emulation_prevention(&self.rbsp);
        let mut out = Vec::with_capacity(1 + escaped.len());
        out.push(self.header.to_byte());
        out.extend_from_slice(&escaped);
        out
    }
}
