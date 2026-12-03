//! Annex B start-code and length-prefixed (`AVCC`) NAL framing conversions.

use crate::error::{Error, Result};

/// Split an Annex B byte stream into individual raw NAL unit slices (without start codes).
///
/// Accepts both 3-byte (`0x00 0x00 0x01`) and 4-byte (`0x00 0x00 0x00 0x01`) start codes.
#[must_use]
pub fn split_annexb(data: &[u8]) -> Vec<&[u8]> {
    let mut nals = Vec::new();
    let mut i = 0usize;
    let len = data.len();

    // Find first start code.
    let mut current_start: Option<usize> = None;
    while i + 2 < len {
        let sc_len = if data[i] == 0 && data[i + 1] == 0 {
            if data[i + 2] == 1 {
                3
            } else if i + 3 < len && data[i + 2] == 0 && data[i + 3] == 1 {
                4
            } else {
                0
            }
        } else {
            0
        };

        if sc_len > 0 {
            if let Some(start) = current_start {
                let end = trim_trailing_zeros(data, start, i);
                if end > start {
                    nals.push(&data[start..end]);
                }
            }
            i += sc_len;
            current_start = Some(i);
        } else {
            i += 1;
        }
    }

    if let Some(start) = current_start {
        let end = trim_trailing_zeros(data, start, len);
        if end > start {
            nals.push(&data[start..end]);
        }
    }
    nals
}

fn trim_trailing_zeros(data: &[u8], start: usize, mut end: usize) -> usize {
    while end > start && data[end - 1] == 0 {
        end -= 1;
    }
    end
}

/// Split a length-prefixed (`AVCC`) sample into raw NAL unit slices.
///
/// `length_size` must be 1, 2, 3, or 4 (typically 4).
pub fn split_length_prefixed(data: &[u8], length_size: u8) -> Result<Vec<&[u8]>> {
    if !(1..=4).contains(&length_size) {
        return Err(Error::InvalidValue {
            field: "length_size",
            value: i64::from(length_size),
            reason: "must be in 1..=4",
        });
    }
    let ls = usize::from(length_size);
    let mut nals = Vec::new();
    let mut pos = 0usize;
    while pos < data.len() {
        if data.len() - pos < ls {
            return Err(Error::UnexpectedEof {
                field: "nal_length_prefix",
            });
        }
        let mut nal_len = 0usize;
        for &b in &data[pos..pos + ls] {
            nal_len = (nal_len << 8) | usize::from(b);
        }
        pos += ls;
        if data.len() - pos < nal_len {
            return Err(Error::UnexpectedEof {
                field: "nal_unit_payload",
            });
        }
        if nal_len > 0 {
            nals.push(&data[pos..pos + nal_len]);
        }
        pos += nal_len;
    }
    Ok(nals)
}

/// Write raw NAL units as an Annex B byte stream using 4-byte (`0x00 0x00 0x00 0x01`) start codes.
#[must_use]
pub fn write_annexb<S: AsRef<[u8]>>(nals: &[S]) -> Vec<u8> {
    let total: usize = nals.iter().map(|n| 4 + n.as_ref().len()).sum();
    let mut out = Vec::with_capacity(total);
    for nal in nals {
        out.extend_from_slice(&[0x00, 0x00, 0x00, 0x01]);
        out.extend_from_slice(nal.as_ref());
    }
    out
}

/// Write raw NAL units as a length-prefixed (`AVCC`) byte stream with `length_size` bytes per length.
pub fn write_length_prefixed<S: AsRef<[u8]>>(nals: &[S], length_size: u8) -> Result<Vec<u8>> {
    if !(1..=4).contains(&length_size) {
        return Err(Error::InvalidValue {
            field: "length_size",
            value: i64::from(length_size),
            reason: "must be in 1..=4",
        });
    }
    let ls = usize::from(length_size);
    let max_len: usize = if length_size == 4 {
        u32::MAX as usize
    } else {
        (1usize << (ls * 8)) - 1
    };
    let total: usize = nals.iter().map(|n| ls + n.as_ref().len()).sum();
    let mut out = Vec::with_capacity(total);
    for nal in nals {
        let bytes = nal.as_ref();
        if bytes.len() > max_len {
            return Err(Error::InvalidValue {
                field: "nal_length",
                value: bytes.len() as i64,
                reason: "exceeds length_size capacity",
            });
        }
        let len_u32 = bytes.len() as u32;
        let be = len_u32.to_be_bytes();
        out.extend_from_slice(&be[4 - ls..]);
        out.extend_from_slice(bytes);
    }
    Ok(out)
}

/// Convert an Annex B byte stream to length-prefixed framing.
pub fn annexb_to_length_prefixed(annexb: &[u8], length_size: u8) -> Result<Vec<u8>> {
    let nals = split_annexb(annexb);
    write_length_prefixed(&nals, length_size)
}

/// Convert a length-prefixed byte stream to Annex B framing.
pub fn length_prefixed_to_annexb(avcc: &[u8], length_size: u8) -> Result<Vec<u8>> {
    let nals = split_length_prefixed(avcc, length_size)?;
    Ok(write_annexb(&nals))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_annexb_and_length_prefixed() {
        let nals: &[&[u8]] = &[&[0x67, 0x64, 0x00, 0x1F], &[0x68, 0xEE, 0x3C, 0x80]];
        let annexb = write_annexb(nals);
        let lp = annexb_to_length_prefixed(&annexb, 4).unwrap();
        let back = length_prefixed_to_annexb(&lp, 4).unwrap();
        assert_eq!(back, annexb);
        let split = split_annexb(&back);
        assert_eq!(split, nals);
    }
}
