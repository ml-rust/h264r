//! RBSP emulation-prevention byte (`0x00 0x00 0x03`) stripping and insertion.

use crate::error::{Error, Result};

/// Strip H.264 emulation-prevention bytes (`0x00 0x00 0x03`) from a NAL payload,
/// returning the decoded RBSP bytes.
pub fn strip_emulation_prevention(nal_body: &[u8]) -> Result<Vec<u8>> {
    let mut rbsp = Vec::with_capacity(nal_body.len());
    let mut zeros = 0u32;
    for &b in nal_body {
        if zeros == 2 && b == 0x03 {
            zeros = 0;
            continue;
        }
        if zeros >= 2 && b <= 0x01 {
            return Err(Error::InvalidSyntax {
                field: "rbsp",
                reason: "unescaped start code prefix inside NAL unit",
            });
        }
        rbsp.push(b);
        if b == 0x00 {
            zeros = zeros.saturating_add(1);
        } else {
            zeros = 0;
        }
    }
    Ok(rbsp)
}

/// Insert H.264 emulation-prevention bytes (`0x00 0x00 0x03`) into RBSP bytes,
/// producing a valid NAL payload.
#[must_use]
pub fn insert_emulation_prevention(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 64 + 4);
    let mut zeros = 0u32;
    for &b in rbsp {
        if zeros == 2 && b <= 0x03 {
            out.push(0x03);
            zeros = 0;
        }
        out.push(b);
        if b == 0x00 {
            zeros = zeros.saturating_add(1);
        } else {
            zeros = 0;
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_emulation_prevention() {
        let cases: &[&[u8]] = &[
            &[],
            &[0x00],
            &[0x00, 0x00],
            &[0x00, 0x00, 0x00],
            &[0x00, 0x00, 0x01],
            &[0x00, 0x00, 0x02],
            &[0x00, 0x00, 0x03],
            &[0x00, 0x00, 0x04],
            &[0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0xAA, 0x00, 0x00, 0x03],
        ];
        for &rbsp in cases {
            let escaped = insert_emulation_prevention(rbsp);
            let recovered = strip_emulation_prevention(&escaped).unwrap();
            assert_eq!(recovered, rbsp);
        }
    }
}
