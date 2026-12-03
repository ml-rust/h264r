//! Supplemental Enhancement Information (SEI) essentials (ITU-T H.264 Annex D).

use crate::bits::{BitReader, BitWriter};
use crate::error::{Error, Result};

/// Parsed essential SEI payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SeiMessage {
    /// Payload type 5: `user_data_unregistered` (16-byte UUID + payload).
    UserDataUnregistered {
        /// 16-byte UUID.
        uuid: [u8; 16],
        /// Raw user data bytes.
        data: Vec<u8>,
    },
    /// Payload type 6: `recovery_point`.
    RecoveryPoint {
        /// Number of frames after which output is exact.
        recovery_frame_cnt: u32,
        /// Exact match flag.
        exact_match: bool,
        /// Broken link flag.
        broken_link: bool,
        /// Changing slice group IDC.
        changing_slice_group_idc: u8,
    },
    /// Any other SEI message preserved as `(payload_type, payload_bytes)`.
    Other {
        /// SEI payload type code.
        payload_type: u32,
        /// Raw payload bytes.
        payload: Vec<u8>,
    },
}

impl SeiMessage {
    /// Parse all SEI messages contained in an SEI RBSP.
    pub fn parse_rbsp(rbsp: &[u8]) -> Result<Vec<Self>> {
        let mut messages = Vec::new();
        let mut pos = 0usize;
        while pos < rbsp.len() {
            // Stop at rbsp_trailing_bits (0x80 followed by zeros).
            if rbsp[pos] == 0x80 && rbsp[pos + 1..].iter().all(|&b| b == 0) {
                break;
            }
            let payload_type = read_ff_sum(rbsp, &mut pos, "sei.payload_type")?;
            let payload_size = read_ff_sum(rbsp, &mut pos, "sei.payload_size")? as usize;
            if rbsp.len() - pos < payload_size {
                return Err(Error::UnexpectedEof {
                    field: "sei.payload",
                });
            }
            let payload = &rbsp[pos..pos + payload_size];
            pos += payload_size;

            let msg = match payload_type {
                5 if payload.len() >= 16 => {
                    let mut uuid = [0u8; 16];
                    uuid.copy_from_slice(&payload[..16]);
                    Self::UserDataUnregistered {
                        uuid,
                        data: payload[16..].to_vec(),
                    }
                }
                6 => {
                    let mut br = BitReader::new(payload);
                    let recovery_frame_cnt = br.read_ue("recovery_frame_cnt")?;
                    let exact_match = br.read_bit("exact_match_flag")?;
                    let broken_link = br.read_bit("broken_link_flag")?;
                    let changing_slice_group_idc =
                        br.read_bits(2, "changing_slice_group_idc")? as u8;
                    Self::RecoveryPoint {
                        recovery_frame_cnt,
                        exact_match,
                        broken_link,
                        changing_slice_group_idc,
                    }
                }
                _ => Self::Other {
                    payload_type,
                    payload: payload.to_vec(),
                },
            };
            messages.push(msg);
        }
        Ok(messages)
    }

    /// Serialize a slice of SEI messages into an SEI RBSP (with trailing bits).
    #[must_use]
    pub fn write_rbsp(messages: &[Self]) -> Vec<u8> {
        let mut out = Vec::new();
        for msg in messages {
            let (ptype, payload) = match msg {
                Self::UserDataUnregistered { uuid, data } => {
                    let mut buf = Vec::with_capacity(16 + data.len());
                    buf.extend_from_slice(uuid);
                    buf.extend_from_slice(data);
                    (5u32, buf)
                }
                Self::RecoveryPoint {
                    recovery_frame_cnt,
                    exact_match,
                    broken_link,
                    changing_slice_group_idc,
                } => {
                    let mut bw = BitWriter::new();
                    bw.write_ue(*recovery_frame_cnt);
                    bw.write_bit(*exact_match);
                    bw.write_bit(*broken_link);
                    bw.write_bits(u32::from(*changing_slice_group_idc & 0x03), 2);
                    (6u32, bw.into_bytes())
                }
                Self::Other {
                    payload_type,
                    payload,
                } => (*payload_type, payload.clone()),
            };
            write_ff_sum(&mut out, ptype);
            write_ff_sum(&mut out, payload.len() as u32);
            out.extend_from_slice(&payload);
        }
        out.push(0x80);
        out
    }
}

fn read_ff_sum(data: &[u8], pos: &mut usize, field: &'static str) -> Result<u32> {
    let mut sum = 0u32;
    loop {
        let &b = data.get(*pos).ok_or(Error::UnexpectedEof { field })?;
        *pos += 1;
        sum = sum.checked_add(u32::from(b)).ok_or(Error::InvalidSyntax {
            field,
            reason: "SEI ff-sum overflow",
        })?;
        if b != 0xFF {
            return Ok(sum);
        }
    }
}

fn write_ff_sum(out: &mut Vec<u8>, mut val: u32) {
    while val >= 0xFF {
        out.push(0xFF);
        val -= 0xFF;
    }
    out.push(val as u8);
}
