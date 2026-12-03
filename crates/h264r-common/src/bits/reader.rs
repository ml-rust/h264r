//! Checked bit-level reader for H.264 RBSP streams.

use crate::error::{Error, Result};

/// Bounds-checked big-endian bit reader over an RBSP byte slice.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    total_bits: usize,
}

impl<'a> BitReader<'a> {
    /// Create a new bit reader over `data`.
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            total_bits: data.len().saturating_mul(8),
        }
    }

    /// Current bit offset from the start of the buffer.
    #[must_use]
    pub const fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    /// Number of unread bits remaining.
    #[must_use]
    pub const fn bits_remaining(&self) -> usize {
        self.total_bits.saturating_sub(self.bit_pos)
    }

    /// Whether the current position is byte-aligned.
    #[must_use]
    pub const fn is_byte_aligned(&self) -> bool {
        self.bit_pos.is_multiple_of(8)
    }

    /// Read a single bit as `bool`.
    pub fn read_bit(&mut self, field: &'static str) -> Result<bool> {
        if self.bit_pos >= self.total_bits {
            return Err(Error::UnexpectedEof { field });
        }
        let byte_idx = self.bit_pos >> 3;
        let bit_idx = 7 - (self.bit_pos & 7);
        let byte = *self
            .data
            .get(byte_idx)
            .ok_or(Error::UnexpectedEof { field })?;
        self.bit_pos += 1;
        Ok(((byte >> bit_idx) & 1) != 0)
    }

    /// Read `n` unsigned bits (0..=32) in big-endian order.
    pub fn read_bits(&mut self, n: u8, field: &'static str) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 32 {
            return Err(Error::InvalidValue {
                field,
                value: i64::from(n),
                reason: "read_bits supports at most 32 bits",
            });
        }
        if self.bits_remaining() < usize::from(n) {
            return Err(Error::UnexpectedEof { field });
        }
        let mut val = 0u32;
        let mut rem = usize::from(n);
        while rem > 0 {
            let byte_idx = self.bit_pos >> 3;
            let bit_off = self.bit_pos & 7;
            let take = rem.min(8 - bit_off);
            let byte = *self
                .data
                .get(byte_idx)
                .ok_or(Error::UnexpectedEof { field })?;
            let shift = 8 - bit_off - take;
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = (byte >> shift) & mask;
            val = (val << take) | u32::from(chunk);
            self.bit_pos += take;
            rem -= take;
        }
        Ok(val)
    }

    /// Peek up to 32 bits without advancing. Pads with zero bits past EOF.
    #[must_use]
    pub fn peek_bits_padded(&self, n: u8) -> u32 {
        let mut clone = self.clone();
        let avail = clone.bits_remaining().min(usize::from(n)) as u8;
        let v = clone.read_bits(avail, "peek").unwrap_or(0);
        let pad = n.saturating_sub(avail);
        if pad >= 32 { 0 } else { v << pad }
    }

    /// Advance by `n` bits.
    pub fn skip_bits(&mut self, n: usize, field: &'static str) -> Result<()> {
        if self.bits_remaining() < n {
            return Err(Error::UnexpectedEof { field });
        }
        self.bit_pos += n;
        Ok(())
    }

    /// Read unsigned Exp-Golomb code `ue(v)` (ITU-T H.264 Clause 9.1).
    pub fn read_ue(&mut self, field: &'static str) -> Result<u32> {
        let mut leading_zeros = 0u8;
        while !self.read_bit(field)? {
            leading_zeros += 1;
            if leading_zeros > 31 {
                return Err(Error::InvalidSyntax {
                    field,
                    reason: "ue(v) leading zero count exceeds 31",
                });
            }
        }
        if leading_zeros == 0 {
            return Ok(0);
        }
        let suffix = self.read_bits(leading_zeros, field)?;
        let base = 1u32
            .checked_shl(u32::from(leading_zeros))
            .ok_or(Error::InvalidSyntax {
                field,
                reason: "ue(v) overflow",
            })?;
        base.checked_sub(1)
            .and_then(|b| b.checked_add(suffix))
            .ok_or(Error::InvalidSyntax {
                field,
                reason: "ue(v) overflow",
            })
    }

    /// Read signed Exp-Golomb code `se(v)` (ITU-T H.264 Clause 9.1.1).
    pub fn read_se(&mut self, field: &'static str) -> Result<i32> {
        let code_num = self.read_ue(field)?;
        let mag = i64::from(code_num.div_ceil(2));
        let signed = if code_num & 1 == 1 { mag } else { -mag };
        i32::try_from(signed).map_err(|_| Error::InvalidSyntax {
            field,
            reason: "se(v) out of i32 range",
        })
    }

    /// Read truncated Exp-Golomb `te(v)` with upper bound `max_val`.
    pub fn read_te(&mut self, max_val: u32, field: &'static str) -> Result<u32> {
        if max_val == 0 {
            return Ok(0);
        }
        if max_val == 1 {
            let b = self.read_bit(field)?;
            return Ok(u32::from(!b));
        }
        self.read_ue(field)
    }

    /// Align to the next byte boundary by skipping 0..=7 zero bits.
    pub fn align_to_byte(&mut self, field: &'static str) -> Result<()> {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            let skip = 8 - rem;
            self.skip_bits(skip, field)?;
        }
        Ok(())
    }

    /// Return the remaining byte-aligned slice.
    pub fn remaining_aligned_bytes(&self, field: &'static str) -> Result<&'a [u8]> {
        if !self.is_byte_aligned() {
            return Err(Error::InvalidSyntax {
                field,
                reason: "bit reader is not byte-aligned",
            });
        }
        let byte_idx = self.bit_pos >> 3;
        self.data
            .get(byte_idx..)
            .ok_or(Error::UnexpectedEof { field })
    }

    /// ITU-T H.264 `more_rbsp_data()` check.
    ///
    /// Returns `true` if there are syntax bits before the final `rbsp_stop_one_bit`.
    #[must_use]
    pub fn more_rbsp_data(&self) -> bool {
        if self.bit_pos >= self.total_bits {
            return false;
        }
        // Find the last non-zero byte in the RBSP.
        let mut last_byte_idx = self.data.len();
        while last_byte_idx > 0 {
            last_byte_idx -= 1;
            if self.data[last_byte_idx] != 0 {
                let b = self.data[last_byte_idx];
                let trailing_zeros = b.trailing_zeros() as usize;
                let stop_bit_pos = last_byte_idx * 8 + (7 - trailing_zeros);
                return self.bit_pos < stop_bit_pos;
            }
        }
        false
    }
}
