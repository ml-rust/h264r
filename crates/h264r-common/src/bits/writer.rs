//! Bit-level writer for H.264 RBSP streams.

/// Big-endian bit writer producing RBSP bytes.
#[derive(Debug, Clone, Default)]
pub struct BitWriter {
    bytes: Vec<u8>,
    current_byte: u8,
    bits_in_current: u8,
}

impl BitWriter {
    /// Create an empty bit writer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bytes: Vec::new(),
            current_byte: 0,
            bits_in_current: 0,
        }
    }

    /// Create an empty bit writer with pre-allocated byte capacity.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            current_byte: 0,
            bits_in_current: 0,
        }
    }

    /// Total number of bits written so far.
    #[must_use]
    pub const fn bit_len(&self) -> usize {
        self.bytes.len() * 8 + self.bits_in_current as usize
    }

    /// Write a single bit.
    pub fn write_bit(&mut self, bit: bool) {
        self.current_byte = (self.current_byte << 1) | u8::from(bit);
        self.bits_in_current += 1;
        if self.bits_in_current == 8 {
            self.bytes.push(self.current_byte);
            self.current_byte = 0;
            self.bits_in_current = 0;
        }
    }

    /// Write the low `n` bits (0..=32) of `value` in big-endian order.
    pub fn write_bits(&mut self, value: u32, n: u8) {
        if n == 0 {
            return;
        }
        let mut rem = n.min(32);
        while rem > 0 {
            let space = 8 - self.bits_in_current;
            let take = rem.min(space);
            let shift = rem - take;
            let mask = if take == 8 {
                0xFFu32
            } else {
                (1u32 << take) - 1
            };
            let chunk = ((value >> shift) & mask) as u8;
            if take == 8 {
                self.bytes.push(chunk);
            } else {
                self.current_byte = (self.current_byte << take) | chunk;
                self.bits_in_current += take;
                if self.bits_in_current == 8 {
                    self.bytes.push(self.current_byte);
                    self.current_byte = 0;
                    self.bits_in_current = 0;
                }
            }
            rem -= take;
        }
    }

    /// Write unsigned Exp-Golomb code `ue(v)` (ITU-T H.264 Clause 9.1).
    pub fn write_ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let bits = 64 - code.leading_zeros() as u8;
        let leading_zeros = bits - 1;
        if leading_zeros > 0 {
            self.write_bits(0, leading_zeros);
        }
        self.write_bits(code as u32, bits);
    }

    /// Write signed Exp-Golomb code `se(v)` (ITU-T H.264 Clause 9.1.1).
    pub fn write_se(&mut self, value: i32) {
        let code_num = if value > 0 {
            (value as u32).saturating_mul(2).saturating_sub(1)
        } else {
            value.unsigned_abs().saturating_mul(2)
        };
        self.write_ue(code_num);
    }

    /// Write truncated Exp-Golomb `te(v)` with upper bound `max_val`.
    pub fn write_te(&mut self, value: u32, max_val: u32) {
        if max_val == 0 {
            return;
        }
        if max_val == 1 {
            self.write_bit(value == 0);
        } else {
            self.write_ue(value);
        }
    }

    /// Write `rbsp_trailing_bits()`: one `1` bit followed by zero bits to byte-align.
    pub fn write_rbsp_trailing_bits(&mut self) {
        self.write_bit(true);
        if self.bits_in_current != 0 {
            let pad = 8 - self.bits_in_current;
            self.write_bits(0, pad);
        }
    }

    /// Align to the next byte boundary by writing `1` bits (`cabac_alignment_one_bit`).
    pub fn align_to_byte_ones(&mut self) {
        while self.bits_in_current != 0 {
            self.write_bit(true);
        }
    }

    /// Write raw bytes (must be byte-aligned, otherwise pads with zero bits first).
    pub fn write_bytes(&mut self, data: &[u8]) {
        if self.bits_in_current != 0 {
            let pad = 8 - self.bits_in_current;
            self.write_bits(0, pad);
        }
        self.bytes.extend_from_slice(data);
    }

    /// Finalize into RBSP bytes, zero-padding any trailing partial byte.
    #[must_use]
    pub fn into_bytes(mut self) -> Vec<u8> {
        if self.bits_in_current != 0 {
            let pad = 8 - self.bits_in_current;
            self.write_bits(0, pad);
        }
        self.bytes
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::bits::BitReader;

    #[test]
    fn roundtrip_bits_and_golomb() {
        let mut w = BitWriter::new();
        w.write_bit(true);
        w.write_bits(0b10110, 5);
        for v in [0u32, 1, 2, 3, 7, 15, 255, 65535] {
            w.write_ue(v);
        }
        for v in [0i32, 1, -1, 2, -2, 127, -128, 10000, -10000] {
            w.write_se(v);
        }
        w.write_rbsp_trailing_bits();
        let bytes = w.into_bytes();

        let mut r = BitReader::new(&bytes);
        assert!(r.read_bit("b").unwrap());
        assert_eq!(r.read_bits(5, "u5").unwrap(), 0b10110);
        for v in [0u32, 1, 2, 3, 7, 15, 255, 65535] {
            assert_eq!(r.read_ue("ue").unwrap(), v);
        }
        for v in [0i32, 1, -1, 2, -2, 127, -128, 10000, -10000] {
            assert_eq!(r.read_se("se").unwrap(), v);
        }
        assert!(!r.more_rbsp_data());
    }
}
