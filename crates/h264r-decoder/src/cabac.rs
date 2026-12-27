//! CABAC arithmetic decoder (ITU-T H.264 Clause 9.3.3.2).

use h264r_common::error::{Error, Result};
use h264r_common::tables::cabac::{
    CabacCtx, NUM_CABAC_CONTEXTS, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS, init_cabac_contexts,
};

/// ITU-T H.264 CABAC arithmetic decoding engine.
#[derive(Debug, Clone)]
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    /// Next byte to read. It runs on past the end, where all bits are zero.
    byte_pos: usize,
    /// `codIOffset`, followed by `ahead` bits of the slice data.
    window: u64,
    ahead: u32,
    cod_i_range: u32,
    /// Active 460 context models.
    pub ctx: [CabacCtx; NUM_CABAC_CONTEXTS],
}

impl<'a> CabacDecoder<'a> {
    /// Initialize CABAC decoder from byte-aligned slice data.
    pub fn new(data: &'a [u8], slice_type: u8, cabac_init_idc: u8, slice_qp: u8) -> Result<Self> {
        if data.len() < 2 {
            return Err(Error::UnexpectedEof {
                field: "cabac_init",
            });
        }
        Ok(Self {
            data,
            byte_pos: 2,
            window: u64::from(u16::from_be_bytes([data[0], data[1]])),
            ahead: 7,
            cod_i_range: 510,
            ctx: init_cabac_contexts(slice_type, cabac_init_idc, slice_qp),
        })
    }

    /// Have at least the 8 bits ahead that one bin can use.
    #[inline]
    fn refill(&mut self) {
        const STEP: usize = 5;
        if self.ahead >= 8 {
            return;
        }
        let rest = self.data.get(self.byte_pos..).unwrap_or_default();
        let next = match rest.first_chunk::<8>() {
            Some(bytes) => u64::from_be_bytes(*bytes) >> (64 - 8 * STEP),
            None => (0..STEP).fold(0, |bits, at| {
                (bits << 8) | u64::from(rest.get(at).copied().unwrap_or(0))
            }),
        };
        self.window = (self.window << (8 * STEP)) | next;
        self.ahead += 8 * STEP as u32;
        self.byte_pos += STEP;
    }

    /// Decode a regular context-modeled bin (`DecodeDecision`, Clause 9.3.3.2.1).
    pub fn decode_decision(&mut self, ctx_idx: usize) -> Result<u8> {
        self.decide(ctx_idx)
    }

    /// [`Self::decode_decision`] for the loops that run once per coefficient.
    #[inline(always)]
    pub(crate) fn decide(&mut self, ctx_idx: usize) -> Result<u8> {
        self.refill();
        let entry = self.ctx.get_mut(ctx_idx).ok_or(Error::InvalidValue {
            field: "cabac_ctx_idx",
            value: ctx_idx as i64,
            reason: "exceeds 459",
        })?;
        let state = usize::from(entry.state & 63);
        let range_lps = u32::from(RANGE_TAB_LPS[state][((self.cod_i_range >> 6) & 3) as usize]);
        let range_mps = self.cod_i_range - range_lps;
        let limit = u64::from(range_mps) << self.ahead;
        // Renormalize (Clause 9.3.3.2.2) by `shift`, so that the range has 9 bits again.
        let (bin, range, shift) = if self.window < limit {
            entry.state = TRANS_IDX_MPS[state];
            (entry.mps, range_mps, u32::from(range_mps < 256))
        } else {
            self.window -= limit;
            let bin = 1 - entry.mps;
            if state == 0 {
                entry.mps = bin;
            }
            entry.state = TRANS_IDX_LPS[state];
            (bin, range_lps, range_lps.leading_zeros() - 23)
        };
        self.cod_i_range = range << shift;
        self.ahead -= shift;
        Ok(bin)
    }

    /// Decode an equiprobable bypass bin (`DecodeBypass`, Clause 9.3.3.2.3).
    #[inline]
    pub fn decode_bypass(&mut self) -> u8 {
        self.refill();
        self.ahead -= 1;
        let limit = u64::from(self.cod_i_range) << self.ahead;
        if self.window >= limit {
            self.window -= limit;
            1
        } else {
            0
        }
    }

    /// Decode the `end_of_slice_flag` / I_PCM termination bin (Clause 9.3.3.2.4).
    pub fn decode_terminate(&mut self) -> u8 {
        self.refill();
        self.cod_i_range -= 2;
        if self.window >= u64::from(self.cod_i_range) << self.ahead {
            1
        } else {
            let shift = u32::from(self.cod_i_range < 256);
            self.cod_i_range <<= shift;
            self.ahead -= shift;
            0
        }
    }

    /// Decode a truncated unary (`TU`) syntax element up to `c_max` using `ctx_for_bin(bin_idx)`.
    pub fn decode_tu(
        &mut self,
        c_max: u32,
        mut ctx_for_bin: impl FnMut(u32) -> usize,
    ) -> Result<u32> {
        let mut val = 0u32;
        while val < c_max {
            if self.decode_decision(ctx_for_bin(val))? == 0 {
                return Ok(val);
            }
            val += 1;
        }
        Ok(c_max)
    }

    /// Decode an unbounded unary (`U`) syntax element capped at `max_limit`.
    pub fn decode_unary(
        &mut self,
        max_limit: u32,
        field: &'static str,
        mut ctx_for_bin: impl FnMut(u32) -> usize,
    ) -> Result<u32> {
        let mut val = 0u32;
        loop {
            if self.decode_decision(ctx_for_bin(val))? == 0 {
                return Ok(val);
            }
            val += 1;
            if val > max_limit {
                return Err(Error::InvalidValue {
                    field,
                    value: i64::from(val),
                    reason: "unary bin string exceeds syntax bound",
                });
            }
        }
    }

    fn decode_eg_bypass(&mut self, mut val: u32, mut k: u32, field: &'static str) -> Result<u32> {
        while self.decode_bypass() != 0 {
            val = val.checked_add(1u32 << k).ok_or(Error::InvalidSyntax {
                field,
                reason: "overflow in EG suffix",
            })?;
            k += 1;
            if k >= 24 {
                return Err(Error::InvalidSyntax {
                    field,
                    reason: "EG suffix exceeds 24-bit bound",
                });
            }
        }
        let mut suf = 0u32;
        for _ in 0..k {
            suf = (suf << 1) | u32::from(self.decode_bypass());
        }
        val.checked_add(suf).ok_or(Error::InvalidSyntax {
            field,
            reason: "overflow in EG value",
        })
    }

    /// Decode signed UEG3 (`k = 3`, `uCoff = 9`, e.g. `mvd_l0`/`mvd_l1`) per Clause 9.3.2.3.
    pub fn decode_ueg0(&mut self, ctx_base: usize, ctx_inc0: usize) -> Result<i32> {
        let prefix = self.decode_tu(9, |bin| {
            ctx_base
                + match bin {
                    0 => ctx_inc0,
                    1 => 3,
                    2 => 4,
                    3 => 5,
                    _ => 6,
                }
        })?;
        if prefix == 0 {
            return Ok(0);
        }
        let mag = if prefix == 9 {
            self.decode_eg_bypass(prefix, 3, "mvd")?
        } else {
            prefix
        };
        let sign = self.decode_bypass();
        let signed = if sign != 0 {
            -i64::from(mag)
        } else {
            i64::from(mag)
        };
        i32::try_from(signed).map_err(|_| Error::InvalidSyntax {
            field: "mvd",
            reason: "value out of i32 range",
        })
    }

    /// Decode unsigned UEG0 (`k = 0`, `uCoff = 14`, e.g. `coeff_abs_level_minus1`, Clause 9.3.2.3).
    pub fn decode_ueg3(&mut self, ctx_bin0: usize, ctx_bin_gt0: usize) -> Result<u32> {
        if self.decide(ctx_bin0)? == 0 {
            return Ok(0);
        }
        for prefix in 1..14 {
            if self.decide(ctx_bin_gt0)? == 0 {
                return Ok(prefix);
            }
        }
        self.decode_eg_bypass(14, 0, "coeff_abs_level_minus1")
    }

    /// Decode an unsigned `bits`-bit FL syntax element (`ctx_idx`, LSB first, Clause 9.3.2.4).
    pub fn decode_fl(&mut self, bits: u8, ctx_idx: usize) -> Result<u32> {
        let mut val = 0u32;
        for i in 0..bits.min(31) {
            let b = u32::from(self.decode_decision(ctx_idx)?);
            val |= b << i;
        }
        Ok(val)
    }

    /// Align to the next byte boundary (`pcm_alignment_zero_bit`) and read `count` raw PCM bytes.
    pub fn read_pcm_bytes(&mut self, count: usize, field: &'static str) -> Result<&'a [u8]> {
        // Give back the whole bytes that were read ahead.
        let start = (self.byte_pos - self.ahead as usize / 8).min(self.data.len());
        self.window = 0;
        self.ahead = 0;
        self.byte_pos = start;
        let end = start
            .checked_add(count)
            .ok_or(Error::UnexpectedEof { field })?;
        let slice = self
            .data
            .get(start..end)
            .ok_or(Error::UnexpectedEof { field })?;
        self.byte_pos = end;
        Ok(slice)
    }

    /// Re-initialize the arithmetic decoding engine after an `I_PCM` macroblock (Clause 9.3.1.2).
    pub fn reinit_after_pcm(&mut self) -> Result<()> {
        let b0 = *self.data.get(self.byte_pos).ok_or(Error::UnexpectedEof {
            field: "cabac_reinit_pcm",
        })?;
        let b1 = *self
            .byte_pos
            .checked_add(1)
            .and_then(|i| self.data.get(i))
            .ok_or(Error::UnexpectedEof {
                field: "cabac_reinit_pcm",
            })?;
        self.byte_pos += 2;
        self.cod_i_range = 510;
        self.window = u64::from(u16::from_be_bytes([b0, b1]));
        self.ahead = 7;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// The engine as the standard writes it: one bit at a time.
    struct BitEngine<'a> {
        data: &'a [u8],
        bit_pos: usize,
        range: u32,
        offset: u32,
        ctx: [CabacCtx; NUM_CABAC_CONTEXTS],
    }

    impl BitEngine<'_> {
        fn start(&mut self) {
            self.range = 510;
            self.offset = 0;
            for _ in 0..9 {
                self.offset = (self.offset << 1) | self.read_bit();
            }
        }

        fn read_bit(&mut self) -> u32 {
            let byte = self.data.get(self.bit_pos / 8).copied().unwrap_or(0);
            let bit = byte >> (7 - self.bit_pos % 8) & 1;
            self.bit_pos += 1;
            u32::from(bit)
        }

        fn renormalize(&mut self) {
            while self.range < 256 {
                self.range <<= 1;
                self.offset = (self.offset << 1) | self.read_bit();
            }
        }

        fn decision(&mut self, ctx_idx: usize) -> u8 {
            let entry = &mut self.ctx[ctx_idx];
            let lps = RANGE_TAB_LPS[usize::from(entry.state)][(self.range >> 6 & 3) as usize];
            self.range -= u32::from(lps);
            let bin = if self.offset >= self.range {
                self.offset -= self.range;
                self.range = u32::from(lps);
                let bin = 1 - entry.mps;
                if entry.state == 0 {
                    entry.mps = bin;
                }
                entry.state = TRANS_IDX_LPS[usize::from(entry.state)];
                bin
            } else {
                entry.state = TRANS_IDX_MPS[usize::from(entry.state)];
                entry.mps
            };
            self.renormalize();
            bin
        }

        fn bypass(&mut self) -> u8 {
            self.offset = (self.offset << 1) | self.read_bit();
            if self.offset >= self.range {
                self.offset -= self.range;
                1
            } else {
                0
            }
        }

        fn terminate(&mut self) -> u8 {
            self.range -= 2;
            if self.offset >= self.range {
                return 1;
            }
            self.renormalize();
            0
        }
    }

    #[test]
    fn equals_an_engine_that_reads_single_bits() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state >> 16
        };
        for len in (2..40).chain([500, 3000]) {
            // A first byte above 0xfd is no valid start.
            let mut data: Vec<u8> = (0..len).map(|_| random() as u8).collect();
            data[0] &= 0x7f;
            let qp = (random() % 52) as u8;
            let mut fast = CabacDecoder::new(&data, 0, 0, qp).unwrap();
            let mut slow = BitEngine {
                data: &data,
                bit_pos: 0,
                range: 0,
                offset: 0,
                ctx: fast.ctx,
            };
            slow.start();
            for step in 0..len * 12 {
                match random() % 16 {
                    0..3 => assert_eq!(fast.decode_bypass(), slow.bypass(), "{len} {step}"),
                    3 => {
                        let end = slow.terminate();
                        assert_eq!(fast.decode_terminate(), end, "{len} {step}");
                        if end == 0 {
                            continue;
                        }
                        // Raw samples follow at the next byte, then a new start.
                        let count = (random() % 5) as usize;
                        let from = slow.bit_pos.div_ceil(8);
                        let raw = data.get(from..from + count);
                        if raw.is_none() || data.len() < from + count + 2 {
                            break;
                        }
                        assert_eq!(fast.read_pcm_bytes(count, "pcm").ok(), raw);
                        fast.reinit_after_pcm().unwrap();
                        slow.bit_pos = (from + count) * 8;
                        slow.start();
                        if slow.offset >= 510 {
                            break;
                        }
                    }
                    _ => {
                        let ctx = random() as usize % NUM_CABAC_CONTEXTS;
                        let bin = slow.decision(ctx);
                        assert_eq!(fast.decode_decision(ctx).unwrap(), bin, "{len} {step}");
                    }
                }
            }
            assert!(fast.ctx == slow.ctx);
        }
    }

    #[test]
    fn a_bad_context_number_is_an_error() {
        let mut decoder = CabacDecoder::new(&[0, 0, 0], 0, 0, 26).unwrap();
        assert!(decoder.decode_decision(NUM_CABAC_CONTEXTS).is_err());
    }
}
