//! CABAC arithmetic decoder (ITU-T H.264 Clause 9.3.3.2).

use h264r_common::error::{Error, Result};
use h264r_common::tables::cabac::{
    CabacCtx, NUM_CABAC_CONTEXTS, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS, init_cabac_contexts,
};

/// ITU-T H.264 CABAC arithmetic decoding engine.
#[derive(Debug, Clone)]
pub struct CabacDecoder<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bits_left: u8,
    cod_i_range: u32,
    cod_i_offset: u32,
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
        let first_9 = ((u32::from(data[0]) << 1) | u32::from(data[1] >> 7)) & 0x1FF;
        let bit_buf = u32::from(data[1] & 0x7F);
        Ok(Self {
            data,
            byte_pos: 2,
            bit_buf,
            bits_left: 7,
            cod_i_range: 510,
            cod_i_offset: first_9,
            ctx: init_cabac_contexts(slice_type, cabac_init_idc, slice_qp),
        })
    }

    #[inline]
    fn read_bit(&mut self) -> u32 {
        if self.bits_left == 0 {
            if let Some(&b) = self.data.get(self.byte_pos) {
                self.byte_pos += 1;
                self.bit_buf = u32::from(b);
                self.bits_left = 8;
            } else {
                return 0;
            }
        }
        self.bits_left -= 1;
        (self.bit_buf >> self.bits_left) & 1
    }

    /// Decode a regular context-modeled bin (`DecodeDecision`, Clause 9.3.3.2.1).
    pub fn decode_decision(&mut self, ctx_idx: usize) -> Result<u8> {
        let state_entry = self.ctx.get_mut(ctx_idx).ok_or(Error::InvalidValue {
            field: "cabac_ctx_idx",
            value: ctx_idx as i64,
            reason: "exceeds 459",
        })?;
        let q_range_idx = ((self.cod_i_range >> 6) & 3) as usize;
        let range_lps = u32::from(RANGE_TAB_LPS[usize::from(state_entry.state)][q_range_idx]);
        self.cod_i_range -= range_lps;

        let bin_val = if self.cod_i_offset >= self.cod_i_range {
            let val = 1 - state_entry.mps;
            self.cod_i_offset -= self.cod_i_range;
            self.cod_i_range = range_lps;
            if state_entry.state == 0 {
                state_entry.mps = 1 - state_entry.mps;
            }
            state_entry.state = TRANS_IDX_LPS[usize::from(state_entry.state)];
            val
        } else {
            let val = state_entry.mps;
            state_entry.state = TRANS_IDX_MPS[usize::from(state_entry.state)];
            val
        };

        // Renormalize (Clause 9.3.3.2.2).
        while self.cod_i_range < 256 {
            self.cod_i_range <<= 1;
            self.cod_i_offset = (self.cod_i_offset << 1) | self.read_bit();
        }
        Ok(bin_val)
    }

    /// Decode an equiprobable bypass bin (`DecodeBypass`, Clause 9.3.3.2.3).
    pub fn decode_bypass(&mut self) -> u8 {
        self.cod_i_offset = (self.cod_i_offset << 1) | self.read_bit();
        if self.cod_i_offset >= self.cod_i_range {
            self.cod_i_offset -= self.cod_i_range;
            1
        } else {
            0
        }
    }

    /// Decode the `end_of_slice_flag` / I_PCM termination bin (Clause 9.3.3.2.4).
    pub fn decode_terminate(&mut self) -> u8 {
        self.cod_i_range = self.cod_i_range.saturating_sub(2);
        if self.cod_i_offset >= self.cod_i_range {
            1
        } else {
            while self.cod_i_range < 256 {
                self.cod_i_range <<= 1;
                self.cod_i_offset = (self.cod_i_offset << 1) | self.read_bit();
            }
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
        let prefix = self.decode_tu(14, |bin| if bin == 0 { ctx_bin0 } else { ctx_bin_gt0 })?;
        if prefix < 14 {
            return Ok(prefix);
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
        self.bits_left = 0;
        self.bit_buf = 0;
        let end = self
            .byte_pos
            .checked_add(count)
            .ok_or(Error::UnexpectedEof { field })?;
        let slice = self
            .data
            .get(self.byte_pos..end)
            .ok_or(Error::UnexpectedEof { field })?;
        self.byte_pos = end;
        Ok(slice)
    }

    /// Re-initialize the arithmetic decoding engine after an `I_PCM` macroblock (Clause 9.3.1.2).
    pub fn reinit_after_pcm(&mut self) -> Result<()> {
        self.bits_left = 0;
        self.bit_buf = 0;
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
        self.cod_i_offset = ((u32::from(b0) << 1) | u32::from(b1 >> 7)) & 0x1FF;
        self.bit_buf = u32::from(b1 & 0x7F);
        self.bits_left = 7;
        Ok(())
    }
}
