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
    pub fn new(
        data: &'a [u8],
        slice_type: u8,
        cabac_init_idc: u8,
        slice_qp: u8,
    ) -> Result<Self> {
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

    /// Decode the `end_of_slice_flag` / I_PCM termination bin (`DecodeTerminate`, Clause 9.3.3.2.4).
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
}
