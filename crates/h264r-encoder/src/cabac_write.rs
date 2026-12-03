//! CABAC arithmetic encoder (ITU-T H.264 Clause 9.3.4).

use h264r_common::bits::BitWriter;
use h264r_common::tables::cabac::{
    CabacCtx, NUM_CABAC_CONTEXTS, RANGE_TAB_LPS, TRANS_IDX_LPS, TRANS_IDX_MPS, init_cabac_contexts,
};

/// ITU-T H.264 CABAC arithmetic coding engine.
#[derive(Debug, Clone)]
pub struct CabacEncoder {
    low: u32,
    range: u32,
    bits_outstanding: u32,
    first_bit_flag: bool,
    writer: BitWriter,
    /// Active 460 context models.
    pub ctx: [CabacCtx; NUM_CABAC_CONTEXTS],
}

impl CabacEncoder {
    /// Create a new CABAC encoder initialized for `(slice_type, cabac_init_idc, slice_qp)`.
    #[must_use]
    pub fn new(slice_type: u8, cabac_init_idc: u8, slice_qp: u8) -> Self {
        Self {
            low: 0,
            range: 510,
            bits_outstanding: 0,
            first_bit_flag: true,
            writer: BitWriter::with_capacity(1024),
            ctx: init_cabac_contexts(slice_type, cabac_init_idc, slice_qp),
        }
    }

    /// Encode a context-modeled bin (`EncodeDecision`, Clause 9.3.4.2).
    pub fn encode_decision(&mut self, ctx_idx: usize, bin_val: u8) {
        let entry = &mut self.ctx[ctx_idx];
        let q_range = ((self.range >> 6) & 3) as usize;
        let range_lps = u32::from(RANGE_TAB_LPS[usize::from(entry.state)][q_range]);
        self.range -= range_lps;

        if bin_val != entry.mps {
            self.low += self.range;
            self.range = range_lps;
            if entry.state == 0 {
                entry.mps = 1 - entry.mps;
            }
            entry.state = TRANS_IDX_LPS[usize::from(entry.state)];
        } else {
            entry.state = TRANS_IDX_MPS[usize::from(entry.state)];
        }
        self.renormalize();
    }

    /// Encode an equiprobable bypass bin (`EncodeBypass`, Clause 9.3.4.4).
    pub fn encode_bypass(&mut self, bin_val: u8) {
        self.low <<= 1;
        if bin_val != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(0);
        } else {
            self.low -= 512;
            self.bits_outstanding += 1;
        }
    }

    /// Encode the slice termination bin (`EncodeTerminate`, Clause 9.3.4.5).
    pub fn encode_terminate(&mut self, bin_val: u8) {
        self.range -= 2;
        if bin_val != 0 {
            self.low += self.range;
            self.range = 2;
            self.renormalize();
            self.flush();
        } else {
            self.renormalize();
        }
    }

    /// Consume the encoder and return the byte-aligned CABAC slice payload.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.writer.into_bytes()
    }

    fn renormalize(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.bits_outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    fn put_bit(&mut self, b: u8) {
        if self.first_bit_flag {
            self.first_bit_flag = false;
        } else {
            self.writer.write_bit(b != 0);
        }
        while self.bits_outstanding > 0 {
            self.writer.write_bit(b == 0);
            self.bits_outstanding -= 1;
        }
    }

    fn flush(&mut self) {
        self.put_bit(((self.low >> 9) & 1) as u8);
        self.writer.write_bit(((self.low >> 8) & 1) != 0);
        self.writer.write_rbsp_trailing_bits();
    }
}
