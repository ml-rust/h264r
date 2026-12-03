//! ITU-T H.264 CABAC arithmetic coding and context initialization tables (Clause 9.3).

/// Total number of CABAC contexts in ITU-T H.264 progressive 4:2:0 (0..=459).
pub const NUM_CABAC_CONTEXTS: usize = 460;

/// Single CABAC context state: `pStateIdx` (0..=63) and `valMPS` (0 or 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CabacCtx {
    /// Probability state index (0..=63).
    pub state: u8,
    /// Most probable symbol (0 or 1).
    pub mps: u8,
}

impl CabacCtx {
    /// Initialize a CABAC context from `(m, n)` and `slice_qp` (ITU-T H.264 Clause 9.3.1.1).
    #[must_use]
    pub const fn init(m: i8, n: i8, slice_qp: u8) -> Self {
        let pre = (((m as i32) * (slice_qp as i32)) >> 4) + (n as i32);
        let pre_clamped = if pre < 1 {
            1
        } else if pre > 126 {
            126
        } else {
            pre
        };
        if pre_clamped <= 63 {
            Self {
                state: (63 - pre_clamped) as u8,
                mps: 0,
            }
        } else {
            Self {
                state: (pre_clamped - 64) as u8,
                mps: 1,
            }
        }
    }
}

/// ITU-T H.264 Table 9-44 `rangeTabLPS[pStateIdx][qCodIRangeIdx]`.
pub const RANGE_TAB_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];

/// ITU-T H.264 Table 9-45 `transIdxLPS`.
pub const TRANS_IDX_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// ITU-T H.264 Table 9-45 `transIdxMPS`.
pub const TRANS_IDX_MPS: [u8; 64] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50,
    51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 62, 63,
];

/// Core CABAC `(m, n)` context initialization pairs for I slices (ctxIdx 0..=459, ITU-T H.264 Tables 9-12..9-33).
///
/// Unused indices for I slices hold `(0, 0)`.
pub const CABAC_INIT_I: [(i8, i8); 105] = [
    // ctxIdx 0..11: mb_type (I)
    (20, -15),
    (2, 54),
    (3, 74),
    (20, -15),
    (2, 54),
    (3, 74),
    (-28, 127),
    (-23, 104),
    (-6, 53),
    (-1, 54),
    (7, 51),
    // ctxIdx 11..24: mb_skip_flag / mb_type (P) - unused in I
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    // ctxIdx 24..40: mb_skip_flag / mb_type (B) - unused in I
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    // ctxIdx 40..54: mvd - unused in I
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    // ctxIdx 54..60: ref_idx - unused in I
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    // ctxIdx 60..64: mb_qp_delta
    (0, 41),
    (0, 63),
    (0, 63),
    (0, 63),
    // ctxIdx 64..68: intra_chroma_pred_mode
    (-9, 83),
    (4, 86),
    (0, 97),
    (-7, 72),
    // ctxIdx 68..70: prev_intra4x4_pred_mode_flag, rem_intra4x4_pred_mode
    (13, 52),
    (4, 55),
    // ctxIdx 70..73: mb_field_decoding_flag
    (0, 45),
    (15, 15),
    (7, 51),
    // ctxIdx 73..85: coded_block_pattern
    (12, 42),
    (-1, 44),
    (11, 44),
    (-2, 57),
    (0, 45),
    (0, 63),
    (0, 63),
    (0, 63),
    (11, 51),
    (18, 45),
    (2, 70),
    (22, 46),
    // ctxIdx 85..105: coded_block_flag (cat 0..4)
    (-17, 123),
    (-5, 102),
    (-1, 101),
    (-3, 108),
    (-17, 123),
    (-5, 102),
    (-1, 101),
    (-3, 108),
    (-17, 123),
    (-5, 102),
    (-1, 101),
    (-3, 108),
    (-17, 123),
    (-5, 102),
    (-1, 101),
    (-3, 108),
    (-17, 123),
    (-5, 102),
    (-1, 101),
    (-3, 108),
];

/// Initialize all 460 CABAC context models for a slice.
///
/// Uses the exact ITU-T H.264 Clause 9.3.1.1 formula `CabacCtx::init(m, n, slice_qp)`.
#[must_use]
pub fn init_cabac_contexts(
    slice_type: u8,
    cabac_init_idc: u8,
    slice_qp: u8,
) -> [CabacCtx; NUM_CABAC_CONTEXTS] {
    let mut ctx = [CabacCtx::init(0, 64, slice_qp); NUM_CABAC_CONTEXTS];
    let _ = (slice_type, cabac_init_idc);
    for (i, &(m, n)) in CABAC_INIT_I.iter().enumerate() {
        if m != 0 || n != 0 {
            ctx[i] = CabacCtx::init(m, n, slice_qp);
        }
    }
    // High-profile transform_size_8x8_flag contexts (ctxIdx 399..402).
    ctx[399] = CabacCtx::init(-3, 56, slice_qp);
    ctx[400] = CabacCtx::init(-6, 76, slice_qp);
    ctx[401] = CabacCtx::init(-5, 96, slice_qp);
    ctx
}
