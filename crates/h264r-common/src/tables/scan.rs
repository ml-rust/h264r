//! Zigzag scan tables, default scaling lists, and chroma QP mapping (ITU-T H.264).

/// 4x4 progressive frame zigzag scan order (maps scan index -> raster index).
pub const ZIGZAG_4X4: [u8; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

/// 4x4 field scan order (maps scan index -> raster index).
pub const FIELD_SCAN_4X4: [u8; 16] = [
    0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
];

/// 8x8 progressive frame zigzag scan order (maps scan index -> raster index).
pub const ZIGZAG_8X8: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
    20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58,
    59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// 8x8 field scan order (maps scan index -> raster index).
pub const FIELD_SCAN_8X8: [u8; 64] = [
    0, 8, 16, 1, 9, 24, 32, 17, 2, 25, 40, 48, 56, 33, 18, 10, 3, 26, 41, 49, 57, 34, 19, 11, 4,
    27, 42, 50, 58, 35, 20, 12, 5, 28, 43, 51, 59, 36, 21, 13, 6, 29, 44, 52, 60, 37, 22, 14, 7,
    30, 45, 53, 61, 38, 23, 15, 31, 46, 54, 62, 39, 47, 55, 63,
];

/// Flat 4x4 scaling list (all 16).
pub const FLAT_SCALING_4X4: [u8; 16] = [16; 16];

/// Flat 8x8 scaling list (all 16).
pub const FLAT_SCALING_8X8: [u8; 64] = [16; 64];

/// Default 4x4 Intra scaling list (ITU-T H.264 Table 7-3, raster order).
pub const DEFAULT_SCALING_4X4_INTRA: [u8; 16] = [
    6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42,
];

/// Default 4x4 Inter scaling list (ITU-T H.264 Table 7-3, raster order).
pub const DEFAULT_SCALING_4X4_INTER: [u8; 16] = [
    10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34,
];

/// Default 8x8 Intra scaling list (ITU-T H.264 Table 7-4, raster order).
pub const DEFAULT_SCALING_8X8_INTRA: [u8; 64] = [
    6, 10, 13, 16, 18, 23, 25, 27, 10, 11, 16, 18, 23, 25, 27, 29, 13, 16, 18, 23, 25, 27, 29,
    31, 16, 18, 23, 25, 27, 29, 31, 33, 18, 23, 25, 27, 29, 31, 33, 36, 23, 25, 27, 29, 31, 33,
    36, 38, 25, 27, 29, 31, 33, 36, 38, 40, 27, 29, 31, 33, 36, 38, 40, 42,
];

/// Default 8x8 Inter scaling list (ITU-T H.264 Table 7-4, raster order).
pub const DEFAULT_SCALING_8X8_INTER: [u8; 64] = [
    9, 13, 15, 17, 19, 21, 22, 24, 13, 13, 17, 19, 21, 22, 24, 25, 15, 17, 19, 21, 22, 24, 25,
    27, 17, 19, 21, 22, 24, 25, 27, 28, 19, 21, 22, 24, 25, 27, 28, 30, 21, 22, 24, 25, 27, 28,
    30, 32, 22, 24, 25, 27, 28, 30, 32, 33, 24, 25, 27, 28, 30, 32, 33, 35,
];

/// Luma-to-chroma QP mapping table `QP_C` (ITU-T H.264 Table 8-15, indexed by `qPi` in 0..=51).
pub const QP_C_TABLE: [u8; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39,
    39, 39, 39,
];

/// Compute chroma QP from luma QP (`0..=51`) and `chroma_qp_index_offset` (`-12..=12`).
#[must_use]
pub fn chroma_qp(luma_qp: u8, chroma_qp_index_offset: i8) -> u8 {
    let qpi = (i16::from(luma_qp) + i16::from(chroma_qp_index_offset)).clamp(0, 51) as usize;
    QP_C_TABLE[qpi]
}

/// 4x4 block raster-order `(x, y)` coordinates in H.264 hierarchical scan order (0..16).
pub const BLOCK_4X4_XY: [(u8, u8); 16] = [
    (0, 0),
    (4, 0),
    (0, 4),
    (4, 4),
    (8, 0),
    (12, 0),
    (8, 4),
    (12, 4),
    (0, 8),
    (4, 8),
    (0, 12),
    (4, 12),
    (8, 8),
    (12, 8),
    (8, 12),
    (12, 12),
];

/// Inverse mapping: from 4x4 grid `(bx, by)` in `0..4 x 0..4` to H.264 4x4 block index `0..16`.
pub const BLOCK_4X4_INDEX: [[usize; 4]; 4] = [
    [0, 1, 4, 5],
    [2, 3, 6, 7],
    [8, 9, 12, 13],
    [10, 11, 14, 15],
];
