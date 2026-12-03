//! CAVLC residual block decoder (ITU-T H.264 Clause 9.2).

use h264r_common::bits::BitReader;
use h264r_common::error::{Error, Result};
use h264r_common::tables::cavlc::{
    COEFF_TOKEN_CODE, COEFF_TOKEN_LEN, RUN_BEFORE_CODE, RUN_BEFORE_LEN, TOTAL_ZEROS_4X4_CODE,
    TOTAL_ZEROS_4X4_LEN, TOTAL_ZEROS_CHROMA_DC_CODE, TOTAL_ZEROS_CHROMA_DC_LEN, nc_to_table_idx,
};

/// Decode one CAVLC residual block into `coeffs[0..max_num_coeff]` in scan order.
///
/// Returns `total_coeff` (number of non-zero coefficients decoded).
pub fn decode_cavlc_block(
    r: &mut BitReader<'_>,
    nc: i8,
    max_num_coeff: usize,
    coeffs: &mut [i32],
) -> Result<u8> {
    for c in coeffs.iter_mut().take(max_num_coeff) {
        *c = 0;
    }

    let (total_coeff, trailing_ones) = decode_coeff_token(r, nc)?;
    if total_coeff == 0 {
        return Ok(0);
    }
    if usize::from(total_coeff) > max_num_coeff {
        return Err(Error::InvalidValue {
            field: "total_coeff",
            value: i64::from(total_coeff),
            reason: "exceeds max_num_coeff for block",
        });
    }

    let tc = usize::from(total_coeff);
    let t1 = usize::from(trailing_ones);
    let mut levels = [0i32; 16];

    // 1. Trailing ones signs.
    for lev in levels.iter_mut().take(t1) {
        let sign = r.read_bit("trailing_ones_sign_flag")?;
        *lev = if sign { -1 } else { 1 };
    }

    // 2. Remaining non-zero coefficient levels (Clause 9.2.2).
    let mut suffix_length: u8 = if total_coeff > 10 && trailing_ones < 3 {
        1
    } else {
        0
    };
    for (i, slot) in levels.iter_mut().enumerate().take(tc).skip(t1) {
        let mut level_prefix = 0u32;
        while !r.read_bit("level_prefix")? {
            level_prefix += 1;
            if level_prefix > 31 {
                return Err(Error::InvalidSyntax {
                    field: "level_prefix",
                    reason: "exceeds 31 leading zeros",
                });
            }
        }
        let level_suffix_size: u8 = if level_prefix == 14 && suffix_length == 0 {
            4
        } else if level_prefix >= 15 {
            (level_prefix - 3).min(28) as u8
        } else {
            suffix_length
        };
        let level_suffix = if level_suffix_size > 0 {
            r.read_bits(level_suffix_size, "level_suffix")?
        } else {
            0
        };
        let mut level_code = (level_prefix.min(15) << suffix_length) + level_suffix;
        if level_prefix >= 15 && suffix_length == 0 {
            level_code += 15;
        }
        if level_prefix >= 16 {
            level_code += (1u32 << (level_prefix - 3)) - 4096;
        }
        if i == t1 && trailing_ones < 3 {
            level_code += 2;
        }
        let level = if (level_code & 1) == 0 {
            ((level_code + 2) >> 1) as i32
        } else {
            -(((level_code + 1) >> 1) as i32)
        };
        *slot = level;

        if suffix_length == 0 {
            suffix_length = 1;
        }
        let threshold = 3i32 << (suffix_length - 1);
        if level.abs() > threshold && suffix_length < 6 {
            suffix_length += 1;
        }
    }

    // 3. Total zeros.
    let mut zeros_left = if tc < max_num_coeff {
        decode_total_zeros(r, tc, max_num_coeff == 4)?
    } else {
        0
    };

    // 4. Run before each non-zero level (in reverse scan order).
    let mut runs = [0usize; 16];
    for run_slot in runs.iter_mut().take(tc.saturating_sub(1)) {
        if zeros_left == 0 {
            break;
        }
        let run = decode_run_before(r, zeros_left)?;
        if run > zeros_left {
            return Err(Error::InvalidValue {
                field: "run_before",
                value: run as i64,
                reason: "exceeds zeros_left",
            });
        }
        *run_slot = run;
        zeros_left -= run;
    }
    if tc > 0 {
        runs[tc - 1] = zeros_left;
    }

    // 5. Place coefficients into scan positions.
    let mut coeff_num = -1i32;
    for i in (0..tc).rev() {
        coeff_num += runs[i] as i32 + 1;
        if coeff_num < 0 || (coeff_num as usize) >= max_num_coeff {
            return Err(Error::InvalidSyntax {
                field: "cavlc_coeff_pos",
                reason: "coefficient position out of block bounds",
            });
        }
        coeffs[coeff_num as usize] = levels[i];
    }

    Ok(total_coeff)
}

fn decode_coeff_token(r: &mut BitReader<'_>, nc: i8) -> Result<(u8, u8)> {
    let tbl = nc_to_table_idx(nc);
    let max_tc = if tbl == 4 { 4 } else { 16 };
    let peek = r.peek_bits_padded(16);

    for t1 in 0..4usize {
        for tc in t1..=max_tc {
            let len = COEFF_TOKEN_LEN[tbl][t1][tc];
            if len == 0 || r.bits_remaining() < usize::from(len) {
                continue;
            }
            let code = u32::from(COEFF_TOKEN_CODE[tbl][t1][tc]);
            let shifted = peek >> (16 - len);
            if shifted == code {
                r.skip_bits(usize::from(len), "coeff_token")?;
                return Ok((tc as u8, t1 as u8));
            }
        }
    }
    Err(Error::InvalidSyntax {
        field: "coeff_token",
        reason: "no matching CAVLC codeword",
    })
}

fn decode_total_zeros(r: &mut BitReader<'_>, tc: usize, is_chroma_dc: bool) -> Result<usize> {
    let peek = r.peek_bits_padded(16);
    if is_chroma_dc {
        let max_z = 4 - tc;
        for z in 0..=max_z {
            let len = TOTAL_ZEROS_CHROMA_DC_LEN[tc - 1][z];
            if len == 0 || r.bits_remaining() < usize::from(len) {
                continue;
            }
            let code = u32::from(TOTAL_ZEROS_CHROMA_DC_CODE[tc - 1][z]);
            if (peek >> (16 - len)) == code {
                r.skip_bits(usize::from(len), "total_zeros")?;
                return Ok(z);
            }
        }
    } else {
        let max_z = 16 - tc;
        for z in 0..=max_z {
            let len = TOTAL_ZEROS_4X4_LEN[tc - 1][z];
            if len == 0 || r.bits_remaining() < usize::from(len) {
                continue;
            }
            let code = u32::from(TOTAL_ZEROS_4X4_CODE[tc - 1][z]);
            if (peek >> (16 - len)) == code {
                r.skip_bits(usize::from(len), "total_zeros")?;
                return Ok(z);
            }
        }
    }
    Err(Error::InvalidSyntax {
        field: "total_zeros",
        reason: "no matching CAVLC codeword",
    })
}

fn decode_run_before(r: &mut BitReader<'_>, zeros_left: usize) -> Result<usize> {
    let row = (zeros_left - 1).min(6);
    let peek = r.peek_bits_padded(16);
    for run in 0..15usize {
        let len = RUN_BEFORE_LEN[row][run];
        if len == 0 || r.bits_remaining() < usize::from(len) {
            continue;
        }
        let code = u32::from(RUN_BEFORE_CODE[row][run]);
        if (peek >> (16 - len)) == code {
            r.skip_bits(usize::from(len), "run_before")?;
            return Ok(run);
        }
    }
    Err(Error::InvalidSyntax {
        field: "run_before",
        reason: "no matching CAVLC codeword",
    })
}
