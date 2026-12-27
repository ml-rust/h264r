//! Reads partitions, reference indices, and motion vectors of B macroblocks.

use h264r_common::bits::BitReader;
use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;

use super::direct::{derive_direct_blocks, mc_direct_rect};
use super::predict::mc_b_partition;
use crate::cabac::CabacDecoder;
use crate::cabac_mb::{CabacSliceCtx, decode_mvd_comp, decode_ref_idx_cabac, mvp_partition_list};
use crate::mb::PictureState;

/// `B_8x8`: each 8x8 block names its own type.
const B_8X8: u32 = 22;
/// Prediction lists of both partitions for `mb_type` 4..=21, two types per row.
/// Bit 0 selects list 0, bit 1 selects list 1 (Table 7-14).
const PARTITION_LISTS: [[u8; 2]; 9] = [
    [1, 1],
    [2, 2],
    [1, 2],
    [2, 1],
    [1, 3],
    [2, 3],
    [3, 1],
    [3, 2],
    [3, 3],
];
/// Lists and shape (8x8, 8x4, 4x8, 4x4) for `sub_mb_type` 1..=12 (Table 7-18).
const SUB_TYPES: [(u8, usize); 12] = [
    (1, 0),
    (2, 0),
    (3, 0),
    (1, 1),
    (1, 2),
    (2, 1),
    (2, 2),
    (3, 1),
    (3, 2),
    (1, 3),
    (2, 3),
    (3, 3),
];

/// Offset and size of a block inside its macroblock, in luma samples.
type Rect = (usize, usize, usize, usize);

/// Sub-blocks of an 8x8 block for each shape in [`SUB_TYPES`].
const SUB_RECTS: [&[Rect]; 4] = [
    &[(0, 0, 8, 8)],
    &[(0, 0, 8, 4), (0, 4, 8, 4)],
    &[(0, 0, 4, 8), (4, 0, 4, 8)],
    &[(0, 0, 4, 4), (4, 0, 4, 4), (0, 4, 4, 4), (4, 4, 4, 4)],
];

/// Entropy decoder that the motion syntax is read from.
pub(crate) enum MotionBits<'r, 'a> {
    Cabac(&'r mut CabacDecoder<'a>),
    Cavlc(&'r mut BitReader<'a>),
}

impl MotionBits<'_, '_> {
    fn sub_mb_type(&mut self) -> Result<usize> {
        match self {
            Self::Cabac(cabac) => decode_b_sub_mb_type(cabac),
            Self::Cavlc(bits) => {
                let code = bits.read_ue("sub_mb_type")?;
                if code > 12 {
                    return Err(Error::InvalidValue {
                        field: "sub_mb_type",
                        value: i64::from(code),
                        reason: "must be in 0..=12",
                    });
                }
                Ok(code as usize)
            }
        }
    }

    fn ref_idx(
        &mut self,
        ctx: &CabacSliceCtx<'_>,
        state: &PictureState,
        list: usize,
        bx: usize,
        by: usize,
    ) -> Result<u8> {
        let (indices, count, field) = if list == 0 {
            (
                &state.ref_idx_l0,
                ctx.sh.num_ref_idx_l0_active,
                "ref_idx_l0",
            )
        } else {
            (
                &state.ref_idx_l1,
                ctx.sh.num_ref_idx_l1_active,
                "ref_idx_l1",
            )
        };
        let index = match self {
            Self::Cabac(cabac) => {
                decode_ref_idx_cabac(cabac, state, indices, count, field, bx, by, ctx.first_mb)?
            }
            Self::Cavlc(_) if count <= 1 => 0,
            Self::Cavlc(bits) => bits.read_te(u32::from(count - 1), field)?,
        };
        if index >= u32::from(count.max(1)) {
            return Err(Error::InvalidValue {
                field,
                value: i64::from(index),
                reason: "exceeds active reference list length",
            });
        }
        Ok(index as u8)
    }

    fn mvd(
        &mut self,
        ctx: &CabacSliceCtx<'_>,
        state: &PictureState,
        list: usize,
        bx: usize,
        by: usize,
    ) -> Result<[i16; 2]> {
        let (differences, field) = if list == 0 {
            (&state.mvd_l0, "mvd_l0")
        } else {
            (&state.mvd_l1, "mvd_l1")
        };
        match self {
            Self::Cabac(cabac) => {
                decode_mvd_comp(cabac, state, differences, bx, by, ctx.first_mb, field)
            }
            Self::Cavlc(bits) => Ok([bits.read_se(field)? as i16, bits.read_se(field)? as i16]),
        }
    }
}

fn decode_b_sub_mb_type(cabac: &mut CabacDecoder<'_>) -> Result<usize> {
    if cabac.decode_decision(36)? == 0 {
        return Ok(0);
    }
    if cabac.decode_decision(37)? == 0 {
        return Ok(1 + usize::from(cabac.decode_decision(39)?));
    }
    let mut code = 3;
    if cabac.decode_decision(38)? != 0 {
        if cabac.decode_decision(39)? != 0 {
            return Ok(11 + usize::from(cabac.decode_decision(39)?));
        }
        code += 4;
    }
    code += 2 * usize::from(cabac.decode_decision(39)?);
    Ok(code + usize::from(cabac.decode_decision(39)?))
}

/// One macroblock partition with its own reference pictures.
#[derive(Clone, Copy, Default)]
struct Partition {
    rect: Rect,
    /// Bit 0 selects list 0, bit 1 selects list 1. Zero marks a direct 8x8 block.
    lists: u8,
    /// Row of [`SUB_RECTS`] for an 8x8 block. `None` for a partition without sub-blocks.
    shape: Option<usize>,
    refs: [u8; 2],
}

impl Partition {
    fn uses(&self, list: usize) -> bool {
        self.lists & (1 << list) != 0
    }

    /// Blocks with their own motion vector, relative to the macroblock.
    fn vector_rects(&self) -> impl Iterator<Item = Rect> + use<> {
        let (ox, oy, w, h) = self.rect;
        let count = self.shape.map_or(1, |shape| SUB_RECTS[shape].len());
        let shape = self.shape;
        (0..count).map(move |i| match shape {
            Some(shape) => {
                let (x, y, w, h) = SUB_RECTS[shape][i];
                (ox + x, oy + y, w, h)
            }
            None => (ox, oy, w, h),
        })
    }
}

/// Read the partitions of a non-direct B macroblock and predict its samples.
///
/// Returns whether every sub-block is large enough for the 8x8 transform.
pub(crate) fn decode_b_motion(
    bits: &mut MotionBits<'_, '_>,
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    mb_type: u32,
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<bool> {
    let mut parts = [Partition::default(); 4];
    let parts: &mut [Partition] = match mb_type {
        1..=3 => {
            parts[0].rect = (0, 0, 16, 16);
            parts[0].lists = mb_type as u8;
            &mut parts[..1]
        }
        4..=21 => {
            let lists = PARTITION_LISTS[(mb_type as usize - 4) / 2];
            let rects = if mb_type.is_multiple_of(2) {
                [(0, 0, 16, 8), (0, 8, 16, 8)]
            } else {
                [(0, 0, 8, 16), (8, 0, 8, 16)]
            };
            for i in 0..2 {
                parts[i].rect = rects[i];
                parts[i].lists = lists[i];
            }
            &mut parts[..2]
        }
        B_8X8 => {
            for (i, part) in parts.iter_mut().enumerate() {
                part.rect = ((i & 1) * 8, (i >> 1) * 8, 8, 8);
                if let Some(code) = bits.sub_mb_type()?.checked_sub(1) {
                    let (lists, shape) = SUB_TYPES[code];
                    part.lists = lists;
                    part.shape = Some(shape);
                }
            }
            &mut parts[..]
        }
        _ => {
            return Err(Error::InvalidValue {
                field: "b_mb_type",
                value: i64::from(mb_type),
                reason: "must be in 1..=22 for a B macroblock with motion",
            });
        }
    };
    clear_motion(state, mb_x, mb_y);
    if parts.iter().any(|part| part.lists == 0) {
        let blocks = derive_direct_blocks(ctx, mb_x, mb_y, state)?;
        for part in parts.iter().filter(|part| part.lists == 0) {
            let (ox, oy, ..) = part.rect;
            mc_direct_rect(ctx, mb_x, mb_y, &blocks, ox, oy, 8, frame, state)?;
        }
    }
    read_ref_indices(bits, ctx, mb_x, mb_y, parts, state)?;
    // The partition number and shape steer the predictor of 16x8 and 8x16 blocks.
    let predictor_shape = match mb_type {
        4..=21 if mb_type.is_multiple_of(2) => 1,
        4..=21 => 2,
        _ => 0,
    };
    read_vectors(bits, ctx, mb_x, mb_y, predictor_shape, parts, state)?;
    predict_partitions(ctx, mb_x, mb_y, parts, frame, state)?;
    Ok(parts.iter().all(|part| match part.shape {
        Some(shape) => shape == 0,
        None => part.lists != 0 || ctx.direct_8x8_inference_flag,
    }))
}

fn clear_motion(state: &mut PictureState, mb_x: usize, mb_y: usize) {
    for dy in 0..4 {
        let row = state.b4_idx(mb_x * 4, mb_y * 4 + dy);
        for idx in row..row + 4 {
            state.ref_idx_l0[idx] = -1;
            state.ref_idx_l1[idx] = -1;
            state.mv_l0[idx] = [0, 0];
            state.mv_l1[idx] = [0, 0];
            state.mvd_l0[idx] = [0, 0];
            state.mvd_l1[idx] = [0, 0];
            state.b4_is_direct[idx] = false;
        }
    }
}

/// Store `value` for every 4x4 block of `rect`.
fn fill<T: Copy>(field: &mut [T], stride: usize, mb: (usize, usize), rect: Rect, value: T) {
    let (ox, oy, w, h) = rect;
    for by in (mb.1 * 4 + oy / 4)..(mb.1 * 4 + (oy + h) / 4) {
        let start = by * stride + mb.0 * 4 + ox / 4;
        field[start..start + w / 4].fill(value);
    }
}

fn read_ref_indices(
    bits: &mut MotionBits<'_, '_>,
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    parts: &mut [Partition],
    state: &mut PictureState,
) -> Result<()> {
    let stride = state.mb_w * 4;
    for list in 0..2 {
        for part in parts.iter_mut().filter(|part| part.uses(list)) {
            let (ox, oy, ..) = part.rect;
            let (bx, by) = (mb_x * 4 + ox / 4, mb_y * 4 + oy / 4);
            let index = bits.ref_idx(ctx, state, list, bx, by)?;
            part.refs[list] = index;
            let field = if list == 0 {
                &mut state.ref_idx_l0
            } else {
                &mut state.ref_idx_l1
            };
            fill(field, stride, (mb_x, mb_y), part.rect, index as i8);
        }
    }
    Ok(())
}

fn read_vectors(
    bits: &mut MotionBits<'_, '_>,
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    predictor_shape: u32,
    parts: &[Partition],
    state: &mut PictureState,
) -> Result<()> {
    let stride = state.mb_w * 4;
    for list in 0..2 {
        for (number, part) in parts.iter().enumerate().filter(|(_, p)| p.uses(list)) {
            for rect in part.vector_rects() {
                let (bx, by) = (mb_x * 4 + rect.0 / 4, mb_y * 4 + rect.1 / 4);
                let (vectors, indices) = if list == 0 {
                    (&state.mv_l0, &state.ref_idx_l0)
                } else {
                    (&state.mv_l1, &state.ref_idx_l1)
                };
                let predicted = mvp_partition_list(
                    state,
                    vectors,
                    indices,
                    bx,
                    by,
                    rect.2 / 4,
                    part.refs[list] as i8,
                    predictor_shape,
                    number,
                    ctx.first_mb,
                );
                let mvd = bits.mvd(ctx, state, list, bx, by)?;
                let mv = [
                    predicted[0].wrapping_add(mvd[0]),
                    predicted[1].wrapping_add(mvd[1]),
                ];
                let (vectors, differences) = if list == 0 {
                    (&mut state.mv_l0, &mut state.mvd_l0)
                } else {
                    (&mut state.mv_l1, &mut state.mvd_l1)
                };
                fill(vectors, stride, (mb_x, mb_y), rect, mv);
                fill(differences, stride, (mb_x, mb_y), rect, mvd);
            }
        }
    }
    Ok(())
}

fn predict_partitions(
    ctx: &CabacSliceCtx<'_>,
    mb_x: usize,
    mb_y: usize,
    parts: &[Partition],
    frame: &mut FrameBuf,
    state: &mut PictureState,
) -> Result<()> {
    for part in parts.iter().filter(|part| part.lists != 0) {
        for (ox, oy, w, h) in part.vector_rects() {
            let idx = state.b4_idx(mb_x * 4 + ox / 4, mb_y * 4 + oy / 4);
            let (mv0, mvd0) = (state.mv_l0[idx], state.mvd_l0[idx]);
            let (mv1, mvd1) = (state.mv_l1[idx], state.mvd_l1[idx]);
            mc_b_partition(
                ctx,
                mb_x,
                mb_y,
                ox,
                oy,
                w,
                h,
                part.uses(0),
                usize::from(part.refs[0]),
                mv0,
                mvd0,
                part.uses(1),
                usize::from(part.refs[1]),
                mv1,
                mvd1,
                false,
                frame,
                state,
            )?;
        }
    }
    Ok(())
}
