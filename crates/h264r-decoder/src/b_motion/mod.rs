//! Motion decoding and prediction of B macroblocks, shared by CABAC and CAVLC
//! (ITU-T H.264 Clause 7.3.5.1, 7.3.5.2 and 8.4).

mod direct;
mod predict;
mod syntax;

pub(crate) use direct::mc_direct_mb;
pub(crate) use syntax::{MotionBits, decode_b_motion};
