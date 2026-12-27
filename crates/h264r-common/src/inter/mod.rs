//! H.264 Inter prediction: 6-tap luma half-pel, bilinear quarter-pel, chroma eighth-pel, and weighted prediction.

pub mod chroma;
pub mod luma;
mod patch;
pub mod weight;

pub use chroma::mc_chroma;
pub use luma::mc_luma;
pub use weight::{WeightParam, apply_bi_weight, apply_uni_weight, avg_pred, implicit_weights};
