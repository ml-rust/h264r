//! H.264 in-loop deblocking filter (ITU-T H.264 Clause 8.7).

pub mod bs;
pub mod filter;

pub use bs::{BlockDeblockInfo, compute_bs};
pub use filter::{
    deblock_chroma_edge_h, deblock_chroma_edge_v, deblock_luma_edge_h, deblock_luma_edge_v,
};
