//! Bit-level I/O, Exp-Golomb coding, and RBSP emulation prevention.

pub mod rbsp;
pub mod reader;
pub mod writer;

pub use rbsp::{insert_emulation_prevention, strip_emulation_prevention};
pub use reader::BitReader;
pub use writer::BitWriter;
