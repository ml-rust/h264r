//! H.264 Intra prediction modes for 4x4, 8x8, 16x16 luma, and 8x8 chroma (ITU-T H.264 Clause 8.3).

pub mod chroma;
pub mod pred16;
pub mod pred4;
pub mod pred8;

/// Intra 4x4 / 8x8 directional prediction modes (0..=8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Intra4x4Mode {
    /// Mode 0: Vertical.
    Vertical = 0,
    /// Mode 1: Horizontal.
    Horizontal = 1,
    /// Mode 2: DC.
    Dc = 2,
    /// Mode 3: Diagonal Down-Left.
    DiagonalDownLeft = 3,
    /// Mode 4: Diagonal Down-Right.
    DiagonalDownRight = 4,
    /// Mode 5: Vertical-Right.
    VerticalRight = 5,
    /// Mode 6: Horizontal-Down.
    HorizontalDown = 6,
    /// Mode 7: Vertical-Left.
    VerticalLeft = 7,
    /// Mode 8: Horizontal-Up.
    HorizontalUp = 8,
}

impl Intra4x4Mode {
    /// Convert from mode index `0..=8`.
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Vertical),
            1 => Some(Self::Horizontal),
            2 => Some(Self::Dc),
            3 => Some(Self::DiagonalDownLeft),
            4 => Some(Self::DiagonalDownRight),
            5 => Some(Self::VerticalRight),
            6 => Some(Self::HorizontalDown),
            7 => Some(Self::VerticalLeft),
            8 => Some(Self::HorizontalUp),
            _ => None,
        }
    }
}

/// Intra 16x16 luma prediction modes (0..=3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Intra16x16Mode {
    /// Mode 0: Vertical.
    Vertical = 0,
    /// Mode 1: Horizontal.
    Horizontal = 1,
    /// Mode 2: DC.
    Dc = 2,
    /// Mode 3: Plane.
    Plane = 3,
}

impl Intra16x16Mode {
    /// Convert from mode index `0..=3`.
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Vertical),
            1 => Some(Self::Horizontal),
            2 => Some(Self::Dc),
            3 => Some(Self::Plane),
            _ => None,
        }
    }
}

/// Intra 8x8 chroma prediction modes (0..=3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum IntraChromaMode {
    /// Mode 0: DC.
    Dc = 0,
    /// Mode 1: Horizontal.
    Horizontal = 1,
    /// Mode 2: Vertical.
    Vertical = 2,
    /// Mode 3: Plane.
    Plane = 3,
}

impl IntraChromaMode {
    /// Convert from mode index `0..=3`.
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Dc),
            1 => Some(Self::Horizontal),
            2 => Some(Self::Vertical),
            3 => Some(Self::Plane),
            _ => None,
        }
    }
}
