//! Typed error definitions for `h264r`.

use core::fmt;

/// Result alias using [`Error`].
pub type Result<T> = core::result::Result<T, Error>;

/// Typed error returned by `h264r` operations.
///
/// Every bitstream and config error names the offending syntax field and value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Unexpected end of bitstream while reading a named field.
    UnexpectedEof {
        /// Syntax element or stage being read.
        field: &'static str,
    },
    /// A syntax field or config parameter is outside its legal range.
    InvalidValue {
        /// Syntax element or config parameter name.
        field: &'static str,
        /// Observed value.
        value: i64,
        /// Allowed range or constraint description.
        reason: &'static str,
    },
    /// Malformed bitstream syntax or structure.
    InvalidSyntax {
        /// Syntax element or structure name.
        field: &'static str,
        /// Explanation of the violation.
        reason: &'static str,
    },
    /// A valid H.264 feature intentionally refused by `h264r` scope.
    Unsupported {
        /// Refused feature or syntax element name.
        feature: &'static str,
        /// Observed value.
        value: i64,
        /// Scope explanation.
        reason: &'static str,
    },
    /// Missing parameter set referenced by a PPS or slice.
    MissingParameterSet {
        /// Parameter set kind (`"SPS"` or `"PPS"`).
        kind: &'static str,
        /// Referenced identifier.
        id: u8,
    },
    /// Frame buffer or plane stride/dimension mismatch.
    InvalidFrame {
        /// Offending plane or field name.
        field: &'static str,
        /// Observed value.
        value: usize,
        /// Expected constraint.
        reason: &'static str,
    },
    /// Decoder or encoder internal state error.
    InvalidState {
        /// Operation that failed.
        operation: &'static str,
        /// State constraint description.
        reason: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof { field } => {
                write!(f, "unexpected end of bitstream while reading {field}")
            }
            Self::InvalidValue {
                field,
                value,
                reason,
            } => write!(f, "invalid {field} = {value}: {reason}"),
            Self::InvalidSyntax { field, reason } => {
                write!(f, "invalid syntax in {field}: {reason}")
            }
            Self::Unsupported {
                feature,
                value,
                reason,
            } => write!(f, "unsupported {feature} = {value}: {reason}"),
            Self::MissingParameterSet { kind, id } => {
                write!(f, "missing {kind} with id {id}")
            }
            Self::InvalidFrame {
                field,
                value,
                reason,
            } => write!(f, "invalid frame {field} = {value}: {reason}"),
            Self::InvalidState { operation, reason } => {
                write!(f, "invalid state for {operation}: {reason}")
            }
        }
    }
}

impl std::error::Error for Error {}
