//! Frame plane representations and colour metadata aligned with `vidr`.

use crate::error::{Error, Result};

/// Supported 8-bit 4:2:0 pixel formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Planar Y, U, V (4:2:0, 8-bit).
    I420,
    /// Semi-planar Y followed by interleaved UV (4:2:0, 8-bit).
    Nv12,
}

/// Chroma sample location for 4:2:0 frames (H.264 VUI `chroma_sample_loc_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromaLocation {
    /// Unspecified in bitstream.
    #[default]
    Unspecified,
    /// Type 0: MPEG-2 / H.264 default left-aligned.
    Left,
    /// Type 1: MPEG-1 / JPEG center-aligned.
    Center,
    /// Type 2: top-left.
    TopLeft,
    /// Type 3: top.
    Top,
    /// Type 4: bottom-left.
    BottomLeft,
    /// Type 5: bottom.
    Bottom,
}

impl ChromaLocation {
    /// Convert from H.264 VUI `chroma_sample_loc_type_top_field` (0..=5).
    #[must_use]
    pub const fn from_vui(code: u32) -> Self {
        match code {
            0 => Self::Left,
            1 => Self::Center,
            2 => Self::TopLeft,
            3 => Self::Top,
            4 => Self::BottomLeft,
            5 => Self::Bottom,
            _ => Self::Unspecified,
        }
    }

    /// Convert to H.264 VUI code, if specified.
    #[must_use]
    pub const fn to_vui(self) -> Option<u32> {
        match self {
            Self::Unspecified => None,
            Self::Left => Some(0),
            Self::Center => Some(1),
            Self::TopLeft => Some(2),
            Self::Top => Some(3),
            Self::BottomLeft => Some(4),
            Self::Bottom => Some(5),
        }
    }
}

/// ITU-T H.273 / H.264 VUI colour metadata carried on decoded and encoded frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorFacts {
    /// Colour primaries (ITU-T H.273; 1 = BT.709, 2 = Unspecified).
    pub primaries: u8,
    /// Transfer characteristics (ITU-T H.273; 1 = BT.709, 2 = Unspecified).
    pub transfer: u8,
    /// Matrix coefficients (ITU-T H.273; 1 = BT.709, 2 = Unspecified).
    pub matrix: u8,
    /// `true` for full range (0..=255), `false` for limited/studio range (16..=235).
    pub full_range: bool,
    /// Chroma sample location for 4:2:0 subsampling.
    pub chroma_location: ChromaLocation,
}

impl ColorFacts {
    /// Unspecified colour metadata (limited range).
    pub const UNSPECIFIED: Self = Self {
        primaries: 2,
        transfer: 2,
        matrix: 2,
        full_range: false,
        chroma_location: ChromaLocation::Unspecified,
    };

    /// Standard BT.709 SDR limited range with left chroma location.
    pub const BT709: Self = Self {
        primaries: 1,
        transfer: 1,
        matrix: 1,
        full_range: false,
        chroma_location: ChromaLocation::Left,
    };
}

impl Default for ColorFacts {
    fn default() -> Self {
        Self::UNSPECIFIED
    }
}

/// Borrowed zero-copy view over an 8-bit 4:2:0 frame's planes.
#[derive(Debug, Clone, Copy)]
pub enum FrameView<'a> {
    /// Planar 4:2:0 (Y, U, V) with per-plane row strides in bytes.
    I420 {
        /// Display width in luma samples.
        width: u32,
        /// Display height in luma samples.
        height: u32,
        /// Luma plane bytes.
        y: &'a [u8],
        /// Luma row stride in bytes.
        y_stride: usize,
        /// Cb (U) plane bytes.
        u: &'a [u8],
        /// Cb row stride in bytes.
        u_stride: usize,
        /// Cr (V) plane bytes.
        v: &'a [u8],
        /// Cr row stride in bytes.
        v_stride: usize,
    },
    /// Semi-planar 4:2:0 (Y, interleaved UV) with per-plane row strides in bytes.
    Nv12 {
        /// Display width in luma samples.
        width: u32,
        /// Display height in luma samples.
        height: u32,
        /// Luma plane bytes.
        y: &'a [u8],
        /// Luma row stride in bytes.
        y_stride: usize,
        /// Interleaved CbCr (UV) plane bytes.
        uv: &'a [u8],
        /// Interleaved UV row stride in bytes.
        uv_stride: usize,
    },
}

impl<'a> FrameView<'a> {
    /// Display width in luma samples.
    #[must_use]
    pub const fn width(&self) -> u32 {
        match *self {
            Self::I420 { width, .. } | Self::Nv12 { width, .. } => width,
        }
    }

    /// Display height in luma samples.
    #[must_use]
    pub const fn height(&self) -> u32 {
        match *self {
            Self::I420 { height, .. } | Self::Nv12 { height, .. } => height,
        }
    }

    /// Pixel format of this view.
    #[must_use]
    pub const fn format(&self) -> PixelFormat {
        match *self {
            Self::I420 { .. } => PixelFormat::I420,
            Self::Nv12 { .. } => PixelFormat::Nv12,
        }
    }

    /// Check dimensions, strides, and plane lengths.
    pub fn check(&self) -> Result<()> {
        let w = self.width() as usize;
        let h = self.height() as usize;
        if w == 0 {
            return Err(Error::InvalidFrame {
                field: "width",
                value: w,
                reason: "must be greater than 0",
            });
        }
        if h == 0 {
            return Err(Error::InvalidFrame {
                field: "height",
                value: h,
                reason: "must be greater than 0",
            });
        }
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        match *self {
            Self::I420 {
                y,
                y_stride,
                u,
                u_stride,
                v,
                v_stride,
                ..
            } => {
                check_plane("y", y, y_stride, w, h)?;
                check_plane("u", u, u_stride, cw, ch)?;
                check_plane("v", v, v_stride, cw, ch)?;
            }
            Self::Nv12 {
                y,
                y_stride,
                uv,
                uv_stride,
                ..
            } => {
                check_plane("y", y, y_stride, w, h)?;
                check_plane("uv", uv, uv_stride, cw.saturating_mul(2), ch)?;
            }
        }
        Ok(())
    }
}

fn check_plane(
    name: &'static str,
    buf: &[u8],
    stride: usize,
    min_row: usize,
    rows: usize,
) -> Result<()> {
    if stride < min_row {
        return Err(Error::InvalidFrame {
            field: name,
            value: stride,
            reason: "stride is smaller than row width",
        });
    }
    let needed = stride
        .checked_mul(rows.saturating_sub(1))
        .and_then(|v| v.checked_add(min_row))
        .ok_or(Error::InvalidFrame {
            field: name,
            value: stride,
            reason: "plane byte size overflow",
        })?;
    if buf.len() < needed {
        return Err(Error::InvalidFrame {
            field: name,
            value: buf.len(),
            reason: "plane buffer shorter than required stride * height",
        });
    }
    Ok(())
}

/// Owned 8-bit 4:2:0 planar picture buffer (always stored internally as I420).
///
/// Strides are multiples of 16 bytes for clean macroblock indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameBuf {
    /// Cropped display width in luma samples.
    pub width: u32,
    /// Cropped display height in luma samples.
    pub height: u32,
    /// Coded width in luma samples (multiple of 16).
    pub coded_width: usize,
    /// Coded height in luma samples (multiple of 16).
    pub coded_height: usize,
    /// Luma plane (size `coded_width * coded_height`).
    pub y: Vec<u8>,
    /// Cb plane (size `(coded_width / 2) * (coded_height / 2)`).
    pub u: Vec<u8>,
    /// Cr plane (size `(coded_width / 2) * (coded_height / 2)`).
    pub v: Vec<u8>,
    /// Colour metadata associated with this frame.
    pub color: ColorFacts,
    /// Presentation timestamp (passed through or derived).
    pub pts: i64,
}

impl FrameBuf {
    /// Allocate a zero-initialized frame buffer for the given display dimensions.
    pub fn new(width: u32, height: u32, color: ColorFacts, pts: i64) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidFrame {
                field: if width == 0 { "width" } else { "height" },
                value: 0,
                reason: "dimensions must be positive",
            });
        }
        let coded_width = (width as usize).div_ceil(16) * 16;
        let coded_height = (height as usize).div_ceil(16) * 16;
        let y_len = coded_width
            .checked_mul(coded_height)
            .ok_or(Error::InvalidFrame {
                field: "y",
                value: coded_width,
                reason: "luma plane size overflow",
            })?;
        let cw = coded_width / 2;
        let ch = coded_height / 2;
        let c_len = cw.checked_mul(ch).ok_or(Error::InvalidFrame {
            field: "chroma",
            value: cw,
            reason: "chroma plane size overflow",
        })?;
        Ok(Self {
            width,
            height,
            coded_width,
            coded_height,
            y: vec![0u8; y_len],
            u: vec![128u8; c_len],
            v: vec![128u8; c_len],
            color,
            pts,
        })
    }

    /// Construct an owned `FrameBuf` from a borrowed [`FrameView`], replicating edge
    /// pixels to pad odd or non-multiple-of-16 dimensions.
    pub fn from_view(view: FrameView<'_>, color: ColorFacts, pts: i64) -> Result<Self> {
        view.check()?;
        let mut buf = Self::new(view.width(), view.height(), color, pts)?;
        let w = view.width() as usize;
        let h = view.height() as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let c_stride = buf.coded_width / 2;

        match view {
            FrameView::I420 {
                y,
                y_stride,
                u,
                u_stride,
                v,
                v_stride,
                ..
            } => {
                copy_and_pad(
                    y,
                    y_stride,
                    w,
                    h,
                    &mut buf.y,
                    buf.coded_width,
                    buf.coded_height,
                );
                copy_and_pad(
                    u,
                    u_stride,
                    cw,
                    ch,
                    &mut buf.u,
                    c_stride,
                    buf.coded_height / 2,
                );
                copy_and_pad(
                    v,
                    v_stride,
                    cw,
                    ch,
                    &mut buf.v,
                    c_stride,
                    buf.coded_height / 2,
                );
            }
            FrameView::Nv12 {
                y,
                y_stride,
                uv,
                uv_stride,
                ..
            } => {
                copy_and_pad(
                    y,
                    y_stride,
                    w,
                    h,
                    &mut buf.y,
                    buf.coded_width,
                    buf.coded_height,
                );
                let dst_ch = buf.coded_height / 2;
                for row in 0..ch {
                    let src_row = &uv[row * uv_stride..row * uv_stride + cw * 2];
                    let u_dst = &mut buf.u[row * c_stride..row * c_stride + c_stride];
                    let v_dst = &mut buf.v[row * c_stride..row * c_stride + c_stride];
                    for col in 0..cw {
                        u_dst[col] = src_row[col * 2];
                        v_dst[col] = src_row[col * 2 + 1];
                    }
                    let last_u = u_dst[cw - 1];
                    let last_v = v_dst[cw - 1];
                    for col in cw..c_stride {
                        u_dst[col] = last_u;
                        v_dst[col] = last_v;
                    }
                }
                for row in ch..dst_ch {
                    let prev_start = (ch - 1) * c_stride;
                    let cur_start = row * c_stride;
                    buf.u
                        .copy_within(prev_start..prev_start + c_stride, cur_start);
                    buf.v
                        .copy_within(prev_start..prev_start + c_stride, cur_start);
                }
            }
        }
        Ok(buf)
    }

    /// Move the sample at (`left`, `top`) to the plane origin, for streams that crop there.
    ///
    /// Both offsets are even luma sample counts, as 4:2:0 cropping requires.
    pub fn crop_origin(&mut self, left: usize, top: usize) {
        if left == 0 && top == 0 {
            return;
        }
        let stride = self.coded_width;
        let planes = [
            (&mut self.y, stride, left, top),
            (&mut self.u, stride / 2, left / 2, top / 2),
            (&mut self.v, stride / 2, left / 2, top / 2),
        ];
        for (plane, stride, left, top) in planes {
            let start = top.saturating_mul(stride).saturating_add(left);
            if start < plane.len() {
                plane.copy_within(start.., 0);
            }
        }
    }

    /// Luma row stride in bytes.
    #[must_use]
    pub const fn y_stride(&self) -> usize {
        self.coded_width
    }

    /// Chroma row stride in bytes.
    #[must_use]
    pub const fn c_stride(&self) -> usize {
        self.coded_width / 2
    }

    /// Export tightly packed I420 bytes (Y then U then V) at display dimensions.
    #[must_use]
    pub fn to_i420_bytes(&self) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let c_stride = self.c_stride();
        let mut out = Vec::with_capacity(w * h + 2 * cw * ch);
        for row in 0..h {
            out.extend_from_slice(&self.y[row * self.coded_width..row * self.coded_width + w]);
        }
        for row in 0..ch {
            out.extend_from_slice(&self.u[row * c_stride..row * c_stride + cw]);
        }
        for row in 0..ch {
            out.extend_from_slice(&self.v[row * c_stride..row * c_stride + cw]);
        }
        out
    }

    /// Export tightly packed NV12 planes `(y_plane, uv_plane)` at display dimensions.
    #[must_use]
    pub fn to_nv12_planes(&self) -> (Vec<u8>, Vec<u8>) {
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let c_stride = self.c_stride();
        let mut y_out = Vec::with_capacity(w * h);
        for row in 0..h {
            y_out.extend_from_slice(&self.y[row * self.coded_width..row * self.coded_width + w]);
        }
        let mut uv_out = Vec::with_capacity(cw * ch * 2);
        for row in 0..ch {
            let u_row = &self.u[row * c_stride..row * c_stride + cw];
            let v_row = &self.v[row * c_stride..row * c_stride + cw];
            for col in 0..cw {
                uv_out.push(u_row[col]);
                uv_out.push(v_row[col]);
            }
        }
        (y_out, uv_out)
    }
}

fn copy_and_pad(
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    dst: &mut [u8],
    dst_stride: usize,
    dst_h: usize,
) {
    for row in 0..h {
        let src_row = &src[row * src_stride..row * src_stride + w];
        let dst_row = &mut dst[row * dst_stride..row * dst_stride + dst_stride];
        dst_row[..w].copy_from_slice(src_row);
        let last = src_row[w - 1];
        for px in &mut dst_row[w..dst_stride] {
            *px = last;
        }
    }
    for row in h..dst_h {
        let prev = (h - 1) * dst_stride;
        let cur = row * dst_stride;
        dst.copy_within(prev..prev + dst_stride, cur);
    }
}
