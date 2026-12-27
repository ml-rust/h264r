//! Decoded Picture Buffer (DPB), POC calculation (types 0, 1, 2), reference list construction, and MMCO.

use std::collections::VecDeque;

use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;
use h264r_common::params::Sps;
use h264r_common::params::sps::CropRect;

use crate::slice::{MmcoOp, RefPicListMod, SliceHeader};

/// Reference status of a picture in the DPB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefStatus {
    /// Not used for reference.
    Unused,
    /// Short-term reference picture.
    ShortTerm,
    /// Long-term reference picture with `long_term_frame_idx`.
    LongTerm(u32),
}

/// One decoded picture slot held in the DPB.
#[derive(Debug, Clone)]
pub struct DpbPicture {
    /// Decoded frame planes + colour facts.
    pub frame: FrameBuf,
    /// Picture Order Count (display order).
    pub poc: i32,
    /// `frame_num` from slice header.
    pub frame_num: u32,
    /// Wrapped `frame_num` used for short-term ordering.
    pub frame_num_wrap: i32,
    /// Current reference status.
    pub ref_status: RefStatus,
    /// Whether this picture still needs to be emitted in display order.
    pub needed_for_output: bool,
    /// Per-4x4 L0 motion vector field (for temporal B_Direct collocated lookup).
    pub mv_l0: Vec<[i16; 2]>,
    /// Per-4x4 L0 reference index (`-1` = unused, for spatial `colZeroFlag`).
    pub ref_idx_l0: Vec<i8>,
    /// Per-4x4 L0 reference POC (for temporal B_Direct).
    pub ref_poc_l0: Vec<Option<i32>>,
    /// Per-4x4 L1 motion vector field (for collocated B_Direct lookup).
    pub mv_l1: Vec<[i16; 2]>,
    /// Per-4x4 L1 reference index (`-1` = unused).
    pub ref_idx_l1: Vec<i8>,
    /// Per-4x4 L1 reference POC.
    pub ref_poc_l1: Vec<Option<i32>>,
}

/// Decoded Picture Buffer and POC state machine.
#[derive(Debug, Default)]
pub struct Dpb {
    pics: Vec<DpbPicture>,
    output_queue: VecDeque<FrameBuf>,
    max_dpb_size: usize,
    max_long_term_frame_idx: Option<u32>,
    /// Cropping of the pictures in `pics`.
    crop: CropRect,
    // POC type 0 state
    prev_poc_msb: i32,
    prev_poc_lsb: u32,
    /// `frame_num` of the last reference picture (`PrevRefFrameNum`).
    prev_ref_frame_num: u32,
    // POC type 1 & 2 state
    prev_frame_num: u32,
    prev_frame_num_offset: i32,
}

impl Dpb {
    /// Create a new empty DPB.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_dpb_size: 16,
            ..Self::default()
        }
    }

    /// Compute POC for the current picture (ITU-T H.264 Clause 8.2.1, types 0, 1, and 2).
    pub fn compute_poc(&mut self, sps: &Sps, sh: &SliceHeader) -> i32 {
        if sh.is_idr {
            self.prev_poc_msb = 0;
            self.prev_poc_lsb = 0;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
        }

        match sps.pic_order_cnt_type {
            0 => {
                let max_lsb = sps.max_pic_order_cnt_lsb() as i32;
                let half = max_lsb / 2;
                let lsb = sh.pic_order_cnt_lsb as i32;
                let prev_lsb = self.prev_poc_lsb as i32;
                let poc_msb = if lsb < prev_lsb && (prev_lsb - lsb) >= half {
                    self.prev_poc_msb + max_lsb
                } else if lsb > prev_lsb && (lsb - prev_lsb) > half {
                    self.prev_poc_msb - max_lsb
                } else {
                    self.prev_poc_msb
                };
                if sh.nal_ref_idc != 0 {
                    self.prev_poc_msb = poc_msb;
                    self.prev_poc_lsb = sh.pic_order_cnt_lsb;
                }
                poc_msb + lsb
            }
            1 => {
                let max_fn = sps.max_frame_num() as i32;
                let fn_offset = if sh.frame_num < self.prev_frame_num {
                    self.prev_frame_num_offset + max_fn
                } else {
                    self.prev_frame_num_offset
                };
                let abs_frame_num = if !sps.offset_for_ref_frame.is_empty() {
                    fn_offset + sh.frame_num as i32
                } else {
                    0
                };
                let abs_frame_num = if sh.nal_ref_idc == 0 && abs_frame_num > 0 {
                    abs_frame_num - 1
                } else {
                    abs_frame_num
                };
                let expected = if abs_frame_num > 0 {
                    let cycle_len = sps.offset_for_ref_frame.len() as i32;
                    let cycle_sum: i32 = sps.offset_for_ref_frame.iter().sum();
                    let poc_cycle_cnt = (abs_frame_num - 1) / cycle_len;
                    let idx_in_cycle = ((abs_frame_num - 1) % cycle_len) as usize;
                    let mut exp = poc_cycle_cnt * cycle_sum;
                    for &off in &sps.offset_for_ref_frame[..=idx_in_cycle] {
                        exp += off;
                    }
                    exp
                } else {
                    0
                };
                let expected = if sh.nal_ref_idc == 0 {
                    expected + sps.offset_for_non_ref_pic
                } else {
                    expected
                };
                self.prev_frame_num = sh.frame_num;
                self.prev_frame_num_offset = fn_offset;
                expected + sh.delta_pic_order_cnt[0]
            }
            _ => {
                // POC type 2.
                let max_fn = sps.max_frame_num() as i32;
                let fn_offset = if sh.frame_num < self.prev_frame_num {
                    self.prev_frame_num_offset + max_fn
                } else {
                    self.prev_frame_num_offset
                };
                let temp_poc = if sh.nal_ref_idc == 0 {
                    2 * (fn_offset + sh.frame_num as i32) - 1
                } else {
                    2 * (fn_offset + sh.frame_num as i32)
                };
                self.prev_frame_num = sh.frame_num;
                self.prev_frame_num_offset = fn_offset;
                temp_poc
            }
        }
    }

    /// Build `RefPicList0` (indices into `self.pics`) for a P or B slice.
    pub fn build_ref_list_l0(&mut self, sps: &Sps, sh: &SliceHeader, cur_poc: i32) -> Vec<usize> {
        self.update_frame_num_wrap(sps, sh.frame_num);
        let mut short_refs: Vec<usize> = self
            .pics
            .iter()
            .enumerate()
            .filter(|(_, p)| p.ref_status == RefStatus::ShortTerm)
            .map(|(i, _)| i)
            .collect();
        let mut long_refs: Vec<usize> = self
            .pics
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p.ref_status, RefStatus::LongTerm(_)))
            .map(|(i, _)| i)
            .collect();

        if sh.slice_type == crate::slice::SliceType::P {
            short_refs.sort_by(|&a, &b| {
                self.pics[b]
                    .frame_num_wrap
                    .cmp(&self.pics[a].frame_num_wrap)
            });
        } else {
            short_refs = self.initial_b_lists(cur_poc).0;
            long_refs.clear();
        }

        long_refs.sort_by_key(|&i| match self.pics[i].ref_status {
            RefStatus::LongTerm(idx) => idx,
            _ => u32::MAX,
        });

        let mut list = short_refs;
        list.extend(long_refs);
        let active = usize::from(sh.num_ref_idx_l0_active);
        self.apply_ref_list_mod(
            &mut list,
            active,
            sps,
            sh.frame_num,
            &sh.ref_pic_list_mod_l0,
        );
        list
    }

    /// Initial `RefPicList0` and `RefPicList1` of a B slice (Clause 8.2.4.2.3).
    fn initial_b_lists(&self, cur_poc: i32) -> (Vec<usize>, Vec<usize>) {
        let marked = |wanted: fn(RefStatus) -> bool| -> Vec<usize> {
            let pics = self.pics.iter().enumerate();
            pics.filter(|(_, p)| wanted(p.ref_status))
                .map(|(i, _)| i)
                .collect()
        };
        let (mut past, mut future): (Vec<usize>, Vec<usize>) =
            marked(|status| status == RefStatus::ShortTerm)
                .into_iter()
                .partition(|&i| self.pics[i].poc <= cur_poc);
        past.sort_by_key(|&i| std::cmp::Reverse(self.pics[i].poc));
        future.sort_by_key(|&i| self.pics[i].poc);
        let mut long = marked(|status| matches!(status, RefStatus::LongTerm(_)));
        long.sort_by_key(|&i| match self.pics[i].ref_status {
            RefStatus::LongTerm(idx) => idx,
            _ => u32::MAX,
        });
        let l0: Vec<usize> = [&past[..], &future, &long].concat();
        let mut l1: Vec<usize> = [&future[..], &past, &long].concat();
        if l1.len() > 1 && l1 == l0 {
            l1.swap(0, 1);
        }
        (l0, l1)
    }

    /// Build `RefPicList1` (indices into `self.pics`) for a B slice.
    pub fn build_ref_list_l1(&mut self, sps: &Sps, sh: &SliceHeader, cur_poc: i32) -> Vec<usize> {
        self.update_frame_num_wrap(sps, sh.frame_num);
        let mut list = self.initial_b_lists(cur_poc).1;
        let active = usize::from(sh.num_ref_idx_l1_active);
        self.apply_ref_list_mod(
            &mut list,
            active,
            sps,
            sh.frame_num,
            &sh.ref_pic_list_mod_l1,
        );
        list
    }

    /// Access a picture in the DPB by index.
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&DpbPicture> {
        self.pics.get(idx)
    }

    /// Insert a newly decoded picture, run reference marking (sliding window or MMCO),
    /// and bump any pictures ready for display output.
    pub fn insert_picture(
        &mut self,
        sps: &Sps,
        sh: &SliceHeader,
        mut pic: DpbPicture,
    ) -> Result<()> {
        let max_refs = usize::from(sps.max_num_ref_frames).max(1);
        self.max_dpb_size = sps
            .vui
            .as_ref()
            .and_then(|v| v.bitstream_restriction)
            .map_or(max_dpb_frames(sps).max(max_refs), |(_, buf)| {
                (buf as usize).clamp(max_refs, 16)
            });

        if sh.is_idr {
            if !sh.no_output_of_prior_pics_flag {
                self.flush_to_output();
            } else {
                self.pics.clear();
            }
            self.max_long_term_frame_idx = if sh.long_term_reference_flag {
                Some(0)
            } else {
                None
            };
            pic.ref_status = if sh.nal_ref_idc == 0 {
                RefStatus::Unused
            } else if sh.long_term_reference_flag {
                RefStatus::LongTerm(0)
            } else {
                RefStatus::ShortTerm
            };
        } else if sh.nal_ref_idc != 0 {
            self.update_frame_num_wrap(sps, sh.frame_num);
            if !sh.mmco_ops.is_empty() {
                self.apply_mmco(sps, sh, &mut pic)?;
            } else {
                self.slide_window(max_refs);
                pic.ref_status = RefStatus::ShortTerm;
            }
        } else {
            pic.ref_status = RefStatus::Unused;
        }

        if sh.nal_ref_idc != 0 {
            self.prev_ref_frame_num = pic.frame_num;
        }
        self.crop = sps.crop;
        self.pics.push(pic);
        self.bump_full(sps);
        Ok(())
    }

    /// Insert placeholder references for the frame numbers that the stream skips before `sh`
    /// (Clause 8.2.5.2). Each one repeats the last reference picture and is never shown.
    pub fn fill_frame_num_gap(&mut self, sps: &Sps, sh: &SliceHeader) {
        let max_fn = sps.max_frame_num().max(1);
        let ahead = (sh.frame_num + max_fn - self.prev_ref_frame_num % max_fn) % max_fn;
        if sh.is_idr || !sps.gaps_in_frame_num_allowed || ahead < 2 {
            return;
        }
        let previous = self.prev_ref_frame_num;
        let Some(mut last) = self
            .pics
            .iter()
            .rfind(|p| p.ref_status != RefStatus::Unused && p.frame_num == previous)
            .cloned()
        else {
            return;
        };
        last.needed_for_output = false;
        last.ref_status = RefStatus::ShortTerm;
        let max_refs = usize::from(sps.max_num_ref_frames).max(1);
        // Older placeholders leave the window again, so only the last ones matter.
        let first = ahead.saturating_sub(max_refs as u32).max(1);
        for step in first..ahead {
            let frame_num = (previous + step) % max_fn;
            self.update_frame_num_wrap(sps, frame_num);
            self.slide_window(max_refs);
            let mut placeholder = last.clone();
            placeholder.frame_num = frame_num;
            placeholder.frame_num_wrap = frame_num as i32;
            self.prev_ref_frame_num = frame_num;
            self.pics.push(placeholder);
            self.bump_full(sps);
        }
    }

    /// Release the oldest short-term reference when the reference window is full.
    fn slide_window(&mut self, max_refs: usize) {
        let references = self.pics.iter();
        let count = references
            .filter(|p| p.ref_status != RefStatus::Unused)
            .count();
        if count >= max_refs
            && let Some(oldest) = self
                .pics
                .iter_mut()
                .filter(|p| p.ref_status == RefStatus::ShortTerm)
                .min_by_key(|p| p.frame_num_wrap)
        {
            oldest.ref_status = RefStatus::Unused;
        }
    }

    /// Emit pictures until the buffer and the reorder depth are within their limits.
    fn bump_full(&mut self, sps: &Sps) {
        // Bump oldest-POC pictures whenever DPB exceeds max_dpb_size or reorder depth.
        let max_reorder = sps
            .vui
            .as_ref()
            .and_then(|v| v.bitstream_restriction)
            .map_or(
                if sps.pic_order_cnt_type == 2 {
                    0
                } else {
                    self.max_dpb_size
                },
                |(r, _)| r as usize,
            );
        loop {
            self.pics
                .retain(|p| p.needed_for_output || p.ref_status != RefStatus::Unused);
            let waiting = self.pics.iter().filter(|p| p.needed_for_output).count();
            let full = self.pics.len() > self.max_dpb_size;
            if (waiting <= max_reorder && !full) || !self.bump_one() {
                return;
            }
        }
    }

    /// Pop the next display-order frame, if available.
    pub fn pop_output(&mut self) -> Option<FrameBuf> {
        self.output_queue.pop_front()
    }

    /// Flush all remaining output pictures in ascending POC order.
    pub fn flush_to_output(&mut self) {
        while self.bump_one() {}
        self.pics.clear();
    }

    fn bump_one(&mut self) -> bool {
        let best = self
            .pics
            .iter()
            .enumerate()
            .filter(|(_, p)| p.needed_for_output)
            .min_by_key(|(_, p)| p.poc)
            .map(|(i, _)| i);
        if let Some(idx) = best {
            let p = &mut self.pics[idx];
            p.needed_for_output = false;
            let mut frame = p.frame.clone();
            frame.crop_origin(self.crop.left as usize, self.crop.top as usize);
            self.output_queue.push_back(frame);
            true
        } else {
            false
        }
    }

    fn update_frame_num_wrap(&mut self, sps: &Sps, cur_frame_num: u32) {
        let max_fn = sps.max_frame_num() as i32;
        for pic in &mut self.pics {
            if pic.ref_status == RefStatus::ShortTerm {
                pic.frame_num_wrap = if pic.frame_num > cur_frame_num {
                    pic.frame_num as i32 - max_fn
                } else {
                    pic.frame_num as i32
                };
            }
        }
    }

    fn apply_ref_list_mod(
        &self,
        list: &mut Vec<usize>,
        active: usize,
        sps: &Sps,
        cur_frame_num: u32,
        mods: &[RefPicListMod],
    ) {
        let max_fn = sps.max_frame_num() as i32;
        let mut pic_num_pred = cur_frame_num as i32;
        list.truncate(active);
        for (ref_idx, &cmd) in mods.iter().enumerate() {
            let target = match cmd {
                RefPicListMod::SubShortTerm(diff_m1) => {
                    let mut p = pic_num_pred - (diff_m1 as i32 + 1);
                    if p < 0 {
                        p += max_fn;
                    }
                    pic_num_pred = p;
                    self.pics.iter().position(|pic| {
                        pic.ref_status == RefStatus::ShortTerm
                            && (pic.frame_num_wrap.rem_euclid(max_fn) == p)
                    })
                }
                RefPicListMod::AddShortTerm(diff_m1) => {
                    let mut p = pic_num_pred + (diff_m1 as i32 + 1);
                    if p >= max_fn {
                        p -= max_fn;
                    }
                    pic_num_pred = p;
                    self.pics.iter().position(|pic| {
                        pic.ref_status == RefStatus::ShortTerm
                            && (pic.frame_num_wrap.rem_euclid(max_fn) == p)
                    })
                }
                RefPicListMod::LongTerm(lt_idx) => self
                    .pics
                    .iter()
                    .position(|pic| pic.ref_status == RefStatus::LongTerm(lt_idx)),
            };
            if let Some(dpb_idx) = target {
                // Only later copies leave the list. Earlier ones stay, since an encoder repeats a
                // picture to give it several weights.
                let insert_at = ref_idx.min(list.len());
                list.insert(insert_at, dpb_idx);
                let mut position = 0;
                list.retain(|&entry| {
                    position += 1;
                    position <= insert_at + 1 || entry != dpb_idx
                });
                list.truncate(active);
            }
        }
    }

    fn apply_mmco(&mut self, sps: &Sps, sh: &SliceHeader, cur: &mut DpbPicture) -> Result<()> {
        let max_fn = sps.max_frame_num() as i32;
        let cur_fn = sh.frame_num as i32;
        let mut cur_marked_lt = false;
        for &op in &sh.mmco_ops {
            match op {
                MmcoOp::UnmarkShortTerm { diff_minus1 } => {
                    let target_pn = (cur_fn - (diff_minus1 as i32 + 1)).rem_euclid(max_fn);
                    for p in &mut self.pics {
                        if p.ref_status == RefStatus::ShortTerm
                            && p.frame_num_wrap.rem_euclid(max_fn) == target_pn
                        {
                            p.ref_status = RefStatus::Unused;
                        }
                    }
                }
                MmcoOp::UnmarkLongTerm { long_term_pic_num } => {
                    for p in &mut self.pics {
                        if p.ref_status == RefStatus::LongTerm(long_term_pic_num) {
                            p.ref_status = RefStatus::Unused;
                        }
                    }
                }
                MmcoOp::AssignLongTerm {
                    diff_minus1,
                    long_term_frame_idx,
                } => {
                    for p in &mut self.pics {
                        if p.ref_status == RefStatus::LongTerm(long_term_frame_idx) {
                            p.ref_status = RefStatus::Unused;
                        }
                    }
                    let target_pn = (cur_fn - (diff_minus1 as i32 + 1)).rem_euclid(max_fn);
                    for p in &mut self.pics {
                        if p.ref_status == RefStatus::ShortTerm
                            && p.frame_num_wrap.rem_euclid(max_fn) == target_pn
                        {
                            p.ref_status = RefStatus::LongTerm(long_term_frame_idx);
                        }
                    }
                }
                MmcoOp::SetMaxLongTerm { max_plus1 } => {
                    self.max_long_term_frame_idx = max_plus1.checked_sub(1);
                    for p in &mut self.pics {
                        if let RefStatus::LongTerm(idx) = p.ref_status
                            && self.max_long_term_frame_idx.is_none_or(|m| idx > m)
                        {
                            p.ref_status = RefStatus::Unused;
                        }
                    }
                }
                MmcoOp::ResetAll => {
                    while self.bump_one() {}
                    for p in &mut self.pics {
                        p.ref_status = RefStatus::Unused;
                    }
                    self.max_long_term_frame_idx = None;
                    cur.poc = 0;
                    cur.frame_num = 0;
                    cur.frame_num_wrap = 0;
                    self.prev_poc_msb = 0;
                    self.prev_poc_lsb = 0;
                    self.prev_frame_num = 0;
                    self.prev_frame_num_offset = 0;
                }
                MmcoOp::MarkCurrentLongTerm {
                    long_term_frame_idx,
                } => {
                    if self
                        .max_long_term_frame_idx
                        .is_some_and(|m| long_term_frame_idx > m)
                    {
                        return Err(Error::InvalidValue {
                            field: "long_term_frame_idx",
                            value: i64::from(long_term_frame_idx),
                            reason: "exceeds max_long_term_frame_idx",
                        });
                    }
                    for p in &mut self.pics {
                        if p.ref_status == RefStatus::LongTerm(long_term_frame_idx) {
                            p.ref_status = RefStatus::Unused;
                        }
                    }
                    cur.ref_status = RefStatus::LongTerm(long_term_frame_idx);
                    cur_marked_lt = true;
                }
            }
        }
        if !cur_marked_lt {
            cur.ref_status = RefStatus::ShortTerm;
        }
        Ok(())
    }
}

/// Picture buffer size that the level allows (Table A-1, `MaxDpbFrames`).
fn max_dpb_frames(sps: &Sps) -> usize {
    let max_mbs = match sps.level_idc {
        0..=10 => 396,
        11 if sps.constraint_flags & 0x10 != 0 => 396,
        11 => 900,
        12..=20 => 2376,
        21 => 4752,
        22..=30 => 8100,
        31 => 18_000,
        32 => 20_480,
        40 | 41 => 32_768,
        42 => 34_816,
        50 => 110_400,
        51 | 52 => 184_320,
        _ => 696_320,
    };
    let picture_mbs = sps.width_in_mbs.saturating_mul(sps.height_in_mbs).max(1);
    (max_mbs / picture_mbs).clamp(1, 16) as usize
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use h264r_common::frame::ColorFacts;
    use h264r_common::params::sps::CropRect;
    use h264r_common::params::{ScalingLists, Vui};

    use crate::slice::SliceType;

    fn test_sps(max_refs: u8, vui: Option<Vui>) -> Sps {
        Sps {
            profile_idc: 66,
            constraint_flags: 0xC0,
            level_idc: 20,
            id: 0,
            log2_max_frame_num_minus4: 0, // max_frame_num = 16
            pic_order_cnt_type: 2,
            log2_max_pic_order_cnt_lsb_minus4: 0,
            delta_pic_order_always_zero_flag: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: max_refs,
            gaps_in_frame_num_allowed: false,
            width_in_mbs: 1,
            height_in_mbs: 1,
            direct_8x8_inference_flag: true,
            crop: CropRect::default(),
            scaling_matrix_present: false,
            scaling_lists: ScalingLists::flat(),
            vui,
        }
    }

    fn test_slice(
        slice_type: SliceType,
        frame_num: u32,
        is_idr: bool,
        mmco_ops: Vec<MmcoOp>,
    ) -> SliceHeader {
        SliceHeader {
            first_mb_in_slice: 0,
            slice_type,
            pps_id: 0,
            frame_num,
            is_idr,
            idr_pic_id: 0,
            pic_order_cnt_lsb: 0,
            delta_pic_order_cnt_bottom: 0,
            delta_pic_order_cnt: [0, 0],
            direct_spatial_mv_pred_flag: false,
            num_ref_idx_l0_active: 2,
            num_ref_idx_l1_active: 1,
            ref_pic_list_mod_l0: Vec::new(),
            ref_pic_list_mod_l1: Vec::new(),
            pred_weight_table: None,
            no_output_of_prior_pics_flag: false,
            long_term_reference_flag: false,
            mmco_ops,
            cabac_init_idc: 0,
            slice_qp_y: 26,
            disable_deblocking_filter_idc: 1,
            slice_alpha_c0_offset: 0,
            slice_beta_offset: 0,
            nal_ref_idc: 2,
        }
    }

    fn test_pic(pts: i64, poc: i32, frame_num: u32) -> DpbPicture {
        DpbPicture {
            frame: FrameBuf::new(16, 16, ColorFacts::UNSPECIFIED, pts).unwrap(),
            poc,
            frame_num,
            frame_num_wrap: frame_num as i32,
            ref_status: RefStatus::Unused,
            needed_for_output: true,
            mv_l0: Vec::new(),
            ref_idx_l0: Vec::new(),
            ref_poc_l0: Vec::new(),
            mv_l1: Vec::new(),
            ref_idx_l1: Vec::new(),
            ref_poc_l1: Vec::new(),
        }
    }

    #[test]
    fn mmco_reset_all_flushes_prior_outputs_and_resets_poc_type2() {
        let sps = test_sps(
            2,
            Some(Vui {
                bitstream_restriction: Some((2, 4)),
                ..Vui::default()
            }),
        );
        let mut dpb = Dpb::new();

        let sh0 = test_slice(SliceType::I, 0, true, Vec::new());
        let poc0 = dpb.compute_poc(&sps, &sh0);
        dpb.insert_picture(&sps, &sh0, test_pic(0, poc0, 0))
            .unwrap();

        let sh1 = test_slice(SliceType::P, 5, false, Vec::new());
        let poc1 = dpb.compute_poc(&sps, &sh1);
        dpb.insert_picture(&sps, &sh1, test_pic(1, poc1, 5))
            .unwrap();
        assert!(dpb.pop_output().is_none());

        // MMCO 5 (ResetAll) must flush prior outputs before cur and reset POC type 2 state.
        let sh2 = test_slice(SliceType::P, 6, false, vec![MmcoOp::ResetAll]);
        let poc2 = dpb.compute_poc(&sps, &sh2);
        dpb.insert_picture(&sps, &sh2, test_pic(2, poc2, 6))
            .unwrap();

        assert_eq!(dpb.pop_output().unwrap().pts, 0);
        assert_eq!(dpb.pop_output().unwrap().pts, 1);
        assert!(dpb.pop_output().is_none());

        // Next picture with frame_num=1 must compute POC=2 (not wrapped +32 from prev_frame_num=6).
        let sh3 = test_slice(SliceType::P, 1, false, Vec::new());
        assert_eq!(dpb.compute_poc(&sps, &sh3), 2);

        dpb.flush_to_output();
        assert_eq!(dpb.pop_output().unwrap().pts, 2);
    }

    #[test]
    fn non_idr_i_slice_frame_num_wrap_evicts_oldest_short_term_ref() {
        let sps = test_sps(2, None);
        let mut dpb = Dpb::new();

        let sh0 = test_slice(SliceType::I, 0, true, Vec::new());
        let poc0 = dpb.compute_poc(&sps, &sh0);
        dpb.insert_picture(&sps, &sh0, test_pic(0, poc0, 0))
            .unwrap();

        let sh14 = test_slice(SliceType::P, 14, false, Vec::new());
        let poc14 = dpb.compute_poc(&sps, &sh14);
        dpb.insert_picture(&sps, &sh14, test_pic(14, poc14, 14))
            .unwrap();

        let sh15 = test_slice(SliceType::P, 15, false, Vec::new());
        let poc15 = dpb.compute_poc(&sps, &sh15);
        dpb.insert_picture(&sps, &sh15, test_pic(15, poc15, 15))
            .unwrap();

        // Non-IDR I slices wrap frame_num to 0 then 1 without calling build_ref_list_l0.
        // Without update_frame_num_wrap in insert_picture, fn=15 retains stale wrap=15 > 0
        // and fn=0 (pts=16) would be evicted at fn=1 instead of fn=15 (pts=15).
        let sh_wrap0 = test_slice(SliceType::I, 0, false, Vec::new());
        let poc_wrap0 = dpb.compute_poc(&sps, &sh_wrap0);
        dpb.insert_picture(&sps, &sh_wrap0, test_pic(16, poc_wrap0, 0))
            .unwrap();

        let sh_wrap1 = test_slice(SliceType::I, 1, false, Vec::new());
        let poc_wrap1 = dpb.compute_poc(&sps, &sh_wrap1);
        dpb.insert_picture(&sps, &sh_wrap1, test_pic(17, poc_wrap1, 1))
            .unwrap();

        let sh_next = test_slice(SliceType::P, 2, false, Vec::new());
        let poc_next = dpb.compute_poc(&sps, &sh_next);
        let l0 = dpb.build_ref_list_l0(&sps, &sh_next, poc_next);
        let ref_pts: Vec<i64> = l0
            .iter()
            .map(|&idx| dpb.get(idx).unwrap().frame.pts)
            .collect();
        assert_eq!(ref_pts, vec![17, 16]);
    }
}
