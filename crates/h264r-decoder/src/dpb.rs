//! Decoded Picture Buffer (DPB), POC calculation (types 0, 1, 2), reference list construction, and MMCO.

use std::collections::VecDeque;

use h264r_common::error::{Error, Result};
use h264r_common::frame::FrameBuf;
use h264r_common::params::Sps;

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
    // POC type 0 state
    prev_poc_msb: i32,
    prev_poc_lsb: u32,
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
            return 0;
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
            // B-slice L0: POC <= cur_poc descending, then POC > cur_poc ascending.
            let mut past: Vec<usize> = short_refs
                .iter()
                .copied()
                .filter(|&i| self.pics[i].poc <= cur_poc)
                .collect();
            let mut future: Vec<usize> = short_refs
                .iter()
                .copied()
                .filter(|&i| self.pics[i].poc > cur_poc)
                .collect();
            past.sort_by(|&a, &b| self.pics[b].poc.cmp(&self.pics[a].poc));
            future.sort_by(|&a, &b| self.pics[a].poc.cmp(&self.pics[b].poc));
            short_refs = past;
            short_refs.extend(future);
        }

        long_refs.sort_by_key(|&i| match self.pics[i].ref_status {
            RefStatus::LongTerm(idx) => idx,
            _ => u32::MAX,
        });

        let mut list = short_refs;
        list.extend(long_refs);
        self.apply_ref_list_mod(&mut list, sps, sh.frame_num, &sh.ref_pic_list_mod_l0);
        list.truncate(usize::from(sh.num_ref_idx_l0_active));
        list
    }

    /// Build `RefPicList1` (indices into `self.pics`) for a B slice.
    pub fn build_ref_list_l1(
        &mut self,
        sps: &Sps,
        sh: &SliceHeader,
        cur_poc: i32,
        l0: &[usize],
    ) -> Vec<usize> {
        self.update_frame_num_wrap(sps, sh.frame_num);
        let short_refs: Vec<usize> = self
            .pics
            .iter()
            .enumerate()
            .filter(|(_, p)| p.ref_status == RefStatus::ShortTerm)
            .map(|(i, _)| i)
            .collect();
        let mut future: Vec<usize> = short_refs
            .iter()
            .copied()
            .filter(|&i| self.pics[i].poc > cur_poc)
            .collect();
        let mut past: Vec<usize> = short_refs
            .iter()
            .copied()
            .filter(|&i| self.pics[i].poc <= cur_poc)
            .collect();
        future.sort_by(|&a, &b| self.pics[a].poc.cmp(&self.pics[b].poc));
        past.sort_by(|&a, &b| self.pics[b].poc.cmp(&self.pics[a].poc));

        let mut long_refs: Vec<usize> = self
            .pics
            .iter()
            .enumerate()
            .filter(|(_, p)| matches!(p.ref_status, RefStatus::LongTerm(_)))
            .map(|(i, _)| i)
            .collect();
        long_refs.sort_by_key(|&i| match self.pics[i].ref_status {
            RefStatus::LongTerm(idx) => idx,
            _ => u32::MAX,
        });

        let mut list = future;
        list.extend(past);
        list.extend(long_refs);

        if list.len() > 1 && list == l0 {
            list.swap(0, 1);
        }
        self.apply_ref_list_mod(&mut list, sps, sh.frame_num, &sh.ref_pic_list_mod_l1);
        list.truncate(usize::from(sh.num_ref_idx_l1_active));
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
            .map_or(max_refs.max(4), |(_, buf)| {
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
            if !sh.mmco_ops.is_empty() {
                self.apply_mmco(sps, sh, &mut pic)?;
            } else {
                // Sliding window: evict oldest short-term reference if at capacity.
                let ref_count = self
                    .pics
                    .iter()
                    .filter(|p| p.ref_status != RefStatus::Unused)
                    .count();
                if ref_count >= max_refs
                    && let Some(oldest) = self
                        .pics
                        .iter_mut()
                        .filter(|p| p.ref_status == RefStatus::ShortTerm)
                        .min_by_key(|p| p.frame_num_wrap)
                {
                    oldest.ref_status = RefStatus::Unused;
                }
                pic.ref_status = RefStatus::ShortTerm;
            }
        } else {
            pic.ref_status = RefStatus::Unused;
        }

        self.pics.push(pic);

        // Bump oldest-POC pictures whenever DPB exceeds max_dpb_size or reorder depth.
        let max_reorder = sps
            .vui
            .as_ref()
            .and_then(|v| v.bitstream_restriction)
            .map_or(if sps.pic_order_cnt_type == 2 { 0 } else { 4 }, |(r, _)| {
                r as usize
            });
        while self.pics.iter().filter(|p| p.needed_for_output).count() > max_reorder
            || self.pics.len() > self.max_dpb_size
        {
            if !self.bump_one() {
                break;
            }
        }

        self.pics
            .retain(|p| p.needed_for_output || p.ref_status != RefStatus::Unused);
        Ok(())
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
            self.output_queue.push_back(p.frame.clone());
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
        sps: &Sps,
        cur_frame_num: u32,
        mods: &[RefPicListMod],
    ) {
        let max_fn = sps.max_frame_num() as i32;
        let mut pic_num_pred = cur_frame_num as i32;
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
                if let Some(existing) = list.iter().position(|&x| x == dpb_idx) {
                    list.remove(existing);
                }
                let insert_at = ref_idx.min(list.len());
                list.insert(insert_at, dpb_idx);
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
                    for p in &mut self.pics {
                        p.ref_status = RefStatus::Unused;
                    }
                    self.max_long_term_frame_idx = None;
                    cur.poc = 0;
                    self.prev_poc_msb = 0;
                    self.prev_poc_lsb = 0;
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
