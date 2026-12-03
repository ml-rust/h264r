//! Deterministic bitstream mutation safety tests for the `h264r` decoder.

#![cfg(all(feature = "decoder", feature = "encoder"))]
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use h264r::{AvccConfig, Config, Decoder, Encoder, FrameView, Profile, RateControl};
use h264r_common::nal::annexb::split_annexb;
use h264r_common::nal::{NalUnit, NalUnitType};
use h264r_common::params::Sps;

const MAX_TEST_MBS: u64 = 4096;
const SEED: u64 = 0x9E37_79B9_7F4A_7C15_u64;

fn make_gradient_i420(w: usize, h: usize, phase: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; w * h];
    for r in 0..h {
        for c in 0..w {
            y[r * w + c] = ((r * 3 + c * 5 + usize::from(phase) * 7) % 220 + 16) as u8;
        }
    }
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for r in 0..ch {
        for c in 0..cw {
            u[r * cw + c] = ((r * 2 + c * 3 + usize::from(phase)) % 180 + 40) as u8;
            v[r * cw + c] =
                ((200usize.saturating_sub(r * 2 + c * 2) + usize::from(phase)) % 180 + 40) as u8;
        }
    }
    (y, u, v)
}

fn encode_sample(profile: Profile, annexb: bool) -> (Option<Vec<u8>>, Vec<u8>, usize) {
    let w = 48usize;
    let h = 32usize;
    let mut cfg = Config::new(w as u32, h as u32);
    cfg.profile = profile;
    cfg.rate_control = RateControl::Cqp(22);
    cfg.gop_length = 4;
    cfg.annexb = annexb;

    let mut enc = Encoder::new(cfg).unwrap();
    let avcc = if annexb {
        None
    } else {
        Some(enc.config_record().unwrap())
    };

    let mut stream = Vec::new();
    let mut first_slice_offset = 0usize;
    for f in 0..3u8 {
        let (y, u, v) = make_gradient_i420(w, h, f);
        let view = FrameView::I420 {
            width: w as u32,
            height: h as u32,
            y: &y,
            y_stride: w,
            u: &u,
            u_stride: w / 2,
            v: &v,
            v_stride: w / 2,
        };
        enc.send(view, i64::from(f)).unwrap();
        let pkt = enc.receive().unwrap();
        if f == 0 {
            first_slice_offset = if annexb {
                find_third_start_code_payload(&pkt.data)
            } else {
                4
            };
        }
        stream.extend_from_slice(&pkt.data);
    }
    (avcc, stream, first_slice_offset)
}

fn find_third_start_code_payload(annexb: &[u8]) -> usize {
    let mut count = 0usize;
    let mut i = 0usize;
    while i + 3 < annexb.len() {
        if annexb[i] == 0 && annexb[i + 1] == 0 && annexb[i + 2] == 0 && annexb[i + 3] == 1 {
            count += 1;
            if count == 3 {
                return (i + 5).min(annexb.len());
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    0
}

fn sps_exceeds_mb_limit(raw_nal: &[u8]) -> bool {
    let Ok(nal) = NalUnit::parse(raw_nal) else {
        return false;
    };
    if nal.header.nal_unit_type != NalUnitType::Sps {
        return false;
    }
    let Ok(sps) = Sps::parse(&nal.rbsp) else {
        return false;
    };
    u64::from(sps.width_in_mbs).saturating_mul(u64::from(sps.height_in_mbs)) > MAX_TEST_MBS
}

fn run_annexb(stream: &[u8]) -> usize {
    if split_annexb(stream).into_iter().any(sps_exceeds_mb_limit) {
        return 0;
    }
    let mut dec = Decoder::new();
    let _ = dec.send(stream);
    dec.flush();
    while dec.receive().is_some() {}
    1
}

fn run_avcc(avcc: &[u8], stream: &[u8]) -> usize {
    if AvccConfig::parse(avcc).is_ok_and(|cfg| cfg.sps_nals.iter().any(|s| sps_exceeds_mb_limit(s)))
    {
        return 0;
    }
    if let Ok(mut dec) = Decoder::from_avcc(avcc) {
        let _ = dec.send(stream);
        dec.flush();
        while dec.receive().is_some() {}
    }
    1
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn truncation_offsets(len: usize) -> Vec<usize> {
    let mut offsets = Vec::new();
    let step = (len / 64).max(1);
    for off in (0..len).step_by(step) {
        offsets.push(off);
    }
    for off in len.saturating_sub(16)..len {
        offsets.push(off);
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

fn exercise_stream_mutations<F>(base: &[u8], payload_start: usize, mut run: F) -> usize
where
    F: FnMut(&[u8]) -> usize,
{
    let mut cases = 0usize;
    let start = payload_start.min(base.len());
    let slice_len = base.len().saturating_sub(start);

    // 1. Truncations across the whole stream.
    for len in truncation_offsets(base.len()) {
        cases += run(&base[..len]);
    }

    if slice_len == 0 {
        return cases;
    }

    let mut mutated = base.to_vec();

    // 2. Single-bit flips across slice payload bytes.
    let flip_step = (slice_len / 64).max(1);
    for pos in (start..base.len()).step_by(flip_step) {
        let orig = base[pos];
        for bit in 0..8u8 {
            mutated[pos] = orig ^ (1u8 << bit);
            cases += run(&mutated);
        }
        mutated[pos] = orig;
    }

    // 3. Zero-fills and 0xFF bursts of lengths 1, 4, 16, 64.
    let anchor_offsets = [
        start,
        start + slice_len / 3,
        start + (slice_len * 2) / 3,
        base.len().saturating_sub(1),
    ];
    for burst_len in [1usize, 4, 16, 64] {
        for &pos in &anchor_offsets {
            let end = pos.saturating_add(burst_len).min(base.len());
            for fill in [0x00u8, 0xFFu8] {
                mutated[pos..end].fill(fill);
                cases += run(&mutated);
                mutated[pos..end].copy_from_slice(&base[pos..end]);
            }
        }
    }

    // 4. 256 fixed-seed xorshift64 mutations over slice payload bytes.
    let mut rng = SEED;
    for _ in 0..256 {
        mutated.copy_from_slice(base);
        let edits = ((xorshift64(&mut rng) % 4) + 1) as usize;
        for _ in 0..edits {
            let off = start + (xorshift64(&mut rng) as usize % slice_len);
            let op = xorshift64(&mut rng) % 3;
            let val = (xorshift64(&mut rng) & 0xFF) as u8;
            match op {
                0 => mutated[off] ^= val.max(1),
                1 => mutated[off] = val,
                _ => mutated[off] = mutated[off].wrapping_add(val),
            }
        }
        cases += run(&mutated);
    }

    cases
}

fn exercise_avcc_header_mutations(avcc: &[u8], stream: &[u8]) -> usize {
    let mut cases = 0usize;
    for len in 0..=avcc.len() {
        cases += run_avcc(&avcc[..len], stream);
    }
    let mut mutated = avcc.to_vec();
    for pos in 0..avcc.len() {
        let orig = avcc[pos];
        for bit in 0..8u8 {
            mutated[pos] = orig ^ (1u8 << bit);
            cases += run_avcc(&mutated, stream);
        }
        mutated[pos] = orig;
    }
    for burst_len in [1usize, 4, 16] {
        for pos in [0usize, 4, 6].into_iter().filter(|&p| p < avcc.len()) {
            let end = pos.saturating_add(burst_len).min(avcc.len());
            for fill in [0x00u8, 0xFFu8] {
                mutated[pos..end].fill(fill);
                cases += run_avcc(&mutated, stream);
                mutated[pos..end].copy_from_slice(&avcc[pos..end]);
            }
        }
    }
    cases
}

#[test]
fn mutated_bitstreams_never_panic() {
    let (_, high_annexb, high_start) = encode_sample(Profile::High, true);
    let high_cases = exercise_stream_mutations(&high_annexb, high_start, run_annexb);
    assert!(
        high_cases > 500,
        "expected >500 High Annex B mutation cases"
    );

    let (_, cb_annexb, cb_start) = encode_sample(Profile::ConstrainedBaseline, true);
    let cb_cases = exercise_stream_mutations(&cb_annexb, cb_start, run_annexb);
    assert!(
        cb_cases > 500,
        "expected >500 Baseline Annex B mutation cases"
    );

    let (avcc_opt, avcc_stream, avcc_start) = encode_sample(Profile::High, false);
    let avcc = avcc_opt.unwrap();
    let avcc_stream_cases =
        exercise_stream_mutations(&avcc_stream, avcc_start, |s| run_avcc(&avcc, s));
    let avcc_hdr_cases = exercise_avcc_header_mutations(&avcc, &avcc_stream);
    assert!(
        avcc_stream_cases > 500 && avcc_hdr_cases > 100,
        "expected >500 avcC stream and >100 avcC header cases"
    );
}
