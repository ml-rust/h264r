//! End-to-end round-trip, determinism, rate-control, and avcC integration tests.

#![cfg(all(feature = "decoder", feature = "encoder"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use h264r::{AvccConfig, ColorFacts, Config, Decoder, Encoder, FrameView, Profile, RateControl};
use h264r_common::nal::NalUnit;
use h264r_common::params::Pps;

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

#[test]
fn roundtrip_matches_encoder_recon_across_qps_and_profiles() {
    for profile in [Profile::High, Profile::Main, Profile::ConstrainedBaseline] {
        for qp in [0u8, 12, 23, 36, 51] {
            let w = 48usize;
            let h = 32usize;
            let mut cfg = Config::new(w as u32, h as u32);
            cfg.profile = profile;
            cfg.rate_control = RateControl::Cqp(qp);
            cfg.gop_length = 4;

            let mut enc = Encoder::new(cfg).unwrap();
            let mut dec = Decoder::new();

            let mut recons = Vec::new();
            for f in 0..4u8 {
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
                recons.push(enc.last_reconstructed_frame().unwrap().clone());
                let pkt = enc.receive().unwrap();
                assert_eq!(pkt.is_keyframe, f == 0);
                dec.send(&pkt.data).unwrap();
            }
            dec.flush();

            let mut decoded = Vec::new();
            while let Some(frame) = dec.receive() {
                decoded.push(frame);
            }
            assert_eq!(decoded.len(), 4);
            for (idx, (dec_f, enc_r)) in decoded.iter().zip(recons.iter()).enumerate() {
                assert_eq!(
                    dec_f.to_i420_bytes(),
                    enc_r.to_i420_bytes(),
                    "pixel mismatch at frame {idx} profile={profile:?} qp={qp}"
                );
                assert_eq!(dec_f.color, ColorFacts::BT709);
            }
        }
    }
}

#[test]
fn roundtrip_odd_size_nv12_and_avcc() {
    let w = 50usize;
    let h = 34usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let (y, u, v) = make_gradient_i420(w, h, 3);
    let mut uv = Vec::with_capacity(cw * ch * 2);
    for i in 0..(cw * ch) {
        uv.push(u[i]);
        uv.push(v[i]);
    }

    let mut cfg = Config::new(w as u32, h as u32);
    cfg.annexb = false;
    cfg.rate_control = RateControl::Crf(24.0);
    let mut enc = Encoder::new(cfg).unwrap();
    let avcc = enc.config_record().unwrap();

    let view = FrameView::Nv12 {
        width: w as u32,
        height: h as u32,
        y: &y,
        y_stride: w,
        uv: &uv,
        uv_stride: cw * 2,
    };
    enc.send(view, 100).unwrap();
    let recon = enc.last_reconstructed_frame().unwrap().clone();
    let pkt = enc.receive().unwrap();

    let mut dec = Decoder::from_avcc(&avcc).unwrap();
    dec.send(&pkt.data).unwrap();
    dec.flush();
    let out = dec.receive().unwrap();
    assert_eq!(out.width, w as u32);
    assert_eq!(out.height, h as u32);
    assert_eq!(out.to_i420_bytes(), recon.to_i420_bytes());
}

#[test]
fn determinism_and_forced_keyframe_and_abr() {
    let w = 64usize;
    let h = 48usize;
    let encode_with_threads = |threads: usize| -> Vec<Vec<u8>> {
        let mut cfg = Config::new(w as u32, h as u32);
        cfg.threads = threads;
        cfg.rate_control = RateControl::Abr { bitrate_kbps: 200 };
        cfg.gop_length = 30;
        let mut enc = Encoder::new(cfg).unwrap();
        let mut out = Vec::new();
        for f in 0..5u8 {
            if f == 3 {
                enc.request_keyframe();
            }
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
            assert_eq!(pkt.is_keyframe, f == 0 || f == 3);
            out.push(pkt.data);
        }
        out
    };

    let run1 = encode_with_threads(1);
    let run4 = encode_with_threads(4);
    assert_eq!(run1, run4, "output bytes must not depend on thread count");
}

#[test]
fn cabac_profile_pps_flag_and_pskip_roundtrip() {
    for (profile, expect_cabac) in [
        (Profile::High, true),
        (Profile::Main, true),
        (Profile::ConstrainedBaseline, false),
    ] {
        let w = 48usize;
        let h = 32usize;
        let mut cfg = Config::new(w as u32, h as u32);
        cfg.profile = profile;
        cfg.rate_control = RateControl::Cqp(22);
        cfg.gop_length = 4;

        let mut enc = Encoder::new(cfg).unwrap();
        let avcc = AvccConfig::parse(&enc.config_record().unwrap()).unwrap();
        let pps_nal = NalUnit::parse(&avcc.pps_nals[0]).unwrap();
        let pps = Pps::parse(&pps_nal.rbsp, None).unwrap();
        assert_eq!(pps.entropy_coding_mode_flag, expect_cabac);

        let mut dec = Decoder::new();
        let mut recons = Vec::new();
        for f in 0..4u8 {
            // Frame 1 repeats phase 0 to trigger P_Skip; phases 2 and 3 trigger P_L0_16x16.
            let phase = if f <= 1 { 0 } else { f };
            let (y, u, v) = make_gradient_i420(w, h, phase);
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
            recons.push(enc.last_reconstructed_frame().unwrap().clone());
            let pkt = enc.receive().unwrap();
            dec.send(&pkt.data).unwrap();
        }
        dec.flush();

        let mut decoded = Vec::new();
        while let Some(frame) = dec.receive() {
            decoded.push(frame);
        }
        assert_eq!(decoded.len(), 4);
        for (idx, (dec_f, enc_r)) in decoded.iter().zip(recons.iter()).enumerate() {
            assert_eq!(
                dec_f.to_i420_bytes(),
                enc_r.to_i420_bytes(),
                "CABAC/CAVLC skip roundtrip mismatch at frame {idx} profile={profile:?}"
            );
        }
    }
}
