//! End-to-end round-trip, determinism, rate-control, and avcC integration tests.

#![cfg(all(feature = "decoder", feature = "encoder"))]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use h264r::{
    AvccConfig, ColorFacts, Config, Decoder, Encoder, Error, FrameView, Preset, Profile,
    RateControl,
};
use h264r_common::bits::BitReader;
use h264r_common::nal::NalUnit;
use h264r_common::nal::annexb::split_annexb;
use h264r_common::params::{Pps, Sps};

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

fn make_textured_i420(w: usize, h: usize, phase: u8, mixed: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; w * h];
    for r in 0..h {
        for c in 0..w {
            let mb_x = c / 16;
            let mb_y = r / 16;
            if mixed && (mb_x + mb_y) % 2 == 1 {
                y[r * w + c] = 128;
            } else {
                let d = (r + c + usize::from(phase) * 3) % 12;
                let v = if d < 6 {
                    20 + d * 38
                } else {
                    20 + (11 - d) * 38
                };
                y[r * w + c] = v as u8;
            }
        }
    }
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    for r in 0..ch {
        for c in 0..cw {
            u[r * cw + c] = ((r * 5 + c * 7 + usize::from(phase) * 11) % 160 + 48) as u8;
            v[r * cw + c] = ((210usize.saturating_sub(r * 4 + c * 6) + usize::from(phase) * 9)
                % 160
                + 48) as u8;
        }
    }
    (y, u, v)
}

fn parse_cavlc_idr_first_mb_type(annexb_pkt: &[u8]) -> u32 {
    let nals = split_annexb(annexb_pkt);
    let idr = NalUnit::parse(nals[2]).unwrap();
    let mut r = BitReader::new(&idr.rbsp);
    let _ = r.read_ue("first_mb_in_slice").unwrap();
    let _ = r.read_ue("slice_type").unwrap();
    let _ = r.read_ue("pps_id").unwrap();
    let _ = r.read_bits(4, "frame_num").unwrap();
    let _ = r.read_ue("idr_pic_id").unwrap();
    let _ = r.read_bits(6, "pic_order_cnt_lsb").unwrap();
    let _ = r.read_bit("no_output_of_prior_pics_flag").unwrap();
    let _ = r.read_bit("long_term_reference_flag").unwrap();
    let _ = r.read_se("slice_qp_delta").unwrap();
    let _ = r.read_ue("disable_deblocking_filter_idc").unwrap();
    let _ = r.read_se("slice_alpha_c0_offset_div2").unwrap();
    let _ = r.read_se("slice_beta_offset_div2").unwrap();
    r.read_ue("mb_type").unwrap()
}

#[test]
fn intra_4x4_roundtrip_across_profiles_and_qps() {
    for mixed in [false, true] {
        for profile in [Profile::High, Profile::Main, Profile::ConstrainedBaseline] {
            for qp in [0u8, 18, 32] {
                let w = 64usize;
                let h = 48usize;
                let mut cfg = Config::new(w as u32, h as u32);
                cfg.profile = profile;
                cfg.rate_control = RateControl::Cqp(qp);
                cfg.gop_length = 4;

                let mut enc = Encoder::new(cfg).unwrap();
                let mut dec = Decoder::new();
                let mut recons = Vec::new();

                for f in 0..3u8 {
                    let (y, u, v) = make_textured_i420(w, h, f, mixed);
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
                    if f == 0 && profile == Profile::ConstrainedBaseline {
                        assert_eq!(
                            parse_cavlc_idr_first_mb_type(&pkt.data),
                            0,
                            "expected Intra_4x4 (mb_type=0) for textured MB 0 at qp={qp}"
                        );
                    }
                    dec.send(&pkt.data).unwrap();
                }
                dec.flush();

                let mut decoded = Vec::new();
                while let Some(frame) = dec.receive() {
                    decoded.push(frame);
                }
                assert_eq!(decoded.len(), 3);
                for (idx, (dec_f, enc_r)) in decoded.iter().zip(recons.iter()).enumerate() {
                    assert_eq!(
                        dec_f.to_i420_bytes(),
                        enc_r.to_i420_bytes(),
                        "Intra_4x4 roundtrip mismatch at frame {idx} mixed={mixed} profile={profile:?} qp={qp}"
                    );
                }
            }
        }
    }
}

#[test]
fn intra_8x8_high_profile_roundtrip() {
    let w = 64usize;
    let h = 48usize;
    for pattern in 0..3u8 {
        for qp in [0u8, 18, 28, 38] {
            let mut cfg = Config::new(w as u32, h as u32);
            cfg.profile = Profile::High;
            cfg.rate_control = RateControl::Cqp(qp);
            cfg.gop_length = 4;

            let mut enc = Encoder::new(cfg).unwrap();
            let avcc = AvccConfig::parse(&enc.config_record().unwrap()).unwrap();
            let pps_nal = NalUnit::parse(&avcc.pps_nals[0]).unwrap();
            let pps = Pps::parse(&pps_nal.rbsp, None).unwrap();
            assert!(
                pps.transform_8x8_mode_flag,
                "High profile must enable transform_8x8_mode_flag"
            );

            let mut dec = Decoder::new();
            let mut recons = Vec::new();
            for f in 0..3u8 {
                let (y, u, v) = match pattern {
                    0 => make_gradient_i420(w, h, f),
                    1 => make_textured_i420(w, h, f, true),
                    _ => make_textured_i420(w, h, f, false),
                };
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
            assert_eq!(decoded.len(), 3);
            for (idx, (dec_f, enc_r)) in decoded.iter().zip(recons.iter()).enumerate() {
                assert_eq!(
                    dec_f.to_i420_bytes(),
                    enc_r.to_i420_bytes(),
                    "Intra_8x8 High profile roundtrip mismatch at frame {idx} pattern={pattern} qp={qp}"
                );
            }
        }
    }
}

#[test]
fn b_frame_lookahead_roundtrip_and_determinism() {
    for bad_profile in [Profile::Baseline, Profile::ConstrainedBaseline] {
        let mut bad = Config::new(48, 32);
        bad.profile = bad_profile;
        bad.b_frames = 1;
        assert!(matches!(
            Encoder::new(bad).unwrap_err(),
            Error::InvalidValue {
                field: "b_frames",
                ..
            }
        ));
    }
    let mut too_many = Config::new(48, 32);
    too_many.b_frames = 16;
    assert!(matches!(
        Encoder::new(too_many).unwrap_err(),
        Error::InvalidValue {
            field: "b_frames",
            value: 16,
            ..
        }
    ));

    for profile in [Profile::High, Profile::Main] {
        for (w, h) in [(48usize, 32usize), (50usize, 34usize)] {
            let cw = w.div_ceil(2);
            let run_encode = |threads: usize| -> (Vec<_>, Vec<_>) {
                let mut cfg = Config::new(w as u32, h as u32);
                cfg.profile = profile;
                cfg.b_frames = 2;
                cfg.num_refs = 2;
                cfg.gop_length = 8;
                cfg.rate_control = RateControl::Cqp(22);
                cfg.threads = threads;
                cfg.keep_reconstructed = true;

                let mut enc = Encoder::new(cfg).unwrap();
                for f in 0..8u8 {
                    let phase = if f <= 1 { 0 } else { f };
                    let (y, u, v) = make_textured_i420(w, h, phase, true);
                    let view = FrameView::I420 {
                        width: w as u32,
                        height: h as u32,
                        y: &y,
                        y_stride: w,
                        u: &u,
                        u_stride: cw,
                        v: &v,
                        v_stride: cw,
                    };
                    enc.send(view, i64::from(f)).unwrap();
                }
                enc.flush().unwrap();

                let mut pkts = Vec::new();
                while let Some(pkt) = enc.receive() {
                    pkts.push(pkt);
                }
                let recons = enc
                    .last_reconstructed_frames()
                    .into_iter()
                    .cloned()
                    .collect::<Vec<_>>();
                (pkts, recons)
            };

            let (pkts1, recons1) = run_encode(1);
            let (pkts4, _) = run_encode(4);
            assert_eq!(
                pkts1, pkts4,
                "B-frame output must be invariant to thread count for {profile:?} {w}x{h}"
            );
            assert_eq!(pkts1.len(), 8);
            assert_eq!(recons1.len(), 8);

            let pts_order: Vec<i64> = pkts1.iter().map(|p| p.pts).collect();
            assert_eq!(pts_order, vec![0, 3, 1, 2, 6, 4, 5, 7]);
            assert!(pkts1[0].is_keyframe);
            assert!(pkts1[1..].iter().all(|p| !p.is_keyframe));
            for &(idx, expected_ref_idc) in &[
                (1usize, 2u8),
                (2, 0),
                (3, 0),
                (4, 2),
                (5, 0),
                (6, 0),
                (7, 2),
            ] {
                let nals = split_annexb(&pkts1[idx].data);
                let nal = NalUnit::parse(nals[0]).unwrap();
                assert_eq!(nal.header.nal_ref_idc, expected_ref_idc);
            }
            for pkt in &pkts1 {
                assert!(pkt.dts <= pkt.pts, "dts={} > pts={}", pkt.dts, pkt.pts);
            }
            for pair in pkts1.windows(2) {
                assert!(
                    pair[0].dts < pair[1].dts,
                    "non-monotonic dts: {} >= {}",
                    pair[0].dts,
                    pair[1].dts
                );
            }

            let mut dec = Decoder::new();
            for pkt in &pkts1 {
                dec.send(&pkt.data).unwrap();
            }
            dec.flush();

            let mut decoded = Vec::new();
            while let Some(frame) = dec.receive() {
                decoded.push(frame);
            }
            assert_eq!(decoded.len(), 8);
            for (idx, (dec_f, enc_r)) in decoded.iter().zip(recons1.iter()).enumerate() {
                assert_eq!(
                    dec_f.to_i420_bytes(),
                    enc_r.to_i420_bytes(),
                    "B-frame roundtrip mismatch at display frame {idx} profile={profile:?} {w}x{h}"
                );
            }
        }
    }
}

#[test]
fn odd_dimensions_rejected_and_2x2_roundtrip() {
    for (w, h, expected_field) in [(49u32, 32u32, "width"), (48, 33, "height"), (1, 1, "width")] {
        let err = Encoder::new(Config::new(w, h)).unwrap_err();
        assert!(
            matches!(err, Error::InvalidValue { field, .. } if field == expected_field),
            "expected InvalidValue on {expected_field} for {w}x{h}, got {err:?}"
        );
    }

    let w = 2usize;
    let h = 2usize;
    let (y, u, v) = make_gradient_i420(w, h, 0);
    let mut cfg = Config::new(w as u32, h as u32);
    cfg.rate_control = RateControl::Cqp(20);
    let mut enc = Encoder::new(cfg).unwrap();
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
    enc.send(view, 0).unwrap();
    let recon = enc.last_reconstructed_frame().unwrap().clone();
    let pkt = enc.receive().unwrap();

    let mut dec = Decoder::new();
    dec.send(&pkt.data).unwrap();
    dec.flush();
    let out = dec.receive().unwrap();
    assert_eq!(out.width, 2);
    assert_eq!(out.height, 2);
    assert_eq!(out.to_i420_bytes(), recon.to_i420_bytes());
}

fn make_scene_cut_frame(w: usize, h: usize, frame_idx: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let cw = w / 2;
    let ch = h / 2;
    let mut y = vec![0u8; w * h];
    let mut u = vec![128u8; cw * ch];
    let mut v = vec![128u8; cw * ch];

    if frame_idx < 2 {
        // Scene A: dark smooth gradient.
        for r in 0..h {
            for c in 0..w {
                y[r * w + c] = (16 + (r + c + usize::from(frame_idx) * 2) % 32) as u8;
            }
        }
        for r in 0..ch {
            for c in 0..cw {
                u[r * cw + c] = (116 + (r + c) % 12) as u8;
                v[r * cw + c] = (132 + (r + c) % 12) as u8;
            }
        }
    } else if frame_idx < 4 {
        // Scene B: abrupt cut to bright high-contrast checkerboard.
        let shift = usize::from(frame_idx - 2);
        for r in 0..h {
            for c in 0..w {
                let tile = ((r / 8) + (c / 8) + shift) & 1;
                y[r * w + c] = if tile == 0 { 235 } else { 40 };
            }
        }
        for r in 0..ch {
            for c in 0..cw {
                let tile = ((r / 4) + (c / 4) + shift) & 1;
                u[r * cw + c] = if tile == 0 { 200 } else { 64 };
                v[r * cw + c] = if tile == 0 { 64 } else { 200 };
            }
        }
    } else {
        // Scene C: abrupt cut to bright high-contrast vertical bars.
        for r in 0..h {
            for c in 0..w {
                let bar = (c / 4 + usize::from(frame_idx)) & 1;
                y[r * w + c] = if bar == 0 { 228 } else { 24 };
            }
        }
        for r in 0..ch {
            for c in 0..cw {
                let bar = (c / 2 + usize::from(frame_idx)) & 1;
                u[r * cw + c] = if bar == 0 { 72 } else { 192 };
                v[r * cw + c] = if bar == 0 { 196 } else { 68 };
            }
        }
    }
    (y, u, v)
}

#[test]
fn scene_cut_intra_fallback_roundtrip_and_determinism() {
    let w = 64usize;
    let h = 48usize;
    let cw = w / 2;
    let frame_count = 6u8;

    for (profile, b_frames) in [
        (Profile::ConstrainedBaseline, 0u8),
        (Profile::High, 0u8),
        (Profile::High, 2u8),
    ] {
        let run_encode = |threads: usize| -> (Vec<_>, Vec<_>) {
            let mut cfg = Config::new(w as u32, h as u32);
            cfg.profile = profile;
            cfg.b_frames = b_frames;
            cfg.num_refs = if b_frames > 0 { 2 } else { 1 };
            cfg.gop_length = 12;
            cfg.rate_control = RateControl::Cqp(24);
            cfg.threads = threads;
            cfg.keep_reconstructed = true;

            let mut enc = Encoder::new(cfg).unwrap();
            for f in 0..frame_count {
                let (y, u, v) = make_scene_cut_frame(w, h, f);
                let view = FrameView::I420 {
                    width: w as u32,
                    height: h as u32,
                    y: &y,
                    y_stride: w,
                    u: &u,
                    u_stride: cw,
                    v: &v,
                    v_stride: cw,
                };
                enc.send(view, i64::from(f)).unwrap();
            }
            enc.flush().unwrap();

            let mut pkts = Vec::new();
            while let Some(pkt) = enc.receive() {
                pkts.push(pkt);
            }
            let recons = enc
                .last_reconstructed_frames()
                .into_iter()
                .cloned()
                .collect::<Vec<_>>();
            (pkts, recons)
        };

        let (pkts1, recons1) = run_encode(1);
        let (pkts4, _) = run_encode(4);
        assert_eq!(
            pkts1, pkts4,
            "scene-cut output must be deterministic across thread counts for {profile:?} b_frames={b_frames}"
        );
        assert_eq!(pkts1.len(), usize::from(frame_count));
        assert_eq!(recons1.len(), usize::from(frame_count));

        let mut dec = Decoder::new();
        for pkt in &pkts1 {
            dec.send(&pkt.data).unwrap();
        }
        dec.flush();

        let mut decoded = Vec::new();
        while let Some(frame) = dec.receive() {
            decoded.push(frame);
        }
        assert_eq!(decoded.len(), usize::from(frame_count));
        for (idx, (dec_f, enc_r)) in decoded.iter().zip(recons1.iter()).enumerate() {
            assert_eq!(
                dec_f.to_i420_bytes(),
                enc_r.to_i420_bytes(),
                "scene-cut roundtrip mismatch at display frame {idx} profile={profile:?} b_frames={b_frames}"
            );
        }
    }
}

#[test]
fn keep_reconstructed_false_retains_empty_history_while_p_frames_decode() {
    let w = 48usize;
    let h = 32usize;
    let cw = w / 2;
    let cfg = Config::new(w as u32, h as u32);
    assert!(!cfg.keep_reconstructed);

    let mut enc = Encoder::new(cfg).unwrap();
    let mut pkts = Vec::new();
    for f in 0..4u8 {
        let (y, u, v) = make_gradient_i420(w, h, f);
        let view = FrameView::I420 {
            width: w as u32,
            height: h as u32,
            y: &y,
            y_stride: w,
            u: &u,
            u_stride: cw,
            v: &v,
            v_stride: cw,
        };
        enc.send(view, i64::from(f) * 33).unwrap();
        while let Some(pkt) = enc.receive() {
            pkts.push(pkt);
        }
    }
    assert_eq!(pkts.len(), 4);
    assert!(enc.last_reconstructed_frames().is_empty());
    assert!(enc.reconstructed_frame(0).is_none());
    assert!(enc.last_reconstructed_frame().is_some());

    let mut dec = Decoder::new();
    for pkt in &pkts {
        dec.send(&pkt.data).unwrap();
    }
    dec.flush();
    let mut decoded = 0usize;
    while dec.receive().is_some() {
        decoded += 1;
    }
    assert_eq!(decoded, 4);
}

#[test]
fn fixed_frame_rate_false_clears_vui_flag_in_sps() {
    let mut cfg = Config::new(32, 32);
    assert!(cfg.fixed_frame_rate);
    let default_enc = Encoder::new(cfg.clone()).unwrap();
    let default_avcc = AvccConfig::parse(&default_enc.config_record().unwrap()).unwrap();
    let default_sps_nal = NalUnit::parse(&default_avcc.sps_nals[0]).unwrap();
    let default_sps = Sps::parse(&default_sps_nal.rbsp).unwrap();
    assert_eq!(default_sps.vui.unwrap().timing_info, Some((1, 60, true)));

    cfg.fixed_frame_rate = false;
    let vfr_enc = Encoder::new(cfg).unwrap();
    let vfr_avcc = AvccConfig::parse(&vfr_enc.config_record().unwrap()).unwrap();
    let vfr_sps_nal = NalUnit::parse(&vfr_avcc.sps_nals[0]).unwrap();
    let vfr_sps = Sps::parse(&vfr_sps_nal.rbsp).unwrap();
    assert_eq!(vfr_sps.vui.unwrap().timing_info, Some((1, 60, false)));
}

#[test]
fn fast_screen_preset_encodes_decodable_annexb_and_avcc_frames() {
    let w = 64usize;
    let h = 48usize;
    let cw = w / 2;

    for (profile, b_frames, annexb) in [
        (Profile::High, 0u8, true),
        (Profile::High, 2u8, true),
        (Profile::ConstrainedBaseline, 0u8, true),
        (Profile::High, 0u8, false),
    ] {
        let mut cfg = Config::new(w as u32, h as u32);
        cfg.profile = profile;
        cfg.b_frames = b_frames;
        cfg.num_refs = if b_frames > 0 { 2 } else { 1 };
        cfg.preset = Preset::FastScreen;
        cfg.annexb = annexb;
        cfg.keep_reconstructed = true;
        cfg.fixed_frame_rate = false;

        let mut enc = Encoder::new(cfg).unwrap();
        for f in 0..5u8 {
            let (y, u, v) = make_scene_cut_frame(w, h, f);
            let view = FrameView::I420 {
                width: w as u32,
                height: h as u32,
                y: &y,
                y_stride: w,
                u: &u,
                u_stride: cw,
                v: &v,
                v_stride: cw,
            };
            enc.send(view, i64::from(f) * 100).unwrap();
        }
        enc.flush().unwrap();

        let mut pkts = Vec::new();
        while let Some(pkt) = enc.receive() {
            pkts.push(pkt);
        }
        assert_eq!(pkts.len(), 5);
        let recons: Vec<_> = enc
            .last_reconstructed_frames()
            .into_iter()
            .cloned()
            .collect();
        assert_eq!(recons.len(), 5);

        let mut dec = if annexb {
            Decoder::new()
        } else {
            let avcc = enc.config_record().unwrap();
            Decoder::from_avcc(&avcc).unwrap()
        };
        for pkt in &pkts {
            dec.send(&pkt.data).unwrap();
        }
        dec.flush();

        let mut decoded = Vec::new();
        while let Some(frame) = dec.receive() {
            decoded.push(frame);
        }
        assert_eq!(decoded.len(), 5);
        for (idx, (dec_f, enc_r)) in decoded.iter().zip(recons.iter()).enumerate() {
            assert_eq!(
                dec_f.to_i420_bytes(),
                enc_r.to_i420_bytes(),
                "FastScreen mismatch at frame {idx} profile={profile:?} b_frames={b_frames} annexb={annexb}"
            );
        }
    }
}
