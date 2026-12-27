//! Cross-decode oracle comparing `h264r::Decoder` byte-for-byte against `ffmpeg`.

#![cfg(all(feature = "decoder", feature = "encoder"))]
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::Write;
use std::process::{Command, Stdio};

use h264r::{Config, Decoder, Encoder, FrameView, Profile, RateControl};

fn has_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .is_ok_and(|out| out.status.success())
}

fn make_mixed_i420(w: usize, h: usize, phase: u8) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; w * h];
    for r in 0..h {
        for c in 0..w {
            let mb_x = c / 16;
            let mb_y = r / 16;
            // Checkerboard of flat MBs (Intra_16x16) and high-detail MBs (Intra_4x4).
            if (mb_x + mb_y).is_multiple_of(2) {
                let d = (r + c + usize::from(phase) * 3) % 12;
                let v = if d < 6 {
                    20 + d * 38
                } else {
                    20 + (11 - d) * 38
                };
                y[r * w + c] = v as u8;
            } else {
                y[r * w + c] = ((128 + usize::from(phase) * 17) % 220 + 16) as u8;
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

fn decode_with_h264r(bitstream: &[u8]) -> Vec<u8> {
    let mut dec = Decoder::new();
    dec.send(bitstream).unwrap();
    dec.flush();
    let mut out = Vec::new();
    while let Some(frame) = dec.receive() {
        out.extend_from_slice(&frame.to_i420_bytes());
    }
    out
}

fn decode_with_ffmpeg(bitstream: &[u8]) -> Result<Vec<u8>, String> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-xerror",
            "-f",
            "h264",
            "-i",
            "-",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn ffmpeg: {e}"))?;

    let mut stdin = child.stdin.take().unwrap();
    let output = std::thread::scope(|s| {
        let writer = s.spawn(move || {
            let res = stdin.write_all(bitstream);
            drop(stdin);
            res
        });
        let output = child.wait_with_output().unwrap();
        let write_res = writer.join().unwrap();
        (output, write_res)
    });

    output
        .1
        .map_err(|e| format!("failed to write to ffmpeg stdin: {e}"))?;
    let out = output.0;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(out.stdout)
}

#[test]
fn h264r_matches_ffmpeg_byte_for_byte() {
    if !has_ffmpeg() {
        eprintln!("skipping ffmpeg_oracle: ffmpeg not found on PATH");
        return;
    }

    for profile in [Profile::High, Profile::Main, Profile::ConstrainedBaseline] {
        for qp in [0u8, 18, 36, 51] {
            for (w, h) in [(48usize, 32usize), (50usize, 34usize)] {
                let mut cfg = Config::new(w as u32, h as u32);
                cfg.profile = profile;
                cfg.rate_control = RateControl::Cqp(qp);
                cfg.gop_length = 4;

                let mut enc = Encoder::new(cfg).unwrap();
                let mut bitstream = Vec::new();
                let cw = w.div_ceil(2);

                for f in 0..4u8 {
                    // Frame 0: IDR (Intra_4x4 + Intra_16x16), Frame 1: repeat -> P_Skip,
                    // Frames 2..3: changing phase -> P_16x16.
                    let phase = if f <= 1 { 0 } else { f };
                    let (y, u, v) = make_mixed_i420(w, h, phase);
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
                    let pkt = enc.receive().unwrap();
                    bitstream.extend_from_slice(&pkt.data);
                }

                let h264r_yuv = decode_with_h264r(&bitstream);
                let ffmpeg_yuv = decode_with_ffmpeg(&bitstream).unwrap();
                assert_eq!(
                    h264r_yuv, ffmpeg_yuv,
                    "YUV mismatch vs ffmpeg for profile={profile:?} qp={qp} {w}x{h}"
                );
            }
        }
    }
}

#[test]
fn h264r_b_frames_match_ffmpeg_byte_for_byte() {
    if !has_ffmpeg() {
        eprintln!("skipping ffmpeg_oracle: ffmpeg not found on PATH");
        return;
    }

    for profile in [Profile::High, Profile::Main] {
        for qp in [0u8, 18, 36, 51] {
            for (w, h) in [(48usize, 32usize), (50usize, 34usize)] {
                let mut cfg = Config::new(w as u32, h as u32);
                cfg.profile = profile;
                cfg.b_frames = 2;
                cfg.num_refs = 2;
                cfg.rate_control = RateControl::Cqp(qp);
                cfg.gop_length = 8;

                let mut enc = Encoder::new(cfg).unwrap();
                let mut bitstream = Vec::new();
                let cw = w.div_ceil(2);

                for f in 0..8u8 {
                    let phase = if f <= 1 { 0 } else { f };
                    let (y, u, v) = make_mixed_i420(w, h, phase);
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
                while let Some(pkt) = enc.receive() {
                    bitstream.extend_from_slice(&pkt.data);
                }

                let h264r_yuv = decode_with_h264r(&bitstream);
                let ffmpeg_yuv = decode_with_ffmpeg(&bitstream).unwrap();
                assert_eq!(
                    h264r_yuv, ffmpeg_yuv,
                    "B-frame YUV mismatch vs ffmpeg for profile={profile:?} qp={qp} {w}x{h}"
                );
            }
        }
    }
}

/// Encode a moving test picture with `x264`, or return `None` when `ffmpeg` lacks `libx264`.
fn encode_with_x264(args: &[&str]) -> Option<Vec<u8>> {
    let source = "testsrc2=s=176x144:r=25,noise=alls=6:allf=t:all_seed=7,\
                  fade=t=in:st=0.4:d=0.5,format=yuv420p";
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-f", "lavfi", "-i", source])
        .args(["-frames:v", "30", "-c:v", "libx264", "-threads", "1"])
        .args(args)
        .args(["-f", "h264", "-"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    if output.status.success() {
        return Some(output.stdout);
    }
    let reason = String::from_utf8_lossy(&output.stderr);
    assert!(
        reason.contains("Unknown encoder"),
        "x264 refused {args:?}: {reason}"
    );
    None
}

#[test]
fn x264_streams_match_ffmpeg_byte_for_byte() {
    if !has_ffmpeg() {
        eprintln!("skipping ffmpeg_oracle: ffmpeg not found on PATH");
        return;
    }
    let slower = ["-preset", "slower"];
    let cases: &[(&str, &[&str], &str)] = &[
        ("all partitions", &["-preset", "veryslow"], "ref=6"),
        ("temporal direct", &slower, "direct=temporal:bframes=5"),
        ("no 8x8 transform", &slower, "8x8dct=0:level=1.1"),
        (
            "no reordered references",
            &slower,
            "b-pyramid=none:weightp=0",
        ),
        ("open groups", &slower, "open-gop=1:keyint=12"),
        (
            "CAVLC",
            &["-preset", "slower", "-coder", "vlc"],
            "bframes=3",
        ),
        (
            "CAVLC slices",
            &["-preset", "slower", "-coder", "vlc"],
            "slices=5:direct=temporal",
        ),
        ("short slices", &slower, "slice-max-mbs=17:deblock=2,2"),
        ("constrained intra", &slower, "constrained-intra=1:slices=2"),
        ("default scaling matrix", &slower, "cqm=jvt"),
        ("Main", &["-profile:v", "main"], "slices=3"),
        ("Baseline", &["-profile:v", "baseline"], "slices=3"),
    ];
    for (name, args, params) in cases {
        let args = [args, &["-x264-params", params][..]].concat();
        let Some(bitstream) = encode_with_x264(&args) else {
            eprintln!("skipping x264 streams: ffmpeg has no libx264");
            return;
        };
        let expected = decode_with_ffmpeg(&bitstream).unwrap();
        assert!(!expected.is_empty(), "{name}: ffmpeg returned no pictures");
        assert!(
            decode_with_h264r(&bitstream) == expected,
            "{name}: pictures differ from ffmpeg"
        );
    }
}
