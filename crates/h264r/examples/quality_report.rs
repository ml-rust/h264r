//! Quality, bitrate, and deterministic benchmark driver for `h264r`.

#![forbid(unsafe_code)]

use std::fs::File;
use std::hint::black_box;
use std::io::Write;
use std::process::ExitCode;

use h264r::{Config, Decoder, Encoder, Frame, FrameView, Profile, RateControl};

const WIDTH: usize = 128;
const HEIGHT: usize = 96;
const REPORT_FRAMES: usize = 12;
const BENCH_FRAMES: usize = 30;
const FPS: usize = 30;

struct ReportRow {
    profile: Profile,
    qp: u8,
    bitrate_kbps: f64,
    y_psnr: f64,
    u_psnr: f64,
    v_psnr: f64,
    y_ssim: f64,
}

fn make_synthetic_frame(w: usize, h: usize, frame_idx: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y = vec![0u8; w * h];
    let box_x = (frame_idx * 5) % (w - 32);
    let box_y = (frame_idx * 3) % (h - 24);

    for r in 0..h {
        for c in 0..w {
            let in_box = c >= box_x && c < box_x + 32 && r >= box_y && r < box_y + 24;
            let sample = if in_box {
                let lx = c - box_x;
                let ly = r - box_y;
                let stripe = ((lx * 3 + ly * 2 + frame_idx * 7) % 16) * 11;
                (40 + stripe).min(235)
            } else if (r / 16 + c / 16).is_multiple_of(2) {
                let grad = (r * 2 + c * 3) % 180;
                24 + grad
            } else {
                // Smooth static background region to exercise skip and 16x16 intra modes.
                128 + ((r / 8 + c / 8) % 4) * 8
            };
            y[r * w + c] = sample as u8;
        }
    }

    let cw = w / 2;
    let ch = h / 2;
    let mut u = vec![0u8; cw * ch];
    let mut v = vec![0u8; cw * ch];
    let cbox_x = box_x / 2;
    let cbox_y = box_y / 2;
    for r in 0..ch {
        for c in 0..cw {
            let in_box = c >= cbox_x && c < cbox_x + 16 && r >= cbox_y && r < cbox_y + 12;
            if in_box {
                u[r * cw + c] = (80 + ((c + frame_idx * 3) % 64)) as u8;
                v[r * cw + c] = (180usize.saturating_sub((r + frame_idx * 2) % 48)) as u8;
            } else {
                u[r * cw + c] = (96 + ((r + c) % 48)) as u8;
                v[r * cw + c] = (152usize.saturating_sub((r * 2 + c) % 48)) as u8;
            }
        }
    }
    (y, u, v)
}

fn plane_sse(
    orig: &[u8],
    orig_stride: usize,
    dec: &[u8],
    dec_stride: usize,
    w: usize,
    h: usize,
) -> u64 {
    let mut sse = 0u64;
    for r in 0..h {
        let o_row = &orig[r * orig_stride..r * orig_stride + w];
        let d_row = &dec[r * dec_stride..r * dec_stride + w];
        for (&a, &b) in o_row.iter().zip(d_row.iter()) {
            let diff = i64::from(a) - i64::from(b);
            sse += (diff * diff) as u64;
        }
    }
    sse
}

fn psnr_db(sse: u64, samples: usize) -> f64 {
    if sse == 0 || samples == 0 {
        return 99.99;
    }
    let mse = (sse as f64) / (samples as f64);
    10.0 * ((255.0 * 255.0) / mse).log10()
}

fn ssim_y_8x8(orig: &[u8], dec: &[u8], w: usize, h: usize, dec_stride: usize) -> f64 {
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    const N: f64 = 64.0;

    if w < 8 || h < 8 {
        return 1.0;
    }
    let mut total = 0.0f64;
    let mut windows = 0usize;
    for y0 in 0..=(h - 8) {
        for x0 in 0..=(w - 8) {
            let mut sx = 0u64;
            let mut sy = 0u64;
            let mut sxx = 0u64;
            let mut syy = 0u64;
            let mut sxy = 0u64;
            for dy in 0..8 {
                let o_row = &orig[(y0 + dy) * w + x0..(y0 + dy) * w + x0 + 8];
                let d_row = &dec[(y0 + dy) * dec_stride + x0..(y0 + dy) * dec_stride + x0 + 8];
                for (&ox, &dx) in o_row.iter().zip(d_row.iter()) {
                    let x = u64::from(ox);
                    let y = u64::from(dx);
                    sx += x;
                    sy += y;
                    sxx += x * x;
                    syy += y * y;
                    sxy += x * y;
                }
            }
            let mu_x = (sx as f64) / N;
            let mu_y = (sy as f64) / N;
            let var_x = ((sxx as f64) / N - mu_x * mu_x).max(0.0);
            let var_y = ((syy as f64) / N - mu_y * mu_y).max(0.0);
            let cov_xy = (sxy as f64) / N - mu_x * mu_y;
            let num = (2.0 * mu_x * mu_y + C1) * (2.0 * cov_xy + C2);
            let den = (mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2);
            total += num / den;
            windows += 1;
        }
    }
    total / (windows as f64)
}

fn encode_and_decode(
    profile: Profile,
    qp: u8,
    num_frames: usize,
) -> Result<(ReportRow, Vec<Frame>), String> {
    let mut cfg = Config::new(WIDTH as u32, HEIGHT as u32);
    cfg.profile = profile;
    cfg.rate_control = RateControl::Cqp(qp);
    cfg.gop_length = num_frames as u32;
    cfg.fps_num = FPS as u32;
    cfg.fps_den = 1;
    cfg.threads = 1;

    let mut enc = Encoder::new(cfg).map_err(|e| format!("encoder init error: {e}"))?;
    let mut dec = Decoder::new();

    let cw = WIDTH / 2;
    let ch = HEIGHT / 2;
    let mut originals = Vec::with_capacity(num_frames);
    let mut total_bytes = 0usize;

    for f in 0..num_frames {
        let (y, u, v) = make_synthetic_frame(WIDTH, HEIGHT, f);
        let view = FrameView::I420 {
            width: WIDTH as u32,
            height: HEIGHT as u32,
            y: &y,
            y_stride: WIDTH,
            u: &u,
            u_stride: cw,
            v: &v,
            v_stride: cw,
        };
        enc.send(view, f as i64)
            .map_err(|e| format!("encode error at frame {f}: {e}"))?;
        let pkt = enc
            .receive()
            .ok_or_else(|| format!("missing packet at frame {f}"))?;
        total_bytes += pkt.data.len();
        dec.send(&pkt.data)
            .map_err(|e| format!("decode error at frame {f}: {e}"))?;
        originals.push((y, u, v));
    }
    dec.flush();

    let mut decoded = Vec::with_capacity(num_frames);
    while let Some(frame) = dec.receive() {
        decoded.push(frame);
    }
    if decoded.len() != num_frames {
        return Err(format!(
            "decoded frame count mismatch: expected {num_frames}, got {}",
            decoded.len()
        ));
    }

    let mut y_sse = 0u64;
    let mut u_sse = 0u64;
    let mut v_sse = 0u64;
    let mut ssim_sum = 0.0f64;

    for ((orig_y, orig_u, orig_v), dec_f) in originals.iter().zip(decoded.iter()) {
        let ys = dec_f.y_stride();
        let cs = dec_f.c_stride();
        y_sse += plane_sse(orig_y, WIDTH, &dec_f.y, ys, WIDTH, HEIGHT);
        u_sse += plane_sse(orig_u, cw, &dec_f.u, cs, cw, ch);
        v_sse += plane_sse(orig_v, cw, &dec_f.v, cs, cw, ch);
        ssim_sum += ssim_y_8x8(orig_y, &dec_f.y, WIDTH, HEIGHT, ys);
    }

    let y_samples = num_frames * WIDTH * HEIGHT;
    let c_samples = num_frames * cw * ch;
    let duration_secs = (num_frames as f64) / (FPS as f64);
    let bitrate_kbps = ((total_bytes as f64) * 8.0 / 1000.0) / duration_secs;

    let row = ReportRow {
        profile,
        qp,
        bitrate_kbps,
        y_psnr: psnr_db(y_sse, y_samples),
        u_psnr: psnr_db(u_sse, c_samples),
        v_psnr: psnr_db(v_sse, c_samples),
        y_ssim: ssim_sum / (num_frames as f64),
    };
    Ok((row, decoded))
}

fn profile_name(profile: Profile) -> &'static str {
    match profile {
        Profile::High => "High",
        Profile::Main => "Main",
        Profile::ConstrainedBaseline => "ConstrainedBaseline",
        Profile::Baseline => "Baseline",
    }
}

fn dump_yuv(path: &str, num_frames: usize) -> Result<(), String> {
    let mut file = File::create(path).map_err(|e| format!("failed to create {path}: {e}"))?;
    for f in 0..num_frames {
        let (y, u, v) = make_synthetic_frame(WIDTH, HEIGHT, f);
        file.write_all(&y)
            .and_then(|()| file.write_all(&u))
            .and_then(|()| file.write_all(&v))
            .map_err(|e| format!("failed to write YUV frame {f}: {e}"))?;
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut bench_mode = false;
    let mut dump_path: Option<String> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => bench_mode = true,
            "--dump-yuv" => {
                let path = args
                    .next()
                    .ok_or_else(|| String::from("missing path after --dump-yuv"))?;
                dump_path = Some(path);
            }
            other => {
                return Err(format!("unknown argument: {other}"));
            }
        }
    }

    if let Some(path) = dump_path {
        return dump_yuv(&path, REPORT_FRAMES);
    }

    if bench_mode {
        let (row, decoded) = encode_and_decode(Profile::High, 26, BENCH_FRAMES)?;
        let _ = black_box((row.bitrate_kbps, row.y_psnr, decoded.len()));
        return Ok(());
    }

    println!("h264r quality report: {WIDTH}x{HEIGHT}, {REPORT_FRAMES} frames @ {FPS} fps (CQP)\n");
    println!(
        "| Profile | QP | Bitrate (kbps) | Y-PSNR (dB) | U-PSNR (dB) | V-PSNR (dB) | Y-SSIM |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");

    for profile in [Profile::High, Profile::Main, Profile::ConstrainedBaseline] {
        for qp in [18u8, 22, 26, 30, 34, 38] {
            let (row, _) = encode_and_decode(profile, qp, REPORT_FRAMES)?;
            println!(
                "| {} | {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.5} |",
                profile_name(row.profile),
                row.qp,
                row.bitrate_kbps,
                row.y_psnr,
                row.u_psnr,
                row.v_psnr,
                row.y_ssim,
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    if let Err(err) = run() {
        eprintln!("quality_report error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
