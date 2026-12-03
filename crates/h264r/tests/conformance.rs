//! JVT / ITU-T H.264 conformance sweep harness gated on `H264R_CONFORMANCE_DIR`.

#![cfg(feature = "decoder")]
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use h264r::{Decoder, Error};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Pass,
    Refusal,
    Unverified,
    Fail,
}

impl Outcome {
    const fn label(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Refusal => "REFUSAL",
            Self::Unverified => "UNVERIFIED",
            Self::Fail => "FAIL",
        }
    }
}

struct SweepRow {
    rel_path: String,
    outcome: Outcome,
    detail: String,
}

fn collect_bitstreams(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    children.sort();
    for path in children {
        if path.is_dir() {
            collect_bitstreams(&path, out);
        } else if let Some(ext) = path.extension().and_then(|s| s.to_str())
            && (ext.eq_ignore_ascii_case("264") || ext.eq_ignore_ascii_case("h264"))
        {
            out.push(path);
        }
    }
}

fn find_companion(bitstream: &Path, target_ext: &str) -> Option<PathBuf> {
    let direct = bitstream.with_extension(target_ext);
    if direct.is_file() {
        return Some(direct);
    }
    let stem = bitstream.file_stem()?.to_str()?;
    let parent = bitstream.parent()?;
    let mut entries: Vec<PathBuf> = fs::read_dir(parent)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();
    for cand in entries {
        if !cand.is_file() {
            continue;
        }
        let Some(ext) = cand.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        if !ext.eq_ignore_ascii_case(target_ext) {
            continue;
        }
        if let Some(c_stem) = cand.file_stem().and_then(|s| s.to_str())
            && c_stem.eq_ignore_ascii_case(stem)
        {
            return Some(cand);
        }
    }
    None
}

fn parse_md5_digests(text: &str) -> Vec<String> {
    let mut digests = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        for tok in trimmed.split_whitespace() {
            let clean = tok.trim_start_matches('*');
            if clean.len() == 32 && clean.bytes().all(|b| b.is_ascii_hexdigit()) {
                digests.push(clean.to_ascii_lowercase());
                break;
            }
        }
    }
    digests
}

fn run_stream(path: &Path) -> (Outcome, String) {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => return (Outcome::Fail, format!("read error: {e}")),
    };
    let mut dec = Decoder::new();
    if let Err(err) = dec.send(&bytes) {
        return match err {
            Error::Unsupported {
                feature,
                value,
                reason,
            } => (Outcome::Refusal, format!("{feature}={value} ({reason})")),
            other => (Outcome::Fail, other.to_string()),
        };
    }
    dec.flush();

    let mut frames = Vec::new();
    let mut decoded_yuv = Vec::new();
    while let Some(frame) = dec.receive() {
        let i420 = frame.to_i420_bytes();
        decoded_yuv.extend_from_slice(&i420);
        frames.push(i420);
    }

    if let Some(yuv_path) = find_companion(path, "yuv") {
        let expected = match fs::read(&yuv_path) {
            Ok(b) => b,
            Err(e) => return (Outcome::Fail, format!("read yuv error: {e}")),
        };
        if decoded_yuv == expected {
            return (
                Outcome::Pass,
                format!("{} frames, {} bytes (yuv)", frames.len(), decoded_yuv.len()),
            );
        }
        return (
            Outcome::Fail,
            format!(
                "yuv mismatch: got {} bytes, expected {} bytes",
                decoded_yuv.len(),
                expected.len()
            ),
        );
    }

    if let Some(md5_path) = find_companion(path, "md5") {
        let md5_text = match fs::read_to_string(&md5_path) {
            Ok(s) => s,
            Err(e) => return (Outcome::Fail, format!("read md5 error: {e}")),
        };
        let digests = parse_md5_digests(&md5_text);
        if digests.is_empty() {
            return (Outcome::Fail, "empty or unparseable .md5 file".to_string());
        }
        if digests.len() == 1 {
            let actual = md5_hex(&decoded_yuv);
            if actual == digests[0] {
                return (
                    Outcome::Pass,
                    format!("{} frames, md5={actual}", frames.len()),
                );
            }
            return (
                Outcome::Fail,
                format!("md5 mismatch: got {actual}, expected {}", digests[0]),
            );
        }
        if digests.len() == frames.len() {
            for (idx, (frame_yuv, exp)) in frames.iter().zip(digests.iter()).enumerate() {
                let actual = md5_hex(frame_yuv);
                if actual != *exp {
                    return (
                        Outcome::Fail,
                        format!("frame {idx} md5 mismatch: got {actual}, expected {exp}"),
                    );
                }
            }
            return (
                Outcome::Pass,
                format!("{} frames (per-frame md5)", frames.len()),
            );
        }
        return (
            Outcome::Fail,
            format!(
                "md5 line count {} does not match decoded frame count {}",
                digests.len(),
                frames.len()
            ),
        );
    }

    (
        Outcome::Unverified,
        format!("{} frames (no .yuv/.md5 companion)", frames.len()),
    )
}

#[test]
fn jvt_conformance_sweep() {
    let Some(dir_os) = std::env::var_os("H264R_CONFORMANCE_DIR") else {
        eprintln!("skipping conformance sweep: H264R_CONFORMANCE_DIR is not set");
        return;
    };
    let root = PathBuf::from(&dir_os);
    if !root.is_dir() {
        eprintln!(
            "skipping conformance sweep: H264R_CONFORMANCE_DIR ({}) is not a directory",
            root.display()
        );
        return;
    }

    let mut files = Vec::new();
    collect_bitstreams(&root, &mut files);
    files.sort();
    if files.is_empty() {
        eprintln!(
            "skipping conformance sweep: no .264 or .h264 files found in {}",
            root.display()
        );
        return;
    }

    let mut rows = Vec::with_capacity(files.len());
    let mut passed = 0usize;
    let mut refused = 0usize;
    let mut unverified = 0usize;
    let mut failed = 0usize;

    for path in &files {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .display()
            .to_string();
        let (outcome, detail) = run_stream(path);
        match outcome {
            Outcome::Pass => passed += 1,
            Outcome::Refusal => refused += 1,
            Outcome::Unverified => unverified += 1,
            Outcome::Fail => failed += 1,
        }
        rows.push(SweepRow {
            rel_path: rel,
            outcome,
            detail,
        });
    }

    eprintln!("=== H264R JVT Conformance Report ===");
    eprintln!("{:<10} | {:<40} | Detail", "Status", "Stream");
    eprintln!("{:-<10}-+-{:-<40}-+-{:-<30}", "", "", "");
    for row in &rows {
        eprintln!(
            "{:<10} | {:<40} | {}",
            row.outcome.label(),
            row.rel_path,
            row.detail
        );
    }
    eprintln!(
        "Summary: total={} pass={} refusal={} unverified={} fail={}",
        rows.len(),
        passed,
        refused,
        unverified,
        failed
    );

    assert_eq!(failed, 0, "{failed} conformance stream(s) failed");
}

#[test]
fn md5_rfc1321_vectors() {
    assert_eq!(md5_hex(b""), "d41d8cd98f00b204e9800998ecf8427e");
    assert_eq!(md5_hex(b"a"), "0cc175b9c0f1b6a831c399e269772661");
    assert_eq!(md5_hex(b"abc"), "900150983cd24fb0d6963f7d28e17f72");
    assert_eq!(
        md5_hex(b"message digest"),
        "f96b697d7cb7938d525a2f31aaf161d0"
    );
    assert_eq!(
        md5_hex(b"abcdefghijklmnopqrstuvwxyz"),
        "c3fcd3d76192e4007dfb496cca67e13b"
    );
}

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, // Round 1
    5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, // Round 2
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, // Round 3
    6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, // Round 4
];

const MD5_K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

/// Compute lowercase hexadecimal RFC 1321 MD5 digest of `input`.
fn md5_hex(input: &[u8]) -> String {
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut msg = input.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0x00);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    let mut a0 = 0x6745_2301_u32;
    let mut b0 = 0xefcd_ab89_u32;
    let mut c0 = 0x98ba_dcfe_u32;
    let mut d0 = 0x1032_5476_u32;

    for chunk in msg.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (word, bytes) in m.iter_mut().zip(chunk.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*bytes);
        }

        let mut a = a0;
        let mut b = b0;
        let mut c = c0;
        let mut d = d0;

        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(MD5_S[i]));
            a = temp;
        }

        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }

    let mut hex = String::with_capacity(32);
    for word in [a0, b0, c0, d0] {
        for byte in word.to_le_bytes() {
            let _ = write!(&mut hex, "{byte:02x}");
        }
    }
    hex
}
