# Contributing to h264r

## Prerequisites

- Rust 1.95 or newer (`edition = "2024"`).
- `cargo-nextest`, `cargo-deny`, and `shellcheck` for local checks.
- `ffmpeg` (test oracle only) for cross-decode tests.

## Build and test

Run these from the repository root (with `CARGO_TARGET_DIR` on fast local scratch):

```bash
cargo fmt --all --check
bash scripts/ci/clippy.sh
cargo nextest run --workspace --all-features --no-fail-fast
cargo test --workspace --all-features --doc
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
cargo deny --exclude-dev check
shellcheck scripts/ci/*.sh
```

## Conventions

- Keep every crate `#![forbid(unsafe_code)]` with zero C dependencies.
- Keep source files under ~1000 lines.
- Return typed `Result` errors in library code. Never panic or index unchecked on bitstream input.
- Update `AGENTS.md`'s `Implemented vs roadmap` table and `CHANGELOG.md` in the same change as any capability change.
- Never commit media files or conformance bitstreams.
