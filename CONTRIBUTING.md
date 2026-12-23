# Contributing

Pull requests to `main` require explicit maintainer review and approval from `@gohaisee`.

Before opening a pull request:
1. Open an issue describing the problem or proposed change first.
2. Make sure `cargo test --release --workspace`, `cargo clippy --workspace --all-targets -- -D warnings`, and Python tests pass.
3. Keep `crates/sense-core` free of `unsafe` outside `src/simd.rs`.
4. All contributions are licensed under AGPL-3.0-only.
