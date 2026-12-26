# BitInf port rules

BitInf is a Rust port of the upstream reference implementation. The reference
checkout (outside this workspace) is READ-ONLY reference behavior.

## Ground rules
- One slice per crate/file. Do not edit another slice's files, the root
  `Cargo.toml`, or `bitinf-core` without asking the coordinator.
- Baseline reference revision: 4f07a6b18 (main). Record its behavior before porting.
- Use `rust-anything` recordings or deterministic fixtures for parity; report only
  commands and outputs actually observed.
- `cargo fmt`, `cargo clippy -p <crate>`, `cargo test -p <crate>` must be run.
- No fabricated results. If a check needs GPU hardware or another OS, say so
  under "not run".
- Return: files changed, tests run, evidence, remaining gaps.
