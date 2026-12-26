<div align="center">

<img src="docs/assets/bitinf-logo.svg" alt="BitInf logo" width="150">

# BitInf

**Legacy stack is the reference. BitInf is the replacement.**

Run local models, serve every API your tools already speak, and operate the whole stack from one Rust workspace.

[![License](https://img.shields.io/badge/license-MITNC--1.0-10A37F?style=flat-square)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-2021-EA6A1C?style=flat-square&logo=rust)](https://www.rust-lang.org/)
[![Tests](https://img.shields.io/badge/tests-1566%20passed-10A37F?style=flat-square)](#verification)
[![Parity](https://img.shields.io/badge/parity-69%2F69-0D0D0D?style=flat-square)](#verification)
[![Website](https://img.shields.io/badge/website-BitInf-10A37F?style=flat-square&logo=github)](https://bitinfai.github.io/BitInf/)

[**Website**](https://bitinfai.github.io/BitInf/) · [**Quick start**](#get-started) · [**Capabilities**](#capabilities) · [**Verification**](#verification) · [**Documentation**](#documentation)

<br />

<img src="docs/assets/readme/hero.svg" alt="BitInf loading a Qwen3 model, serving the OpenAI API and proving greedy output matches llama.cpp" width="1000" />

<sub>One engine, one HTTP surface, one verification loop. Real models. Real evidence.</sub>

</div>

## What BitInf does

BitInf is an independent Rust rebuild of the legacy inference stack. It loads local GGUF and legacy model bundles, serves OpenAI, Anthropic, Responses and legacy llama.cpp-compatible APIs, and ships the tools around them: CLI, control plane, TUI, Host API, embedded Web UI and native desktop shell.

It is not a wrapper around another runtime. The inference engine, serving layer, lifecycle management, compatibility harness and packaging live in one workspace.

- **Run models locally** — dense Llama/Qwen/Qwen2/Qwen3, MoE routing, Qwen4 hybrid blocks, QSA, GDN/SSM, PLE, MTP and vision projection.
- **Speak every API** — Chat Completions, Anthropic Messages, Responses, legacy `/completion`, SSE streaming, tool loops, structured output and stop strings.
- **Operate it** — component installer, model catalog/pinning, downloads, calibration reports, process supervision and health telemetry.
- **Drive it** — CLI with 30+ commands, compatible nested command trees, TUI with detailed wide dashboards, Host API and native desktop window.
- **Prove it** — 1,566 workspace tests, 69/69 differential parity cases and live token-for-token checks against llama.cpp on real models.

## Get started

Install a stable Rust toolchain, then clone and run:

```bash
git clone https://github.com/BitInfAI/BitInf.git
cd BitInf

cargo test --workspace
cargo run -p bitinf-cli -- --help
cargo run -p bitinf-tui --bin bitinf-tui -- --demo
```

### Serve a local model

```bash
cargo run -p bitinf-cli -- serve \
  --model /path/to/model.gguf \
  --tokenizer-dir /path/to/tokenizer
```

Then call the OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is 2+2?"}],"stream":false}'
```

The same server exposes Anthropic `/v1/messages`, Responses, legacy `/completion`, `/props`, `/slots`, `/v1/telemetry`, monitor telemetry and Prometheus metrics.

### Check the whole repository

```bash
python3 scripts/check.py --full
python3 scripts/parity.py            # differential cases use the reference checkout when available
```

## Capabilities

### Engine

| Area | What BitInf ships |
| --- | --- |
| Model loading | GGUF, legacy model bundles, split shards, mmproj, metadata and tensor decoding |
| Architectures | Dense Llama/Qwen/Qwen2/Qwen3, MoE, Qwen4 hybrid, QSA, GDN/SSM, vision |
| Decoding | Sampling, temperature/top-k/top-p/min-p, penalties, seeds, stop strings and cancellation |
| Acceleration | Apple Metal runtime kernels, quantized matrix paths and CUDA/HIP launcher build tooling |
| Advanced | MTP speculative decode, hyper-connections, PLE n-grams, KV codecs and image preprocessing |

### Serving

- OpenAI Chat Completions and OpenAI Responses
- Anthropic Messages
- Legacy llama.cpp-compatible routes and model aliases
- SSE streaming, incremental tool-call parsing and tool loops
- Structured output validation, chat templates and family dialects
- Auth, CORS, lifecycle routes, session accounting, request history and monitor telemetry

### Operate

- `bitinf-cli`: 30+ commands with nested compatible command trees
- Model catalog, pinning, update, move-to-main, reset and remove flows
- Archive install/update/rollback, download queues, feeds, GGUF/model scanning and probing
- Runtime launch state, owner monitoring, `--die-with-pid`, detach and clean shutdown
- Calibration reports, health checks and component state machines

### Host, TUI and desktop

- **TUI**: overview, requests, engine, hardware, logs, serving, wide detail dashboard, braille sparklines and big-digit rate art
- **Host**: workspace/files, uploads, memory, rules, skills, tasks, artifacts, agent tools with approvals, MCP HTTP/SSE calls, update feeds and engine lifecycle
- **Desktop**: native `wry` + `tao` shell, embedded Web UI, browser fallback, single-instance lock and packaging scripts

## Verification

Current gates on the macOS arm64 host:

```text
cargo test --workspace              => 1566 passed, 0 failed
python3 scripts/check.py --full     => OK
python3 scripts/parity.py           => 69 passed, 0 failed, 0 unsupported
```

Live model acceptance, run explicitly when the weights are present:

- **Qwen2.5-0.5B-Instruct Q4_K_M** — greedy token-for-token match with `llama-completion`; chat/Anthropic/Responses JSON+SSE; sampled seed, stop strings, cancellation and 520-token context
- **Qwen3-0.6B Q8_0** — Qwen3 per-head q/k RMSNorm, thinking/non-thinking prompts and the full API dialect matrix
- **SmolLM2-135M-Instruct Q4_K_M** — llama-architecture RoPE path and llama.cpp greedy parity

```bash
BITINF_REAL_MODEL=/path/to/qwen2.5.gguf \
BITINF_REAL_TOKENIZER=/path/to/tokenizer-dir \
cargo test -p bitinf-engine --release live_qwen2_5 -- --ignored --nocapture

BITINF_QWEN3_MODEL=/path/to/Qwen3-0.6B-Q8_0.gguf \
BITINF_QWEN3_TOKENIZER=/path/to/tokenizer-dir \
cargo test -p bitinf-engine --release live_qwen3 -- --ignored --nocapture
```

Additional validation:

- **Linux arm64 Docker** — full workspace tests and clippy; desktop packaging and window-manager close smoke test
- **Windows GNU cross-build** — PE resources, NSIS installer, and Wine 10 headless install/uninstall plus `--version`/`--check`
- **macOS desktop smoke** — native window, embedded route checks and clean shutdown
- **CUDA/HIP** — real `nvcc` PTX/cubin and `hipcc` gfx90a object compilation; runtime execution is hardware-dependent

## Beyond the old stack: the numbers

The legacy stack is the reference. BitInf is the replacement. Compatibility is the entry ticket; every engineering metric below is where BitInf pulls ahead:

| Metric | Legacy stack | BitInf |
| --- | --- | --- |
| Runtime and languages | Python + TypeScript + C++ patchwork across multiple runtimes | **One Rust workspace, one type system, one toolchain** |
| Inference ownership | Model support scattered across subsystems | **Engine, quantized weights, samplers, speculative decoding and backends in one stack** |
| API dialects | Separate implementations with separate state | **Four API dialects over one request state and one streaming path** |
| Operations | Scripts glued around process lifecycle | **Typed CLI, control plane, installer, lifecycle services and error codes** |
| Proof | Manual comparisons and partial coverage | **1,566 passing workspace tests, 69/69 differential parity cases, 0 failed / 0 unsupported** |
| Real-model evidence | Reference behavior only | **Qwen2.5-0.5B, Qwen3-0.6B and SmolLM2-135M checked token-for-token against llama.cpp** |
| Platform delivery | Separate efforts per runtime | **Nine Rust crates, native macOS Metal path, Linux and Windows packaging, CUDA/HIP launcher toolchain** |

The old stack stops at “it works.” BitInf ships the numbers: one workspace, one toolchain, four API dialects, real models verified token-for-token, and a test gate that is the contract.

## Documentation

- [Websites and design assets](site/index.html)
- [Progress log](docs/PROGRESS.md)
- [Porting notes](docs/PORTING.md)
- [Task queue](docs/TASK_QUEUE.md)
- [Parity gap matrix](scripts/parity-gap-matrix.md)

## Contributing

Open an issue for a bug or feature, or send a pull request with a focused change and the commands you ran. Keep changes inside the relevant crate slice, run `cargo fmt`, `cargo clippy -p <crate>` and `cargo test -p <crate>`, and include real evidence for behavior changes.

## License

MITNC-1.0 (MIT + NO CLAUDE License). See [LICENSE](LICENSE).
