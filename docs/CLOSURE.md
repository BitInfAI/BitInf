# BitInf closure checklist

Goal: Rust implementation covers the full old reference stack, and on the same
Windows RTX 5090 host, same model/quantization and a clean environment, the core
performance metrics beat the old stack by at least 10%.

Status: active. Status: active. Mac full workspace gate on 2026-12-27: 1708 passed / 0 failed /
10 ignored; serve 386 passed; MCP 16 tests. Windows P4/QSA device chain and final clean-host benchmark remain
open, so the objective is not complete.

## Acceptance metrics

Measured with one 13-token prompt, temperature 0, thinking off, expected output
`Hello! How can I help you today?` (13 prompt tokens / 9 completion tokens,
finish reason `stop`).

| Metric | Old reference stack | Required target (>=10% better) |
|---|---:|---:|
| Warm TTFT | 0.047 s | <= 0.0423 s |
| Warm per-token | 0.012 s | <= 0.0108 s |
| Warm total | 0.140 s | <= 0.126 s |
| Cold TTFT | 0.406 s | <= 0.3654 s |
| Cold per-token | 0.035 s | <= 0.0315 s |
| Cold total | 0.687 s | <= 0.6183 s |
| Startup to listen | 219.58 s | <= 197.62 s |
| Long prompt prefill | 5.406 s | <= 4.865 s |
| Cancel first token | 2.703 s | <= 2.433 s |

Also record peak GPU memory, host memory, fallback/OOM count, and output/stop
equivalence. Final numbers must come from a clean host (no Ollama, no parallel
benchmarks) and compare against the old stack in the same window.

## Current measured position

Latest verified Windows clean-ish runs (environment still varies):

- `89f3fc25` P4 S2 MoE decode chain: warm TTFT 0.609 s / per-token 0.059 s /
  total 1.125 s; fallback 0; output correct.
- `4a3abdf0` P4 S2 HC read chain: warm TTFT 0.563 s / per-token 0.070 s; HC
  device chain active.
- `9024ccd5` / `ec05b2f2` MoE device top-k: MoE 29.65 -> 20.15 ms, decode total
  66.64 -> 57.35 ms, per-token 0.0675 -> 0.058, TTFT 0.867 -> 0.755 s.
- `8ac2637b` P1/A1 batched prefill: threshold 1.401 s from 1.636 s; GDN prefill
  34.5 -> 20.1 ms/token.

All are still slower than the old-stack 0.047 / 0.012 / 0.140 s; closure is **not
achieved** yet.

## Functional matrix

| Area | Status | Evidence / remaining |
|---|---|---|
| Workspace tests | implemented | Mac full workspace 1708 passed / 0 failed / 10 ignored (2026-12-27); serve 382; MCP 15 tests; Windows latest 0 failed; keep 0 failures |
| API chat/completions/responses/messages | implemented | local serve + parity cases |
| Legacy /completion | implemented | BitInf-only extension |
| Tools + OpenAI tool calls | implemented | `tools.rs` parse/recovery; drifted openers recovered |
| Hy4 output dialect | partial | `hy4_dialect.rs`; final auto-detect / template-family selection + `StreamingToolParser` chunk translation + reasoning event split + effort/template-kwargs helpers + effort normalization/wrap-up + checkpoint/effort-tail + prepare_messages/finish_prompt + reasoning_now/clean helpers |
| Ling-3.2 output dialect | partial | `ling32_dialect.rs`; final auto-detect / template-family selection + `StreamingToolParser` chunk translation + thinking/template-kwargs helpers |
| Inkling-2 output dialect | partial | `inkling_dialect.rs`; final auto-detect / template-family selection + `StreamingToolParser` chunk translation + reasoning event split |
| DSML / JSON streaming OutputParser | partial | JSON wrapper recovery in `parse_output`; streaming `feed`/`finish` state machine missing |
| JSON Schema validation | expanded | `pattern`, property counts, `uniqueItems`, exclusive bounds, `multipleOf`, string `format`, tuple `items`/`additionalItems`, dependentRequired/dependencies |
| MCP | partial | `/mcp` status reports stdio/http transport + protocol/serverInfo (including single stdio helper) + failed-server errors (combined env registry, tested); `cache_images` caches up to 4 PNG/JPEG/WebP by sha256 (JPEG/WebP/cap tested); ToolResult/images -> /mcp/call + optional model_content image paths tested when `BITINF_MCP_MEDIA_DIR` is set; `mcp.rs` stdio client + `BITINF_MCP_STDIO` env wiring into serve state; multiple stdio servers + plain-http Streamable HTTP (`BITINF_MCP_HTTP`, multi-server, chunked/SSE/JSON response), quoted args, timeout, spawn/restart + retry; stdio+HTTP mixed registry via `registry_from_env_all`, combined startup tested; HTTPS via reqwest blocking worker + Mcp-Protocol-Version header, HTTP session 404/session error reinitialize retry + call timeout/Io retry (timeout retry test), cancel/image cache pending; MCP tools auto-declared in chat/Anthropic/Responses; MCP tools auto-declared in chat, Anthropic and Responses pipelines |
| Vision | partial | engine path exists; quantized weight decoding, vision+MTP combination pending |
| MTP / speculative decode | partial | engine APIs and multi-layer tests; serve integration and batch verify pending |
| Pack formats | implemented for target | IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL/Q2_0 grouped bit-exact probe; dense/MoE/GDN/QSA/hc/PLE |
| Canonical file-backed per row | partial | canonical file-handle cache added for plane reads with length/mtime invalidation (runtime replacement coherent); no-fd per-row cache pending |
| Windows desktop resources | implemented | MSVC `rc.exe` staging for non-ASCII paths; GNU `windres`; Windows verification pending |
| Parity | partial | Mac 69/69; Windows needs reference checkout at tmp/reference for 69/69 |
| MSVC build | partial | build.rs fixed for non-ASCII paths; full MSVC check blocked locally by ring toolchain; Windows native verification pending |
| Message normalization | partial | `tool_arguments` recovers truncated JSON via `cut_arguments`; Anthropic rich messages apply env_to_user; `BITINF_ENV_TO_USER=1` moves opencode `<env>` block to first user turn (reference env_to_user); other template gaps remain |
| Final docs/site | ongoing | README/site de-branded; closure matrix is this file |

## Pending performance work

1. P4 remaining device-resident chains: attention, HC write/residual, GDN
   alpha/beta, PLE, single stream/async copy, whole-token CUDA Graph.
2. P5 MTP/spec decode: batch verify + rollback, target per-token 10-20 ms.
3. P6 cold path: parallel/prefetch upload, pinned buffers, per-layer pipeline.
4. P7 clean-host final comparison against old stack for all acceptance metrics.

## Gates run before each snapshot

```bash
cargo fmt --all -- --check
cargo test -p bitinf-engine
cargo test -p bitinf-serve
cargo check --workspace --tests --target x86_64-pc-windows-gnu
bash scripts/check-gpu-kernels.sh
```

Also ensure zero forbidden legacy-name literals in the repository and no fallback
or OOM on the real IQ3_S run.
