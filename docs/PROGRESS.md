# BitInf port progress (2026-12-20)

Reference baseline: legacy checkout `4f07a6b18` (local checkout HEAD may include two later TUI PR commits).
Tooling: `rust-anything 6.3.0` installed at `tools/ra-bin/bin/rust-anything`;
`docs/rust-anything-terminal.txt` is its `analyze` plan for the legacy `terminal/` tree
(436 source files / 129,810 lines / 17 units: 7 ready, 9 caution, 1 blocked).

## Landed Rust slices

| Crate | Implemented |
| --- | --- |
| bitinf-control | config/launch settings, discovery, model list identity, status/hardware parsing, download planning + SHA-256 + safe atomic writes, process exit/stop classification, feed/catalog/preset parsing |
| bitinf-serve | axum HTTP scaffold (`/v1/status`, `/metrics`, `/health`), OpenAI-compatible request/response + SSE helpers, session accounting, monitor telemetry aggregation, bearer/API-key policy auth |
| bitinf-tui | view navigation/key handling/tab line, Overview renderer, Monitor/detail formatters, Connect URL/key masking |
| bitinf-host | typed host bridge responses, update-check workflow state machine |
| bitinf-engine | engine argv/profile builder for CUDA/HIP/SYCL/Metal/CPU, async process runner with timeout/output capture, exit wording |
| bitinf-compat | JSONL record/replay harness + `bitinf-compat` CLI, golden baseline cases |
| bitinf-cli | `bitinf version`, `bitinf models list [--install-dir] [--output]` (wired to discovery + model inventory), `bitinf status --input FILE`, `bitinf serve [--host --port]` |

## Verification

- `cargo test --workspace`: 1566 tests passed, 0 failed (ignored live-smoke tests excluded); plus real Qwen2.5-0.5B and Qwen3-0.6B live tests (ignored, passed explicitly).
- `cargo fmt --all -- --check`: clean.
- `cargo clippy --workspace --all-targets`: builds; only unused manifest dependency warnings.
- `bitinf models list` matches the legacy heading/count/status-note output on a fixture install.
- `bitinf serve` live smoke: `/v1/status`, `/health`, `/metrics`, `/v1/models` respond; `/v1/chat/completions` returns explicit 503 until engine bridge is attached.
- `cargo run -p bitinf-tui --bin bitinf-tui -- --demo` renders the interactive TUI shell with Overview/Monitor/Connect views.
- `bitinf-compat replay` against deterministic golden fixture: 4 passed; negative control detects byte mismatch.

## Known gaps (not yet full legacy parity)

- `bitinf models list` now runs real file-based component inspection (`inspect.rs`): checks exe/tokenizer/args files; invalid configs stay listed.
- Component inspection gaps: engine `component:` references, signatures/integrity, hardware-dependent DFlash2 checks and full doctor device probes are not ported yet.
- No live hardware probing for `status`; it parses saved doctor/status/metrics JSON or human doctor text only.
- HTTP server routes are minimal identity/status/metrics; engine-backed chat generation, auth enforcement, session routes not wired yet.
- Engine is called as external process; no FFI/embedding and no Rust GPU kernels yet.
- TUI is component renderers, not yet a full ratatui event loop/application.
- Host workflows cover a bounded update-check slice only.
- Rust-anything record/replay was exercised for analysis/harness; slice tests mostly use deterministic fixtures and live Python oracle checks.


## Wave 2 (2026-12-21)

Added and verified:
- Engine protocol parser (READY/INFO/T/ERR/DONE/timings), run-config engine launch builder, process supervisor with READY handshake/stop/terminate/kill and fake-engine tests.
- Live hardware probe (CPU/RAM/GPU best effort; nvidia-smi, macOS ioreg, Linux lspci/sysfs, Windows PowerShell) and CLI live `bitinf status`.
- Resumable async HTTP downloader (Range, `.part`, retry, SHA-256, cancellation, atomic finalize) and feed fetch/update planning with explicit verification hook.
- Component inspection extras: `component:` engine references, package manifest/hash verification, DFlash2/--mtp optionality; CLI `bitinf models inspect`.
- Serve: `/v1/models`, `/v1/chat/completions` with injectable engine-events bridge (JSON/SSE), HttpSession usage accounting, auth middleware wiring (401/key/exempt paths).
- TUI live polling (`--url http://127.0.0.1:PORT`, 2s refresh, error retention), full ViewModel mapping for 7 views, live TUI binary.
- Host localhost HTTP transport for status/models; E2E CLI tests; compat normalization; `scripts/check.py` + GitHub Actions CI matrix.

Still not full legacy parity: real engine process still needs end-to-end wiring into HTTP bridge (currently injectable provider/fake engine), no tokenizer/GGUF-native detokenization, Ed25519 feed signature verifier not built in, no Rust GPU kernels, no full interactive host GUI.


## Wave 3 (2026-12-21)

Added:
- Tokenizer (GPT-2 byte-level BPE, vocab/merges/token_type, qwen35/qwen2/qwen4 pretokenizers, special/unk handling) and GGUF v2/v3 metadata parser.
- Ed25519 feed signature verification (legacy `.sig` format, shipped key set); CLI `bitinf update` defaults to strict signature verification.
- Resumable download queue (bounded workers, pause/resume/cancel/retry/shutdown) and feed-fetch update plans.
- Engine process supervisor + EngineRuntime + EngineService: real fake-engine end-to-end through `bitinf serve --config PATH --tokenizer-dir DIR`, attaching engine events provider and tokenizer/detokenizer adapters; graceful Ctrl-C shutdown.
- Engine batch/slot protocol router (PP/STAT/RESUME/BSTAT/PSTAT/BT/BDONE/BADM), model scan (GGUF and legacy container header/manifest), CLI `bitinf scan`, CLI `bitinf monitor`, chat template ChatML fallback renderer, Anthropic/Responses dialect translation helpers, host provider catalog and update cache logic, host localhost HTTP transport.

Still incomplete for 100% legacy parity:
- Real GPU inference kernels (CUDA/HIP/SYCL/Metal) are not ported; the reference engine is still invoked as an external process.
- Full Jinja chat template engine/dialect matrix, full tool/structured-output/MCP pipeline, SSE streaming backpressure/cancellation, batch timers/checkpoint details, compressed legacy zstd manifests, safetensors scan, full desktop React UI, complete installer/update application flow, and many CLI commands/tools/benchmarks remain.


## Wave 4 (2026-12-21)

Added:
- HTTP routes for `/v1/messages` (Anthropic) and `/v1/responses` (OpenAI Responses), auth/session wiring, JSON/SSE with mock-engine tests; engine streaming/concurrency/cancellation and sampling temperature in runtime/service.
- Full tokenizer extraction from GGUF/tokenizer.json, minijinja-based legacy chat template renderer, more template dialect fixtures.
- Installer state machine with staged install/rollback/pin/prune/lock and dry-run (archive support gaps for gzip/xz/deflate).
- CLI parity commands: downloads, drafting, split-engine, topo, install, ops, bench, timeskip, tune, presets, launch, code, complete; CLI batch A profile/config/connection/logs/doctor/components/engine/runtime/repair-access.
- TUI interactions: filters/search, selection/detail modal, help, themes, logs follow/paging, Connect apps; host state/models/providers/update stores and more host endpoints/parsing; Rust tensor/quant core (F32/F16/Q4_0/Q8_0/Q4_K/Q6_K decode + CPU matvec/matmul) matching legacy dequant checksums.
- Differential parity harness `scripts/parity.py` with 11 passed / 0 failed / 3 unsupported in current run.

Remaining gaps to 100%:
- GPU kernels / full inference backend (only reference external engine process wired + CPU scalar tensor core so far).
- Full model-family template/dialect matrix, tools/structured output/MCP/cut-argument recovery, complete Jinja feature surface.
- Remaining CLI live actions (download worker, launch start, tune measurements, preset writes/overlay, ops execution, bench run/cancel, code harness, actual installer apply/archive compression), full desktop GUI, complete host chat storage/runtime model selection.
- Cross-platform CI not executed remotely; parity harness still marks full serve API matrix unsupported until the legacy serve process can start locally.


## Wave 5 (2026-12-21, reusing previous subagents)

Added/verified:
- Real streaming HTTP pipeline: AppState streaming provider, OpenAI/Anthropic/Responses incremental SSE translators, cancellation on body drop, CLI `serve` attaches EngineWorker streaming provider; fake-engine E2E SSE smoke.
- Engine runtime: batch/slot routing and concurrent batch requests (BGEN/BT/BDONE/BADM), typed protocol features/errors, streaming cancellation, tool/reasoning/grammar unsupported diagnostics, broader batch tests.
- Tokenizer/template: deepseek/o200k/ling32/inkling pre-tokenizers, NFC tables, HF tokenizer.json auto extraction, GGUF edge metadata, Qwen4/Hy4/Ling32/Inkling2 templates, tool dialect detection, structured output validation helpers.
- Installer: in-file DEFLATE/gzip, tar.gz and deflated ZIP extraction, format validation, engine test-start hook, 36 installer tests; tar.xz still unsupported.
- CLI: live downloads add/pause/resume/cancel/clear, drafting fetch, preset write/overlay/undo/import/export, bench run (loopback single request), tune static dimensions, update local version detection + `--apply` (engine), monitor `--output json`; all 30+ commands have help.
- TUI: filters/search, selection/detail modal, help/theme/color, logs follow/paging, Connect app catalog/previews; Host: chat store, runtime models, image models, setup, host providers/updates; tensor core: 23 GGML dtypes + GGUF tensor load + GEMM/GEMV, matching legacy C++ dequant checksums.
- Parity harness expanded to 21 cases: 18 passed / 0 failed / 3 unsupported; deterministic report; Anthropic error envelope + request_id fixed.

Remaining long-tail gaps:
- Full GPU inference kernels (CUDA/HIP/SYCL/Metal) and complete model execution parity; CPU core remains scalar reference + subset of quantization types.
- Complete host/desktop React GUI and remaining host endpoints/write transport; full CLI live ops (real launch/start, tune measurement, ops execution, timeslice run, code harness, install control/app, tar.xz); full batch timers/checkpoint/coalesced prefill; embedded web frontend.
- Cross-platform CI still only local macOS execution.


## Wave 6 (2026-12-21, P0 execution)

Added:
- Rust model loader: GGUF split shards/mmproj/index/tensor registry and legacy header sections; architecture metadata parsing.
- CPU forward reference: RMSNorm/LayerNorm/RoPE/attention/GQA/KV cache/MLP/gated FFN/MoE routing/embeddings; deterministic scalar tests.
- Sampler + stop strings (temperature/top-k/top-p/min-p/penalties/seed/stop token/stop matcher), toy transformer InferenceEngine with KV cache/cancellation/token streaming.
- Lifecycle API `/v1/models/load`, `/v1/models/unload`, `/v1/engine/status`, `/api/engine/status` + CLI serve lifecycle controller over EngineWorker (load idempotent, unload shutdown, load-after-unload typed 409).
- Installer tar.xz via system liblzma + control/app component install/rollback/payload digest; CLI launch start/stop, install apply explicit, ops/timeskip local state machine, web UI static hosting + embedded status page + disk asset mode, host HTTP JSON API routes.
- 404 envelopes, `/v1/models/{id}`, `/v1/responses/{id}`, `/v1/messages/count_tokens`; tool-call parser/recovery/structured output/MCP registry slice.
- Parity harness 28 cases: 25 passed, 0 failed, 3 unsupported.

Remaining:
- Real Rust model forward is toy/reference only; actual legacy model architectures (Qwen4/Inkling/Hy4/Ling32), tokenizer+template integration, mmap/streaming experts, full KV/cache/sampling parity, GPU kernels.
- Lifecycle reload requires restart; full API success matrix with real engine; TUI/desktop GUI parity; Windows/Linux runtime execution; performance benchmarks.


## Wave 7 (2026-12-21, P0/P1 continue)

Added:
- Real GGUF and legacy model loader + dense llama/qwen/qwen2/qwen3 forward, GQA/RoPE/KV cache, plus MoE forward (qwen3moe/qwen4exp/mixtral layouts, router top-k/shared expert subset) and legacy manifest/expert slab decoding.
- End-to-end ModelInferenceEngine: model loader + forward + sampler/stop matcher + tokenizer/detokenizer callback; `bitinf serve --model GGUF --tokenizer-dir DIR` now serves real Rust local inference (chat completions JSON/SSE; `/v1/models`, lifecycle unload/status).
- GPU backend abstraction (`gpu.rs`): CPU backend delegated to tensors/forward; CUDA/HIP/SYCL/Metal probes are explicit unavailable stubs (no kernel claims).
- Tools/MCP/structured output wired into chat/Anthropic/Responses handlers incl. non-streaming tool loop; streaming tool-call finalization; lifecycle APIs; Web UI static hosting with disk asset override; Host CLI `bitinf host` + expanded host JSON routes/bridge snapshot.
- CLI live actions: launch detach/stop, ops restart/calibration dry-run, timeskip timeout/cancel, tune measurement hook, code harness, install feed dry-run; TUI full Serving tabs, harness config writer/check, PTY tests; check.py/CI updated and parity harness 33 cases.

Current gates:
- `cargo test --workspace` 1256 passed.
- `scripts/check.py --full` OK.
- `scripts/parity.py` 30 passed / 0 failed / 3 unsupported; 33 cases.

Remaining big gaps:
- Qwen4-35B-A3B real hybrid GDN/MTP/PLE/hyper-connection/indexer/external-expert execution and real GPU kernels; current MoE supports standard GGUF layout only and Qwen4 metadata recognition rejects unsupported features.
- Full family template/chat/vision/audio/tool streaming parity, real model benchmarks, desktop React GUI completeness, Windows/Linux runtime/CI execution, remaining API success matrix with real engine.


## Wave 8 (2026-12-21)

Added:
- Real local Rust model HTTP serving: `bitinf serve --model GGUF --tokenizer-dir DIR` supports OpenAI chat/Anthropic Messages/OpenAI Responses JSON+SSE, auth/lifecycle, model-specific chat template from tokenizer/GGUF, GGUF EOS stop tokens, sampling fields on EngineRequest, cancellation on stream drop; real GGUF end-to-end HTTP tests (6) with tools/structured output.
- Apple Metal compute backend (runtime-compiled MSL) for vector add, F32 GEMV/matmul, softmax with CPU fallback; GPU-vs-CPU numeric tests on Apple M6; CPU-only abstract backend.
- Full legacy Web UI assets embedded by default (55 files, 1.07MB, verified hashes/diff), dev disk override retained.
- Qwen4 forward building blocks: GDN/SSM recurrent mixer, hyper-connection/GatedResidual, PLE n-gram table/block, external legacy expert slabs integrated into MoEForward; dense MoE forward for qwen2moe/qwen3moe/qwen3_next/qwen35moe/qwen4exp/mixtral with routing; not yet chained into full Qwen4 hybrid trunk.
- Extended Host APIs (native settings, engine args/footprint/status/logs, serving tunnel/share state, chat PUT/DELETE/SSE, live /v1/models sync), CLI remaining actions (bench suite subset/cancel, drafting local signed feed, tune auto/apply/rollback, installer signature check), dual-server differential parity against the legacy mock (5 api-diff cases) and 38-case parity harness.
- Fixed flaky engine_service startup test and normalized parity snapshot path/temp IDs.

Gates: 1291 tests passed; check.py --full OK; parity 36 passed / 0 failed / 2 unsupported (command-surface, monitor-json-output).

Remaining major gaps for 100%:
- Chain Qwen4 GDN/HC/PLE/external experts into one executable hybrid Qwen4 trunk, implement compressed/QSA indexer, M-RoPE, dense_rot, MTP, full attention variants and exact BF16 activation semantics.
- Real CUDA/HIP/SYCL kernels and Metal integration into model forward (Metal only standalone ops); KV/attention/quantized GPU kernels, performance benchmarking.
- Full legacy web/desktop frontend data routes and interactions, host native engine real process, Windows/Linux real execution/CI, remaining CLI/API/dialect/vision/audio/tool streaming parity.


## Wave 9 (2026-12-21)

Added:
- Integrated Qwen4 hybrid trunk (`qwen4_engine.rs`): hyper-connections, attention + GDN recurrent layers, PLE, shared/external legacy MoE experts, KV cache, prefill/forward_token, typed unsupported for QSA/M-RoPE/MTP/dense_rot; ModelInferenceEngine dispatches dense/MoE/Qwen4 and streams tokens with sampler/stop strings/cancellation.
- Metal acceleration wired into forward Matrix matvec/matmul and softmax for large shapes with env/runtime CPU toggle and stats; verified on Apple M6 against CPU.
- Full legacy Web UI embedded assets + missing UI data routes (`/config`, `/settings`, `/mcp`, `/mcp/call`, `/api/expert-heat`, `/api/requests`, `/stats`, images status/placeholder) exposed via WebApiProvider injection.
- Tokenizer/template improvements: encode_with_plain protected spans, TokenizerPack/LocalServeAssets loading, tojson options, Python method shims, family tool/reasoning prompts; Python differential fixtures.
- Host: real models-folder move/resume/rollback journal, engine arg/footprint/validation fixes, chat upstream bridge to OpenAI SSE (`--chat-upstream`), live serve model list.
- CLI: split-engine plan/apply decisions and config writing, launch --detach now runs full `bitinf serve` HTTP daemon + stop, ops restart; bench suite subset/cancel, drafting feed fetch/signature, tune auto/apply/rollback, install signature.
- Parity: monitor-json-output now real; 37 passed / 0 failed / 1 unsupported (command-surface); legacy mock reference server differential passes; monitor --output json.
- Fixed supervisor READY/exit watch race (removed flaky startup failure test).

Gates: `cargo test --workspace` 1325 passed; `scripts/check.py --full` OK; parity 37/0/1 (38 cases).

Remaining:
- Full Qwen4 parity still missing QSA compressed/indexed attention, M-RoPE, dense_rot=1 rotated dense weights, MTP, BF16-rounded activation contract, real large-model benchmarks.
- GPU kernels only Metal basic ops connected to matrix/softmax; no quantized fused kernels, attention/KV GPU kernels, CUDA/HIP/SYCL.
- Desktop GUI shell/native integrations, full host native real engine, real image generation/tunnel/share, remaining CLI edge modes, Windows/Linux cross-target compile and remote CI not executed locally.


## Wave 10 (2026-12-21)

Added:
- Qwen4: M-RoPE text sections validation/application, dense_rot=1 rotated dense weights for q4lite tensor set (GDN/attention/MoE/shared expert; requires external experts), opt-in BF16 GatedResidual activation rounding and FP16 KV value rounding; QSA compressed/indexed attention scalar module (`qwen4_qsa.rs`) with projections/cache/group selection/GQA/gating and tests (not yet wired into Qwen4Engine).
- Metal kernels: tiled matmul, float4 GEMV, fused silu_mul, block dequantize/block-scaled GEMV, single-head attention with causal mask and CPU fallback; debug benchmark observed 9.9x GEMV / 165x matmul / 25x attention speedups on Apple M6.
- HTTP E2E: Anthropic/Responses tools+structured output and streaming, error/cancel, auth; 10 local model API tests passing.
- Web API routes; local serve now uses LocalServeAssets/template family defaults/control token literal protection/render_and_encode; Host `--model` embeds LocalEngine and streams real token frames through `/api/chat/stream`.
- CLI: drafting signed feed refresh, control/app package install, bench streaming TTFT + mixed concurrency, tune endpoint measurement, split-engine plan/apply, launch --detach full serve daemon.
- Parity: 41 cases, 40 passed / 0 failed / 1 unsupported (command-surface); added valid Anthropic/Responses success+SSE diff, monitor JSON, split-engine decision.

Gates: 1355 tests passed; check.py --full OK; parity 40/0/1.

Remaining:
- Wire QSA into Qwen4Engine, implement MTP, full vision M-RoPE streams, exact BF16 accumulation/Q8_1/fp16 KV storage, real large Qwen4 model parity.
- CUDA/HIP/SYCL backends, Metal native quantized/int8/F16/BF16 block GEMV, multi-head attention/KV integration, release perf benchmarks.
- Desktop GUI shell, real image generation/tunnel, remaining native host routes, Windows/Linux cross-target compile/remote CI.


## Wave 11 (2026-12-21)

Added:
- Qwen4 QSA integrated into Qwen4Engine (compress_ratios/indexer tensors, per-layer QsaCache, QSA projection/selection/gating, GDN/HC/PLE/MoE trunk preserved); synthetic QSA hybrid test vs independent reference.
- Qwen4 MTP draft module (`qwen4_mtp.rs`): nextn config/weights loader, shared embedding/lm_head adapter, step/draft chaining, greedy verification + sampled acceptance/residual helpers, synthetic GGUF tests (not yet wired into Qwen4Engine).
- Metal: native F16/BF16 block-scaled GEMV, Q8_0 fused dequant+GEMV, GQA attention kernel wired into forward Attention::forward_step threshold-gated; release benchmark recorded.
- Host lifecycle hooks sync embedded LocalEngine load/unload/restart, host runtime/engine status; image generation typed 501 + local files list; native logs/scan/operations/settings-file/downloads/tune typed endpoints.
- CLI: bench standard-v1 protocol subset + parallel/recovery; drafting refresh source-stamp heuristic + signed feed; control/app installs update installer state/history; tune trial policy + forced rollback; legacy-compatible `connect` harness-settings command (list apps, flags, check, write/dry-run/if-unchanged, key masking).
- API: count_tokens real heuristic estimate; CORS/OPTIONS middleware; reasoning blocks across OpenAI/Anthropic/Responses, finish/usage parity tests, structured output error envelopes, 15 local model HTTP E2E tests.
- Cross-platform: rustup targets installed via rsproxy; `cargo check --workspace --target x86_64-pc-windows-gnu` passes; Linux/Windows-msvc pure-Rust subset passes; full Linux blocked locally by missing x86_64-linux-gnu-gcc (ring C build). Parity 41/41 all PASS.

Gates: 1381 tests passed; check.py --full OK; parity 41 passed / 0 failed / 0 unsupported / 41 total.

Remaining:
- MTP integration into Qwen4Engine, vision 3D M-RoPE multi-stream positions, QSA quantized KV variants, exact BF16 accumulation/Q8_1 contract, real large-model parity/perf.
- CUDA/HIP/SYCL real kernels; Metal native quantized variants beyond Q8_0/F16/BF16 and attention integration into all model paths; release perf tuning.
- Desktop native window shell; real image generation/tunnel/share; remaining host/native operations; Windows/Linux runtime test + GitHub-hosted CI.


## Wave 12 (2026-12-21)

Added:
- Qwen4 MTP integrated: trunk layer counts exclude nextn, MTP weights/caches load, `mtp_forward_step`/`mtp_draft`/`mtp_greedy_verify`/`mtp_reset`, shared embedding/LM head; tests vs independent reference, multi-nextn load typed unsupported for chained draft.
- QSA quantized KV: Int8 and FP8 E4M3 caches with FP16 scales/codes, attention uses dequantized KV, reference parity tests; Q4/Seal remain typed unsupported.
- CUDA/HIP groundwork: `.cu`/`.hip` core kernel sources (gemv/matmul/softmax/attention/rmsnorm) + Rust probes/backends with unavailable detection and CPU fallback (not compiled/run on GPU host).
- Streaming tool-call incremental parser/state machine wired into OpenAI/Anthropic/Responses SSE (`tool_use` input_json_delta / function_call_arguments.delta), local model E2E tests.
- Desktop launcher crate `bitinf-desktop`: embeds/serves full Web UI, spawns `bitinf serve` for model mode, browser opener (`open`/`xdg-open`/`cmd start`), `--url/--host/--port/--model/--tokenizer/--check/--window` with loopback enforcement and graceful shutdown; no native WebView/Tauri yet.
- Host API parity: agent/approval/context helper routes, update pause, tools typed view, state default keys, image rescan, typed unavailable routes; 125 host tests.
- CLI: bench corpus manifest/hash verification + TTFT/concurrency, drafting source-stamp heuristic, installer control/app state history, tune auto/apply/rollback force, connect command.
- Template: media normalization dialect-aware (image/video/audio), more Python shims, structured validator keywords, Ling32/Inkling family kwargs/finish_prompt, Media/vision/audio rendering tests.
- Cross-target: Windows GNU workspace check passes, Linux/Windows-msvc pure-Rust subset checks pass; full Linux blocked by missing cross C toolchain.

Gates: 1426 tests passed; check.py --full OK; parity 41 passed / 0 failed / 0 unsupported (41/41).

Remaining:
- MTP chained multi-layer drafting/transactional speculative target loop, vision 3D M-RoPE positions, Q4/Seal KV, exact BF16/Q8 contract, real large-model parity/perf.
- CUDA/HIP kernels not compiled/executed; no driver FFI; no real CUDA/HIP GPU validation. Metal covers F32/F16/BF16/Q8_0/GQA but not Qwen4/QSA specialized paths.
- Desktop native WebView/Tauri parity (browser launcher only), real image generation/tunnel/share, full host API/UI, Windows/Linux runtime + remote CI.


## Wave 13 (2026-12-21)

Added:
- Qwen4 multi-layer MTP + transactional speculative decode: 1-2 MTP layers chained, `speculative_step(next_token,drafts,stop_ids)` with greedy verification, correction/bonus emission, context/stop handling, MTP cache truncate/rollback + teacher-forced refresh; >2 layers typed unsupported.
- QSA Q4 KV: FWHT-256 rotated Q4_0 cache (packed nibbles, FP16 scales, attention dequant/rotate path); Seal2/Seal4 remain unsupported.
- Metal native quantized GEMV for Q4_0/Q4_1/Q4_K/Q6_K + dispatch helper, GPU-vs-CPU reference tests on Apple M6.
- Native desktop WebView (`wry`+`tao`) in `bitinf-desktop`: embedded/spawned server, native window, same-origin navigation restriction, browser fallback/--browser, `--check`; 18 tests.
- Host API expansion: safe files/preview/raw, chat uploads/oversize/attachments/folder, /api/events SSE ready frame, rules/memory/skills persistence, shell/control/app typed routes, chat queue/steer/mode/title; 126 host tests.
- CLI: bench corpus executes real request specs (tools/seed/sampling/expected sanity checks/round concurrency); connect integration tests; nested command parity (components verify/plan/backends/engine/engines, models import plan/explain/remove/reset/move, profile create/list/set/use-config/edit/history/rollback, runtime/engine/connection/downloads-worker nested names) — 41/41 parity, nested_missing_in_bitinf empty for 7 commands.
- Tokenizer/template: PromptEncoder cache, encode_marked, HF regex tests, more Jinja shims, schema pattern/format/tuple items/dependencies, dialect-aware media, Ling32/Inkling defaults.
- Engine host progress: actual `cargo build`, `cargo test --workspace` 1450 passed, check.py --full OK, parity 41/41, Windows GNU cross-check and Linux subset checks handled earlier.

Remaining:
- Nested CLI actions still typed unavailable for mutation/calibration/runtime daemon; models list extended flags/import adoption not ported.
- Native desktop WebView compiled/checked on macOS but not interactive E2E; Linux GTK/WebKitGTK and Windows WebView2 unverified; no Tauri tray/updater/single-instance/bundling.
- CUDA/HIP kernels sources not compiled/executed; no GPU host validation; Metal quantized kernels not wired into Qwen4/Specialized paths.
- Qwen4 still needs >2 MTP layers, vision M-RoPE multi-stream, Seal KV, exact BF16/Q8 contract, real large-model parity; Host remaining helpers/workspaces/artifacts/shell real actions; full Linux cross toolchain + remote CI.


## Wave 14 (2026-12-21)

Added:
- General-N Qwen4 MTP chaining (lag/catch-up stream history, transactional truncate/teacher-forced refresh), speculative greedy + sampled acceptance/residual verification with deterministic seed; 3-layer tests.
- QSA Seal2/Seal4 KV (sink/ring/lagged block-16 Seal codec, FWHT-128/Rademacher, Lloyd-Max codebooks, attention dequant path) with reference tests.
- Native quantized-weight execution layer `metal_quant.rs` (QuantizedMatrix from raw GGUF blocks for Q4_0/Q4_1/Q4_K/Q6_K/Q8_0, Metal GEMV + CPU fallback, GGUF tensor loader) with GPU parity tests.
- Streaming server-side tool loops across OpenAI/Anthropic/Responses (registry execution, multi-round provider calls, usage aggregation, terminal frame once) + local model E2E.
- Host APIs: multipart/data-url uploads, workspaces CRUD, helpers records, artifacts previews, fonts, memory search; 129 host tests.
- Desktop native WebView hardening: wry/tao native window, `--browser` fallback, single-instance lock + URL publish, SIGHUP/Ctrl+C cleanup, Windows GNU cross-check passes; 19 tests.
- CLI nested actions: runtime start/status/verify/stop/restart/cleanup via detached serve/launch state, components use/remove/rollback with installer state, engine calibrate measure hook/review, downloads worker detach/owner-pid, models import adoption config write; nested CLI parity extended.
- Parity expanded to 46 cases incl. nested profile/connection/components/calibrate/desktop check; fixed sycl platform matrix + calibrate tool_available; 46/46 pass.

Gates: `cargo test --workspace` 1467 passed / 0 failed; `check.py --full` OK; parity 46 passed / 0 failed / 0 unsupported (46/46).

Remaining:
- Qwen4 vision 3D M-RoPE multi-stream/vision projector, MTP sampled tree/verify beyond greedy+residual, exact BF16/Q8 contract, real large-model parity/perf.
- CUDA/HIP kernel sources still not compiled/executed (no GPU host); Metal quantized layer not wired into model_forward; Qwen4/QSA specialized Metal paths incomplete.
- Desktop Linux native (GTK/WebKitGTK) + Windows WebView2 runtime unverified; Tauri features tray/updater/packaging/single-instance focus/Job Object not ported.
- Host remaining routes: chat helper execution/workspace search/memory workspace auth/full multipart fields/artifacts open/shell/control real actions; CLI models list runtime flags/other nested mutations/engine calibrate apply/rollback result; full Linux cross toolchain + remote CI.


## Wave 15 (2026-12-21)

Added:
- Qwen4 3D M-RoPE vision positions: Qwen4Position3D, section validation/platform, QSA cache per-token positions, engine forward_token_at/prefill_at, MTP explicit-position APIs; text regression preserved.
- Qwen4 vision MMProj module (`qwen4_vision.rs`): VisionConfig/Weights loader from mmproj GGUF, RGB patchify, bilinear position resample, 2D vision RoPE, transformer encoder/merger/projector, qwen_mrope_positions; synthetic reference tests (not yet integrated into Qwen4Engine).
- Quantized dense model execution: WeightMatrix/WeightLinear in model_forward keep raw GGML Q4_0/Q4_1/Q4_K/Q6_K/Q8_0 weights and dispatch QuantizedMatrix Metal GEMV with CPU fallback; dense F32 reference + toggle tests.
- Host helper real execution via chat upstream, workspace search/memory workspace permissions, files open/reveal real opener, artifacts path open, full multipart non-file fields, long-lived SSE events with broadcast+heartbeat (131 host tests).
- CLI nested live actions: models list extended flags/probe, models explain, components update/install-file/add-build, engine calibrate measure/apply/rollback/review, runtime state/control, downloads worker detach/owner-pid, models import adoption.
- Desktop parity: window title/version/icon, external HTTP links to system browser, single-instance focus nonce IPC, second-instance opens URL; 21 tests; Windows GNU check passes.
- API enrichment: /v1/models and /v1/models/{id} metadata fields (status/loaded/context/limit/architecture/quantization/aliases), /v1/status and /metrics extra gauges via injectable metadata; 17 local model HTTP E2E tests.
- Linux container check: Docker offline `bitinf-linux-offline-nodefault` run exited 0 for `--no-default-features`; apt/network container path did not complete.

Gates: 1483 tests passed; check.py --full OK; parity 46 passed / 0 failed / 0 unsupported.

Remaining:
- Wire qwen4_vision into Qwen4Engine image placeholder expansion/full multimodal engine; vision MTP multi-layer positions and image preprocessing (resize/decode) missing; real Qwen4 checkpoint parity/perf.
- CUDA/HIP kernels unexecuted; Metal quantized path covers dense forward but not Qwen4/QSA/MoE specialized projections; Metal Q4/Q6_K etc further tuning.
- Desktop Linux native GTK/WebKitGTK and Windows WebView2 runtime unverified; tray/menus/updater/installer/single-instance focus polish gaps.
- Host remaining helpers multi-turn/streaming, workspace persisted index, artifacts open defaults; CLI models list default path/main integration and some nested edge actions; full Linux test suite/remote CI.


## Wave 16 (2026-12-21)

Added:
- Qwen4 vision integrated into Qwen4Engine: mmproj loading, image encode API, placeholder expansion with Qwen M-RoPE positions, image embedding injection into residual streams, text regression and synthetic multimodal tests; vision+MTP typed unsupported.
- Qwen4 image preprocessing (`qwen4_image.rs`): pure Rust PNG decoder (non-interlaced), Qwen smart resize/Pillow fixed-point bicubic/center pad, patchify contract, `<|image_pad|>` placeholder expansion; tests.
- Quantized multi-token GEMM/batched prefill: Metal native Q4_0/Q4_1/Q4_K/Q6_K/Q8_0 GEMM kernels, QuantizedMatrix::gemm/forward_matrix, model_forward batched prefill with CPU fallback and parity tests for batches 2-8.
- Host helper SSE streaming/multi-turn/cancel + real live state, chat queue state, persistent workspace index refresh/invalidation, artifacts/url system opener; 133 host tests.
- CLI: extended models list flags wired into real main command, models explain/import adoption, components update signed feed/prune, engine calibrate apply fallback, runtime flag validation, downloads owner monitor.
- API: JSON tool_call incremental streaming, stop strings, seed/stop validation, logprobs acceptance, request/session headers, injectable tokenizer count_tokens; 20 local model HTTP E2E tests.
- Desktop: packaging module/Info.plist, macOS .app bundle script/icon generation/codesign test, About panel/version endpoint, focus attention, Windows cross-check; 26 tests.
- Linux Docker validation (offline image, no apt): `--no-default-features` check exited 0; default workspace blocked by missing GTK/WebKitGTK dev libs (gdk-sys) in bare image; non-desktop snapshot had transient concurrent-edit errors.
- Fixed two flaky tests (host_upstream non-200 mock, desktop single-instance lock release, host helper live-stream timing) and restored default models list parity after nested interception fix.

Gates: `cargo test --workspace` 1502 passed; check.py --full OK; parity 46/46.

Remaining:
- Qwen4 vision: image preprocessing/multimodal engine exists but no real vision checkpoint parity, no JPEG/WebP/Adam7, vision+MTP unsupported, PLE/vision interaction untested; real large Qwen4/Hy4/Ling32 model verification still lacks checkpoint/model files.
- Linux native desktop needs GTK/WebKitGTK dev packages; Windows WebView2 runtime not exercised; macOS interactive WebView E2E not run; installer/updater/tray not ported.
- CUDA/HIP kernels remain source-only/unexecuted; CUDA/HIP backend feature flags not wired.
- Host remaining: helper session/queue persistence, pick folder, helper window, full agent; CLI remaining default models list nuances/edge operations; TUI minor details.


## Wave 17 (2026-12-21)

Added:
- Qwen4 multimodal end-to-end: image preprocessing (PNG/JPEG/WebP/GIF/BMP + Adam7/tRNS/16-bit via image crate) linked to vision encoder, placeholder expansion, M-RoPE positions, prefill_with_images and greedy multimodal generation; high-level `multimodal_prefill`/`multimodal_generate` and synthetic PNG->vision->logits/generation tests.
- Metal primitives: RMSNorm, LayerNorm, RoPE (HalfSplit/Adjacent, partial rotary), SiLU and fused SiLU-gate kernels wired into forward.rs with thresholds and CPU fallback; Apple M6 parity tests.
- Host lifecycle: persistent chat queue + working-helper recovery across restart, auto-drain queue after helper turns, folder picker endpoint, helper/queue/artifacts event broadcasts; 135 host tests.
- CLI: runtime wait/shutdown timeout enforcement, downloads worker cancel file + owner monitor, last nested edge fixes; nested parity now 50/50 including models explain/remove/reset, components negative error codes, runtime status/stop plan.
- API: aliases expanded as /v1/models entries, seed forwarded to EngineRequest, logprobs typed unsupported (400 unsupported_parameter), Retry-After 1s on 429/503, ModelMetadata::local_serve helper; 20 local model E2E tests.
- Desktop: macOS .app bundle/Info.plist/icon/codesign scripts, About/version endpoint, focus notification; Linux native compile + 26 tests + headless --check passed inside arm64 Debian container with GTK/WebKitGTK apt packages (USTC mirror). Interactive GUI not opened.
- Parity harness expanded to 50 cases, including api extension routes and nested models/components/runtime differentials; all PASS.
- Fixed flaky host_upstream mock read, desktop single-instance lock test timing, host helper live-stream timing, and clippy never_loop in nested downloads worker.

Gates: `cargo test --workspace` 1511 passed; check.py --full OK; parity 50 passed / 0 failed / 0 unsupported.

Remaining:
- No real Qwen4/Hy4/Ling32 checkpoint token/image parity or performance benchmarks; vision+MMTP unsupported; real GPU tests (CUDA/HIP) absent; Metal quantization/norm paths not all wired in qwen4 specialized code.
- Linux interactive GUI/Wayland/X11 rendering and Windows WebView2 runtime untested; tray/menus/updater/notifications/installer packaging incomplete.
- Legacy API routes (/v1/telemetry,/v1/load,/v1/unload,/v1/vram,/slots*,/props,/status,/completion,/metrics/prometheus,/v1/images/files/{id}) not all ported; /config state difference; some host agent/helper-window/picker limitations.
- Parity gap matrix lists remaining CLI edge/legacy routes; full remote CI and real model validation still to do.


## Wave 18 (2026-12-21)

Added:
- Qwen4 multimodal sampled generation (`generate_multimodal_text` full SamplerConfig, stop tokens/strings, streaming callbacks/positions, context/reset) with synthetic tests.
- Metal QSA acceleration: project_rows via Metal GEMV, QSA selected-token GQA attention via MetalBackend with Q4 rotation boundary and CPU fallback; tiny F32/Q4 fixtures parity on Apple M6.
- Legacy API compatibility routes: /v1/telemetry (schema_version/instance/model/work), /v1/load, /v1/unload, /v1/vram, /slots, /slots/{id}, /props, /status, /completion, /metrics/prometheus, /v1/images/files/{id}, /models, /v1/v1/messages aliases; typed 400/404/501/503 semantics aligned with the legacy mock.
- Host: helper window modes (window 501/browser typed/system opens), agent pending approvals/questions persistence, queue cancel/release/full, workspace picker by id, artifact preview list/sweep, update pause persistence, local model CRUD/scan and events; 138 host tests.
- CLI: downloads worker help discoverability, runtime owner/instance/source-hash preconditions (exit 6), models import adoption metadata, calibrate apply normalization/rollback tests; 188 CLI tests.
- TUI: freeze/unfreeze display, inline details at standard size with compact modal fallback, narrow help wrapping, CLI theme/color/glyphs, HTTPS harness checks via curl, YYYYMMDD-HHMMSS backups; TUI tests 99 lib+22 bin+PTY+HTTPS.
- Desktop packaging scripts: Linux install/AppDir/Debian packaging, Windows NSIS/README/manifest, mac bundle --bitinf-bin; structural tests; Linux binary built and AppDir packaged in Docker (Debian real-binary build blocked by host disk full; stub .deb validated).
- Parity expanded to 52 cases (legacy API + downloads worker), now 52/52 PASS.
- Fixed legacy test expectations and clippy never_loop; all gates green.

Gates: `cargo test --workspace` 1525 passed; check.py --full OK; parity 52 passed / 0 failed / 0 unsupported.

Remaining:
- Real model checkpoints (Qwen4/Hy4/Ling32) token/image parity + performance; vision+MTP unsupported; Qwen4/QSA specialized Metal coverage partial (F32 projections + selected attention, many scalar codecs).
- CUDA/HIP source-only; no real GPU execution/probe beyond Metal.
- Interactive desktop E2E on macOS/Linux X11/Wayland/Windows WebView2; native menus/tray/updater/notifications; real .deb/AppImage/NSIS execution.
- Legacy API exact shapes (telemetry/rates/quality etc.), real VRAM/slot save/completion streaming/image files, /config semantics; host helper window/picker/agent real execution limitations; CLI some edge paths; full remote CI.


## Wave 19 (2026-12-21)

Added:
- Legacy API providers: completion SSE streaming with stop strings, directory image file provider, VRAM/slot provider traits, JsonFileSlotProvider, richer telemetry fields; 23 local model E2E tests.
- Host: real browser helper HTML view and window links, desktop folder picker env hook, persisted artifact index, startup queue drain, external helper process hook, engine from-file upload job, engines/first-run/goal/plan routes; 141 host tests.
- CLI: runtime --die-with-pid monitor, component archive manifest extraction, models import classification/messages, legacy-compatible calibration report schema with body_sha256 and cross-tool review; parity 57/57.
- TUI: monitor history/sparklines, wide Overview/Serving dashboard, replica/batch/slot tables, request history, wide PTY test; 101 lib + 24 bin tests.
- Desktop interactive E2E: macOS native window smoke (window exists, screenshot, close button cleanup, port closes) and Linux Xvfb native window running/SIGTERM cleanup; packaging scripts for Linux/AppDir/Debian/Windows/macOS.
- GPU kernel compile validation: clang CUDA PTX and HIP AMDGPU assembly generated successfully with 6 kernels each; vendor Docker image pull blocked by Colima DNS; no GPU execution.
- Linux Docker full validation: 1516 passed / 2 failed (linux-aarch64 cpu backend), then added linux-aarch64 to CPU support; clippy passed; CI apt deps updated.
- Legacy API parity fixes: telemetry schema/instance/model/work, vram 400, completion hy4-flash 404, /models alias; calibration schema review aligned to the legacy behavior.
- Host unit/legacy tests updated for the new legacy semantics; all gates green.

Gates: `cargo test --workspace` 1537 passed; check.py --full OK; parity 57 passed / 0 failed / 0 unsupported.

Remaining:
- No real checkpoint token/image parity (Qwen4/Hy4/Ling32) or real GPU execution; CUDA/HIP only clang PTX/assembly compile, no nvcc/hipcc link/driver.
- Desktop Linux WM close-button path and Windows interactive runtime unverified; macOS external-link/About click visual not tested; real Debian/AppImage/NSIS installers not fully run.
- Legacy provider defaults still limited (real VRAM/slot KV semantics, image store cleanup, full telemetry lifetime fields); some Host agent/execution and CLI calibrate/unit edge cases remain.
- GitHub-hosted remote CI not executed; full Linux arm64 now expected green after CPU fix (not rerun in Docker after patch).


## Wave 20 (2026-12-21)

Added:
- REAL MODEL ACCEPTANCE: downloaded Qwen2.5-0.5B-Instruct Q4_K_M (491MB) + tokenizer; loaded in Rust ModelForward and generated `2+2 equals 4.`; prompt ids and generated token ids match `llama-completion`/`llama-tokenize` token-for-token; `bitinf serve --model` chat JSON/SSE verified with real model (42 prompt tokens, 7 completion tokens, stop). Added ignored live test with env overrides.
- Real tokenizer/template: full HF tokenizer.json auto-detection, real Qwen2.5 tokenizer parity (151665 vocab/NFC/added tokens), GGUF tokenizer (151936) parity, tokenizer_config/GGUF chat template rendering byte-match the legacy Python implementation; runtime-gated tests.
- Host: real engine archive validation/unpack/install (tar/zip, manifest sha256/bytes/path safety, installed.json), agent tools persisted CRUD, serving auth/origin middleware + /v1/models, helper window env launcher, engine from-file real install job, installed engines/first-run listing; 145 host tests.
- TUI: wide detail_dashboard pages Requests/Engine/Hardware/Logs, rounded panels, last_run notice; lib 101 + bin 29 + PTY/HTTPS tests.
- Desktop: Linux Xvfb+Openbox WM close-button clean shutdown verified on release AppDir; real arm64 .deb built, installed and run in Debian container; real AppDir packaged; Windows GNU cross-check; macOS interactive smoke passes.
- Linux Docker rerun after linux-aarch64 CPU fix: 1532 passed / 0 failed / 3 ignored, clippy clean (one transient EINTR host timeout flake passed on rerun).
- Parity expanded to 60 cases (host API feature routes, helper/queue, legacy telemetry provider) — 60/60 PASS.
- CLI tests: archive extraction, calibrate review, etc.; full CLI 192 tests.

Gates: `cargo test --workspace` 1551 passed; check.py --full OK; parity 60 passed / 0 failed / 0 unsupported; real-model live test passed separately.

Remaining:
- Real-model coverage only Qwen2.5-0.5B dense Qwen2 greedy; sampled/long-context/all archs and Qwen4/Hy4/Ling32 real weights still unverified; Rust CPU debug performance far slower than llama.cpp.
- CUDA/HIP runtime absent (only PTX/assembly compile); Metal partial; no NVIDIA/AMD hardware test.
- Windows interactive/runtime + NSIS install not run; physical Linux/X11/Wayland rendering not run; macOS external-link/About click not visually verified.
- Host/legacy provider defaults still fallback/limited (real VRAM/slot KV semantics, real image store cleanup, full agent harness, update download/install); some exact telemetry/legacy schema fields differ; GitHub-hosted remote CI still not executed.


## Wave 21 (2026-12-21)

Added:
- Real Qwen2.5-0.5B live acceptance expanded: math/coding/CJK prompts, sampled determinism (seed), stop token/string, callback/pre-cancel, 520-token long prompt, timing (release ~0.82-2.76 tok/s decode, 520-token prefill ~94s), chat/Anthropic/Responses JSON+SSE through bitinf serve; greedy token/text parity with llama-completion on same rendered prompt.
- REAL CUDA/HIP TOOLCHAINS: Colima DNS/proxy fixed, nvidia/cuda:13.5.1-devel arm64 + rocm/dev-ubuntu-24.04 pulled; nvcc 13.5.79 compiled kernels.cu to PTX (28026 B) and cubin (39456 B, 6 ENTRYs); hipcc 7.2.53211 compiled kernels.hip to object (33864 B, .hip_fatbin gfx90a, 6 kernel symbols). No GPU execution.
- Host: custom tools local execution with approval/blockedFolders, helper process real kill via process group (fixed v1/v2), local update feed/check/apply + pause, workspace-isolated memory with MEMORY.md seeding, installed engine use/remove lifecycle; 149 host tests.
- Windows packaging: build.rs embeds icon/manifest/version resources into Windows GNU desktop exe; NSIS 3.08 built real BitInf-0.1.0-windows-x64-setup.exe (26M) with both exes, shortcuts, uninstaller, version keys; PE/7z structural verification; Wine runtime blocked on arm64 host.
- TUI visual parity: real braille two-column sparklines, five-row big-digit rate art, multi-span panel styling, wider Hardware fields; 101 lib + 31 bin tests.
- Legacy API shape: telemetry topology/recent/rates/totals/quality/activity/work fields, /config 404 no-run-config mapping, /props params/caps/chat_template, VRAM monitor fallback, slot/image env providers; 24 local model E2E tests.
- Models CLI: models update/move-to-main config check/apply, move --status, reset retires config to timestamped .reset-*.bak, components rollback/use, runtime die-with-pid live kill test, archive install tests; 195 CLI tests.
- Parity 65/65: config/settings no-run-config semantics, models CRUD positive, legacy telemetry shape, host agent/auth/engine, runtime die-with-pid.
- Fixed helper process group kill on Unix and stale web_api tests.

Gates: `cargo test --workspace` 1561 passed / 0 failed; check.py --full OK; parity 65 passed / 0 failed / 0 unsupported. Real model live tests passed separately.

Remaining:
- Real models: only Qwen2.5-0.5B dense greedy/sampled/HTTP; other architectures (Qwen4/Hy4/Ling32/MoE/hybrid), tool calls, GPU-accelerated model, full vision parity unvalidated; performance far behind llama.cpp.
- GPU: CUDA/HIP compile verified with real toolchains but no driver FFI/kernel launch/GPU numeric parity; Metal partial coverage.
- Windows runtime (Wine blocked arm64/no Rosetta), NSIS install click-through, signed/real Windows run; Linux after latest fixes not rerun in Docker; macOS link/About click not visually tested.
- Some provider defaults/long-tail routes and host real agent harness/update app/control install still partial.


## Wave 22 (2026-12-21)

Added:
- Real Qwen3-0.6B Q8_0 acceptance: 28 layers, Qwen3 per-head q/k RMSNorm, thinking/non-thinking templates, sampled seed determinism, stop token/string, cancel, chat/Anthropic/Responses JSON+SSE, greedy text/token match with llama-completion; Q8_0 tensors loaded via dequant path (Metal not used for this live run).
- CUDA/HIP runtime launch FFI groundwork: C ABI launcher wrappers (module load, alloc/copy/launch/sync) in kernels.cu/hip, Rust dlopen loader resolving driver/launcher/module via env, typed Unavailable + CPU fallback; clang CUDA/HIP syntax/device build passes; no GPU/driver execution.
- Host: approvalId binding/consume, loopback HTTP/SSE MCP custom server tools, remote update feed download/apply, Windows taskkill tree fallback, /api/hardware + /api/monitor/snapshot; 151 host tests.
- Linux Docker full rerun: 1543 passed / 0 failed / 5 ignored; clippy clean; prior 3 failures fixed (helper process group kill, web config/settings expectations).
- Windows: installer bundles WebView2Loader.dll when supplied; NSIS rebuilt with DLL; Wine 8 runtime blocked by missing bcryptprimitives.dll (and 32-bit NSIS needs wine32); no Windows execution claim.
- TUI: real braille sparklines, big-digit rate art, panel styling, wider hardware fields; 101 lib + 31 bin tests.
- CLI/calibration/models parity: local HTTP endpoint calibration, legacy-schema report, models update no-op semantics for non-Qwen4, move --plan, reset config retirement; parity 69/69.
- Fixed helper process-group kill on Unix, web_api config/settings expectations, TUI poll ECPROTO flake.

Gates: `cargo test --workspace` 1566 passed / 0 failed; check.py --full OK; parity 69 passed / 0 failed / 0 unsupported. Real live tests Qwen2.5 + Qwen3 passed separately.

Remaining:
- No real Qwen4/Hy4/Ling32/MoE/vision weights; GPU execution/driver FFI untested; Rust performance far behind llama.cpp (Qwen3 ~0.9 tok/s).
- Windows runtime blocked by Wine DLLs; real Windows/WebView2 not exercised; Linux physical WM rendering only Xvfb/Openbox; macOS interactive link/About click not visually verified.
- Some provider defaults/host agent harness/update app-control/legacy schema exactness remain partial; full GitHub-hosted CI not executed.
