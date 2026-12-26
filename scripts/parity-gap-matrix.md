# Reference ↔ BitInf parity gap matrix

Baseline: Reference main `4f07a6b18` (local git objects and the isolated
`.venv-test` reference server). BitInf inventory: current workspace at the time
of the audit (2026-12-21). Generated from:

- Reference test tree: `git -C ../reference ls-tree -r --name-only 4f07a6b18 terminal/tests`
- Reference/BitInf CLI trees: recursive `--help` with `parse_reference_commands` /
  `parse_bitinf_commands` plus alias parsing
- Reference API: path literals in `terminal/serve/server.py` and the route handlers
  in `terminal/serve/server_parts/`
- BitInf API: `.route(...)` registrations in
  `crates/bitinf-serve/src/server.rs` plus `web_api_routes.rs` / `web_ui.rs`

## 1. Test inventory

| Area | Reference `terminal/tests` | BitInf |
| --- | ---: | ---: |
| Test files | 512 Python files (592 files total) | 5 integration `.rs` files + 1 JSONL fixture; 135 `.rs` files |
| Test definitions | 6071 `def test_*` | 1464 `#[test]` / `#[tokio::test]` attributes |
| `terminal` category | 448 `.py` | 183 cli + 41 compat + 317 control + 331 serve + 120 tui + 130 host + 316 engine + 26 desktop (all crates) |
| `tuning` | 21 `.py` | tune/preset unit tests in cli/control; no separate category |
| `snapshot` | 21 `.py` | golden JSONL (`crates/bitinf-compat/tests/cases/legacy-golden.jsonl`) |
| `desktop` | 7 `.py` | 26 desktop Rust tests; headless `--check` parity case |
| `split` | 5 `.py` | split-engine unit tests + `split-engine-decision` parity case |
| `sycl` | 4 `.py` | engine backend unit tests; no platform-specific sycl parity case |
| `time_skip` | 3 `.py` | timeskip unit tests + local state-machine case |
| `data` / `fixtures` / `core` | 2 / 1 / 1 `.py` | fixture helpers in parity/control tests |

Test-count comparison is structural, not a claim of equal coverage: Reference's
suite is Python integration-heavy (server/terminal/desktop), BitInf's is Rust
unit-test-heavy plus the 69-case differential harness.

## 2. Top-level and nested CLI inventory

- Reference top-level commands: **29**
- BitInf top-level commands: **32**
  - shared: **29** (all Reference top-level names now present, including a real
    `connect` command)
  - intentional BitInf extras: `help`, `host`, `version`
- Nested Reference commands still missing in BitInf: **none**. `downloads worker`
  now exists (foreground `--state` worker plus `--detach`; Reference's hidden
  worker has only `--owner-pid`). `config show` is supported by BitInf as a
  positional action and is recognized by the harness probe (`<cmd> <sub> --help`).
- BitInf-only nested commands (documented, not counted as violations):
  `bench list`; `code info`; `drafting inspect`; `install apply/dry-run/feed/
  plan/validate`; `launch plan/show/start/stop/validate`; `ops info`; `presets
  validate`; `split-engine show/validate/plan`; `timeskip cancel`.

### Nested action status

| Group | Reference/BitInf status | Evidence |
| --- | --- | --- |
| `components plan/verify/backends/engine` | PASS (differential) | `nested-components-parity` |
| `components engines` | both exit 0; output shapes differ | `nested-components-library-actions` |
| `components use/remove/rollback/install-file` | FAIL: missing-engine exit code 5 in BitInf vs 2 in Reference; `install-file` 2 vs 5 | same case |
| `profile create/list/set/use-config/history/rollback` | PASS, exact normalized payloads and revisions | `nested-profile-lifecycle` |
| `profile show/validate` | exit 0 both; BitInf adds `kind`/`path` and full revision, validate schema differs from Reference's plan | inspected, not in the lifecycle sequence |
| `profile edit` | needs an editor; not exercised | gap |
| `connection create/set/list/show` | PASS on shared fields | `nested-connection-set` |
| `models explain` | FAIL: BitInf exit 5 vs Reference exit 0 report | `nested-models-actions` |
| `models import --plan` | both exit 5 / `ok=false` / dict plan; schemas differ | same case |
| `models remove/reset` | FAIL: BitInf reports not ported (exit 5); Reference 2/0 | same case |
| `models list --installed/--served/--json/--quiet` | UNSUPPORTED: BitInf only `--install-dir/--output` | `nested-profile-lifecycle` sub-check |
| `models update/move-to-main/move` | BitInf typed refusal / stubs; Reference live updater | gap matrix, not exercised |
| `engine calibrate --plan` | FAIL: `tool_available=false` vs Reference `true` | `nested-engine-calibrate-plan` |
| `engine calibrate --measure/--apply/--rollback` | not ported; needs engine/measurement | gap matrix |
| `runtime start --plan` | both succeed; BitInf flat plan vs Reference nested launch plan | `nested-runtime-plan` |
| `runtime status` | FAIL: Reference `ok/state=stopped` vs BitInf exit 5 missing launch state | same case |
| `runtime stop --plan` | FAIL exit code 6 vs 5 | same case |
| `runtime cleanup` | both exit 0 / `ok=true`; shapes differ | same case |
| `runtime verify/restart/cleanup(started)` | live owner-lifecycle not exercised | `crates/bitinf-cli/src/nested_cmd.rs:3250` |
| `downloads worker` | PASS for help + empty-queue lifecycle + list; queued-item schema parity UNSUPPORTED | `downloads-worker`; Reference `terminal/reference_control/download_service.py` |
| `ops/timeskip/tune/presets` live actions | BitInf coverage is partial / state-machine local; no full differential | `crates/bitinf-cli/src/nested_cmd.rs` |

## 3. API route inventory

Reference baseline path literals in `terminal/serve/server.py`: **41** distinct
quoted paths (including non-API filesystem paths such as `/dev/shm`, `/fonts/`,
`/sys/class/kfd/...`). BitInf `server.rs` router: **26 unique API paths** plus
the static Web UI router.

BitInf implements the Reference route families:

- `/health`, `/api/health`, `/v1/status`, `/metrics`
- `/v1/models`, `/v1/models/{id}`, `/v1/models/load`, `/v1/models/unload`,
  `/v1/engine/status`, `/api/engine/status`
- `/v1/chat/completions`, `/v1/messages`, `/v1/messages/count_tokens`,
  `/v1/responses`, `/v1/responses/{id}`
- `/config`, `/settings`, `/mcp`, `/mcp/tools`, `/mcp/call`,
  `/api/expert-heat`, `/api/requests`, `/stats`, `/api/monitor/status`,
  `/v1/images/status`, `/v1/images/generations`
- static Web UI pages/assets

Reference routes not exposed by BitInf (from the route inventory and probe):

| Reference route | BitInf behavior |
| --- | --- |
| `/v1/telemetry` | 404; BitInf monitor reads `/v1/status` + `/metrics` |
| `/v1/load`, `/v1/unload` | BitInf uses `/v1/models/load`, `/v1/models/unload` and `/v1/engine/status` |
| `/v1/vram`, `/slots`, `/slots/{action}`, `/props`, `/status`, `/completion` | not routed |
| `/api-monitor` | BitInf serves its own `/api-monitor` HTML in the extension path (probed 200), but not Reference's legacy API contract |
| `/metrics/prometheus` | not routed; BitInf `/metrics` is Prometheus |
| `/v1/images/files/{id}` | not routed; image generation/status routes exist |
| `/v1/v1/...` aliases, `/models` aliases | not routed |

Other observed route-state differences:

- `/config` on the engine-less fixture: Reference `404 {"error":{"message":"this
  server was started without a run config"}}`; BitInf `503
  {"error":{"message":"runtime config is not attached","type":
  "service_unavailable","code":"runtime_config_unavailable"}}`.
- `/v1/models/{id}` now implemented by BitInf and compared on success by
  `api-extension-routes`.
- `/settings` GET/POST and `/mcp` GET match Reference on shared fields; BitInf adds
  settings defaults to `/mcp` and has extra extension routes (`/mcp/tools`,
  `/stats`, `/api/expert-heat`, `/api/requests`, `/v1/images/status`,
  `/api/monitor/status`, `/mcp/call`), covered by `api-extension-routes`.

## 4. Prioritized missing user-visible behaviors

| Priority | Gap | User-visible effect | Reference | BitInf location |
| --- | --- | --- | --- | --- |
| P0 | `models explain` catalog lookup | Launch cannot explain where a model's files should live | `terminal/reference_cli/cli.py:604`; `terminal/reference_control/models.py` | `crates/bitinf-cli/src/nested_cmd.rs:1767` |
| P0 | `models remove` / `reset` | Cannot clean up custom models or restore model defaults | `terminal/reference_cli/cli.py:629,631`; `terminal/reference_control/model_reset.py`, `custom_models.py` | `crates/bitinf-cli/src/nested_cmd.rs:269,275` |
| P0 | Runtime owner lifecycle | Background start/status/stop/verify/restart of the serving daemon unavailable or inconsistent | `terminal/reference_control/management.py:193`; `terminal/reference_control/runtime.py` | `crates/bitinf-cli/src/nested_cmd.rs:3250,3480` |
| P0 | Engine calibration measurement | No decode sweep / report review / apply / rollback; plan says `tool_available=false` | `terminal/reference_control/calibration.py`; `terminal/tools/calibrate.py` | `crates/bitinf-cli/src/nested_cmd.rs:4680,5039` |
| P1 | Components install/use/remove/rollback | Engine library cannot be switched or cleaned up; missing-engine errors differ in exit code | `terminal/reference_control/engine_component.py`; `engine_library.py` | `crates/bitinf-cli/src/nested_cmd.rs` components actions |
| P2 | `downloads worker` queued-item schema | Empty-queue/help parity is green; Reference worker resolves catalog URLs from file keys while BitInf uses its own foreground queue request schema, so cross-implementation item execution is not compared | `terminal/reference_control/download_service.py` | `crates/bitinf-cli/src/downloads_cmd.rs` |
| P1 | `models list --installed/--served` | Cannot limit inventory to installed or currently served model | `terminal/reference_cli/cli.py` models list parser | `crates/bitinf-cli/src/models_cmd.rs` |
| P1 | Models import catalog/adoption | Scan preview works but adopting a model set is unavailable | `terminal/reference_control/models.py` | `crates/bitinf-cli/src/nested_cmd.rs:2227` |
| P2 | Runtime verify/restart semantics | `runtime verify --plan` on stopped profile returns exit 5 vs Reference 6; `runtime restart --plan` returns a 0 would-start plan vs Reference exit 3 not-managed | `terminal/reference_control/management.py:193`, `runtime.py` | `crates/bitinf-cli/src/nested_cmd.rs:3250+` |
| P2 | Components active-engine listing | After `components use`, subsequent `components engines` reports `active=null` while Reference reports the fixture engine active | `terminal/reference_control/engine_library.py` | `crates/bitinf-cli/src/nested_cmd.rs` components actions |
| P2 | Calibration report schema | BitInf local measure report (`kind=engine_calibration`) is rejected by Reference review (exit 5) while BitInf review echoes it; apply/rollback smoke path needs real engine | `terminal/reference_control/calibration.py` | `crates/bitinf-cli/src/nested_cmd.rs:5149,5228` |
| P2 | `/config` state envelope | Different 404/503 error envelope on engine-less server | `terminal/serve/server.py` | `crates/bitinf-serve/src/web_api_routes.rs` |
| P2 | Profile show/validate shape | Extra `kind`/`path`, full revision; validate returns inspection instead of Reference launch plan | `terminal/reference_cli/cli.py` profile handlers | `crates/bitinf-cli/src/nested_cmd.rs` |

## 5. Current harness status

`scripts/parity.py` now has **69 cases**: 68 PASS, 1 FAIL, 0 UNSUPPORTED at
top level (393 checks: 359 passed, 2 failed, 32 unsupported). All 65 prior
cases remain green. The one new FAIL is documented with the other new cases in
[parity-latest-features.md](parity-latest-features.md):

- `host-api-approval-tools-update-engine` (PASS): seeded approval/question
  transitions, custom instructions/command/server tools with approval reuse
  refusal and blocked-folder 403, local update feed check/apply, engine
  use/in-use removal refusal and update-pause resume.
- `nested-models-file-states` (FAIL): `models update` rewrites fixture config
  schema 1->2 + backup while Reference reports updated=false/unchanged;
  `models move --plan` exits 5 not-ported in BitInf; `models reset --yes` file
  state now matches.
- `api-legacy-props-config` (PASS): `/props` shared contract (n_ctx/alias extras
  differ) and `/config` GET/POST now match the 404 no-run-config envelope.
- `qwen3-hf-tokenizer` (PASS, BitInf-only): synthetic Qwen3-style HF BPE
  tokenizer with tiny GGUF; count_tokens=13, prompt_tokens=2, completion 'o'.
  Reference mock has no Qwen3 tokenizer, so differential parity is UNSUPPORTED.

Deterministic replay uses a frozen CLI binary, isolated HOME/XDG state per
side, and normalized temp paths/runtime fields. Two consecutive runs of the
69-case harness produce byte-identical report JSON and stdout.

## 6. Remaining prioritized gaps after this expansion

1. `runtime verify` / `runtime restart` stopped-profile semantics differ (new
   FAIL checks in `nested-runtime-owner`).
2. `components engines` active-engine reporting after `components use`
   (new FAIL check in `components-engine-library-lifecycle`).
3. Calibration report schema/apply-review interoperability; BitInf local hook
   report is not a Reference `reference.engine.calibration` report (new FAIL check in
   `engine-calibrate-local`).
4. Positive signed-feed `components update`, rollback after update, and live
   daemon ownership lifecycle remain untested with offline fixtures.
5. Manual profile show/validate shape extras and models-list envelope shape
   remain documented gaps even though semantic checks pass.
6. Reference legacy routes now PASS via `api-legacy-routes`; downloads worker
   queued-item cross-schema execution remains UNSUPPORTED.
