# Latest-feature parity extension

`scripts/parity.py` now has **69 cases**: 68 PASS, 1 FAIL, 0 UNSUPPORTED at
top level (checks: 393 total, 359 passed, 2 failed, 32 unsupported). All 65
prior cases remain green. The remaining FAIL is a new supported comparison in
`nested-models-file-states`.

## New cases

### `host-api-approval-tools-update-engine` — PASS

Starts BitInf host offline with seeded `agent-pending.json`, a local update
feed (`BITINF_HOST_UPDATE_FEED`), and a local schema-2 engine archive.

- **Approval / answer transitions**: seeded approval `call-1` and question
  `q-1` give agent status pendingApprovals=1/pendingQuestions=1. Bad approval
  body -> 400; wrong session -> 409 `approval-gone`; correct deny -> 200
  `{ok:true,decision:"deny",toolId:"call-1"}`; duplicate -> 409. Question
  answer: bad session -> 400 `bad-id`; missing callId -> 400 `validation`;
  missing question -> 409 `question-gone`; skip=true -> 200
  `{ok:true,skipped:true}`; duplicate -> 409; final pending counts 0/0.
- **Custom tools**: GET/PUT `/api/agent/tools` persist off/search/browser
  settings; `exa-secret` is not echoed (`search.keySet=true`). Instructions
  tool runs deterministic output; command tool requires approval (409
  `approval-required` with approvalId), appears in pending as
  `custom:Echo Input`, approve then rerun with `approvalId` succeeds with
  `exitCode=0`, `stdout="out:hello"`, and reusing the approval returns 409
  `approval-gone`. Blocking the host default workspace causes 403
  `tool_blocked`; clearing restores. A local server-kind tool flow
  (409 approval -> approval -> run) returns `stdout="srv:a:hi"`.
- **Update / engines**: POST `/api/updates/check` with appVersion/nowMs against
  the feed -> 200 `result.reference.status=available`, `latestVersion=v9.9.9`,
  workflow `update_available`. POST `/api/updates/apply` with the local archive
  -> 202 `kind=update-engine`, `state=done`, `result.engine.version=1.2.3`;
  agent status paused=true. GET `/api/engines` -> available with 1.2.3.
  POST `/api/engines/use {"reference":"1.2.3"}` -> 200 engine version 1.2.3;
  unknown remove -> 400; removing the active engine -> 409 `engine-in-use`;
  resume-after-update -> paused=false.

Reference's desktop host routes are Node-owned, so this is a BitInf typed-contract
case (UNSUPPORTED differential sub-check); no network/native engine process is
used.

### `nested-models-file-states` — FAIL

Runs on separate isolated install copies/HOMEs per side:

- PASS `models update --config <copy>/reference-demo.json` exit 0/ok=true on both.
- FAIL file state: Reference reports `updated=false`, leaves config bytes/schema
  unchanged (no backup); BitInf rewrites schema 1->2 and writes
  `reference-demo.json.bak`.
- FAIL `models move --plan --from <root> --install-dir <copy> moved-folder`:
  Reference exits 0 ok=true with a plan (even with no models); BitInf exits 5
  `models move is not ported`.
- PASS `models reset --yes` file state: both exit 0, `applied=true`, remove
  `reference-demo.json`, keep one timestamped reset backup, and leave
  engine/model files untouched.

### `api-legacy-props-config` — PASS

Against Reference mock vs BitInf tiny server:

- `/props`: both 200 with `default_generation_settings` dict, integer
  `total_slots` (both 1), non-empty `model_alias` and `chat_template`. Gap:
  `n_ctx` 32768 (Reference mock) vs 0 (BitInf tiny), alias differs by product, and
  BitInf adds template caps/modalities/autoload/build_info.
- `/config` GET and POST `{}`: both 404 with the exact same
  `this server was started without a run config` envelope (now matching).

### `qwen3-hf-tokenizer` — PASS (BitInf-only)

Creates a synthetic Qwen3-style HF tokenizer directory (`tokenizer.json` with
model type BPE/ByteLevel BPE, `vocab` from the tiny tokens, empty merges;
`chat_template.jinja` literal `hi`) and starts `bitinf serve` with the tiny
GGUF model.

- `GET /health` -> 200 service bitinf.
- `POST /v1/messages/count_tokens` -> 200 `input_tokens=13`.
- `POST /v1/chat/completions` max_tokens=1 -> 200 content `"o"`,
  `usage.prompt_tokens=2`, `completion_tokens=1` (tokenizer loaded and tiny
  model generated via the HF tokenizer path).

The Reference mock reference does not load a Qwen3 tokenizer; differential parity
is UNSUPPORTED. The workspace has no real downloaded Qwen3 weights/tokenizer
set, so this uses the synthetic Qwen3-style HF tokenizer fixture and tiny GGUF,
not a real Qwen3 model.

## Remaining gaps after this extension

1. `models update` apply rewrites the fixture config schema and adds a backup
   where Reference reports no update; `models move --plan` is still not ported
   (`nested-models-file-states` FAIL).
2. Real Qwen3 tokenizer/weights are not present; the HF BPE tokenizer path is
   covered only with a synthetic Qwen3-style fixture and the tiny GGUF model.
3. Host approvals/tools/update/engines are offline typed contracts; real LLM
   tool execution, helper open/system window, remote update download, native
   engine restart/install/use and Reference's Node host are not exercised.
4. Live `runtime --die-with-pid` owner-death behavior and detached daemon
   lifecycle remain untested; only plan/precondition grammar is covered.
5. Signed-feed `components update` / rollback-after-update and real engine
   calibration measure/apply/rollback need a full Reference folder/engine.
6. `downloads worker` queued-item cross-schema execution remains UNSUPPORTED;
   legacy telemetry shape/product extras remain documented gaps.
7. `models list` and `profile show/validate` envelope/shape extras remain gaps
   even where semantic checks pass.

Deterministic replay uses a frozen CLI binary; two consecutive 69-case runs
produce byte-identical report JSON and stdout.
