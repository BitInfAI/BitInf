# Final parity audit cases

`scripts/parity.py` now has **65 cases**: 63 PASS, 2 FAIL, 0 UNSUPPORTED at
top level (checks: 381 total, 345 passed, 6 failed, 30 unsupported). All 60
previous cases stay green. Two FAILs are new supported comparisons that expose
remaining real gaps.

## New cases

### `api-config-state` — FAIL

Starts Reference mock and BitInf tiny servers (engine-less fixture) and probes
`/config` and `/settings`:

- `GET /settings` both 200 `{shared:false, defaults:{}}` (PASS).
- FAIL `GET /config`: Reference 404 `{error:{message:"this server was started
  without a run config"}}`; BitInf 503 `{error:{message:"runtime config is not
  attached", type:"service_unavailable", code:"runtime_config_unavailable"}}`.
- FAIL `POST /config {}`: Reference 404 same no-run-config error; BitInf 400
  `invalid_request_error` asking for `{"set": {...}}`.
- FAIL `POST /config {"set":{"parallel":2}}`: Reference 404; BitInf 503
  `runtime_config_unavailable`.
- FAIL `POST /settings {"defaults":{}}`: Reference 200 `{shared:false,
  defaults:{}}`; BitInf 503 `settings_unavailable`.

### `api-legacy-telemetry-shape` — PASS

Compares the deeper `/v1/telemetry` shape against Reference mock:

- PASS: `instance` shared keys server/id/state/boot_time, with state=ready and
  integer boot_time; model id/loaded identity; rates `answer_tok_s`/
  `answer_window_s`/`prefill_tok_s`; totals output_tokens/prompt_tokens/
  requests; devices is a list on both.
- PASS (after other-slice fixes): BitInf telemetry now carries model `context`
  and work `active`/`queued`/`slots_effective` in addition to the shared
  instance/model/rates/totals/devices fields; the case compares those shapes.
- Recorded extras: Reference top-level activity/devices shape/recent/sampled_at/
  ram/topology/quality; BitInf busy/loaded/lifecycle/monitor/service/started/
  uptime_s/version. Provider/model identity is already covered by
  `api-legacy-telemetry-provider` (`owned_by` differs by product).

### `nested-models-crud-positive` — FAIL

Runs the same commands on separate isolated install copies / HOMEs:

- PASS `models remove demo --install-dir <copy> --yes`: both exit 2, `ok=false`
  (demo is not a custom build).
- FAIL `models move --status`: Reference exits 0 `ok=true interrupted=null`;
  BitInf exits 5 `models move is not ported` (no file moved).
- PASS `models update --config <copy>/reference-demo.json --check` and `models
  move-to-main --config ... --check`: both exit 0/`ok=true`; payloads differ
  (Reference update/move null vs BitInf conservative schema 1->2 and route-change
  changes), recorded as gap.
- PASS `models reset demo --install-dir <copy> --yes`: both exit 0 `applied=true`.
- FAIL reset file state: Reference removes `reference-demo.json` and keeps a
  timestamped `reference-demo.json.reset-*.bak`; BitInf keeps `reference-demo.json`
  and writes `reference-demo.json.bak`.

### `host-api-agent-auth-engine` — PASS

Starts BitInf host offline (`no` native engine/provider calls):

- Agent tools: `GET /api/agent/tools` and `PUT /api/agent/tools {}` return
  200 with custom/groups lists; `POST /api/agent/tools/custom {}` returns 400;
  `PATCH`/`DELETE /api/agent/tools/custom/missing` return 400 error envelopes.
- Engine control: `GET /api/engine` 200; `GET /api/engine/status` 200 with
  running bool/status string; `GET /api/engine/export` schema
  `reference.engine/1`; `POST /api/engine/validate` invalid beginner config
  returns 200 `ok=false` with issues; `GET /api/engine/logs?limit=2` 200;
  `GET /api/engines` 200 status unavailable/engines []; `POST /api/engine/stop`
  200 status stopped/running=false.
- Auth/origin: `GET /v1/models` is 200 before a key is set; `POST /api/state`
  sets `serving.apiKey`; then `/v1/models` without auth is 401
  `unauthorized`, with `Authorization: Bearer` or `x-api-key` is 200;
  non-loopback `Origin: https://evil.example` is 403 `origin_forbidden`, while
  local `http://127.0.0.1:3000` is 200.

### `nested-runtime-die-with-pid` — PASS

With a saved profile on each side:

- `runtime start --profile demo --plan --die-with-pid 0|current-pid|999999`
  exits 0/`ok=true` with a plan on both.
- Non-integer PID, missing value, and
  `runtime restart ... --die-with-pid 123` (option unsupported on restart) all
  exit 2 on both, with no success payload.
- Gap: actual start with `--die-with-pid` (owner death stops the daemon) is a
  live process lifecycle and is not exercised.

## Remaining gaps after this audit

1. `/config` GET/POST and `POST /settings {defaults:{}}` state/status semantics
   differ on the engine-less fixture (new FAIL in `api-config-state`).
2. `models move --status` is not ported; `models reset --yes` leaves the run
   config in place while Reference removes it; update/move-to-main check payloads
   differ (new FAILs in `nested-models-crud-positive`).
4. Live `runtime --die-with-pid` owner-death behavior, detached daemon
   lifecycle, and real engine calibration measure/apply/rollback remain
   untested without a real engine/full Reference folder.
5. Positive signed-feed `components update`/rollback-after-update and native
   engine install/use are outside the offline fixtures.
6. Host routes are BitInf typed contracts; Reference's Node desktop host is not
   started by the Python baseline. Helper open/system window, real agent/LLM
   streaming, and browser/file openers are not exercised. Host `/api/engines/use`
   now returns a typed 400 for an empty request (updated in
   `host-api-feature-routes`).
7. `downloads worker` queued-item cross-schema execution and legacy telemetry
   extras (Reference topology/quality vs BitInf lifecycle/monitor) remain gaps.

Deterministic replay uses a frozen CLI binary; two consecutive 65-case runs
produce byte-identical report JSON and stdout.
