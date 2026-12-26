# Host API and legacy telemetry/provider parity cases

These cases extend `scripts/parity.py` for the BitInf desktop host JSON API
(routes owned by the Rust host; Reference's equivalent desktop host is Node-based
and is not started by the Python baseline harness) and for the legacy telemetry
and provider/model identity contracts.

## `host-api-feature-routes`

Starts `bitinf host` with isolated `data-dir`/`models-dir`, an empty runtime
library, a seeded preview file (`data/previews/preview-1/note.txt`) and a
seeded `data/agent-pending.json` approval. No browser or file opener is
invoked. Checks typed contracts for:

- Provider catalog: `GET /api/providers` (>=20 rows, first `openai`, non-empty
  name), `GET /api/model-providers` (200), `POST /api/model-providers {}` ->
  400 error object.
- Local models: `POST /api/local-models/scan` (shape + canonical directory),
  `POST /api/local-models/inspect` (synthetic tiny GGUF -> typed 400
  `validation`), `GET /api/local-models/browse` (entries/shortcuts), and full
  CRUD: `POST /api/local-models` add, `GET /api/local-models`, `GET
  /api/local-models/{id}`, `PATCH` rename (`name` + `label`), `DELETE`,
  missing GET -> 404 typed error, re-add and `POST
  /api/local-models/remove`.
- Workspaces: `POST /api/workspaces`, `GET /api/workspaces`, `POST
  /api/workspaces/pick` with `workspaceId` (`source=workspace`), with `path`
  (`source=explicit`), and `{}` (typed 501 `folder_picker_unavailable`);
  `POST /api/workspace-index/refresh` (`indexedFiles >= 1`) and `GET
  /api/workspace-index`.
- Artifacts: `GET /api/artifacts/previews` sees the seeded preview and index;
  `POST /api/artifacts/sweep {"maxAgeMs":0}` removes it (`removed=1,kept=0`);
  second `GET` has empty previews and index.
- Agent pending: `GET /api/agent/pending` (by chat and all), `GET
  /api/agent/status` (`pendingApprovals=1`, `pendingQuestions=0`).
- Update pause: `POST /api/chat/pause-for-update` -> agent status paused true;
  `POST /api/chat/resume-after-update` -> paused false; `GET
  /api/updates/check` has `workflow` and `result`.
- Engine from-file: `POST /api/engine/from-file` rejects `.txt` with 400
  `validation`; accepts `engine.tar.gz` bytes with 202
  `kind=install-engine-file`, `state=error` (offline installer unavailable),
  saved path `incoming-engine/engine.tar.gz` and matching byte count; `GET
  /api/engine/job` returns same id; `GET /api/engines` reports unavailable;
  `POST /api/engines/use` returns 501 `engine_control_unavailable`.

Gaps/limits: synthetic tiny GGUF has an invalid tensor layout for positive
scan/inspect, so scan candidates are empty and inspect is a typed error; CRUD
uses a hand-built valid local-model reference record. A positive native engine
install/use and remote update download/apply are outside the offline host.

## `host-api-helper-queue`

Starts `bitinf host` with `BITINF_HOST_HELPER_PROCESS` set to a local script
that sleeps 3 seconds, reads the message from stdin, and prints
`reply <session>/<helper>: <message>`.

- `GET /helper/chat-a/helper-1` returns HTML with the session/helper constants
  and helper state endpoint.
- `POST /api/chat/helper/window` browser mode returns `available=true`,
  `opened=false`, `url=/helper/chat-a/helper-1` (does not launch a browser);
  window mode returns 501 `helper_window_unavailable`.
- Before any turn: helper state is inactive; `POST /api/chat/queue` returns
  409 `queue-idle`.
- While the helper process is active (state polled to `active=true`): queue add
  returns `queued=true` + id; queue list has one item; `GET
  /api/chat/queue?sessionId=chat-a&release=1` keeps the queue and returns
  `released=[]`; `POST /api/chat/queue/cancel` returns `cancelled=id` and empty
  queue.
- After the helper process finishes: reply matches
  `reply chat-a/helper-1: hello`, `process=true`, helper status done with two
  messages; idle `release=1` returns empty queue/released; helper state becomes
  inactive/done.

Gaps/limits: no real chat model/upstream turn; browser `open=true` and system
helper window opener are not invoked. Reference Node host parity is UNSUPPORTED.

## `api-legacy-telemetry-provider`

Starts the Reference mock reference server and BitInf tiny local model server.

- `GET /v1/telemetry` on both: 200, `schema_version=1`,
  `source=server-v1`, and top-level `instance`, `model`, `work`, `rates`,
  `totals`, `devices`. Shape extras differ (Reference topology/quality vs BitInf
  lifecycle/monitor/busy).
- `/v1/models` on both: 200 `object=list`; first entry has non-empty
  `id`/`owned_by` and `status.value=loaded`; `GET /v1/models/{id}` returns 200
  `object=model` with matching id.
- Provider owner strings differ by product (`reference` vs `bitinf`); the host
  provider catalog/model-provider route contracts are in
  `host-api-feature-routes`.

## Status

`scripts/parity.py` has **60 cases**: 60 PASS, 0 FAIL, 0 UNSUPPORTED at top
level; checks total 355 (326 passed, 0 failed, 29 unsupported sub-checks). All
57 prior cases remain green. Two consecutive runs with a frozen CLI binary
produce byte-identical report JSON and stdout.
