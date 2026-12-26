# Running the Reference server for parity

`scripts/parity.py` runs API success cases against two real loopback servers:

| Side | Command | Engine/model |
| --- | --- | --- |
| Reference baseline `4f07a6b18` | `python <snapshot>/terminal/serve/server.py --engine mock --host 127.0.0.1 --port PORT --script "Hello from mock."` | Reference `MockEngine` (no GPU, no pack) |
| BitInf | `bitinf serve --model <fixture>/tiny.gguf --tokenizer-dir <fixture>/tiny-tokenizer` | in-process tiny one-layer Llama GGUF (deterministic token `o`) |

Both are started on ephemeral `127.0.0.1` ports with an isolated `HOME`, and are
stopped after the case. The Reference server is taken from the same baseline
snapshot used by the CLI comparison, not from the checkout's working tree.

## Server packages

Reference's server imports `jinja2`, `yaml`, `regex`, `psutil`, `requests`,
`numpy` and `PIL`. The harness looks for an interpreter that has all of them,
in this order:

1. `--reference-server-python PATH` / `REFERENCE_SERVER_PYTHON`
2. `<reference checkout>/.venv-test/bin/python`
3. `<reference checkout>/.venv/bin/python`
4. `<BitInf>/scripts/.parity-venv/bin/python`
5. the harness interpreter (`sys.executable`)

The reference checkout on this machine already has `.venv-test` with every
server package, so no install was needed. If the checkout has no such venv,
create one:

```sh
python3 -m venv /Users/supre/Documents/tmp/BitInf/scripts/.parity-venv
/Users/supre/Documents/tmp/BitInf/scripts/.parity-venv/bin/python -m pip \
  install jinja2 regex pyyaml psutil requests numpy pillow
```

Then pass `--reference-server-python <BitInf>/scripts/.parity-venv/bin/python` or
set `REFERENCE_SERVER_PYTHON`. Without a suitable interpreter the five
`api-diff-*` cases report `UNSUPPORTED`; the rest of the harness still runs.

## Differential API cases

- `api-diff-telemetry`: `/health`, `/v1/status`, `/v1/models` common contract
- `api-diff-chat`: non-streaming `/v1/chat/completions` success, finish reason
  and completion-token count
- `api-diff-chat-sse`: streaming chunks, role delta, final finish reason and
  `data: [DONE]`
- `api-diff-dialect-errors`: invalid JSON on `/v1/messages` and `/v1/responses`
  (exact status/envelope/request-id contract)
- `api-diff-lifecycle`: initial loaded state, load while loaded, wrong-model
  404, unload and reload. Reference's mock engine cannot unload (it reports
  `status: "unsupported", loaded: true`) and BitInf cannot restart its stopped
  local engine (`409 model_busy`); those capability differences are recorded
  as UNSUPPORTED sub-checks while each side's own exact response is checked.
- `api-diff-anthropic-success`: valid `/v1/messages` JSON and named SSE events.
  Both return a `message` with `msg_*` id, assistant role, `max_tokens` stop
  reason, output_tokens 8 and the same 13-event SSE sequence
  (`message_start` … `message_stop`). The mock emits thinking blocks;
  the tiny model emits text blocks, which is recorded under gaps.
- `api-diff-responses-success`: valid `/v1/responses` JSON and SSE. Both return
  a `response` object with `resp_*` id, `incomplete` status/`max_output_tokens`,
  output_tokens 8, and the core SSE sequence `response.created`,
  `response.in_progress`, `response.output_item.added/done`,
  `response.incomplete`. Reasoning vs message item events differ by engine and
  are listed under gaps.
- `split-engine-decision`: `reference split-engine apply` vs `bitinf split-engine
  apply` on the non-GGUF fixture config. Both decide split=false/cards=0 with
  `written: null`, write no file, and share the "not a single GGUF file set"
  refusal reason. Positive split decisions require a Linux/Windows-AMD host
  with an installed engine/draft layer for Reference, so static-override positive
  decisions are documented as UNSUPPORTED.

Monitor JSON (`monitor-json-output`) compares Reference's `monitor --once --output
json` snapshot with BitInf's structured JSON snapshot on the same loopback
telemetry fixture (service/model/loaded/started, queue, engine, RAM, GPU).

Known intentional differences (model identity, response text, tokenizer and
context size) are listed under each case's `gaps`; the shared structure is what
is compared. Both servers are engine-less on the host: no GPU or real model
pack is required.

## Command-surface policy

`command-surface` is now a real comparison rather than UNSUPPORTED:

- every Reference top-level command must be present in BitInf;
- `help`, `host` and `version` are recognized BitInf-only product extras;
- clap aliases are parsed. An alias that shadows a Reference command name is **not**
  counted as coverage unless it implements the same command. Reference's `connect`
  is the harness-settings connector; BitInf's `connect` is only an alias of
  `connection` (offline connection records), so it is reported as a real missing
  command. Needed main.rs change: add a distinct `connect` subcommand (do not
  reuse the `connection` alias).
- nested command lists are inspected for every shared top-level command.
  Reference subcommands that BitInf exposes as positional actions (for example
  `config show`) are recognized by probing `<cmd> <sub> --help`; remaining
  nested gaps are listed in the case evidence/gaps, while top-level presence is
  the failing gate.

The dialect success cases also validate type-specific block/item shapes:
Anthropic `thinking` blocks (`thinking`/`signature`) vs `text` blocks (`text`),
matching SSE block/delta fields, and Responses `reasoning` vs `message` output
items plus reasoning/output delta events. `api-diff-chat` checks that
`usage.total_tokens == prompt_tokens + completion_tokens` and that the finish
reason is `stop` or `length` for both servers.
