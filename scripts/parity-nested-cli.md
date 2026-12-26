# Nested CLI and desktop parity cases

These cases extend `scripts/parity.py` beyond the 41 baseline cases. They use
isolated temporary fixtures, wipe the fixture `HOME` between the Reference and
BitInf runs, normalise temp paths and runtime fields (`saved_at`, `*_epoch`),
and compare either exact parsed payloads or documented shared projections.

## `nested-components-parity`

- `components backends --output json`: compares the whole backend matrix with
  Reference. On this fixture Reference lists `sycl` on `linux-x86_64` **and**
  `windows-x86_64`; BitInf currently lists only `linux-x86_64`, so this check
  reports a real FAIL. The fix belongs in the nested command's backend matrix,
  not in the harness.
- `components engine --components-dir <empty> --output json`: both exit 5 and
  match envelope/dir/platform/backend/installed/problems/engine/usable;
  `backend_source` and the notice text differ and are documented gaps.
- `components verify --profile <run config> --output json`: shared report
  scalars, issues and same-name components are compared; Reference-only optional
  components (`monitor_tui`, `gpu_driver_probe`) are listed under gaps.
- `components plan <schema-1 manifest> --target linux-x86_64 --backend cpu
  --output json`: valid manifest fixture, both exit 0/usable=true and shared
  plan fields are compared (cache key, artifacts, platforms, entrypoint).

## `nested-profile-lifecycle`

Both sides run the same sequence against an empty fixture `HOME`, with the
reference first, then a wiped home for BitInf:

1. `profile create demo --from-config <config> --output json`
2. `profile list --output json`
3. `profile set demo parallel=8 --output json`
4. `profile history demo --output json`
5. `profile rollback demo --to <initial revision> --output json`
6. `profile list --output json`
7. `profile use-config demo --from-config <second config> --output json`
8. `profile list --output json`
9. `profile history demo --output json`

Exit codes, revisions and normalized JSON payloads must match at every step.
`saved_at`/`*_epoch` runtime values are replaced by a marker. The case also
probes Reference's `models list --installed/--served/--json/--quiet` flags; BitInf
currently exposes only `--install-dir/--output`, so those scope flags are
reported as an UNSUPPORTED sub-check rather than compared.

## `nested-connection-set`

Same wiped-home sequence for both CLIs:

1. `connection create demo --url http://127.0.0.1:8095 --output json`
2. `connection set demo url=http://127.0.0.1:9000 --output json`
3. `connection set demo prefix=/reference --output json`
4. `connection list --output json`
5. `connection show demo --output json`

Common fields are compared (connection body, revisions, schema_version/ok).
BitInf-only `path` and `connection_dir`/`count` fields are listed as gaps.

## `nested-engine-calibrate-plan`

Both run `engine calibrate --profile <config> --plan --output json`. The
read-only plan scalars and shared preflight components are compared. Reference
reports `tool_available=true` (the tools/calibrate.py file exists in the
baseline snapshot); BitInf's nested command currently hardcodes
`tool_available=false`, so this is reported as a real FAIL. Live
`--measure`/`--apply`/`--rollback` paths require an engine and are not run.

## `desktop-check`

Locates `bitinf-desktop` via `BITINF_DESKTOP_BIN`, beside the CLI binary, or in
`target/{debug,release}`. Runs only the headless contracts:

- `bitinf-desktop --help` exits 0 and advertises `--check`, `--model`, `--url`;
- `bitinf-desktop --check` exits 0 with `bitinf-desktop check: ok`,
  `mode: embedded`, the `/`, `/health` and `/web/app.js` 200 route checks and a
  `ui: N embedded assets, N bytes` line.

No window is opened. The Reference baseline has desktop sources but no equivalent
`bitinf-desktop` CLI, recorded as an UNSUPPORTED sub-check. If the binary is
not built the whole case is UNSUPPORTED.
