# Subagent task queue (20 slices)

Active children limit is 8; remaining slices are dispatched as slots free up.

Wave 1 (started): A01 config, A02 models, A03 discovery, A04 status, A05 download,
A06 process, A07 feed, A08 server.

Queued:
A09 api (serve/src/api.rs), A10 session (serve/src/session.rs), A11 monitor
(serve/src/monitor.rs), A12 auth (serve/src/auth.rs), A13 tui shell,
A14 tui overview, A15 tui monitor, A16 tui connect, A17 host_api, A18 workflows,
A19 engine boundary, A20 compat harness.
