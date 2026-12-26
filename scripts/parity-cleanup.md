# Reference-neutral parity configuration

`scripts/parity.py` discovers the reference tree without storing a legacy
product name in the harness:

- `BITINF_REFERENCE_ROOT` (or `REFERENCE_ROOT`, or `--reference-root`) selects
  the reference checkout. If both are unset, the harness scans sibling
  directories for a git checkout containing a `terminal/` CLI entry.
- `BITINF_REFERENCE_ENTRY` optionally selects the CLI entry file directly;
  otherwise the entry is discovered under `<root>/terminal/*.py` by looking
  for an argparse main script (excluding `conftest.py` and `setup.py`).
- The runtime token used for reference-specific comparisons (help/version,
  fixture schema names, env var prefixes and component ids) is derived from
  the discovered entry filename; it is not hard-coded in the script.
- `REFERENCE_SERVER_PYTHON` or `--reference-server-python` selects the
  interpreter with the reference server packages.

CI (`/.github/workflows/ci.yml`) checks out the optional reference into
`.reference/source` and sets `REFERENCE_ROOT` there. The reference repository
is supplied by the repository variable `BITINF_REFERENCE_REPOSITORY`; when it
is unset or checkout fails, the optional reference step is skipped and
reference-backed parity cases report UNSUPPORTED while deterministic checks
continue.

## Residual test-fixture note

The root `tests/golden/` directory still contains two legacy-prefixed fixture
file names, and the version fixture contains two legacy-token occurrences. They are retained because crate-owned
`crates/bitinf-compat/src/normalize.rs` compiles them with `include_str!` and
asserts the legacy command name in its normalization output. Removing or
renaming them requires a coordinated crate-side change.
