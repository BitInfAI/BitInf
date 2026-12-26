# BitInf porting guide

- Legacy reference checkout at revision `4f07a6b18` (main).
- Legacy layout: CLI/TUI, control plane, HTTP server, desktop host, and the
  C++/CUDA/HIP/SYCL/Metal reference engine.
- BitInf crates and ownership are listed in `AGENTS.md` and the task briefs.
- Shared types live in `bitinf-core`; slices depend on them instead of inventing
  competing schemas.
