#!/usr/bin/env python3
"""Local and CI verification for the BitInf workspace.

Modes:
  --quick  cargo fmt --check, build the CLI, then run the fast CLI smoke
           checks (--help and an empty models-list fixture).
  --full   --quick checks plus cargo clippy, cargo test --workspace, a live
           `bitinf serve` /health probe, the differential parity harness
           (`scripts/parity.py`), and the BitInf compatibility e2e test.
           This is the default.

`--no-parity` skips the explicit differential parity harness and compat e2e
stage in --full mode. `cargo test --workspace` still runs the workspace tests.
Missing Reference trees are reported by parity.py as UNSUPPORTED and do
not turn a full run into a failure; the deterministic e2e test still runs.

The script uses only the Python standard library and works from any current
directory. It exits non-zero on the first failed check.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class CheckFailed(Exception):
    """A verification step failed."""


def shown(command: list[str]) -> str:
    return shlex.join(command)


def run_checked(command: list[str]) -> None:
    """Run a long-lived command with its output streamed to the terminal."""
    print(f"\n$ {shown(command)}", flush=True)
    try:
        result = subprocess.run(command, cwd=ROOT, check=False)
    except OSError as exc:
        raise CheckFailed(f"could not run {shown(command)}: {exc}") from exc
    if result.returncode != 0:
        raise CheckFailed(
            f"command exited with status {result.returncode}: {shown(command)}"
        )


def run_captured(command: list[str], timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
    """Run a short command and capture its UTF-8 output."""
    print(f"\n$ {shown(command)}", flush=True)
    try:
        return subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CheckFailed(f"could not run {shown(command)}: {exc}") from exc


def smoke_command(
    command: list[str],
    *,
    expect_stdout: tuple[str, ...] = (),
    timeout: float = 60.0,
) -> None:
    result = run_captured(command, timeout=timeout)
    stdout = result.stdout.rstrip()
    stderr = result.stderr.rstrip()
    if stdout:
        print(stdout, flush=True)
    if stderr:
        print(stderr, file=sys.stderr, flush=True)
    if result.returncode != 0:
        raise CheckFailed(
            f"smoke command exited with status {result.returncode}: {shown(command)}"
        )
    for needle in expect_stdout:
        if needle not in result.stdout:
            raise CheckFailed(
                f"smoke command output did not contain {needle!r}: {shown(command)}"
            )


def cargo_target_dir(cargo: str) -> Path:
    result = run_captured(
        [cargo, "metadata", "--no-deps", "--format-version", "1"], timeout=120.0
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise CheckFailed(f"cargo metadata failed: {detail}")
    try:
        metadata = json.loads(result.stdout)
        return Path(metadata["target_directory"])
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise CheckFailed(f"could not read target_directory from cargo metadata: {exc}") from exc


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def wait_for_health(proc: subprocess.Popen[str], port: int, timeout: float) -> tuple[dict[str, object] | None, str | None]:
    """Poll GET /health until it reports ok, the server exits, or timeout."""
    deadline = time.monotonic() + timeout
    last_error = "no response yet"
    while time.monotonic() < deadline:
        exit_status = proc.poll()
        if exit_status is not None:
            return None, f"server exited with status {exit_status}"

        connection: http.client.HTTPConnection | None = None
        try:
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1.0)
            connection.request("GET", "/health")
            response = connection.getresponse()
            status = response.status
            body = response.read()
        except (OSError, http.client.HTTPException) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if status != 200:
                last_error = f"GET /health returned HTTP {status}"
            else:
                try:
                    payload = json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    last_error = f"GET /health returned invalid JSON: {exc}"
                else:
                    if isinstance(payload, dict) and payload.get("status") == "ok":
                        return payload, None
                    last_error = f"unexpected /health response: {body!r}"
        finally:
            if connection is not None:
                connection.close()

        time.sleep(0.25)

    return None, f"/health stayed unavailable for {timeout:g}s ({last_error})"


def is_bind_conflict(output: str) -> bool:
    lowered = output.lower()
    return any(
        marker in lowered
        for marker in (
            "address already in use",
            "os error 98",
            "os error 10048",
            "winerror 10048",
        )
    )


def serve_smoke(binary: Path, startup_timeout: float = 30.0) -> None:
    """Start `bitinf serve`, assert /health is ok, then stop it."""
    attempts = 3
    for attempt in range(1, attempts + 1):
        port = free_loopback_port()
        command = [str(binary), "serve", "--host", "127.0.0.1", "--port", str(port)]
        print(f"\n$ {shown(command)}", flush=True)
        try:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except OSError as exc:
            raise CheckFailed(f"could not start {shown(command)}: {exc}") from exc

        payload: dict[str, object] | None = None
        health_error: str | None = None
        try:
            payload, health_error = wait_for_health(proc, port, startup_timeout)
        finally:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                output, _ = proc.communicate(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                output, _ = proc.communicate()

        if payload is not None:
            if output.strip():
                print(output.strip(), flush=True)
            print(f"health response: {json.dumps(payload, sort_keys=True)}", flush=True)
            return

        if attempt < attempts and is_bind_conflict(output):
            print(f"port {port} was taken while starting the server; retrying", flush=True)
            continue

        details = output.strip()
        message = f"serve health check failed on port {port}: {health_error}"
        if details:
            message = f"{message}\n{details}"
        raise CheckFailed(message)


def build_cli(cargo: str) -> Path:
    print("\n== CLI build ==", flush=True)
    run_checked([cargo, "build", "-p", "bitinf-cli", "--bin", "bitinf"])

    target_dir = cargo_target_dir(cargo)
    executable_name = "bitinf.exe" if os.name == "nt" else "bitinf"
    binary = target_dir / "debug" / executable_name
    if not binary.is_file():
        raise CheckFailed(f"built CLI was not found at {binary}")
    return binary


def cli_smoke(binary: Path, *, include_server: bool) -> None:
    print("\n== CLI smoke ==", flush=True)
    print("\n== bitinf --help ==", flush=True)
    smoke_command([str(binary), "--help"], expect_stdout=("Usage:",))

    print("\n== bitinf models list (empty fixture) ==", flush=True)
    with tempfile.TemporaryDirectory(prefix="bitinf-install-") as fixture:
        smoke_command([str(binary), "models", "list", "--install-dir", fixture])

    if include_server:
        print("\n== bitinf serve health ==", flush=True)
        serve_smoke(binary)


def print_parity_summary(report_path: Path) -> None:
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"parity summary unavailable: {exc}", flush=True)
        return
    summary = report.get("summary", {})
    print(
        "parity summary: "
        f"{summary.get('passed', 0)} PASS, "
        f"{summary.get('failed', 0)} FAIL, "
        f"{summary.get('unsupported', 0)} UNSUPPORTED, "
        f"{summary.get('total', 0)} total",
        flush=True,
    )
    reference = report.get("reference", {})
    if not reference.get("available"):
        print(
            "parity reference unavailable; differential comparisons are UNSUPPORTED: "
            f"{reference.get('reason')}",
            flush=True,
        )


def parity_and_e2e(cargo: str, binary: Path) -> None:
    print("\n== Differential parity harness ==", flush=True)
    with tempfile.TemporaryDirectory(prefix="bitinf-check-") as temp:
        # Freeze the CLI for the whole parity run. Another local build can
        # replace target/debug/bitinf while the harness is probing command
        # surfaces, which would make one case see two different binaries.
        snapshot = Path(temp) / binary.name
        shutil.copy2(binary, snapshot)
        report_path = Path(temp) / "parity-report.json"
        parity_command = [
            sys.executable,
            str(ROOT / "scripts" / "parity.py"),
            "--bitinf",
            str(snapshot),
            "--json",
            str(report_path),
        ]
        parity_failure: CheckFailed | None = None
        try:
            run_checked(parity_command)
        except CheckFailed as exc:
            parity_failure = exc
        print_parity_summary(report_path)
        if parity_failure is not None:
            raise parity_failure

    print("\n== Compatibility e2e test ==", flush=True)
    run_checked([cargo, "test", "-p", "bitinf-compat", "--test", "e2e"])


def verify(mode: str, *, include_parity: bool = True) -> None:
    cargo = os.environ.get("CARGO") or "cargo"
    if shutil.which(cargo) is None and not Path(cargo).is_file():
        raise CheckFailed(f"cargo was not found on PATH (CARGO={cargo!r})")

    print(f"BitInf verification mode: {mode}", flush=True)
    print(f"workspace: {ROOT}", flush=True)

    run_checked([cargo, "fmt", "--all", "--", "--check"])
    if mode == "full":
        run_checked([cargo, "clippy", "--workspace", "--all-targets"])
        run_checked([cargo, "test", "--workspace", "--no-fail-fast"])
    binary = build_cli(cargo)
    cli_smoke(binary, include_server=mode == "full")
    if mode == "full" and include_parity:
        parity_and_e2e(cargo, binary)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run BitInf formatting, lint, test, and CLI smoke checks.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "--quick       fmt + CLI --help + empty models-list fixture "
            "(no clippy/tests/serve/parity/e2e)\n"
            "--full        fmt + clippy + workspace tests + CLI smoke + parity + e2e\n"
            "--no-parity   skip the differential parity harness and compat e2e in --full\n"
            "Default: --full"
        ),
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--quick",
        action="store_true",
        help="run the fast format and CLI smoke checks only",
    )
    modes.add_argument(
        "--full",
        action="store_true",
        help="run every check, including clippy, tests, parity, e2e, and smoke (default)",
    )
    parser.add_argument(
        "--no-parity",
        action="store_true",
        help="skip the differential parity harness and compat e2e stage",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mode = "quick" if args.quick else "full"
    try:
        verify(mode, include_parity=not args.no_parity)
    except CheckFailed as exc:
        print(f"\nFAILED ({mode}): {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr, flush=True)
        return 130
    print(f"\nOK: BitInf {mode} verification passed.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
