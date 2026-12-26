#!/usr/bin/env python3
"""Differential parity harness: BitInf (Rust) against the Reference Python reference.

The reference is Reference's terminal CLI at baseline ``4f07a6b18``.  When the
checkout named by ``--reference-root`` is on a different revision, the baseline
tree is materialised from git objects into a cached snapshot directory, so the
checkout itself is never modified.

Every check is deterministic and offline apart from loopback HTTP against a
fake telemetry server started inside this process.  Commands that have no
Reference counterpart, and outputs whose shape intentionally differs, are
reported as UNSUPPORTED with a reason instead of being silently equated.
Comparisons that do run are reported as PASS or FAIL; the process exits 1 when
any check is FAIL.

Status rules per case:
  PASS         every supported comparison matched and at least one ran
  FAIL         a supported comparison differed (or a command crashed)
  UNSUPPORTED  no supported comparison exists or could run

Known gaps (fields/commands BitInf does not expose yet) are listed on each case
under ``gaps`` so a PASS never hides an unimplemented surface.  Temporary
paths, loopback ports, timestamps and process ids are normalised before
comparison and before they are written to the report.

Usage:
  python3 scripts/parity.py [--bitinf PATH] [--reference-root PATH]
                            [--reference-rev SHA] [--reference-python PATH]
                            [--json REPORT.json] [--timeout SECONDS]

Exit status: 0 no FAIL, 1 a real mismatch, 2 setup error (missing binary, etc.).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFERENCE_REV = "4f07a6b18"
REFERENCE_TOKEN = "reference"


def reference_entry_for(root: Path) -> Path | None:
    override = os.environ.get("BITINF_REFERENCE_ENTRY")
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_file() else None
    terminal = root / "terminal"
    if not terminal.is_dir():
        return None
    candidates = sorted(
        path
        for path in terminal.glob("*.py")
        if path.name not in {"conftest.py", "setup.py"}
    )
    for candidate in candidates:
        try:
            text = candidate.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "argparse" in text and "def main" in text:
            return candidate
    return candidates[0] if len(candidates) == 1 else None


def discover_reference_root() -> Path:
    configured = os.environ.get("BITINF_REFERENCE_ROOT") or os.environ.get("REFERENCE_ROOT")
    if configured:
        return Path(configured).expanduser()
    parent = REPO_ROOT.parent
    if parent.is_dir():
        for candidate in sorted(parent.iterdir()):
            if candidate == REPO_ROOT or not candidate.is_dir():
                continue
            if (candidate / ".git").exists() and reference_entry_for(candidate) is not None:
                return candidate
    return parent / "reference"

PASS = "PASS"
FAIL = "FAIL"
UNSUPPORTED = "UNSUPPORTED"

#: Top-level commands that exist in both CLIs and are exercised by this harness.
CORE_COMMANDS = ("serve", "models", "status", "scan", "update", "monitor")

#: Python packages Reference's server preflight requires (terminal/reference.py).
SERVER_PACKAGES = ("jinja2", "yaml", "regex", "psutil", "requests", "numpy", "PIL")

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
PREVIEW_LIMIT = 2400

STATUS_FIXTURE = {
    "service": "reference",
    "model": "qwen3-30b",
    "version": "0.1.0",
    "started": 100,
    "uptime_s": 42,
    "loaded": True,
}

MODELS_FIXTURE = {
    "object": "list",
    "data": [
        {"id": "qwen3-30b", "object": "model", "created": 100, "owned_by": "reference"}
    ],
}

METRICS_FIXTURE = {
    "live": {
        "state": "reading",
        "queued": 2,
        "prompt_read": 5,
        "prompt_total": 10,
    },
    "engine": {"model": "qwen3-30b", "version": "8.0.0"},
    "hardware": {
        "gpu_util": 50.0,
        "gpu_mem_used": 2 * GIB,
        "gpu_mem_total": 8 * GIB,
        "gpu_temp": 60.0,
        "gpu_power": 100.0,
        "cpu_pct": 12.0,
        "ram_used": 4 * GIB,
        "ram_total": 16 * GIB,
    },
    "hardware_static": {
        "gpu_name": "Test GPU",
        "gpu_count": 1,
        "cores": 8,
        "threads": 16,
        "cpu_name": "Test CPU",
    },
}


FEED_FIXTURE = {
    "schema_version": 1,
    "channel": "stable",
    "sequence": 7,
    "generated_at": "2026-11-06T00:00:00Z",
    "expires_at": None,
    "engine": {
        "packages": [
            {
                "version": "0.2.12",
                "platform": "linux-x86_64",
                "backend": "cuda",
                "variant": "cuda13",
                "archs": ["sm_86"],
                "min_driver": {"nvidia": "570.0"},
                "min_runtime": "0.1.40",
                "build_id": "build-0.2.12",
                "format": "tar.gz",
                "url": "/engine.bin",
                "size": 5,
                "sha256": "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824",
                "manifest_sha256": "b" * 64,
                "installed_bytes": 20,
                "notes": "",
            }
        ]
    },
    "control": {
        "version": "0.2.9",
        "packages": [
            {
                "platform": "linux-x86_64",
                "format": "tar.gz",
                "url": "/control.tar.gz",
                "size": 11,
                "sha256": "9d53d84b8c3865a2482f7300ba0d23b399b88548b24216c64e0821bf45fe4019",
                "installed_bytes": 20,
                "entry": "reference.py",
            }
        ],
    },
}


DOWNLOAD_HELLO = b"hello"
DOWNLOAD_RESUMED = b"resumed"
HELLO_SHA256 = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
CHAT_COMPLETION_FIXTURE = {
    "id": "chatcmpl-fixture",
    "object": "chat.completion",
    "model": "mock-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
}

#: Native fake engine used by lifecycle/launch/chat cases. It speaks the same
#: READY/GEN/T/DONE/QUIT protocol as the Rust serve tests and emits token ids
#: 0,1,2,2,3, which the companion tokenizer decodes as "hello".
FAKE_ENGINE_SOURCE = r"""use std::io::{self, BufRead, Write};

fn main() {
    println!("INFO model=fake depth=2");
    println!("READY 4096 stop hold");
    let _ = io::stdout().flush();
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break; };
        let command = line.split_whitespace().next().unwrap_or("");
        match command {
            "GEN" => {
                for token in ["0", "1", "2", "2", "3"] {
                    println!("T {token}");
                }
                println!("DONE 5 5 1.0 2.0 stop");
            }
            "PING" => println!("INFO pong=1"),
            "QUIT" => break,
            _ => {}
        }
        let _ = io::stdout().flush();
    }
}
"""


class Normalizer:
    """Stable stand-ins for machine-local values in captured output."""

    def __init__(self, root: Path) -> None:
        roots = {str(root), os.path.realpath(str(root))}
        forms: set[str] = set()
        for raw in roots:
            form = raw.rstrip("/\\")
            if not form:
                continue
            variants = {form}
            if os.name == "nt" or "\\" in form:
                variants.add(form.replace("\\", "/"))
                variants.add(form.replace("/", "\\"))
                if len(form) >= 2 and form[1] == ":":
                    variants.add(form[0].lower() + form[1:])
                    variants.add(form[0].upper() + form[1:])
                if not form.startswith("\\\\?\\") and (
                    len(form) >= 2 and form[1] == ":"
                ):
                    variants.add("\\\\?\\" + form)
            for variant in variants:
                forms.add(variant)
                # JSON strings escape Windows backslashes as two characters.
                forms.add(json.dumps(variant, ensure_ascii=False)[1:-1])
                forms.add(json.dumps(variant, ensure_ascii=True)[1:-1])
        self._forms = sorted((form for form in forms if form), key=len, reverse=True)

    def text(self, value: str) -> str:
        text = str(value).replace("\r\n", "\n").replace("\r", "\n")
        for form in self._forms:
            text = text.replace(form, "<TEMP_DIR>")
        # Rust canonicalize on Windows may add a verbatim prefix or change the
        # drive-letter case; catch the fixture root even when the spelling
        # differs from the forms above. This also catches a preview truncated
        # inside the random fixture suffix.
        text = re.sub(
            r"(?i)(?:[A-Za-z]:)?[\\/][^\s\"'<>\r\n]*?bitinf-parity-[A-Za-z0-9_-]*",
            "<TEMP_DIR>",
            text,
        )
        text = re.sub(
            r"(?i)(?:[A-Za-z]:)?[\\/][^\s\"'<>\r\n]*bitinf-snapshot",
            "<BITINF_BIN>",
            text,
        )
        text = re.sub(
            r"(?i)\b(127\.0\.0\.1|localhost|\[::1\]):(\d+)\b",
            r"\1:<PORT>",
            text,
        )
        text = re.sub(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?"
            r"(?:Z|[+-]\d{2}:?\d{2})?",
            "<TIMESTAMP>",
            text,
        )
        text = re.sub(r"\b\d{2}:\d{2}:\d{2}\b", "<TIME>", text)
        text = re.sub(
            r"(?i)\b(pid|ppid)(\s*[:=]\s*|\s+)\d+",
            lambda match: match.group(1) + match.group(2) + "<PID>",
            text,
        )
        return text

    def evidence_text(self, value: str) -> str:
        """Text stored in the report: hide run-specific ids, times and digests."""
        text = self.text(value)
        text = re.sub(
            r'"((?:pid|ppid|launcher_pid))"\s*:\s*\d+',
            r'"\1":"<PID>"',
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r'"((?:started_at|finished_at|created_at|updated_at|created|started|'
            r'createdat|updatedat|loadedat|savedat|exportedat|completedat|'
            r'uptimesec|timestamp|time|at))"\s*:\s*-?\d+(?:\.\d+)?',
            r'"\1":"<TIMESTAMP>"',
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\breq_[0-9a-fA-F]+\b", "<REQUEST_ID>", text)
        text = re.sub(r"\bchatcmpl-[0-9a-fA-F]+\b", "<COMPLETION_ID>", text)
        text = re.sub(r"\bmsg_[0-9a-fA-F]+\b", "<MESSAGE_ID>", text)
        text = re.sub(r"\bresp_[0-9a-fA-F]+\b", "<RESPONSE_ID>", text)
        text = re.sub(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
            r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
            "<UUID>",
            text,
        )
        text = re.sub(r"\bop-\d+-\d+\b", "<OPERATION_ID>", text)
        text = re.sub(r"\bjob-[0-9a-fA-F]{16}\b", "<JOB_ID>", text)
        text = re.sub(r"\bruntime-\d+-[0-9a-fA-F]+\b", "<RUNTIME_ID>", text)
        text = re.sub(r"\b[0-9a-f]{64}\b", "<SHA256>", text)
        text = re.sub(r"\b[0-9a-f]{32}\b", "<ID32>", text)
        text = re.sub(r"\b[0-9a-f]{16}\b", "<ID16>", text)
        return text

    def obj(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.obj(item) for item in value]
        if isinstance(value, dict):
            return {key: self.obj(item) for key, item in value.items()}
        return value


def short(value: Any, limit: int = 220) -> str:
    """Deterministic one-line rendering for a detail string."""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    text = text.replace("\n", "\\n")
    if len(text) > limit:
        text = text[:limit] + "…"
    return text


def preview(text: str, limit: int = PREVIEW_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def run_process(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            argv,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "argv": [str(part) for part in argv],
            "exit_code": 124,
            "stdout": _text(exc.stdout),
            "stderr": _text(exc.stderr)
            + f"\nparity: command timed out after {timeout:g}s\n",
        }
    except OSError as exc:
        return {
            "argv": [str(part) for part in argv],
            "exit_code": 127,
            "stdout": "",
            "stderr": f"parity: could not start command: {exc}\n",
        }
    return {
        "argv": [str(part) for part in argv],
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def evidence(result: dict[str, Any], norm: Normalizer) -> dict[str, Any]:
    # Digests in evidence are replaced with a placeholder: fixture configs embed
    # the temporary root, so their SHA-256 changes per run. Comparison paths use
    # Normalizer.text/obj (without this replacement) and still compare digests.
    stdout = norm.evidence_text(result["stdout"])
    stderr = norm.evidence_text(result["stderr"])
    return {
        "argv": [norm.text(part) for part in result["argv"]],
        "exit_code": result["exit_code"],
        "stdout_sha256": sha256_text(stdout),
        "stderr_sha256": sha256_text(stderr),
        "stdout_preview": preview(stdout),
        "stderr_preview": preview(stderr),
    }


class Case:
    def __init__(
        self, case_id: str, title: str, normalizer: Normalizer | None = None
    ) -> None:
        self.id = case_id
        self.title = title
        self.normalizer = normalizer
        self.checks: list[dict[str, str]] = []
        self.gaps: list[str] = []
        self.evidence: dict[str, Any] = {}
        self.status = UNSUPPORTED

    def _stable(self, detail: str) -> str:
        text = str(detail)
        if self.normalizer is not None:
            text = self.normalizer.evidence_text(text)
        return re.sub(r"\breq_[0-9a-fA-F]+\b", "<REQUEST_ID>", text)

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append(
            {
                "name": name,
                "status": PASS if ok else FAIL,
                "detail": self._stable(detail),
            }
        )

    def unsupported(self, name: str, detail: str) -> None:
        self.checks.append(
            {"name": name, "status": UNSUPPORTED, "detail": self._stable(detail)}
        )

    def gap(self, text: str) -> None:
        if text not in self.gaps:
            self.gaps.append(text)

    def add_result(self, label: str, result: dict[str, Any], norm: Normalizer) -> None:
        self.evidence[label] = evidence(result, norm)

    def add_raw(self, label: str, value: Any) -> None:
        self.evidence[label] = value

    def finish(self) -> dict[str, Any]:
        if not self.checks:
            self.checks.append(
                {
                    "name": "no_checks",
                    "status": FAIL,
                    "detail": "the case produced neither a comparison nor an unsupported reason",
                }
            )
        statuses = [item["status"] for item in self.checks]
        if FAIL in statuses:
            self.status = FAIL
        elif PASS in statuses:
            self.status = PASS
        else:
            self.status = UNSUPPORTED
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "checks": self.checks,
            "gaps": self.gaps,
            "evidence": self.evidence,
        }


def summarize(mismatches: list[str]) -> str:
    if not mismatches:
        return "all compared values match"
    extra = len(mismatches) - 8
    text = "; ".join(mismatches[:8])
    if extra > 0:
        text += f"; (+{extra} more mismatches)"
    return text


def subset_mismatches(actual: Any, reference: Any, path: str) -> list[str]:
    """Every value BitInf reports must equal the reference value at that path."""
    if isinstance(actual, dict):
        if not isinstance(reference, dict):
            return [f"{path}: BitInf is an object but Reference is {short(reference)}"]
        mismatches: list[str] = []
        for key, value in actual.items():
            if key not in reference:
                mismatches.append(f"{path}.{key}: not present in Reference output")
            else:
                mismatches.extend(
                    subset_mismatches(value, reference[key], f"{path}.{key}")
                )
        return mismatches
    if isinstance(actual, list):
        if not isinstance(reference, list) or len(actual) != len(reference):
            return [
                f"{path}: BitInf list of {len(actual)} vs Reference "
                f"{short(reference)}"
            ]
        mismatches = []
        for index, (left, right) in enumerate(zip(actual, reference)):
            mismatches.extend(subset_mismatches(left, right, f"{path}[{index}]"))
        return mismatches
    if actual != reference:
        return [f"{path}: BitInf={short(actual)} Reference={short(reference)}"]
    return []


def common_mismatches(actual: Any, reference: Any, path: str) -> list[str]:
    """Compare only keys present on both sides; additions are reported as gaps."""
    if isinstance(actual, dict) and isinstance(reference, dict):
        mismatches: list[str] = []
        for key in sorted(set(actual) & set(reference)):
            mismatches.extend(
                common_mismatches(actual[key], reference[key], f"{path}.{key}")
            )
        return mismatches
    if isinstance(actual, list) and isinstance(reference, list):
        if len(actual) != len(reference):
            return [
                f"{path}: BitInf list of {len(actual)} vs Reference "
                f"{short(reference)}"
            ]
        mismatches = []
        for index, (left, right) in enumerate(zip(actual, reference)):
            mismatches.extend(common_mismatches(left, right, f"{path}[{index}]"))
        return mismatches
    if actual != reference:
        return [f"{path}: BitInf={short(actual)} Reference={short(reference)}"]
    return []


def added_keys(actual: dict[str, Any], reference: dict[str, Any]) -> set[str]:
    return set(actual) - set(reference)


def missing_keys(reference: dict[str, Any], actual: dict[str, Any]) -> set[str]:
    return set(reference) - set(actual)


class TelemetryServer:
    """Loopback /v1/status + /metrics + 404 /v1/telemetry fixture."""

    def __init__(self) -> None:
        self._paths: list[str] = []
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def _reply(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def _record(self) -> str:
                path = self.path.split("?", 1)[0]
                with owner._lock:
                    owner._paths.append(path)
                return path

            def do_GET(self) -> None:  # noqa: N802 - http.server naming
                path = self._record()
                if path == "/files/data.bin":
                    self._reply(200, DOWNLOAD_HELLO, "application/octet-stream")
                    return
                if path == "/files/resumed.bin":
                    self._reply(200, DOWNLOAD_RESUMED, "application/octet-stream")
                    return
                if path == "/v1/status":
                    status, payload = 200, STATUS_FIXTURE
                elif path == "/v1/models":
                    status, payload = 200, MODELS_FIXTURE
                elif path == "/metrics":
                    status, payload = 200, METRICS_FIXTURE
                elif path == "/feed.json":
                    status, payload = 200, FEED_FIXTURE
                else:
                    status, payload = 404, {"error": {"message": "not found"}}
                body = json.dumps(payload, sort_keys=True).encode("utf-8")
                self._reply(status, body, "application/json")

            def do_POST(self) -> None:  # noqa: N802 - http.server naming
                path = self._record()
                if path == "/v1/chat/completions":
                    body = json.dumps(CHAT_COMPLETION_FIXTURE, sort_keys=True).encode("utf-8")
                    self._reply(200, body, "application/json")
                else:
                    self._reply(
                        404,
                        b'{"error":{"message":"not found"}}',
                        "application/json",
                    )

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, name="parity-telemetry", daemon=True
        )
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def take_paths(self) -> list[str]:
        with self._lock:
            paths = list(self._paths)
            self._paths.clear()
        return paths

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


class Context:
    def __init__(
        self,
        *,
        bitinf: Path,
        python: str,
        reference_entry: Path | None,
        reference_available: bool,
        reference_reason: str | None,
        reference_token: str | None = None,
        fixture_root: Path,
        timeout: float,
        telemetry: TelemetryServer,
        server_python: str | None = None,
        server_python_reason: str | None = None,
    ) -> None:
        self.bitinf = bitinf
        self.python = python
        self.reference_entry = reference_entry
        self.reference_token = reference_token or (
            reference_entry.stem if reference_entry is not None else "reference"
        )
        self.baseline_root = reference_entry.parent.parent if reference_entry is not None else None
        self.server_python = server_python
        self.server_python_reason = server_python_reason
        self.reference_available = reference_available
        self.reference_reason = reference_reason
        self.fixture_root = fixture_root
        self.timeout = timeout
        self.telemetry = telemetry
        self.norm = Normalizer(fixture_root)
        self.env = child_env(fixture_root / "home")
        self.help_runs: tuple[dict[str, Any], dict[str, Any]] | None = None
        self.monitor_snapshot_run: dict[str, Any] | None = None
        self.fixtures: dict[str, Any] = {}
        self._fake_engine: Path | None = None
        self._fake_engine_error: str | None = None

    def fake_engine(self) -> tuple[Path | None, str | None]:
        """Compile a tiny native fake engine once per parity run.

        A native helper keeps engine-backed cases runnable on Windows, where
        executing the POSIX shell/Python fixture scripts would need a wrapper.
        """
        if self._fake_engine is None and self._fake_engine_error is None:
            self._fake_engine, self._fake_engine_error = compile_fake_engine(
                self.fixture_root
            )
        return self._fake_engine, self._fake_engine_error

    def fake_engine_config(self, label: str) -> tuple[Path, Path] | None:
        engine, error = self.fake_engine()
        if engine is None:
            self._fake_engine_error = error
            return None
        directory = self.fixture_root / f"{label}-fake-engine"
        tokenizer = directory / "tokenizer"
        write_fake_tokenizer(tokenizer)
        config = directory / "run.json"
        config.write_text(
            json.dumps(
                {
                    "exe": str(engine),
                    "tokenizer": str(tokenizer),
                    "args": [],
                    "model_name": "Mock Model",
                    "backend": "cpu",
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        return config, tokenizer

    def run(
        self, argv: list[str], env_extra: dict[str, str] | None = None
    ) -> dict[str, Any]:
        env = dict(self.env)
        if env_extra:
            env.update(env_extra)
        return run_process(
            argv, cwd=self.fixture_root, env=env, timeout=self.timeout
        )

    def run_bitinf(
        self, args: Iterable[str], env_extra: dict[str, str] | None = None
    ) -> dict[str, Any]:
        return self.run([str(self.bitinf), *args], env_extra=env_extra)

    def run_reference(
        self, args: Iterable[str], env_extra: dict[str, str] | None = None
    ) -> dict[str, Any]:
        if self.reference_entry is None:
            raise RuntimeError("Reference is unavailable")
        return self.run(
            [self.python, str(self.reference_entry), *args], env_extra=env_extra
        )

    def require_reference(self, case: Case) -> bool:
        if self.reference_available:
            return True
        case.unsupported(
            "reference_available",
            self.reference_reason or "Reference is unavailable",
        )
        return False


def child_env(home: Path) -> dict[str, str]:
    home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for key in list(env):
        lowered = key.lower()
        if lowered in ("http_proxy", "https_proxy", "all_proxy"):
            env.pop(key, None)
        elif lowered in ("pythonpath", "pythonhome"):
            env.pop(key, None)
        elif key.upper().startswith((f"{REFERENCE_TOKEN.upper()}_", "BITINF_")):
            env.pop(key, None)
    env.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "APPDATA": str(home / ".config"),
            "LOCALAPPDATA": str(home / ".local" / "share"),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_DATA_HOME": str(home / ".local" / "share"),
            "XDG_STATE_HOME": str(home / ".local" / "state"),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "NO_COLOR": "1",
            "TERM": "dumb",
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    return env


# ---------------------------------------------------------------------------
# Fixtures


def gpt2_byte_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte-to-printable-character table."""
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    code_points = list(byte_values)
    extra = 0
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            code_points.append(256 + extra)
            extra += 1
    return dict(zip(byte_values, map(chr, code_points)))


def write_fake_tokenizer(directory: Path) -> None:
    """A one-token-per-byte GPT-2 vocabulary whose first ids spell "hello"."""
    directory.mkdir(parents=True, exist_ok=True)
    byte_to_char = gpt2_byte_to_unicode()
    preferred = [ord("h"), ord("e"), ord("l"), ord("o")]
    order = preferred + [byte for byte in range(256) if byte not in preferred]
    vocab = {byte_to_char[byte]: index for index, byte in enumerate(order)}
    (directory / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    (directory / "merges.txt").write_text("", encoding="utf-8")
    (directory / "token_type.json").write_text(
        json.dumps([0] * 256), encoding="utf-8"
    )


def compile_fake_engine(root: Path) -> tuple[Path | None, str | None]:
    """Build a native fake engine so lifecycle cases run on all CI platforms."""
    compiler = os.environ.get("RUSTC") or shutil.which("rustc")
    if not compiler:
        return None, "rustc is not on PATH; engine lifecycle cases cannot build the fake engine"
    directory = root / "fake-engine"
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "fake_engine.rs"
    source.write_text(FAKE_ENGINE_SOURCE, encoding="utf-8")
    name = "fake-engine.exe" if os.name == "nt" else "fake-engine"
    output = directory / name
    result = run_process(
        [compiler, "--edition=2021", str(source), "-o", str(output)],
        cwd=root,
        env=os.environ.copy(),
        timeout=120.0,
    )
    if result["exit_code"] != 0 or not output.is_file():
        detail = (result["stderr"] or result["stdout"]).strip()
        return None, f"could not compile fake engine: {short(detail)}"
    return output, None


def gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def gguf_bytes(*, arch: str = "qwen4exp", split: tuple[int, int] | None = None) -> bytes:
    metadata = b""
    count = 1
    metadata += gguf_string("general.architecture") + struct.pack("<I", 8)
    metadata += gguf_string(arch)
    if split is not None:
        number, total = split
        metadata += gguf_string("split.no") + struct.pack("<I", 2)
        metadata += struct.pack("<H", number)
        metadata += gguf_string("split.count") + struct.pack("<I", 2)
        metadata += struct.pack("<H", total)
        count += 2
    header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 1)
    header += struct.pack("<Q", count) + metadata
    tensor = gguf_string("token_embd.weight") + struct.pack("<I", 1)
    tensor += struct.pack("<Q", 16) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    return header + tensor + b"\x00" * 64


TINY_TOKENS = [
    "h", "e", "l", "o", "x", "?", "<", "|", "i", "m", "_", "s", "t", "a", "r", ">",
    "u", "n", "d", "\u010a", "k", "/",
]


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def tiny_gguf_bytes() -> bytes:
    """One-layer Llama GGUF whose greedy output is always token id 3 ('o').

    Mirrors crates/bitinf-cli/src/local_serve.rs::tiny_gguf_bytes so the
    in-process BitInf serve path can be exercised without a GPU or pack.
    """
    vocab = len(TINY_TOKENS)
    d_model = 6
    metadata = b""
    count = 0

    def meta_str(key: str, value: str) -> None:
        nonlocal metadata, count
        metadata += _gguf_string(key) + struct.pack("<I", 8) + _gguf_string(value)
        count += 1

    def meta_u32(key: str, value: int) -> None:
        nonlocal metadata, count
        metadata += _gguf_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)
        count += 1

    def meta_f32(key: str, value: float) -> None:
        nonlocal metadata, count
        metadata += _gguf_string(key) + struct.pack("<I", 6) + struct.pack("<f", value)
        count += 1

    def meta_str_array(key: str, values: list[str]) -> None:
        nonlocal metadata, count
        metadata += _gguf_string(key) + struct.pack("<I", 9) + struct.pack("<I", 8)
        metadata += struct.pack("<Q", len(values))
        for value in values:
            metadata += _gguf_string(value)
        count += 1

    def f32(values: list[float]) -> bytes:
        return b"".join(struct.pack("<f", value) for value in values)

    zeros = [0.0] * (d_model * d_model)
    ones = [1.0] * d_model
    embeddings: list[float] = []
    for _ in range(vocab):
        embeddings.extend([1.0] + [0.0] * (d_model - 1))
    output = [0.0] * (vocab * d_model)
    output[3 * d_model] = 1.0
    tensors = [
        ("token_embd.weight", [d_model, vocab], f32(embeddings)),
        ("blk.0.attn_norm.weight", [d_model], f32(ones)),
        ("blk.0.attn_q.weight", [d_model, d_model], f32(zeros)),
        ("blk.0.attn_k.weight", [d_model, d_model], f32(zeros)),
        ("blk.0.attn_v.weight", [d_model, d_model], f32(zeros)),
        ("blk.0.attn_output.weight", [d_model, d_model], f32(zeros)),
        ("blk.0.ffn_norm.weight", [d_model], f32(ones)),
        ("blk.0.ffn_gate.weight", [d_model, d_model], f32(zeros)),
        ("blk.0.ffn_up.weight", [d_model, d_model], f32(zeros)),
        ("blk.0.ffn_down.weight", [d_model, d_model], f32(zeros)),
        ("output_norm.weight", [d_model], f32(ones)),
        ("output.weight", [d_model, vocab], f32(output)),
    ]

    meta_str("general.architecture", "llama")
    meta_str("general.name", "tiny local serve fixture")
    meta_u32("llama.embedding_length", d_model)
    meta_u32("llama.block_count", 1)
    meta_u32("llama.context_length", 128)
    meta_u32("llama.attention.head_count", 2)
    meta_u32("llama.attention.head_count_kv", 2)
    meta_u32("llama.attention.key_length", 3)
    meta_u32("llama.attention.value_length", 3)
    meta_u32("llama.rope.dimension_count", 2)
    meta_f32("llama.rope.freq_base", 10000.0)
    meta_u32("llama.feed_forward_length", d_model)
    meta_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    meta_u32("llama.vocab_size", vocab)
    meta_str_array("tokenizer.ggml.tokens", TINY_TOKENS)

    header = bytearray()
    header += b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<Q", len(tensors)) + struct.pack("<Q", count)
    header += metadata
    payload = bytearray()
    offsets: list[int] = []
    for _, _, data in tensors:
        offsets.append(len(payload))
        payload += data
    for (name, dims, _), offset in zip(tensors, offsets):
        header += _gguf_string(name) + struct.pack("<I", len(dims))
        for dim in dims:
            header += struct.pack("<Q", dim)
        header += struct.pack("<I", 0) + struct.pack("<Q", offset)
    data_offset = ((len(header) + 31) // 32) * 32
    header += b"\x00" * (data_offset - len(header))
    return bytes(header) + bytes(payload)


def write_tiny_model(root: Path) -> tuple[Path, Path]:
    tokenizer = root / "tiny-tokenizer"
    tokenizer.mkdir(parents=True, exist_ok=True)
    model = root / "tiny.gguf"
    model.write_bytes(tiny_gguf_bytes())
    vocab = {token: index for index, token in enumerate(TINY_TOKENS)}
    (tokenizer / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    (tokenizer / "merges.txt").write_text("", encoding="utf-8")
    (tokenizer / "token_type.json").write_text(
        json.dumps([0] * len(TINY_TOKENS)) + "\n", encoding="utf-8"
    )
    return model, tokenizer


def write_model_config(install: Path, fixture_root: Path) -> None:
    tokenizer = fixture_root / "tokenizer"
    pack = fixture_root / "pack"
    config = {
        "exe": str(fixture_root / "engine.bin"),
        "tokenizer": str(tokenizer),
        "args": ["--pack", str(pack)],
        "model_name": "Demo Model",
        "backend": "cpu",
    }
    (install / f"{REFERENCE_TOKEN}-demo.json").write_text(
        json.dumps(config, sort_keys=True) + "\n", encoding="utf-8"
    )
    (install / f"{REFERENCE_TOKEN}-broken.json").write_text("{not json\n", encoding="utf-8")


def preset_fixture(preset_id: str = "a" * 32, name: str = "Fast") -> dict[str, Any]:
    """A complete reference preset document the Reference baseline can list/show."""
    return {
        "schema": f"{REFERENCE_TOKEN}.preset/1",
        "id": preset_id,
        "name": name,
        "created": "2026-01-01T00:00:00+0000",
        "created_epoch": 100.0,
        "tuner": {"mode": "quick", "version": "1", "seconds": 900, "outcome": "improved"},
        "choices": {"model": "qwen3", "context": 32768},
        "identity": {},
        "slot": "fixture-slot",
        "settings": {
            "args": {"--kv": "q4_0"},
            "env": {"DEMO_VAR": "1"},
            "per_request": {"top_p": 0.9},
        },
        "answers": {"class": "exact", "fields": []},
        "baseline": {
            "args": {},
            "decode_tok_s": 60.0,
            "pp4k_tok_s": 1500.0,
            "pairs": 2,
            "noise_aa_decode": 0.004,
        },
        "measured": {
            "decode_tok_s": 64.0,
            "pp4k_tok_s": 1500.0,
            "pp_long_tok_s": 1400.0,
            "vram_peak_mib": 9000,
            "rss_peak_mib": 12000,
        },
        "recheck": {"last_ok": None},
    }


def make_fixtures(root: Path) -> dict[str, Any]:
    install = root / "install"
    empty_install = root / "empty-install"
    tokenizer = root / "tokenizer"
    pack = root / "pack"
    for directory in (install, empty_install, tokenizer, pack):
        directory.mkdir(parents=True, exist_ok=True)
    engine = root / "engine.bin"
    engine.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    os.chmod(engine, 0o755)
    (tokenizer / "vocab.json").write_text("{}\n", encoding="utf-8")
    (tokenizer / "merges.txt").write_text("m\n", encoding="utf-8")
    (tokenizer / "token_type.json").write_text("{}\n", encoding="utf-8")
    write_model_config(install, root)

    gguf_folder = root / "gguf"
    gguf_folder.mkdir(parents=True, exist_ok=True)
    (gguf_folder / "model.gguf").write_bytes(gguf_bytes())
    (gguf_folder / "custom-00001-of-00003.gguf").write_bytes(
        gguf_bytes(split=(0, 3))
    )
    single_folder = root / "gguf-single"
    single_folder.mkdir(parents=True, exist_ok=True)
    (single_folder / "only.gguf").write_bytes(gguf_bytes())

    home = root / "home"
    home.mkdir(parents=True, exist_ok=True)
    tiny_gguf, tiny_tokenizer = write_tiny_model(root)
    component_manifest = root / "component-manifest.json"
    component_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "demo-component",
                "version": "1.2.3",
                "kind": "engine",
                "backend": "cpu",
                "platforms": ["linux-x86_64"],
                "artifacts": [
                    {
                        "name": "engine.tar.gz",
                        "sha256": "a" * 64,
                        "bytes": 123,
                        "format": "tar.gz",
                    }
                ],
                "requires": [],
                "entrypoint": "bin/engine",
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    config2 = root / "reference-demo-copy.json"
    config2.write_bytes((install / f"{REFERENCE_TOKEN}-demo.json").read_bytes())

    return {
        "component_manifest": component_manifest,
        "config2": config2,
        "tiny_gguf": tiny_gguf,
        "tiny_tokenizer": tiny_tokenizer,
        "root": root,
        "install": install,
        "empty_install": empty_install,
        "tokenizer": tokenizer,
        "pack": pack,
        "engine": engine,
        "config": install / f"{REFERENCE_TOKEN}-demo.json",
        "gguf_folder": gguf_folder,
        "single_folder": single_folder,
        "status_saved": root / "reference-status-saved.json",
        "normalized_saved": root / "bitinf-normalized-status.json",
    }


# ---------------------------------------------------------------------------
# Reference resolution


def git_output(root: Path, args: list[str]) -> tuple[int, str, str]:
    completed = run_process(
        ["git", "-C", str(root), *args],
        cwd=root,
        env=os.environ.copy(),
        timeout=60.0,
    )
    return completed["exit_code"], completed["stdout"], completed["stderr"]


def commit_for(root: Path, revision: str) -> str | None:
    code, stdout, _ = git_output(root, ["rev-parse", f"{revision}^{{commit}}"])
    if code != 0:
        return None
    value = stdout.strip()
    return value or None


def extract_snapshot(root: Path, revision: str, destination: Path) -> str | None:
    """Extract terminal/ and engine/CMakeLists.txt at revision into a fresh dir."""
    temp = Path(tempfile.mkdtemp(prefix="bitinf-parity-snap-"))
    argv = [
        "git",
        "-C",
        str(root),
        "archive",
        revision,
        "terminal",
        "engine/CMakeLists.txt",
    ]
    process = subprocess.Popen(
        argv,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    error: str | None = None
    try:
        assert process.stdout is not None
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                name = member.name
                if name.startswith("/") or ".." in Path(name).parts:
                    raise ValueError(f"unsafe archive path {name!r}")
                target = temp / name
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = archive.extractfile(member)
                    if source is not None:
                        target.write_bytes(source.read())
        code = process.wait()
        stderr = _text(process.stderr.read() if process.stderr else b"")
        if code != 0:
            error = f"git archive {revision} failed: {stderr.strip()}"
    except Exception as exc:  # noqa: BLE001 - report the setup failure
        process.kill()
        process.wait()
        error = f"could not extract Reference {revision}: {exc}"
    if error is not None:
        shutil.rmtree(temp, ignore_errors=True)
        return error
    if destination.exists():
        shutil.rmtree(temp, ignore_errors=True)
        return None
    try:
        os.rename(temp, destination)
    except OSError:
        entry = reference_entry_for(destination)
        if destination.exists() and entry is not None:
            shutil.rmtree(temp, ignore_errors=True)
        else:
            shutil.rmtree(temp, ignore_errors=True)
            return f"could not publish snapshot {destination}"
    return None


def resolve_reference(
    root: Path, revision: str
) -> tuple[Path | None, str | None, str]:
    """Return (entry, error, source) using the reference tree's CLI entry."""
    if not root.is_dir():
        return None, f"Reference checkout not found: {root}", "missing"
    entry = reference_entry_for(root)
    if entry is None:
        return None, f"Reference CLI entry not found under {root / 'terminal'}", "missing"
    wanted = commit_for(root, revision)
    if wanted is None:
        return None, f"revision {revision} not found in {root}", "missing"
    head = commit_for(root, "HEAD")
    if head == wanted:
        return entry, None, "worktree"
    snapshot = Path(tempfile.gettempdir()) / f"bitinf-parity-reference-{wanted[:12]}"
    if reference_entry_for(snapshot) is None:
        error = extract_snapshot(root, wanted, snapshot)
        if error is not None:
            return None, error, "missing"
    snapshot_entry = reference_entry_for(snapshot)
    if snapshot_entry is None:
        return None, f"Reference CLI entry not found under {snapshot / 'terminal'}", "missing"
    return snapshot_entry, None, "snapshot"


def parse_bitinf_commands(help_text: str) -> set[str]:
    commands: set[str] = set()
    in_commands = False
    for line in help_text.splitlines():
        if line.strip() == "Commands:":
            in_commands = True
            continue
        if in_commands:
            if not line.strip():
                break
            match = re.match(r"^\s{2}([a-z][a-z0-9_-]*)\s", line)
            if match:
                commands.add(match.group(1))
    return commands


def parse_bitinf_aliases(help_text: str) -> dict[str, str]:
    """Map visible clap aliases to their top-level target command."""
    aliases: dict[str, str] = {}
    in_commands = False
    for line in help_text.splitlines():
        if line.strip() == "Commands:":
            in_commands = True
            continue
        if in_commands:
            if not line.strip():
                break
            match = re.match(r"^\s{2}([a-z][a-z0-9_-]*)\s", line)
            if not match:
                continue
            target = match.group(1)
            for group in re.findall(r"\[alias(?:es)?:\s*([^\]]+)\]", line):
                for alias in group.split(","):
                    name = alias.strip()
                    if name:
                        aliases[name] = target
    return aliases


def parse_reference_commands(help_text: str) -> set[str]:
    """Subcommand names from the argparse usage braces (not option choices)."""
    usage = help_text.split("\n\n", 1)[0]
    for match in re.finditer(r"\{([^{}]+)\}", usage):
        prefix = usage[: match.start()]
        # ``[--shell {bash,zsh,fish}]`` is an option choice, not a subcommand.
        if prefix.count("[") > prefix.count("]"):
            continue
        return {
            item.strip()
            for item in match.group(1).split(",")
            if item.strip()
        }
    return set()


# ---------------------------------------------------------------------------
# Cases


def case_root_help(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf = ctx.run_bitinf(["--help"])
    reference = ctx.run_reference(["--help"])
    ctx.help_runs = (bitinf, reference)
    case.add_result("bitinf_help", bitinf, ctx.norm)
    case.add_result("reference_help", reference, ctx.norm)
    case.check(
        "exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    bitinf_commands = parse_bitinf_commands(bitinf["stdout"])
    reference_commands = parse_reference_commands(reference["stdout"])
    case.check(
        "help_lists_commands",
        bool(bitinf_commands) and bool(reference_commands),
        f"bitinf={len(bitinf_commands)} commands, reference={len(reference_commands)} commands",
    )
    missing = [
        command
        for command in CORE_COMMANDS
        if command not in bitinf_commands or command not in reference_commands
    ]
    case.check(
        "shared_core_commands_advertised",
        not missing,
        "shared core commands served by both: "
        + ", ".join(CORE_COMMANDS)
        + (f"; missing: {', '.join(missing)}" if missing else ""),
    )
    case.check(
        "usage_header_present",
        "Usage:" in bitinf["stdout"]
        and f"usage: {ctx.reference_token}" in reference["stdout"],
        "bitinf prints 'Usage:', reference prints its argparse usage header",
    )
    case.gap(
        "Help text is CLI-specific (clap vs argparse) and is not byte-compared; "
        "only exit status, command availability and the shared core surface are checked."
    )


def case_root_version(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf = ctx.run_bitinf(["--version"])
    reference = ctx.run_reference(["--version"])
    case.add_result("bitinf_version", bitinf, ctx.norm)
    case.add_result("reference_version", reference, ctx.norm)
    case.check(
        "exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    bitinf_line = bitinf["stdout"].strip().splitlines()[0] if bitinf["stdout"].strip() else ""
    reference_line = reference["stdout"].strip().splitlines()[0] if reference["stdout"].strip() else ""
    ok = bool(re.match(r"^bitinf \d+\.\d+\.\d+(?:\s|$)", bitinf_line)) and bool(
        re.match(rf"^{re.escape(ctx.reference_token)} \d+\.\d+\.\d+(?:\s|$)", reference_line)
    )
    case.check(
        "both_print_name_and_version",
        ok,
        f"bitinf={short(bitinf_line, 120)}; reference={short(reference_line, 160)}",
    )
    case.gap(
        "Product identity and version strings intentionally differ: "
        f"{bitinf_line!r} vs {reference_line!r}; only the name+version shape is compared."
    )


def case_command_surface(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    if ctx.help_runs is None:
        ctx.help_runs = (ctx.run_bitinf(["--help"]), ctx.run_reference(["--help"]))
    bitinf, reference = ctx.help_runs
    case.add_result("bitinf_help", bitinf, ctx.norm)
    case.add_result("reference_help", reference, ctx.norm)
    bitinf_commands = parse_bitinf_commands(bitinf["stdout"])
    reference_commands = parse_reference_commands(reference["stdout"])
    bitinf_aliases = parse_bitinf_aliases(bitinf["stdout"])
    reference_only = sorted(reference_commands - bitinf_commands)
    bitinf_only = sorted(bitinf_commands - reference_commands)
    shared = sorted(bitinf_commands & reference_commands)
    intentional_extras = {"help", "host", "version"}
    unexpected_extras = sorted(set(bitinf_only) - intentional_extras)

    alias_notes: list[str] = []
    for name in reference_only:
        if name in bitinf_aliases:
            alias_notes.append(
                f"{name} is a BitInf alias of {bitinf_aliases[name]!r}, not a distinct implementation"
            )
    case.check(
        "all_reference_top_level_commands_present",
        not reference_only,
        "missing Reference top-level commands: "
        + (", ".join(reference_only) if reference_only else "none")
        + ("; " + "; ".join(alias_notes) if alias_notes else ""),
    )
    case.check(
        "bitinf_extras_are_intentional",
        not unexpected_extras,
        f"BitInf-only={bitinf_only}; expected intentional extras subset "
        f"{sorted(intentional_extras)}; unexpected={unexpected_extras}",
    )
    if "connect" in reference_only and "connect" in bitinf_aliases:
        bitinf_connect = ctx.run_bitinf(["connect", "--help"])
        reference_connect = ctx.run_reference(["connect", "--help"])
        bitinf_target = bitinf_aliases["connect"]
        case.add_result("bitinf_connect_help", bitinf_connect, ctx.norm)
        case.add_result("reference_connect_help", reference_connect, ctx.norm)
        bitinf_text = ctx.norm.text(bitinf_connect["stdout"])
        reference_text = ctx.norm.text(reference_connect["stdout"])
        semantic_match = (
            "Save, list, show, or validate offline connection records"
            in bitinf_text
            and "connection records" not in reference_text
        )
        case.check(
            "connect_alias_semantics_match_reference_command",
            not semantic_match,
            f"BitInf `connect` is an alias of `{bitinf_target}` and describes offline "
            "connection records; Reference `connect` is the harness-settings connector "
            "('Shows the settings file and environment an app needs...'). The alias "
            "does not implement Reference's `connect` command.",
        )

    nested_missing: dict[str, list[str]] = {}
    nested_extra: dict[str, list[str]] = {}
    nested_positional: list[str] = []
    nested_errors: list[str] = []
    nested_blocked: list[str] = []
    for command in shared:
        bitinf_help = ctx.run_bitinf([command, "--help"])
        reference_help = ctx.run_reference([command, "--help"])
        if bitinf_help["exit_code"] != 0:
            nested_errors.append(
                f"{command}: bitinf --help exit {bitinf_help['exit_code']}"
            )
            continue
        if reference_help["exit_code"] != 0:
            stderr = ctx.norm.text(reference_help["stderr"])
            if "missing packages the API server needs" in stderr:
                nested_blocked.append(command)
            else:
                nested_errors.append(
                    f"{command}: reference --help exit {reference_help['exit_code']}"
                )
            continue
        bitinf_subs = parse_bitinf_commands(ctx.norm.text(bitinf_help["stdout"]))
        bitinf_subs.discard("help")
        reference_subs = parse_reference_commands(ctx.norm.text(reference_help["stdout"]))
        if not bitinf_subs and not reference_subs:
            continue
        missing: list[str] = []
        for subcommand in sorted(reference_subs - bitinf_subs):
            probe = ctx.run_bitinf([command, subcommand, "--help"])
            if (
                probe["exit_code"] == 0
                and "Usage:" in ctx.norm.text(probe["stdout"])
            ):
                nested_positional.append(f"{command} {subcommand}")
            else:
                missing.append(subcommand)
        extra = sorted(bitinf_subs - reference_subs)
        if missing:
            nested_missing[command] = missing
        if extra:
            nested_extra[command] = extra
    case.check(
        "nested_help_parses_for_shared_commands",
        not nested_errors,
        summarize(nested_errors)
        if nested_errors
        else f"{len(shared)} shared commands parsed"
        + (f"; Reference help blocked for {nested_blocked}" if nested_blocked else ""),
    )
    case.add_raw(
        "command_surface",
        {
            "shared_top_level": shared,
            "reference_only": reference_only,
            "bitinf_only": bitinf_only,
            "intentional_bitinf_extras": sorted(intentional_extras),
            "unexpected_bitinf_extras": unexpected_extras,
            "bitinf_aliases": bitinf_aliases,
            "nested_missing_in_bitinf": nested_missing,
            "nested_supported_via_positional_action": nested_positional,
            "nested_bitinf_only": nested_extra,
            "nested_reference_help_blocked": nested_blocked,
        },
    )
    if reference_only:
        case.gap(
            "Real missing Reference top-level command(s): "
            + ", ".join(reference_only)
            + ". Needed main.rs change: add a distinct `connect` command implementing "
            "Reference's harness-settings connector; do not reuse the `connection` alias."
        )
    if bitinf_only:
        case.gap(
            "Intentional BitInf-only top-level commands: "
            + ", ".join(bitinf_only)
            + " (help is clap's built-in, version is the product version subcommand, "
            "host is the desktop host JSON API)."
        )
    if nested_missing:
        case.gap(
            "Reference nested commands without a BitInf counterpart: "
            + "; ".join(
                f"{command}: {', '.join(subs)}"
                for command, subs in sorted(nested_missing.items())
            )
        )
    if nested_extra:
        case.gap(
            "BitInf-only nested commands: "
            + "; ".join(
                f"{command}: {', '.join(subs)}"
                for command, subs in sorted(nested_extra.items())
            )
        )
    if nested_positional:
        case.gap(
            "Reference nested commands accepted by BitInf as positional actions: "
            + ", ".join(nested_positional)
        )
    case.gap(
        "Aliases are parsed from clap help; an alias that shadows a Reference command "
        "name is not counted as coverage unless the target implements the same "
        "command. Nested command gaps are documented; top-level presence is the "
        "gate for this case."
    )


def case_models_list_json(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    install = ctx.fixtures["install"]
    bitinf = ctx.run_bitinf(
        ["models", "list", "--install-dir", str(install), "--output", "json"]
    )
    reference = ctx.run_reference(
        ["models", "list", "--install-dir", str(install), "--output", "json"]
    )
    case.add_result("bitinf_json", bitinf, ctx.norm)
    case.add_result("reference_json", reference, ctx.norm)
    case.check(
        "exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("json_parses", False, f"invalid JSON: {exc}")
        return
    shared_top = (
        "schema_version",
        "ok",
        "scope",
        "install_dir",
        "install_dir_source",
        "install_dirs",
        "model_count",
        "discovery_limit",
    )
    mismatches = [
        f"{key}: BitInf={short(bitinf_value.get(key))} "
        f"Reference={short(reference_value.get(key))}"
        for key in shared_top
        if bitinf_value.get(key) != reference_value.get(key)
    ]
    case.check(
        "shared_top_level_fields_match",
        not mismatches,
        summarize(mismatches)
        if mismatches
        else "schema_version/ok/scope/install_dir(s)/source/model_count/discovery_limit match",
    )
    reference_rows = {row.get("id"): row for row in reference_value.get("models", [])}
    bitinf_rows = {row.get("id"): row for row in bitinf_value.get("models", [])}
    row_mismatches: list[str] = []
    if set(bitinf_rows) != set(reference_rows):
        row_mismatches.append(
            f"model ids: BitInf={sorted(bitinf_rows)} Reference={sorted(reference_rows)}"
        )
    for model_id, row in bitinf_rows.items():
        if model_id in reference_rows:
            row_mismatches.extend(
                common_mismatches(row, reference_rows[model_id], f"models.{model_id}")
            )
    case.check(
        "model_rows_match_on_bitinf_fields",
        not row_mismatches,
        summarize(row_mismatches) if row_mismatches else "id/name/component_status/error match",
    )
    case.check(
        "model_row_order_matches",
        [row.get("id") for row in bitinf_value.get("models", [])]
        == [row.get("id") for row in reference_value.get("models", [])],
        "BitInf row order "
        f"{[row.get('id') for row in bitinf_value.get('models', [])]} vs "
        f"Reference {[row.get('id') for row in reference_value.get('models', [])]}",
    )
    reference_only_keys: set[str] = set()
    bitinf_only_keys: set[str] = set()
    for model_id, row in bitinf_rows.items():
        if model_id in reference_rows:
            reference_only_keys |= missing_keys(reference_rows[model_id], row)
            bitinf_only_keys |= added_keys(row, reference_rows[model_id])
    if reference_only_keys:
        case.gap(
            "Reference models rows expose fields BitInf omits: "
            + ", ".join(sorted(reference_only_keys))
        )
    if bitinf_only_keys:
        case.gap(
            "BitInf models rows add fields Reference does not report: "
            + ", ".join(sorted(bitinf_only_keys))
        )
    case.gap(
        "JSON key order and spacing differ between the two encoders; comparison "
        "is on parsed JSON, not raw bytes."
    )


def case_models_list_human(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    install = ctx.fixtures["install"]
    bitinf = ctx.run_bitinf(["models", "list", "--install-dir", str(install)])
    reference = ctx.run_reference(["models", "list", "--install-dir", str(install)])
    case.add_result("bitinf_human", bitinf, ctx.norm)
    case.add_result("reference_human", reference, ctx.norm)
    case.check(
        "exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    reference_rows = [line for line in ctx.norm.text(reference["stdout"]).splitlines() if line.strip()]
    row_pattern = re.compile(r"^\S+  (?:present|invalid|missing_or_invalid)  ")
    bitinf_rows = [
        line
        for line in ctx.norm.text(bitinf["stdout"]).splitlines()
        if row_pattern.match(line)
    ]
    case.check(
        "model_rows_match",
        bitinf_rows == reference_rows,
        "rows equal"
        if bitinf_rows == reference_rows
        else f"BitInf={short(bitinf_rows)} Reference={short(reference_rows)}",
    )
    count_line = f"{len(reference_rows)} models found."
    case.check(
        "count_matches_reference_rows",
        count_line in bitinf["stdout"],
        f"expected BitInf sentence {count_line!r} for {len(reference_rows)} Reference rows",
    )
    case.gap(
        "BitInf adds a column header, a blank line, a count sentence and a status "
        "note around the same model rows; Reference prints only the rows."
    )


def case_models_list_empty(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    install = ctx.fixtures["empty_install"]
    bitinf_json = ctx.run_bitinf(
        ["models", "list", "--install-dir", str(install), "--output", "json"]
    )
    reference_json = ctx.run_reference(
        ["models", "list", "--install-dir", str(install), "--output", "json"]
    )
    bitinf_human = ctx.run_bitinf(["models", "list", "--install-dir", str(install)])
    reference_human = ctx.run_reference(["models", "list", "--install-dir", str(install)])
    case.add_result("bitinf_json", bitinf_json, ctx.norm)
    case.add_result("reference_json", reference_json, ctx.norm)
    case.add_result("bitinf_human", bitinf_human, ctx.norm)
    case.add_result("reference_human", reference_human, ctx.norm)
    case.check(
        "exit_codes_match",
        bitinf_json["exit_code"]
        == reference_json["exit_code"]
        == bitinf_human["exit_code"]
        == reference_human["exit_code"]
        == 0,
        f"bitinf json/human={bitinf_json['exit_code']}/{bitinf_human['exit_code']}, "
        f"reference json/human={reference_json['exit_code']}/{reference_human['exit_code']}",
    )
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf_json["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference_json["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("json_parses", False, f"invalid JSON: {exc}")
        return
    case.check(
        "empty_json_matches",
        bitinf_value == reference_value,
        "empty inventory JSON equal after path normalization"
        if bitinf_value == reference_value
        else f"BitInf={short(bitinf_value)} Reference={short(reference_value)}",
    )
    bitinf_text = ctx.norm.text(bitinf_human["stdout"])
    reference_text = ctx.norm.text(reference_human["stdout"])
    case.check(
        "empty_human_matches",
        bitinf_text == reference_text,
        "empty inventory human text equal after path normalization"
        if bitinf_text == reference_text
        else f"BitInf={short(bitinf_text)} Reference={short(reference_text)}",
    )


def case_models_inspect_json(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    install = ctx.fixtures["install"]
    common = ["models", "inspect", "demo", "--install-dir", str(install), "--output", "json"]
    bitinf = ctx.run_bitinf(common)
    reference = ctx.run_reference(common)
    case.add_result("bitinf_json", bitinf, ctx.norm)
    case.add_result("reference_json", reference, ctx.norm)
    case.check(
        "exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("json_parses", False, f"invalid JSON: {exc}")
        return
    mismatches: list[str] = []
    for key in ("schema_version", "ok", "scope", "install_dir"):
        if bitinf_value.get(key) != reference_value.get(key):
            mismatches.append(
                f"{key}: BitInf={short(bitinf_value.get(key))} "
                f"Reference={short(reference_value.get(key))}"
            )
    mismatches.extend(
        common_mismatches(
            bitinf_value.get("model", {}), reference_value.get("model", {}), "model"
        )
    )
    bitinf_components = bitinf_value.get("components", {})
    reference_components = reference_value.get("components", {})
    for key in ("source_config", "backend", "ok"):
        if bitinf_components.get(key) != reference_components.get(key):
            mismatches.append(
                f"components.{key}: BitInf={short(bitinf_components.get(key))} "
                f"Reference={short(reference_components.get(key))}"
            )
    if bitinf_components.get("issues") != reference_components.get("issues"):
        mismatches.append(
            "components.issues: "
            f"BitInf={short(bitinf_components.get('issues'))} "
            f"Reference={short(reference_components.get('issues'))}"
        )
    reference_by_name = {
        item.get("name"): item for item in reference_components.get("components", [])
    }
    bitinf_names = {
        item.get("name") for item in bitinf_components.get("components", [])
    }
    for item in bitinf_components.get("components", []):
        name = item.get("name")
        if name not in reference_by_name:
            mismatches.append(f"components.{name}: not present in Reference output")
        else:
            mismatches.extend(
                common_mismatches(item, reference_by_name[name], f"components.{name}")
            )
    case.check(
        "inspection_projection_matches",
        not mismatches,
        summarize(mismatches) if mismatches else "model/components shared fields match",
    )
    top_added = sorted(
        added_keys(bitinf_value, reference_value) - {"unsupported_fields"}
    )
    if top_added:
        case.gap(
            "BitInf inspect adds top-level fields Reference does not report: "
            + ", ".join(top_added)
        )
    unsupported = bitinf_value.get("unsupported_fields")
    if unsupported:
        case.gap(
            f"BitInf declares {len(unsupported)} Reference inspect fields unsupported: "
            + ", ".join(str(item) for item in unsupported)
        )
    reference_only = sorted(set(reference_by_name) - bitinf_names)
    if reference_only:
        case.gap(
            "Reference inspect reports components BitInf omits: "
            + ", ".join(str(name) for name in reference_only)
        )
    per_component_extra: set[str] = set()
    per_component_added: set[str] = set()
    for name in bitinf_names & set(reference_by_name):
        bitinf_item = next(
            item for item in bitinf_components["components"] if item.get("name") == name
        )
        per_component_extra |= missing_keys(reference_by_name[name], bitinf_item)
        per_component_added |= added_keys(bitinf_item, reference_by_name[name])
    if per_component_extra:
        case.gap(
            "Reference component entries expose fields BitInf omits: "
            + ", ".join(sorted(per_component_extra))
        )
    if per_component_added:
        case.gap(
            "BitInf component entries add fields Reference does not report: "
            + ", ".join(sorted(per_component_added))
        )
    case.gap(
        "JSON key order and spacing differ between the two encoders; comparison "
        "is on parsed JSON, not raw bytes."
    )


def case_models_inspect_human(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    install = ctx.fixtures["install"]
    common = ["models", "inspect", "demo", "--install-dir", str(install)]
    bitinf = ctx.run_bitinf(common)
    reference = ctx.run_reference(common)
    case.add_result("bitinf_human", bitinf, ctx.norm)
    case.add_result("reference_human", reference, ctx.norm)
    case.check(
        "exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    bitinf_lines = ctx.norm.text(bitinf["stdout"]).splitlines()
    reference_lines = ctx.norm.text(reference["stdout"]).splitlines()
    case.check(
        "headline_and_config_match",
        bitinf_lines[:2] == reference_lines[:2],
        f"BitInf={short(bitinf_lines[:2])} Reference={short(reference_lines[:2])}",
    )
    reference_count = next(
        (line for line in reference_lines if line.startswith("Components: ")), "missing"
    )
    bitinf_count = next(
        (line for line in bitinf_lines if line.startswith("Components: ")), "missing"
    )
    case.unsupported(
        "component_count_parity",
        f"Reference prints {reference_count!r}; BitInf prints {bitinf_count!r}. "
        "The difference is the optional/gpu-driver components listed in "
        "unsupported_fields, which are not ported.",
    )
    case.gap(
        "BitInf appends Missing parts, Issues, Component details and Unsupported "
        "fields sections; Reference's human inspect is three headline lines."
    )


def case_models_inspect_errors(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    install = ctx.fixtures["install"]
    variants = [
        ("unknown_id_human", ["models", "inspect", "ghost", "--install-dir", str(install)]),
        (
            "unknown_id_json",
            ["models", "inspect", "ghost", "--install-dir", str(install), "--output", "json"],
        ),
        (
            "invalid_id_json",
            ["models", "inspect", "../demo", "--install-dir", str(install), "--output", "json"],
        ),
    ]
    for label, args in variants:
        bitinf = ctx.run_bitinf(args)
        reference = ctx.run_reference(args)
        case.add_result(f"{label}_bitinf", bitinf, ctx.norm)
        case.add_result(f"{label}_reference", reference, ctx.norm)
        case.check(
            f"{label}_exit_code_matches",
            bitinf["exit_code"] == reference["exit_code"],
            f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
        )
        if args[-1] != "json":
            bitinf_message = bitinf["stderr"].strip().removeprefix("bitinf: ")
            reference_message = reference["stderr"].strip().removeprefix(
                f"{ctx.reference_token}: "
            )
            case.check(
                f"{label}_message_matches",
                bitinf_message == reference_message and bool(reference_message),
                f"BitInf={short(bitinf_message)} Reference={short(reference_message)}",
            )
            continue
        try:
            bitinf_value = ctx.norm.obj(json.loads(bitinf["stdout"]))
            reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
        except (json.JSONDecodeError, TypeError) as exc:
            case.check(f"{label}_json_parses", False, f"invalid JSON: {exc}")
            continue
        case.check(
            f"{label}_error_json_matches",
            bitinf_value == reference_value,
            "error envelopes equal (key order ignored)"
            if bitinf_value == reference_value
            else f"BitInf={short(bitinf_value)} Reference={short(reference_value)}",
        )
    case.gap(
        "Human error prefixes differ by program name (bitinf: vs reference:); only "
        "the message after the prefix is compared."
    )


def _scan_json_pair(case: Case, ctx: Context, path: Path, label: str, norm: Normalizer) -> None:
    bitinf = ctx.run_bitinf(["scan", str(path), "--output", "json"])
    reference = ctx.run_reference(["scan", str(path), "--output", "json"])
    case.add_result(f"{label}_bitinf_json", bitinf, ctx.norm)
    case.add_result(f"{label}_reference_json", reference, ctx.norm)
    if not (
        bitinf["exit_code"] == reference["exit_code"] == 0
    ):
        case.check(
            f"{label}_exit_codes_match",
            bitinf["exit_code"] == reference["exit_code"],
            f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
        )
        return
    case.check(f"{label}_exit_codes_match", True, "both exit 0")
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check(f"{label}_json_parses", False, f"invalid JSON: {exc}")
        return
    shared_top = (
        "schema_version",
        "ok",
        "path",
        "kind",
        "writes_nothing",
        "verify",
        "write_to",
        "folder",
    )
    mismatches = [
        f"{key}: BitInf={short(bitinf_value.get(key))} "
        f"Reference={short(reference_value.get(key))}"
        for key in shared_top
        if key in reference_value or key in bitinf_value
        if bitinf_value.get(key) != reference_value.get(key)
    ]
    case.check(
        f"{label}_shared_top_level_fields_match",
        not mismatches,
        summarize(mismatches)
        if mismatches
        else "schema_version/ok/path/kind/writes_nothing/verify/write_to/folder match",
    )
    reference_files = {item.get("name"): item for item in reference_value.get("files", [])}
    bitinf_files = {item.get("name"): item for item in bitinf_value.get("files", [])}
    file_mismatches: list[str] = []
    if set(bitinf_files) != set(reference_files):
        file_mismatches.append(
            f"file names: BitInf={sorted(bitinf_files)} Reference={sorted(reference_files)}"
        )
    for name, item in bitinf_files.items():
        if name in reference_files:
            file_mismatches.extend(common_mismatches(item, reference_files[name], f"files.{name}"))
    case.check(
        f"{label}_file_metadata_matches",
        not file_mismatches,
        summarize(file_mismatches)
        if file_mismatches
        else "name/path/bytes/role/format/arch/split match for every file",
    )
    reference_missing = sorted(
        item.get("name")
        for build in reference_value.get("builds", [])
        for item in build.get("missing", [])
        if item.get("name")
    )
    bitinf_missing = sorted(
        item.get("name") for item in bitinf_value.get("missing", []) if item.get("name")
    )
    case.check(
        f"{label}_missing_names_match",
        reference_missing == bitinf_missing,
        f"Reference={reference_missing} BitInf={bitinf_missing}",
    )
    reference_builds = {
        build.get("title"): build for build in reference_value.get("builds", [])
    }
    bitinf_sets = {item.get("name"): item for item in bitinf_value.get("sets", [])}
    state_mismatches: list[str] = []
    for name, build in reference_builds.items():
        if name not in bitinf_sets:
            state_mismatches.append(f"set {name}: absent in BitInf")
        elif build.get("state") != bitinf_sets[name].get("state"):
            state_mismatches.append(
                f"set {name}: BitInf={bitinf_sets[name].get('state')} "
                f"Reference={build.get('state')}"
            )
    case.check(
        f"{label}_build_states_match",
        not state_mismatches,
        summarize(state_mismatches)
        if state_mismatches
        else "every Reference build has a BitInf set with the same state",
    )
    extra_sets = sorted(set(bitinf_sets) - set(reference_builds))
    if extra_sets:
        case.gap(
            f"{label}: BitInf reports sets that Reference does not report as builds: "
            + ", ".join(str(name) for name in extra_sets)
        )
    reference_only = sorted(set(reference_value) - set(bitinf_value))
    bitinf_only = sorted(set(bitinf_value) - set(reference_value))
    case.gap(
        f"{label}: Reference-only scan JSON fields: {', '.join(reference_only) or 'none'}; "
        f"BitInf-only scan JSON fields: {', '.join(bitinf_only) or 'none'}"
    )
    file_extra: set[str] = set()
    file_added: set[str] = set()
    for name in set(bitinf_files) & set(reference_files):
        file_extra |= missing_keys(reference_files[name], bitinf_files[name])
        file_added |= added_keys(bitinf_files[name], reference_files[name])
    if file_extra:
        case.gap(
            f"{label}: Reference-only per-file fields: " + ", ".join(sorted(file_extra))
        )
    if file_added:
        case.gap(
            f"{label}: BitInf-only per-file fields: " + ", ".join(sorted(file_added))
        )
    case.unsupported(
        f"{label}_extended_json_schema_parity",
        "JSON schemas differ (Reference builds/problems/choices/use vs BitInf "
        "sets/issues/missing; Reference verified/build fields have no BitInf "
        "counterpart). Only shared fields are compared.",
    )


def _scan_human_pair(case: Case, ctx: Context, path: Path, label: str, names: list[str]) -> None:
    bitinf = ctx.run_bitinf(["scan", str(path)])
    reference = ctx.run_reference(["scan", str(path)])
    case.add_result(f"{label}_bitinf_human", bitinf, ctx.norm)
    case.add_result(f"{label}_reference_human", reference, ctx.norm)
    case.check(
        f"{label}_human_exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    bitinf_text = ctx.norm.text(bitinf["stdout"])
    reference_text = ctx.norm.text(reference["stdout"])
    absent = [
        name for name in names if name not in bitinf_text or name not in reference_text
    ]
    case.check(
        f"{label}_human_lists_files",
        not absent,
        "all fixture file names present in both outputs"
        if not absent
        else f"absent from at least one side: {absent}",
    )
    case.check(
        f"{label}_human_unchanged_sentence",
        "Your files are not changed." in bitinf_text
        and "Your files are not changed." in reference_text,
        "both outputs end with the unchanged-files sentence",
    )
    case.unsupported(
        f"{label}_human_text_parity",
        "Human wording, headings and model classification differ between the "
        "Reference scan summary and the BitInf typed summary; only shared file "
        "names and the unchanged-files sentence are compared.",
    )


def case_scan_gguf(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    folder = ctx.fixtures["gguf_folder"]
    single = ctx.fixtures["single_folder"]

    _scan_json_pair(case, ctx, folder, "folder", ctx.norm)
    _scan_json_pair(case, ctx, single, "single", ctx.norm)

    _scan_human_pair(
        case,
        ctx,
        folder,
        "folder",
        ["model.gguf", "custom-00001-of-00003.gguf", "custom-00002-of-00003.gguf", "custom-00003-of-00003.gguf"],
    )
    _scan_human_pair(case, ctx, single, "single", ["only.gguf"])

    reference_human = ctx.run_reference(["scan", str(single)])
    bitinf_human = ctx.run_bitinf(["scan", str(single)])
    case.add_result("single_classification_reference", reference_human, ctx.norm)
    case.add_result("single_classification_bitinf", bitinf_human, ctx.norm)
    reference_text = ctx.norm.text(reference_human["stdout"])
    bitinf_text = ctx.norm.text(bitinf_human["stdout"])
    if "Reference does not know this model" in reference_text and "found" in bitinf_text:
        case.gap(
            "Single unknown GGUF classification differs: Reference prints 'other ...' "
            "and 'Reference does not know this model...', BitInf prints a '<name>' "
            "heading and a 'found' line."
        )
    if "custom" in ctx.norm.text(
        ctx.run_reference(["scan", str(folder)])["stdout"]
    ):
        case.gap(
            "Folder scan: Reference prints only detected builds/other rows; BitInf "
            "prints a heading for every set, including a complete single model "
            "that Reference lists as 'other'."
        )


def case_status_input(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    url = ctx.telemetry.url
    ctx.telemetry.take_paths()
    reference_live = ctx.run_reference(["status", "--url", url, "--output", "json"])
    case.add_result("reference_status_json", reference_live, ctx.norm)
    case.check(
        "reference_status_exit",
        reference_live["exit_code"] == 0,
        f"reference status --output json exit {reference_live['exit_code']}",
    )
    saved = ctx.fixtures["status_saved"]
    saved.write_text(reference_live["stdout"], encoding="utf-8")
    bitinf_json = ctx.run_bitinf(
        ["status", "--input", str(saved), "--output", "json"]
    )
    bitinf_human = ctx.run_bitinf(["status", "--input", str(saved), "--output", "human"])
    case.add_result("bitinf_status_json", bitinf_json, ctx.norm)
    case.add_result("bitinf_status_human", bitinf_human, ctx.norm)
    case.check(
        "bitinf_status_exit",
        bitinf_json["exit_code"] == bitinf_human["exit_code"] == 0,
        f"bitinf status json/human exit {bitinf_json['exit_code']}/{bitinf_human['exit_code']}",
    )
    try:
        reference_envelope = ctx.norm.obj(json.loads(reference_live["stdout"]))
        snapshot = reference_envelope.get("snapshot", {})
        bitinf_value = ctx.norm.obj(json.loads(bitinf_json["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("json_parses", False, f"invalid JSON: {exc}")
        return

    mismatches: list[str] = []

    def expect(label: str, actual: Any, expected: Any) -> None:
        if expected is None:
            return
        if actual != expected:
            mismatches.append(f"{label}: BitInf={actual!r} Reference={expected!r}")

    server = snapshot.get("instance", {}).get("server")
    expect("service", bitinf_value.get("service"), server)
    model = snapshot.get("model", {}).get("id")
    expect("model", bitinf_value.get("model"), model)
    loaded = snapshot.get("model", {}).get("loaded")
    expect("readiness.model_loaded", bitinf_value.get("readiness", {}).get("model_loaded"), loaded)
    ram = snapshot.get("ram", {})
    expect("hardware.ram.used_bytes", bitinf_value.get("hardware", {}).get("ram", {}).get("used_bytes"), ram.get("used"))
    expect("hardware.ram.total_bytes", bitinf_value.get("hardware", {}).get("ram", {}).get("total_bytes"), ram.get("total"))
    gpus = {item.get("index"): item for item in bitinf_value.get("hardware", {}).get("gpus", [])}
    for device in snapshot.get("devices", []):
        gpu = gpus.get(device.get("index"))
        if gpu is None:
            mismatches.append(f"hardware.gpus[{device.get('index')}]: absent in BitInf")
            continue
        expect(f"gpus[{device.get('index')}].name", gpu.get("name"), device.get("name"))
        if device.get("mem_total") is not None:
            expect(
                f"gpus[{device.get('index')}].vram_mib",
                gpu.get("vram_mib"),
                device["mem_total"] // MIB,
            )
        if device.get("mem_used") is not None:
            expect(
                f"gpus[{device.get('index')}].used_mib",
                gpu.get("used_mib"),
                device["mem_used"] / MIB,
            )
        for source_key, target_key in (
            ("util", "util_pct"),
            ("temp", "temp_c"),
            ("power", "power_w"),
        ):
            expect(
                f"gpus[{device.get('index')}].{target_key}",
                gpu.get(target_key),
                device.get(source_key),
            )
    case.check(
        "normalized_values_match_reference_snapshot",
        not mismatches,
        summarize(mismatches)
        if mismatches
        else "service/model/loaded/GPU/RAM values match the Reference snapshot",
    )

    human_text = ctx.norm.text(bitinf_human["stdout"])
    expected_lines: list[str] = []
    if isinstance(server, str):
        expected_lines.append(f"Service: {server}")
    if isinstance(model, str):
        expected_lines.append(f"Model: {model}")
    if isinstance(loaded, bool):
        expected_lines.append(f"Loaded: {'yes' if loaded else 'no'}")
    if ram.get("used") is not None and ram.get("total") is not None:
        expected_lines.append(
            f"RAM: {ram['used'] / GIB:.1f} / {ram['total'] / GIB:.1f} GiB"
        )
    for device in snapshot.get("devices", []):
        parts = [f"GPU {device.get('index')}: {device.get('name')}"]
        if device.get("mem_total") is not None:
            parts.append(f"{device['mem_total'] // MIB} MiB")
        parts.append("backend unknown")
        if device.get("mem_used") is not None:
            parts.append(f"used {rust_number(device['mem_used'] / MIB)} MiB")
        if device.get("util") is not None:
            parts.append(f"util {rust_number(device['util'])}%")
        if device.get("temp") is not None:
            parts.append(f"temp {rust_number(device['temp'])} C")
        if device.get("power") is not None:
            parts.append(f"power {rust_number(device['power'])} W")
        expected_lines.append(" | ".join(parts))
    absent = [line for line in expected_lines if line not in human_text]
    case.check(
        "human_lines_match_reference_values",
        not absent,
        "expected lines present: " + ", ".join(expected_lines)
        if not absent
        else f"missing lines: {absent}",
    )

    normalized_saved = ctx.fixtures["normalized_saved"]
    normalized_saved.write_text(bitinf_json["stdout"], encoding="utf-8")
    roundtrip = ctx.run_bitinf(
        ["status", "--input", str(normalized_saved), "--output", "json"]
    )
    case.add_result("bitinf_status_roundtrip_json", roundtrip, ctx.norm)
    try:
        roundtrip_value = ctx.norm.obj(json.loads(roundtrip["stdout"]))
        case.check(
            "normalized_json_round_trips",
            roundtrip["exit_code"] == 0 and roundtrip_value == bitinf_value,
            "feeding BitInf's normalized JSON back returns the same document",
        )
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("normalized_json_round_trips", False, f"invalid round-trip JSON: {exc}")

    case.gap(
        "Reference `status` is a live telemetry snapshot command, not a saved-input "
        "command. Parity is checked by feeding Reference's actual `status --output "
        "json` into BitInf `status --input` and comparing the fields BitInf "
        "normalizes; Reference snapshot-only fields (work, rates, topology, recent, "
        "totals, activity, quality, boot_time) have no BitInf status counterpart."
    )
    case.gap(
        "Reference's human status view is its TUI overview; BitInf --input --output "
        "human is the normalized field summary, so only the derived lines are compared."
    )


def rust_number(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def case_monitor_once(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    url = ctx.telemetry.url
    ctx.telemetry.take_paths()
    reference_json = ctx.run_reference(["monitor", "--once", "--url", url, "--output", "json"])
    reference_paths = sorted(set(ctx.telemetry.take_paths()))
    ctx.monitor_snapshot_run = reference_json
    reference_human = ctx.run_reference(["monitor", "--once", "--url", url])
    reference_human_paths = sorted(set(ctx.telemetry.take_paths()))
    bitinf = ctx.run_bitinf(["monitor", "--once", "--endpoint", url])
    bitinf_paths = sorted(set(ctx.telemetry.take_paths()))
    case.add_result("reference_monitor_json", reference_json, ctx.norm)
    case.add_result("reference_monitor_human", reference_human, ctx.norm)
    case.add_result("bitinf_monitor_human", bitinf, ctx.norm)
    case.add_raw("http_paths", {"reference_json": reference_paths, "reference_human": reference_human_paths, "bitinf": bitinf_paths})
    case.check(
        "exit_codes_match",
        reference_json["exit_code"] == reference_human["exit_code"] == bitinf["exit_code"] == 0,
        f"reference json/human={reference_json['exit_code']}/{reference_human['exit_code']}, "
        f"bitinf={bitinf['exit_code']}",
    )
    case.check(
        "common_endpoints_requested",
        all(path in reference_paths for path in ("/v1/status", "/metrics"))
        and all(path in bitinf_paths for path in ("/v1/status", "/metrics")),
        f"reference={reference_paths}, bitinf={bitinf_paths}",
    )
    try:
        reference_value = ctx.norm.obj(json.loads(reference_json["stdout"]))
        snapshot = reference_value.get("snapshot", {})
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("reference_json_parses", False, f"invalid JSON: {exc}")
        return
    bitinf_text = ctx.norm.text(bitinf["stdout"])
    expected: list[str] = []
    server = snapshot.get("instance", {}).get("server")
    if isinstance(server, str):
        expected.append(f"Service: {server}")
    model = snapshot.get("model", {}).get("id")
    if isinstance(model, str):
        expected.append(f"Model: {model}")
    loaded = snapshot.get("model", {}).get("loaded")
    if isinstance(loaded, bool):
        expected.append(f"Loaded: {'yes' if loaded else 'no'}")
    queued = snapshot.get("work", {}).get("queued")
    if isinstance(queued, int) and not isinstance(queued, bool):
        expected.append(f"queued {queued}")
    ram = snapshot.get("ram", {})
    if ram.get("used") is not None and ram.get("total") is not None:
        expected.append(
            f"RAM: {ram['used'] / GIB:.1f} GiB / {ram['total'] / GIB:.1f} GiB"
        )
    devices = snapshot.get("devices", [])
    if devices:
        device = devices[0]
        parts = [f"GPU: {device.get('name')} x{len(devices)}"]
        if device.get("util") is not None:
            parts.append(f"util {rust_number(device['util'])}%")
        if device.get("mem_used") is not None and device.get("mem_total") is not None:
            parts.append(
                f"VRAM {device['mem_used'] / GIB:.1f} GiB / "
                f"{device['mem_total'] / GIB:.1f} GiB"
            )
        if device.get("temp") is not None:
            parts.append(f"temp {rust_number(device['temp'])} C")
        if device.get("power") is not None:
            parts.append(f"power {rust_number(device['power'])} W")
        expected.append(" | ".join(parts))
    absent = [line for line in expected if line not in bitinf_text]
    case.check(
        "bitinf_summary_matches_reference_snapshot",
        not absent,
        "values present: " + ", ".join(expected)
        if not absent
        else f"missing in BitInf output: {absent}",
    )
    if "/v1/telemetry" in reference_paths and "/v1/telemetry" not in bitinf_paths:
        case.gap(
            "Reference probes /v1/telemetry first and falls back to /metrics + "
            "/v1/status; BitInf monitor only requests /v1/status and /metrics."
        )
    case.gap(
        "Human presentation differs: Reference renders the TUI Overview view; BitInf "
        "prints a concise Status/Metrics summary. Only shared telemetry values "
        "and requested endpoints are compared."
    )
    case.gap(
        "Reference monitor and BitInf monitor expose the shared telemetry values; "
        "the JSON document shape is compared separately in monitor-json-output."
    )


def case_monitor_json_output(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    url = ctx.telemetry.url
    bitinf = ctx.run_bitinf(
        ["monitor", "--once", "--endpoint", url, "--output", "json"]
    )
    case.add_result("bitinf_monitor_json", bitinf, ctx.norm)
    if ctx.monitor_snapshot_run is None:
        case.unsupported(
            "reference_monitor_json",
            "Reference monitor JSON snapshot was not captured by monitor-once",
        )
        return
    reference = ctx.monitor_snapshot_run
    case.add_result("reference_monitor_json", reference, ctx.norm)
    case.check(
        "json_exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}: "
        f"bitinf stderr={short(bitinf['stderr'].strip())}, "
        f"reference stderr={short(reference['stderr'].strip())}",
    )
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("json_documents_parse", False, f"invalid JSON: {exc}")
        return
    case.check(
        "json_documents_parse",
        isinstance(bitinf_value, dict)
        and isinstance(reference_value, dict)
        and bitinf_value.get("schema_version") == 1
        and reference_value.get("schema_version") == 1,
        "both snapshots are schema_version 1 JSON objects",
    )
    snapshot = reference_value.get("snapshot", {})
    status = bitinf_value.get("status", {})
    metrics = bitinf_value.get("metrics", {})
    payload = metrics.get("payload", {}) if isinstance(metrics, dict) else {}
    instance = snapshot.get("instance", {}) if isinstance(snapshot, dict) else {}
    model = snapshot.get("model", {}) if isinstance(snapshot, dict) else {}
    work = snapshot.get("work", {}) if isinstance(snapshot, dict) else {}
    hardware = payload.get("hardware", {}) if isinstance(payload, dict) else {}
    live = payload.get("live", {}) if isinstance(payload, dict) else {}
    engine = payload.get("engine", {}) if isinstance(payload, dict) else {}

    mismatches: list[str] = []
    for label, actual, expected in (
        ("status.service", status.get("service"), instance.get("server")),
        ("status.model", status.get("model"), model.get("id")),
        ("status.loaded", status.get("loaded"), model.get("loaded")),
        ("status.started", status.get("started"), instance.get("boot_time")),
        ("metrics.live.queued", live.get("queued"), work.get("queued")),
        ("metrics.engine.model", engine.get("model"), model.get("id")),
    ):
        if actual != expected:
            mismatches.append(f"{label}: BitInf={actual!r} Reference={expected!r}")
    ram = snapshot.get("ram", {}) if isinstance(snapshot, dict) else {}
    for label, actual, expected in (
        ("metrics.hardware.ram_used", hardware.get("ram_used"), ram.get("used")),
        ("metrics.hardware.ram_total", hardware.get("ram_total"), ram.get("total")),
    ):
        if actual != expected:
            mismatches.append(f"{label}: BitInf={actual!r} Reference={expected!r}")
    devices = snapshot.get("devices", []) if isinstance(snapshot, dict) else []
    if devices and isinstance(devices[0], dict):
        device = devices[0]
        for label, actual, expected in (
            ("metrics.hardware.gpu_util", hardware.get("gpu_util"), device.get("util")),
            ("metrics.hardware.gpu_mem_used", hardware.get("gpu_mem_used"), device.get("mem_used")),
            ("metrics.hardware.gpu_mem_total", hardware.get("gpu_mem_total"), device.get("mem_total")),
            ("metrics.hardware.gpu_temp", hardware.get("gpu_temp"), device.get("temp")),
            ("metrics.hardware.gpu_power", hardware.get("gpu_power"), device.get("power")),
        ):
            if actual != expected:
                mismatches.append(f"{label}: BitInf={actual!r} Reference={expected!r}")
    case.check(
        "json_snapshot_shared_values_match",
        not mismatches,
        summarize(mismatches)
        if mismatches
        else "status, work, model, engine, RAM and GPU telemetry values match the Reference snapshot",
    )
    case.gap(
        "BitInf's JSON output nests `status` and `metrics.payload`; Reference wraps "
        "a single `snapshot` with extra schema fields. Shared telemetry values are "
        "compared rather than the full document shape."
    )


def importlib_status(python: str, env: dict[str, str], cwd: Path) -> dict[str, bool] | None:
    code = (
        "import importlib.util as u, json; "
        f"print(json.dumps({{m: bool(u.find_spec(m)) for m in {list(SERVER_PACKAGES)!r}}}))"
    )
    result = run_process(
        [python, "-c", code], cwd=cwd, env=env, timeout=30.0
    )
    if result["exit_code"] != 0:
        return None
    try:
        parsed = json.loads(result["stdout"])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def find_server_python(
    reference_root: Path,
    preferred: str | None,
    env: dict[str, str],
    cwd: Path,
) -> tuple[str | None, list[str], str | None]:
    """Find an interpreter that can run Reference's reference server.

    An explicit CLI/env override is tried first, then the checkout's existing
    ``.venv-test``/``.venv``, the CI ``scripts/.parity-venv`` and finally the
    harness interpreter. Both POSIX ``bin/python`` and Windows
    ``Scripts/python.exe`` layouts are checked. The first interpreter with
    every package is returned; a missing-package reason stays for the report
    when none works.
    """
    def venv_pythons(base: Path) -> list[str]:
        return [
            str(base / "bin" / "python"),
            str(base / "Scripts" / "python.exe"),
            str(base / "Scripts" / "python"),
        ]

    candidates: list[str] = []
    for value in (
        preferred,
        os.environ.get("REFERENCE_SERVER_PYTHON"),
        *venv_pythons(reference_root / ".venv-test"),
        *venv_pythons(reference_root / ".venv"),
        *venv_pythons(REPO_ROOT / "scripts" / ".parity-venv"),
        sys.executable,
    ):
        if value and value not in candidates:
            candidates.append(value)
    first_missing: tuple[str, list[str]] | None = None
    for candidate in candidates:
        if os.sep in candidate or "/" in candidate:
            path = Path(candidate)
            if not path.is_file():
                continue
            resolved = str(path)
        else:
            found = shutil.which(candidate)
            if found is None:
                continue
            resolved = found
        status = importlib_status(resolved, env, cwd)
        if status is None:
            continue
        missing = [name for name in SERVER_PACKAGES if not status.get(name)]
        if not missing:
            return resolved, [], None
        if first_missing is None:
            first_missing = (resolved, missing)
    if first_missing is not None:
        return None, first_missing[1], first_missing[0]
    return None, list(SERVER_PACKAGES), None


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def http_request(
    method: str,
    url: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 2.0,
) -> tuple[int, dict[str, str], str]:
    data: bytes | None
    if body is None:
        data = None
    elif isinstance(body, bytes):
        data = body
    elif isinstance(body, str):
        data = body.encode("utf-8")
    else:
        data = json.dumps(body).encode("utf-8")
    request_headers = {"Accept": "application/json"}
    if data is not None:
        request_headers["Content-Type"] = "application/json"
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(
        url, data=data, method=method, headers=request_headers
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return (
                response.status,
                {key.lower(): value for key, value in response.headers.items()},
                response.read().decode("utf-8", "replace"),
            )
    except urllib.error.HTTPError as exc:
        return (
            exc.code,
            {key.lower(): value for key, value in exc.headers.items()},
            exc.read().decode("utf-8", "replace"),
        )
    except (urllib.error.URLError, OSError) as exc:
        return 0, {}, f"{type(exc).__name__}: {exc}"


def http_get(url: str, timeout: float = 1.0) -> tuple[int, str]:
    status, _, body = http_request("GET", url, timeout=timeout)
    return status, body


def wait_for_health(proc: subprocess.Popen[str], base_url: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        status, _ = http_get(base_url + "/health", timeout=0.5)
        if status == 200:
            return True
        time.sleep(0.2)
    return False


def stop_process(proc: subprocess.Popen[str] | None) -> str:
    if proc is None:
        return ""
    if proc.poll() is None:
        proc.terminate()
    try:
        output, _ = proc.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        output, _ = proc.communicate()
    return output or ""


def case_serve_api(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    if ctx.server_python is None:
        case.unsupported(
            "reference_serve_prerequisites",
            ctx.server_python_reason
            or "no interpreter with Reference server packages was found",
        )
        return
    reference_proc, reference_base, reference_output = start_reference_reference_server(ctx)
    if reference_proc is None:
        case.unsupported(
            "server_start",
            "Reference mock server did not become healthy: "
            + ctx.norm.evidence_text(reference_output)[-1600:],
        )
        return
    bitinf_proc, bitinf_base, bitinf_output = start_bitinf_server(ctx)
    if bitinf_proc is None:
        stop_process(reference_proc)
        case.check(
            "bitinf_server_started",
            False,
            "BitInf scaffold server did not become healthy: "
            + ctx.norm.evidence_text(bitinf_output)[-1600:],
        )
        return
    try:
        endpoints: dict[str, Any] = {}
        for path in ("/health", "/api/health", "/metrics", "/v1/status"):
            results: dict[str, Any] = {}
            for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
                status, headers, body = http_request("GET", base + path, timeout=5.0)
                parsed = _json_body(body)
                entry: dict[str, Any] = {"status": status}
                if isinstance(parsed, dict):
                    entry["keys"] = sorted(parsed)
                    if path in ("/health", "/api/health"):
                        entry["status_value"] = parsed.get("status")
                        entry["service"] = parsed.get("service")
                        entry["model"] = parsed.get("model")
                    elif path == "/v1/status":
                        entry["service"] = parsed.get("service")
                        entry["model"] = parsed.get("model")
                        entry["loaded"] = parsed.get("loaded")
                else:
                    entry["content_type"] = headers.get("content-type")
                    entry["has_bitinf_metric"] = "bitinf_service_info{" in body
                    entry["has_business_metric"] = "bitinf_uptime_seconds" in body
                results[label] = entry
            endpoints[path] = results
        case.add_raw("endpoints", endpoints)
        case.check(
            "health_endpoints_ok",
            endpoints["/health"]["reference"]["status"]
            == endpoints["/health"]["bitinf"]["status"]
            == 200
            and endpoints["/api/health"]["reference"]["status"]
            == endpoints["/api/health"]["bitinf"]["status"]
            == 200,
            "/health and /api/health return 200 on both servers",
        )
        case.check(
            "health_payload_status_ok",
            endpoints["/health"]["reference"].get("status_value") == "ok"
            and endpoints["/health"]["bitinf"].get("status_value") == "ok",
            "both /health payloads report status=ok",
        )
        case.check(
            "metrics_and_status_ok",
            endpoints["/metrics"]["reference"]["status"]
            == endpoints["/metrics"]["bitinf"]["status"]
            == 200
            and endpoints["/v1/status"]["reference"]["status"]
            == endpoints["/v1/status"]["bitinf"]["status"]
            == 200,
            "/metrics and /v1/status return 200 on both servers",
        )
        case.gap(
            "Only the shared read-only identity/telemetry route statuses and health "
            "status are compared here; success payload fields are covered by "
            "api-diff-telemetry and chat/dialect success by the api-diff-* cases."
        )
    finally:
        stop_process(bitinf_proc)
        stop_process(reference_proc)


def case_subcommand_help(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    if ctx.help_runs is None:
        ctx.help_runs = (ctx.run_bitinf(["--help"]), ctx.run_reference(["--help"]))
    bitinf_help, reference_help = ctx.help_runs
    bitinf_commands = parse_bitinf_commands(bitinf_help["stdout"])
    reference_commands = parse_reference_commands(reference_help["stdout"])
    shared = sorted(bitinf_commands & reference_commands)
    bitinf_only = sorted(bitinf_commands - reference_commands)
    checked = sorted(bitinf_commands - {"help"})
    bitinf_failures: list[str] = []
    reference_failures: list[str] = []
    blocked: list[str] = []
    for command in checked:
        result = ctx.run_bitinf([command, "--help"])
        text = ctx.norm.text(result["stdout"])
        if (
            result["exit_code"] != 0
            or "Usage:" not in text
            or command not in text
        ):
            bitinf_failures.append(
                f"{command}: exit {result['exit_code']}, "
                f"usage={'Usage:' in text}, named={command in text}"
            )
    for command in shared:
        result = ctx.run_reference([command, "--help"])
        if result["exit_code"] != 0:
            stderr = ctx.norm.text(result["stderr"])
            if "missing packages the API server needs" in stderr:
                blocked.append(command)
            else:
                reference_failures.append(
                    f"{command}: exit {result['exit_code']}: {short(stderr)}"
                )
            continue
        text = ctx.norm.text(result["stdout"]).lower()
        if "usage" not in text or command not in text:
            reference_failures.append(f"{command}: help lacks usage or command name")
    case.check(
        "bitinf_help_for_every_top_level_command",
        not bitinf_failures,
        summarize(bitinf_failures)
        if bitinf_failures
        else f"{len(checked)} commands exit 0 with Usage and their name",
    )
    case.check(
        "reference_help_for_shared_commands",
        not reference_failures,
        summarize(reference_failures)
        if reference_failures
        else f"{len(shared)} shared commands exit 0 with usage"
        + (f"; {len(blocked)} blocked by missing server packages" if blocked else ""),
    )
    if blocked:
        case.unsupported(
            "reference_help_blocked_by_missing_server_packages",
            "Reference refuses even --help for: "
            + ", ".join(blocked)
            + " (its preflight requires the optional server packages).",
        )
    case.add_raw(
        "help_surface",
        {"shared": shared, "bitinf_only": bitinf_only, "reference_help_blocked": blocked},
    )
    case.gap(
        "Help wording, options and subcommand lists differ by CLI implementation and "
        "are not byte-compared; each side's own --help must exit 0, print usage and "
        "name the command."
    )


def _compare_json_fields(
    case: Case,
    ctx: Context,
    label: str,
    bitinf_result: dict[str, Any],
    reference_result: dict[str, Any],
    keys: Iterable[str],
) -> None:
    case.add_result(f"{label}_bitinf", bitinf_result, ctx.norm)
    case.add_result(f"{label}_reference", reference_result, ctx.norm)
    if bitinf_result["exit_code"] != reference_result["exit_code"]:
        case.check(
            f"{label}_exit_codes_match",
            False,
            f"bitinf={bitinf_result['exit_code']}, reference={reference_result['exit_code']}",
        )
        return
    if bitinf_result["exit_code"] != 0:
        case.check(
            f"{label}_exit",
            False,
            f"both exited {bitinf_result['exit_code']}: "
            f"bitinf={short(bitinf_result['stderr'].strip())} "
            f"reference={short(reference_result['stderr'].strip())}",
        )
        return
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf_result["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference_result["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check(f"{label}_json_parses", False, f"invalid JSON: {exc}")
        return
    mismatches = [
        f"{key}: BitInf={short(bitinf_value.get(key))} "
        f"Reference={short(reference_value.get(key))}"
        for key in keys
        if bitinf_value.get(key) != reference_value.get(key)
    ]
    case.check(
        f"{label}_shared_fields",
        not mismatches,
        summarize(mismatches)
        if mismatches
        else "shared fields match: " + ", ".join(keys),
    )
    reference_only = sorted(set(reference_value) - set(bitinf_value))
    bitinf_only = sorted(set(bitinf_value) - set(reference_value))
    if reference_only or bitinf_only:
        case.gap(
            f"{label}: Reference-only fields: {', '.join(reference_only) or 'none'}; "
            f"BitInf-only fields: {', '.join(bitinf_only) or 'none'}"
        )


def case_offline_inventory(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"]
    empty = root / "empty-state"
    (empty / "components").mkdir(parents=True, exist_ok=True)
    config = ctx.fixtures["config"]
    checks: list[tuple[str, list[str], list[str], tuple[str, ...]]] = [
        (
            "connection_list",
            ["connection", "list", "--output", "json"],
            ["connection", "list", "--output", "json"],
            ("schema_version", "ok", "connections"),
        ),
        (
            "downloads_list",
            [
                "downloads",
                "--output",
                "json",
                "list",
                "--state",
                str(empty / "queue.json"),
            ],
            ["downloads", "list", "--output", "json"],
            ("schema_version", "ok", "items"),
        ),
        (
            "timeskip_list",
            [
                "timeskip",
                "--output",
                "json",
                "list",
                "--state-dir",
                str(empty / "time-skip"),
            ],
            ["timeskip", "list", "--output", "json"],
            ("schema_version", "ok", "runs"),
        ),
        (
            "tune_list",
            [
                "tune",
                "--output",
                "json",
                "list",
                "--state-dir",
                str(empty / "tuning"),
            ],
            ["tune", "list", "--output", "json"],
            ("schema_version", "ok", "jobs"),
        ),
        (
            "presets_list",
            [
                "presets",
                "--output",
                "json",
                "list",
                "--dir",
                str(empty / "presets"),
            ],
            ["presets", "list", "--output", "json"],
            ("schema_version", "ok", "presets"),
        ),
        (
            "drafting_plan",
            ["drafting", "plan", "--config", str(config), "--output", "json"],
            ["drafting", "plan", "--config", str(config), "--output", "json"],
            ("schema_version", "ok", "needed"),
        ),
        (
            "config_show",
            ["config", "show", "--output", "json"],
            ["config", "show", "--output", "json"],
            ("schema_version", "ok"),
        ),
        (
            "components_engines",
            [
                "components",
                "--components-dir",
                str(empty / "components"),
                "--output",
                "json",
            ],
            [
                "components",
                "engines",
                "--components-dir",
                str(empty / "components"),
                "--output",
                "json",
            ],
            ("schema_version", "ok", "components_dir"),
        ),
    ]
    for label, bitinf_args, reference_args, keys in checks:
        bitinf = ctx.run_bitinf(bitinf_args)
        reference = ctx.run_reference(reference_args)
        _compare_json_fields(case, ctx, label, bitinf, reference, keys)
    case.gap(
        "config shares a command name but not semantics: Reference `config show` "
        "reports connection URL/credential origins; BitInf reports offline "
        "install/profile paths and launch defaults. Only schema_version/ok compare."
    )
    case.gap(
        "components: Reference `components engines` groups packages by family; BitInf "
        "`components` lists package manifests. Only schema_version/ok/components_dir compare."
    )
    case.gap(
        "drafting plan: Reference reports the pinned DFlash2/MTP download plan "
        "(file/size/repo); BitInf reports an offline local-file decision. Only "
        "schema_version/ok/needed compare."
    )
    case.gap(
        "The empty-state checks use an isolated HOME and empty queue/state/preset/"
        "component folders, so a populated local state cannot leak into the comparison."
    )


def case_doctor_json(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    args = [
        "doctor",
        "--profile",
        str(ctx.fixtures["config"]),
        "--output",
        "json",
    ]
    bitinf = ctx.run_bitinf(args)
    reference = ctx.run_reference(args)
    case.add_result("bitinf_json", bitinf, ctx.norm)
    case.add_result("reference_json", reference, ctx.norm)
    case.check(
        "exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("json_parses", False, f"invalid JSON: {exc}")
        return
    mismatches: list[str] = []
    for key in ("schema_version", "ok"):
        if bitinf_value.get(key) != reference_value.get(key):
            mismatches.append(
                f"{key}: BitInf={short(bitinf_value.get(key))} "
                f"Reference={short(reference_value.get(key))}"
            )
    bitinf_report = bitinf_value.get("report", {})
    reference_report = reference_value.get("report", {})
    for key in ("schema_version", "ok", "backend", "source_config"):
        if bitinf_report.get(key) != reference_report.get(key):
            mismatches.append(
                f"report.{key}: BitInf={short(bitinf_report.get(key))} "
                f"Reference={short(reference_report.get(key))}"
            )
    if bitinf_report.get("issues") != reference_report.get("issues"):
        mismatches.append(
            "report.issues: "
            f"BitInf={short(bitinf_report.get('issues'))} "
            f"Reference={short(reference_report.get('issues'))}"
        )
    reference_by_name = {
        item.get("name"): item for item in reference_report.get("components", [])
    }
    bitinf_names = {item.get("name") for item in bitinf_report.get("components", [])}
    for item in bitinf_report.get("components", []):
        name = item.get("name")
        if name not in reference_by_name:
            mismatches.append(f"report.components.{name}: absent in Reference")
        else:
            mismatches.extend(
                common_mismatches(
                    item, reference_by_name[name], f"report.components.{name}"
                )
            )
    case.check(
        "doctor_report_projection_matches",
        not mismatches,
        summarize(mismatches)
        if mismatches
        else "envelope, backend, source_config, issues and shared component fields match",
    )
    reference_only_components = sorted(set(reference_by_name) - bitinf_names)
    if reference_only_components:
        case.gap(
            "Reference doctor reports components BitInf omits: "
            + ", ".join(str(name) for name in reference_only_components)
        )
    reference_only = sorted(set(reference_report) - set(bitinf_report))
    bitinf_only = sorted(set(bitinf_report) - set(reference_report))
    if reference_only or bitinf_only:
        case.gap(
            "doctor report fields: Reference-only "
            + (", ".join(reference_only) or "none")
            + "; BitInf-only "
            + (", ".join(bitinf_only) or "none")
        )
    case.gap(
        "The live hardware probe is not compared; `--live` reads host hardware and "
        "is outside this deterministic offline harness."
    )


def case_update_dry_run(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    feed_url = ctx.telemetry.url + "/feed.json"
    ctx.telemetry.take_paths()
    reference = ctx.run_reference(
        ["update", "--check", "--feed", feed_url, "--output", "json"]
    )
    reference_paths = sorted(set(ctx.telemetry.take_paths()))
    bitinf = ctx.run_bitinf(["update", "--feed", feed_url, "--dry-run"])
    bitinf_paths = sorted(set(ctx.telemetry.take_paths()))
    stage = ctx.fixtures["root"] / "update-stage"
    bitinf_accept = ctx.run_bitinf(
        [
            "update",
            "--feed",
            feed_url,
            "--dry-run",
            "--accept-unverified",
            "--download-dir",
            str(stage),
        ]
    )
    case.add_result("reference_update_check", reference, ctx.norm)
    case.add_result("bitinf_update_dry_run_unsigned", bitinf, ctx.norm)
    case.add_result("bitinf_update_dry_run_accept_unverified", bitinf_accept, ctx.norm)
    case.add_raw(
        "http_paths",
        {"reference": reference_paths, "bitinf": bitinf_paths},
    )
    case.check(
        "exit_codes_match",
        reference["exit_code"] == bitinf["exit_code"] and reference["exit_code"] != 0,
        f"reference={reference['exit_code']}, bitinf={bitinf['exit_code']}",
    )
    case.check(
        "signature_fetch_attempted",
        all(path in reference_paths for path in ("/feed.json", "/feed.json.sig"))
        and all(path in bitinf_paths for path in ("/feed.json", "/feed.json.sig")),
        f"reference={reference_paths}, bitinf={bitinf_paths}",
    )
    reference_text = ctx.norm.text(reference["stdout"] + reference["stderr"])
    bitinf_text = ctx.norm.text(bitinf["stdout"] + bitinf["stderr"])
    case.check(
        "missing_signature_rejected",
        reference["exit_code"] != 0
        and bitinf["exit_code"] != 0
        and ".sig" in reference_text
        and ".sig" in bitinf_text,
        f"reference={short(reference_text.strip())}; bitinf={short(bitinf_text.strip())}",
    )
    try:
        reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("reference_error_envelope", False, f"invalid JSON: {exc}")
    else:
        error = reference_value.get("error", {})
        case.check(
            "reference_error_envelope",
            reference_value.get("ok") is False
            and isinstance(error, dict)
            and error.get("code") == reference["exit_code"],
            f"ok={reference_value.get('ok')}, error={short(error)}",
        )
    case.check(
        "bitinf_reports_verification_failure",
        "verification failed" in bitinf_text and "signature" in bitinf_text,
        short(bitinf_text.strip()),
    )
    case.check(
        "accept_unverified_dry_run_exit",
        bitinf_accept["exit_code"] == 0,
        f"exit {bitinf_accept['exit_code']}: {short(bitinf_accept['stderr'].strip())}",
    )
    accept_text = ctx.norm.text(bitinf_accept["stdout"])
    case.check(
        "accept_unverified_dry_run_plan",
        "Update plan" in accept_text
        and "dry-run" in accept_text
        and "feed verification: unverified" in accept_text,
        short(accept_text[:400]),
    )
    case.check(
        "dry_run_creates_no_staging_directory",
        not stage.exists(),
        f"staging directory exists: {stage.exists()}",
    )
    case.unsupported(
        "accept_unverified_success_parity",
        "Reference update always verifies pinned keys and has no --accept-unverified "
        "or --dry-run flag; the BitInf-only success path is checked for exit, plan "
        "output and no-side-effect invariants, not against a Reference success plan.",
    )
    case.gap(
        "Reference update --check and BitInf update --dry-run have different plan "
        "report schemas; only unsigned-feed rejection, requested signature paths "
        "and the BitInf dry-run safety invariants are compared."
    )
    case.gap(
        "A successfully verified update plan was not compared: no trusted signed "
        "feed is available offline without changing the pinned test keys."
    )


def case_complete_shells(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    for shell in ("bash", "zsh", "fish"):
        bitinf = ctx.run_bitinf(["complete", "--shell", shell])
        reference = ctx.run_reference(["complete", "--shell", shell])
        case.add_result(f"{shell}_bitinf", bitinf, ctx.norm)
        case.add_result(f"{shell}_reference", reference, ctx.norm)
        bitinf_text = ctx.norm.text(bitinf["stdout"])
        reference_text = ctx.norm.text(reference["stdout"])
        case.check(
            f"{shell}_exit_codes_match",
            bitinf["exit_code"] == reference["exit_code"] == 0,
            f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
        )
        case.check(
            f"{shell}_completion_names_program",
            "bitinf" in bitinf_text
            and ctx.reference_token in reference_text
            and len(bitinf_text) > 50
            and len(reference_text) > 50,
            f"bitinf chars={len(bitinf_text)}, reference chars={len(reference_text)}",
        )
    case.gap(
        "Completion scripts are generated from each binary's own grammar and are "
        "not byte-compared; only exit status and program-specific output are checked."
    )


def _api_clean(ctx: Context, value: Any) -> Any:
    """JSON-safe evidence with timestamps/request ids removed."""
    try:
        return json.loads(ctx.norm.evidence_text(json.dumps(value, sort_keys=True)))
    except (json.JSONDecodeError, TypeError):
        return ctx.norm.evidence_text(str(value))


def start_bitinf_server(
    ctx: Context,
    timeout: float = 20.0,
    *,
    extra_args: list[str] | None = None,
    env_extra: dict[str, str] | None = None,
) -> tuple[subprocess.Popen[str] | None, str, str]:
    env = dict(ctx.env)
    if env_extra:
        env.update(env_extra)
    base = ""
    for attempt in range(1, 4):
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                str(ctx.bitinf),
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                *(extra_args or []),
            ],
            cwd=str(ctx.fixture_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if wait_for_health(proc, base, timeout):
            return proc, base, ""
        output = stop_process(proc)
        lowered = output.lower()
        bind_conflict = any(
            marker in lowered
            for marker in (
                "address already in use",
                "could not bind",
                "os error 98",
                "os error 10048",
                "winerror 10048",
            )
        )
        if attempt < 3 and bind_conflict:
            continue
        return None, base, output
    return None, base, ""


def start_bitinf_model_server(
    ctx: Context, timeout: float = 30.0
) -> tuple[subprocess.Popen[str] | None, str, str]:
    return start_bitinf_server(
        ctx,
        timeout=timeout,
        extra_args=[
            "--model",
            str(ctx.fixtures["tiny_gguf"]),
            "--tokenizer-dir",
            str(ctx.fixtures["tiny_tokenizer"]),
        ],
    )


def start_reference_reference_server(
    ctx: Context, timeout: float = 45.0
) -> tuple[subprocess.Popen[str] | None, str, str]:
    if ctx.server_python is None:
        return None, "", ctx.server_python_reason or "Reference server Python unavailable"
    if ctx.baseline_root is None:
        return None, "", "Reference baseline root unavailable"
    server_py = ctx.baseline_root / "terminal" / "serve" / "server.py"
    if not server_py.is_file():
        return None, "", f"Reference server entry not found: {server_py}"
    base = ""
    for attempt in range(1, 4):
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                ctx.server_python,
                str(server_py),
                "--engine",
                "mock",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--script",
                "Hello from mock.",
            ],
            cwd=str(ctx.fixture_root),
            env=ctx.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if wait_for_health(proc, base, timeout):
            return proc, base, ""
        output = stop_process(proc)
        lowered = output.lower()
        bind_conflict = any(
            marker in lowered
            for marker in (
                "address already in use",
                "could not bind",
                "os error 98",
                "os error 10048",
                "winerror 10048",
            )
        )
        if attempt < 3 and bind_conflict:
            continue
        return None, base, output
    return None, base, ""


def parse_sse_data(text: str) -> tuple[list[Any], bool, int]:
    chunks: list[Any] = []
    done = False
    invalid = 0
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            continue
        try:
            chunks.append(json.loads(data))
        except (json.JSONDecodeError, TypeError):
            invalid += 1
    return chunks, done, invalid


def _json_body(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def case_api_models_telemetry(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    proc, base, startup = start_bitinf_server(ctx)
    if proc is None:
        case.add_raw("startup_output", ctx.norm.evidence_text(startup)[-2000:])
        case.check("server_started", False, "bitinf serve did not become healthy")
        return
    summaries: dict[str, Any] = {}
    try:
        health_ok = True
        for path in ("/health", "/api/health"):
            status, headers, body = http_request("GET", base + path)
            parsed = _json_body(body)
            summaries[path] = {
                "status": status,
                "keys": sorted(parsed) if isinstance(parsed, dict) else [],
                "status_value": parsed.get("status") if isinstance(parsed, dict) else None,
                "service": parsed.get("service") if isinstance(parsed, dict) else None,
                "model": parsed.get("model") if isinstance(parsed, dict) else None,
                "version": parsed.get("version") if isinstance(parsed, dict) else None,
            }
            health_ok = (
                health_ok
                and status == 200
                and isinstance(parsed, dict)
                and parsed.get("status") == "ok"
                and parsed.get("service") == "bitinf"
                and parsed.get("model") == "unknown"
            )
        case.check(
            "health_routes",
            health_ok,
            "/health and /api/health return 200 with status=ok, service=bitinf, model=unknown",
        )

        status_code, headers, body = http_request("GET", base + "/v1/status")
        parsed = _json_body(body)
        status_ok = (
            status_code == 200
            and isinstance(parsed, dict)
            and all(
                key in parsed
                for key in ("service", "model", "version", "started", "uptime_s")
            )
            and parsed.get("service") == "bitinf"
            and parsed.get("model") == "unknown"
        )
        case.check(
            "v1_status_route",
            status_ok,
            f"status={status_code}, keys="
            f"{sorted(parsed) if isinstance(parsed, dict) else []}",
        )
        summaries["/v1/status"] = {
            "status": status_code,
            "keys": sorted(parsed) if isinstance(parsed, dict) else [],
            "service": parsed.get("service") if isinstance(parsed, dict) else None,
            "model": parsed.get("model") if isinstance(parsed, dict) else None,
            "version": parsed.get("version") if isinstance(parsed, dict) else None,
        }

        metrics_code, metrics_headers, metrics_body = http_request(
            "GET", base + "/metrics"
        )
        metrics_ok = (
            metrics_code == 200
            and "bitinf_service_info{" in metrics_body
            and "bitinf_uptime_seconds" in metrics_body
            and metrics_body.lstrip().startswith("# HELP")
        )
        case.check(
            "metrics_route",
            metrics_ok,
            f"status={metrics_code}, content_type="
            f"{metrics_headers.get('content-type')!r}, service_info="
            f"{'bitinf_service_info{' in metrics_body}",
        )
        summaries["/metrics"] = {
            "status": metrics_code,
            "content_type": metrics_headers.get("content-type"),
            "has_service_info": "bitinf_service_info{" in metrics_body,
            "has_uptime": "bitinf_uptime_seconds" in metrics_body,
        }

        models_code, headers, body = http_request("GET", base + "/v1/models")
        parsed = _json_body(body)
        data = parsed.get("data") if isinstance(parsed, dict) else None
        entry_ok = isinstance(data, list) and all(
            isinstance(entry, dict)
            and {"id", "object", "created", "owned_by"} <= set(entry)
            and entry.get("object") == "model"
            for entry in data
        )
        models_ok = (
            models_code == 200
            and isinstance(parsed, dict)
            and parsed.get("object") == "list"
            and entry_ok
        )
        case.check(
            "v1_models_route",
            models_ok,
            f"status={models_code}, object="
            f"{parsed.get('object') if isinstance(parsed, dict) else None}, "
            f"entry_keys={sorted(data[0]) if data else []}",
        )
        summaries["/v1/models"] = {
            "status": models_code,
            "object": parsed.get("object") if isinstance(parsed, dict) else None,
            "entry_keys": sorted(data[0]) if data else [],
            "entries": [
                {
                    "id": entry.get("id"),
                    "object": entry.get("object"),
                    "owned_by": entry.get("owned_by"),
                }
                for entry in (data or [])
                if isinstance(entry, dict)
            ],
        }

        chat_code, headers, body = http_request(
            "POST",
            base + "/v1/chat/completions",
            {
                "model": "unknown",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        parsed = _json_body(body)
        error = parsed.get("error") if isinstance(parsed, dict) else None
        chat_ok = (
            chat_code == 503
            and isinstance(error, dict)
            and {"message", "type", "param", "code"} <= set(error)
            and error.get("code") == "engine_bridge_not_attached"
        )
        case.check(
            "chat_completions_unavailable_envelope",
            chat_ok,
            f"status={chat_code}, body={short(parsed)}",
        )
        summaries["/v1/chat/completions"] = {
            "status": chat_code,
            "body": _api_clean(ctx, parsed),
        }

        responses_code, headers, body = http_request(
            "POST",
            base + "/v1/responses",
            {"model": "unknown", "input": "hi"},
        )
        parsed = _json_body(body)
        error = parsed.get("error") if isinstance(parsed, dict) else None
        responses_ok = (
            responses_code == 503
            and isinstance(error, dict)
            and {"message", "type", "param", "code"} <= set(error)
            and error.get("code") == "engine_bridge_not_attached"
        )
        case.check(
            "responses_unavailable_envelope",
            responses_ok,
            f"status={responses_code}, body={short(parsed)}",
        )
        summaries["/v1/responses"] = {
            "status": responses_code,
            "body": _api_clean(ctx, parsed),
        }
        case.add_raw("routes", summaries)
        case.gap(
            "BitInf's scaffold /v1/models entries carry only id/object/created/"
            "owned_by; Reference's loaded-model entries add status, max_model_len/"
            "context_length/max_context_length, limit, meta and architecture. "
            "The scaffold has no loaded engine, so those values have no comparison."
        )
        case.gap(
            "Only the scaffold (no engine) telemetry and error routes are compared; "
            "engine-backed chat, image, session and auth routes need a fake engine "
            "harness and are outside this offline case."
        )
    finally:
        stop_process(proc)


def case_api_anthropic_messages(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    proc, base, startup = start_bitinf_server(ctx)
    if proc is None:
        case.add_raw("startup_output", ctx.norm.evidence_text(startup)[-2000:])
        case.check("server_started", False, "bitinf serve did not become healthy")
        return
    headers = {"anthropic-version": "2023-06-01"}
    evidence: dict[str, Any] = {}
    try:
        status, response_headers, body = http_request(
            "POST",
            base + "/v1/messages",
            {
                "model": "unknown",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers=headers,
        )
        parsed = _json_body(body)
        error = parsed.get("error") if isinstance(parsed, dict) else None
        case.check(
            "messages_unavailable_status",
            status == 503,
            f"status={status}",
        )
        case.check(
            "messages_error_object",
            isinstance(error, dict) and {"message", "type", "code"} <= set(error),
            f"error={short(error)}",
        )
        case.check(
            "messages_anthropic_top_level_type",
            isinstance(parsed, dict) and parsed.get("type") == "error",
            f"Reference baseline adds top-level type=error to /v1/messages errors; "
            f"BitInf body={short(parsed)}",
        )
        case.check(
            "messages_anthropic_request_id_body",
            isinstance(parsed, dict)
            and isinstance(parsed.get("request_id"), str)
            and parsed["request_id"].startswith("req_"),
            f"Reference adds request_id (req_...); BitInf body={short(parsed)}",
        )
        case.check(
            "messages_anthropic_request_id_header",
            bool(response_headers.get("request-id")),
            "Reference sets the request-id response header for /v1/messages errors; "
            f"BitInf headers={sorted(response_headers)}",
        )
        evidence["unavailable"] = {
            "status": status,
            "body": _api_clean(ctx, parsed),
            "headers": {
                "content-type": response_headers.get("content-type"),
                "request-id": bool(response_headers.get("request-id")),
            },
        }

        invalid_status, invalid_headers, invalid_body = http_request(
            "POST",
            base + "/v1/messages",
            "{not json",
            headers=headers,
        )
        invalid_parsed = _json_body(invalid_body)
        case.check(
            "messages_invalid_json_error_status",
            invalid_status >= 400,
            f"status={invalid_status} (the scaffold rejects before body parsing)",
        )
        case.check(
            "messages_invalid_json_anthropic_envelope",
            isinstance(invalid_parsed, dict)
            and invalid_parsed.get("type") == "error"
            and isinstance(invalid_parsed.get("request_id"), str)
            and bool(invalid_headers.get("request-id")),
            f"Reference adds type/request_id/header to every /v1/messages error >=400; "
            f"BitInf body={short(invalid_parsed)}, "
            f"request-id={'request-id' in invalid_headers}, status={invalid_status}",
        )
        evidence["invalid_json"] = {
            "status": invalid_status,
            "body": _api_clean(ctx, invalid_parsed),
            "headers": {
                "content-type": invalid_headers.get("content-type"),
                "request-id": bool(invalid_headers.get("request-id")),
            },
        }
        case.add_raw("routes", evidence)
        case.gap(
            "The expected Anthropic error envelope is taken from Reference baseline "
            "4f07a6b18 (`serve/server.py::_json`): top-level type='error', a "
            "request_id and the request-id response header for /v1/messages errors. "
            "Successful/streaming Anthropic responses need an engine and are not probed."
        )
    finally:
        stop_process(proc)



def case_full_help_surface(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    if ctx.help_runs is None:
        ctx.help_runs = (ctx.run_bitinf(["--help"]), ctx.run_reference(["--help"]))
    top_commands = sorted(parse_bitinf_commands(ctx.help_runs[0]["stdout"]))
    checked: list[str] = []
    failures: list[str] = []

    def walk(prefix: list[str]) -> None:
        result = ctx.run_bitinf([*prefix, "--help"])
        path = " ".join(prefix)
        checked.append(path)
        text = ctx.norm.text(result["stdout"])
        if (
            result["exit_code"] != 0
            or "Usage:" not in text
            or prefix[-1] not in text
        ):
            failures.append(
                f"{path}: exit {result['exit_code']}, usage={'Usage:' in text}, "
                f"named={prefix[-1] in text}"
            )
            return
        if len(prefix) >= 3:
            return
        for subcommand in sorted(parse_bitinf_commands(result["stdout"])):
            if subcommand == "help":
                continue
            walk([*prefix, subcommand])

    for command in top_commands:
        if command == "help":
            continue
        walk([command])
    case.check(
        "every_top_level_and_nested_help",
        not failures,
        summarize(failures)
        if failures
        else f"{len(checked)} command paths exit 0 with Usage and their name",
    )
    case.add_raw("checked_paths", checked)
    case.gap(
        "The recursive help tree is enumerated for BitInf only; Reference's shared "
        "top-level commands are covered by subcommand-help-surface, and its bench/"
        "serve help is blocked by missing optional server packages."
    )


def case_presets_file_store(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "presets-case"
    shared = root / "shared"
    live = root / "live"
    for directory in (shared, live):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{'a' * 32}.json").write_text(
            json.dumps(preset_fixture(), sort_keys=True) + "\n", encoding="utf-8"
        )
    preset_env = {f"{ctx.reference_token.upper()}_PRESET_DIR": str(shared)}
    bitinf_list = ctx.run_bitinf(
        ["presets", "--dir", str(shared), "list", "--output", "json"]
    )
    reference_list = ctx.run_reference(
        ["presets", "list", "--output", "json"], env_extra=preset_env
    )
    case.add_result("bitinf_list", bitinf_list, ctx.norm)
    case.add_result("reference_list", reference_list, ctx.norm)
    case.check(
        "list_exit_codes_match",
        bitinf_list["exit_code"] == reference_list["exit_code"] == 0,
        f"bitinf={bitinf_list['exit_code']}, reference={reference_list['exit_code']}",
    )
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf_list["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference_list["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("list_json_parses", False, f"invalid JSON: {exc}")
        bitinf_value = reference_value = None
    if isinstance(bitinf_value, dict) and isinstance(reference_value, dict):
        bitinf_items = bitinf_value.get("presets", [])
        reference_items = reference_value.get("presets", [])
        mismatches: list[str] = []
        if len(bitinf_items) != len(reference_items) or len(reference_items) != 1:
            mismatches.append(
                f"preset counts: BitInf={len(bitinf_items)} Reference={len(reference_items)}"
            )
        elif isinstance(bitinf_items[0], dict) and isinstance(reference_items[0], dict):
            for key in ("id", "name", "active", "choices"):
                if bitinf_items[0].get(key) != reference_items[0].get(key):
                    mismatches.append(
                        f"presets[0].{key}: BitInf={short(bitinf_items[0].get(key))} "
                        f"Reference={short(reference_items[0].get(key))}"
                    )
        case.check(
            "list_summary_projection_matches",
            not mismatches,
            summarize(mismatches)
            if mismatches
            else "id/name/active/choices match the Reference list summary",
        )

    bitinf_show = ctx.run_bitinf(
        ["presets", "--dir", str(shared), "show", "aaaa", "--output", "json"]
    )
    reference_show = ctx.run_reference(
        ["presets", "show", "aaaa", "--output", "json"], env_extra=preset_env
    )
    case.add_result("bitinf_show", bitinf_show, ctx.norm)
    case.add_result("reference_show", reference_show, ctx.norm)
    case.check(
        "show_exit_codes_match",
        bitinf_show["exit_code"] == reference_show["exit_code"] == 0,
        f"bitinf={bitinf_show['exit_code']}, reference={reference_show['exit_code']}",
    )
    try:
        bitinf_show_value = ctx.norm.obj(json.loads(bitinf_show["stdout"]))
        reference_show_value = ctx.norm.obj(json.loads(reference_show["stdout"]))
        mismatches = common_mismatches(
            bitinf_show_value.get("preset", {}),
            reference_show_value.get("preset", {}),
            "preset",
        )
        case.check(
            "show_preset_projection_matches",
            not mismatches,
            summarize(mismatches)
            if mismatches
            else "shared preset fields match the Reference show output",
        )
        reference_only = sorted(
            set(reference_show_value.get("preset", {}))
            - set(bitinf_show_value.get("preset", {}))
        )
        bitinf_only = sorted(
            set(bitinf_show_value.get("preset", {}))
            - set(reference_show_value.get("preset", {}))
        )
        if reference_only or bitinf_only:
            case.gap(
                "Preset show fields: Reference-only "
                + (", ".join(reference_only) or "none")
                + "; BitInf-only "
                + (", ".join(bitinf_only) or "none")
            )
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("show_json_parses", False, f"invalid JSON: {exc}")

    # BitInf-only write lifecycle on a copy; Reference write bytes are not compared.
    steps: dict[str, Any] = {}

    def run_json(args: list[str]) -> tuple[dict[str, Any], Any]:
        result = ctx.run_bitinf(args)
        parsed = _json_body(result["stdout"])
        return result, parsed

    def live_items() -> list[Any]:
        result = ctx.run_bitinf(
            ["presets", "--dir", str(live), "list", "--output", "json"]
        )
        parsed = _json_body(result["stdout"])
        return parsed.get("presets", []) if isinstance(parsed, dict) else []

    apply_result, apply_json = run_json(
        ["presets", "--dir", str(live), "apply", "aaaa", "--output", "json"]
    )
    apply_items = live_items()
    active = bool(apply_items and apply_items[0].get("active") is True)
    case.check(
        "apply_marks_preset_active",
        apply_result["exit_code"] == 0
        and isinstance(apply_json, dict)
        and apply_json.get("ok") is True
        and active,
        f"exit={apply_result['exit_code']}, active={active}",
    )
    steps["apply"] = {"exit": apply_result["exit_code"], "active": active}

    rename_result, rename_json = run_json(
        ["presets", "--dir", str(live), "rename", "aaaa", "Faster", "--output", "json"]
    )
    rename_items = live_items()
    renamed = bool(rename_items and rename_items[0].get("name") == "Faster")
    case.check(
        "rename_changes_name",
        rename_result["exit_code"] == 0
        and isinstance(rename_json, dict)
        and rename_json.get("ok") is True
        and renamed,
        f"exit={rename_result['exit_code']}, renamed={renamed}",
    )
    steps["rename"] = {"exit": rename_result["exit_code"], "name": "Faster" if renamed else None}

    exported = root / "exported-preset.json"
    export_result, export_json = run_json(
        [
            "presets",
            "--dir",
            str(live),
            "export",
            "aaaa",
            "--file",
            str(exported),
            "--output",
            "json",
        ]
    )
    exported_value = None
    if exported.is_file():
        try:
            exported_value = json.loads(exported.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, TypeError):
            exported_value = None
    export_ok = (
        export_result["exit_code"] == 0
        and isinstance(export_json, dict)
        and export_json.get("ok") is True
        and isinstance(exported_value, dict)
        and exported_value.get("schema") == f"{ctx.reference_token}.preset/1"
        and exported_value.get("id") == "a" * 32
    )
    case.check(
        "export_writes_preset_file",
        export_ok,
        f"exit={export_result['exit_code']}, file={exported.is_file()}, "
        f"schema={exported_value.get('schema') if isinstance(exported_value, dict) else None}",
    )
    steps["export"] = {
        "exit": export_result["exit_code"],
        "file_written": exported.is_file(),
        "schema": exported_value.get("schema") if isinstance(exported_value, dict) else None,
    }

    delete_result, delete_json = run_json(
        ["presets", "--dir", str(live), "delete", "aaaa", "--output", "json"]
    )
    delete_items = live_items()
    case.check(
        "delete_removes_preset",
        delete_result["exit_code"] == 0
        and isinstance(delete_json, dict)
        and delete_json.get("ok") is True
        and delete_items == [],
        f"exit={delete_result['exit_code']}, remaining={len(delete_items)}",
    )
    steps["delete"] = {"exit": delete_result["exit_code"], "remaining": len(delete_items)}
    case.add_raw("write_lifecycle", steps)
    case.unsupported(
        "reference_write_lifecycle_parity",
        "Reference's preset apply/rename/export/delete write results are not compared "
        "byte-for-byte; the shared store is compared for list/show and BitInf's "
        "write lifecycle is checked on its own copy.",
    )
    case.gap(
        "Reference preset list summaries include answers/settings/notice/gain fields "
        "that BitInf list rows do not expose; the full preset body is compared via show."
    )


def case_downloads_live_queue(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "downloads-case"
    data = root / "data"
    root.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    queue = root / "queue.json"
    request = {
        "url": ctx.telemetry.url + "/files/resumed.bin",
        "root": str(data),
        "file": {"name": "resumed.bin", "bytes": 7},
    }
    seeded = {
        "schema_version": 1,
        "next_id": 4,
        "items": [
            {
                "id": "d1",
                "title": "paused one",
                "state": "paused",
                "request": request,
                "done_bytes": 0,
                "total_bytes": 7,
                "percent": 0,
            },
            {
                "id": "d2",
                "title": "queued one",
                "state": "queued",
                "request": request,
                "done_bytes": 0,
                "total_bytes": 7,
                "percent": 0,
            },
        ],
    }
    queue.write_text(json.dumps(seeded, sort_keys=True), encoding="utf-8")
    steps: dict[str, Any] = {}

    def run_download(args: list[str]) -> tuple[dict[str, Any], Any]:
        result = ctx.run_bitinf(["downloads", "--output", "json", *args, "--state", str(queue)])
        return result, _json_body(result["stdout"])

    resume_result, resume_json = run_download(["resume", "d1"])
    resume_state = (
        resume_json.get("item", {}).get("state") if isinstance(resume_json, dict) else None
    )
    resumed_file = data / "resumed.bin"
    case.check(
        "resume_completes_paused_item",
        resume_result["exit_code"] == 0
        and isinstance(resume_json, dict)
        and resume_json.get("ok") is True
        and resume_state == "done"
        and resumed_file.is_file()
        and resumed_file.read_bytes() == DOWNLOAD_RESUMED,
        f"exit={resume_result['exit_code']}, state={resume_state}, "
        f"file={resumed_file.is_file()}",
    )
    steps["resume"] = {"exit": resume_result["exit_code"], "state": resume_state}

    pause_result, pause_json = run_download(["pause", "d2"])
    pause_state = (
        pause_json.get("item", {}).get("state") if isinstance(pause_json, dict) else None
    )
    case.check(
        "pause_queued_item",
        pause_result["exit_code"] == 0
        and isinstance(pause_json, dict)
        and pause_json.get("ok") is True
        and pause_state == "paused",
        f"exit={pause_result['exit_code']}, state={pause_state}",
    )
    steps["pause"] = {"exit": pause_result["exit_code"], "state": pause_state}

    pause_done_result, pause_done_json = run_download(["pause", "d1"])
    error = pause_done_json.get("error", {}) if isinstance(pause_done_json, dict) else {}
    case.check(
        "pause_done_item_error_envelope",
        pause_done_result["exit_code"] == 5
        and isinstance(pause_done_json, dict)
        and pause_done_json.get("schema_version") == 1
        and pause_done_json.get("ok") is False
        and isinstance(error, dict)
        and error.get("code") == 5
        and "cannot be paused" in str(error.get("message", "")),
        f"exit={pause_done_result['exit_code']}, body={short(pause_done_json)}",
    )
    steps["pause_done_error"] = _api_clean(ctx, pause_done_json)

    part = data / "resumed.bin.part"
    part.write_bytes(b"half")
    cancel_result, cancel_json = run_download(["cancel", "d2", "--discard"])
    cancel_state = (
        cancel_json.get("item", {}).get("state") if isinstance(cancel_json, dict) else None
    )
    discarded = cancel_json.get("discarded", []) if isinstance(cancel_json, dict) else []
    case.check(
        "cancel_discard_removes_partial",
        cancel_result["exit_code"] == 0
        and isinstance(cancel_json, dict)
        and cancel_json.get("ok") is True
        and cancel_state == "cancelled"
        and len(discarded) == 1
        and not part.exists(),
        f"exit={cancel_result['exit_code']}, state={cancel_state}, "
        f"discarded={len(discarded)}, part={part.exists()}",
    )
    steps["cancel_discard"] = {
        "exit": cancel_result["exit_code"],
        "state": cancel_state,
        "discarded": len(discarded),
        "part_removed": not part.exists(),
    }

    clear_result, clear_json = run_download(["clear"])
    saved = _json_body(queue.read_text(encoding="utf-8"))
    remaining = len(saved.get("items", [])) if isinstance(saved, dict) else None
    case.check(
        "clear_finished_items",
        clear_result["exit_code"] == 0
        and isinstance(clear_json, dict)
        and clear_json.get("ok") is True
        and clear_json.get("cleared") == 2
        and remaining == 0,
        f"exit={clear_result['exit_code']}, cleared="
        f"{clear_json.get('cleared') if isinstance(clear_json, dict) else None}, "
        f"remaining={remaining}",
    )
    steps["clear"] = {
        "exit": clear_result["exit_code"],
        "cleared": clear_json.get("cleared") if isinstance(clear_json, dict) else None,
        "remaining": remaining,
    }

    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "title": "Demo download",
                "files": [
                    {
                        "name": "data.bin",
                        "bytes": 5,
                        "url": ctx.telemetry.url + "/files/data.bin",
                    }
                ],
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    add_queue = root / "queue-add.json"
    add_dest = root / "add-data"
    add_result = ctx.run_bitinf(
        [
            "downloads",
            "--output",
            "json",
            "add",
            str(manifest),
            "--dest",
            str(add_dest),
            "--state",
            str(add_queue),
        ]
    )
    add_json = _json_body(add_result["stdout"])
    add_state = add_json.get("item", {}).get("state") if isinstance(add_json, dict) else None
    add_percent = add_json.get("item", {}).get("percent") if isinstance(add_json, dict) else None
    saved_add = _json_body(add_queue.read_text(encoding="utf-8")) if add_queue.is_file() else None
    saved_state = (
        saved_add.get("items", [{}])[0].get("state")
        if isinstance(saved_add, dict) and saved_add.get("items")
        else None
    )
    add_file = add_dest / "data.bin"
    case.check(
        "add_downloads_manifest_and_persists_done",
        add_result["exit_code"] == 0
        and isinstance(add_json, dict)
        and add_json.get("ok") is True
        and add_state == "done"
        and add_percent == 100
        and saved_state == "done"
        and add_file.is_file()
        and add_file.read_bytes() == DOWNLOAD_HELLO,
        f"exit={add_result['exit_code']}, state={add_state}, percent={add_percent}, "
        f"saved_state={saved_state}, file={add_file.is_file()}",
    )
    steps["add"] = {
        "exit": add_result["exit_code"],
        "state": add_state,
        "percent": add_percent,
        "saved_state": saved_state,
        "file_bytes": len(add_file.read_bytes()) if add_file.is_file() else None,
    }
    case.add_raw("steps", steps)
    case.unsupported(
        "reference_live_download_queue_parity",
        "Reference's queue is owned by its detached worker and stored at its own "
        "state location; this harness drives BitInf's foreground queue against a "
        "loopback manifest and checks exact state/exit invariants. Byte parity "
        "against a Reference queue run is not attempted.",
    )
    case.gap(
        "Download item ids/timestamps/speeds are generated at run time and are not "
        "written into the report; the queued item state, file contents, percent and "
        "error envelopes are compared instead."
    )


def case_drafting_live_fetch(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "drafting-case"
    data_dir = root / "data"
    root.mkdir(parents=True, exist_ok=True)
    url = ctx.telemetry.url + "/files/data.bin"
    fetch = ctx.run_bitinf(
        [
            "drafting",
            "--data-dir",
            str(data_dir),
            "--mode",
            "dflash2",
            "fetch",
            "--url",
            url,
            "--name",
            "drafter.bin",
            "--sha256",
            HELLO_SHA256,
            "--output",
            "json",
        ]
    )
    fetch_value = _json_body(fetch["stdout"])
    rows = fetch_value.get("files", []) if isinstance(fetch_value, dict) else []
    destination = data_dir / "dflash2" / "drafter.bin"
    case.check(
        "fetch_localhost_url_and_sha256",
        fetch["exit_code"] == 0
        and isinstance(fetch_value, dict)
        and fetch_value.get("ok") is True
        and fetch_value.get("kind") == "drafting_fetch"
        and fetch_value.get("fetched") is True
        and isinstance(rows, list)
        and len(rows) == 1
        and rows[0].get("name") == "drafter.bin"
        and rows[0].get("bytes") == 5
        and destination.is_file()
        and destination.read_bytes() == DOWNLOAD_HELLO,
        f"exit={fetch['exit_code']}, body={short(_api_clean(ctx, fetch_value)) if fetch_value else short(fetch['stderr'])}",
    )
    case.add_raw(
        "fetch",
        {
            "exit": fetch["exit_code"],
            "ok": fetch_value.get("ok") if isinstance(fetch_value, dict) else None,
            "kind": fetch_value.get("kind") if isinstance(fetch_value, dict) else None,
            "fetched": fetch_value.get("fetched") if isinstance(fetch_value, dict) else None,
            "files": [
                {"name": row.get("name"), "bytes": row.get("bytes")}
                for row in rows
                if isinstance(row, dict)
            ],
            "file_bytes": len(destination.read_bytes()) if destination.is_file() else None,
            "sha256": HELLO_SHA256,
        },
    )

    bad_dir = root / "data-bad"
    bad_fetch = ctx.run_bitinf(
        [
            "drafting",
            "--data-dir",
            str(bad_dir),
            "--mode",
            "dflash2",
            "fetch",
            "--url",
            url,
            "--name",
            "bad.bin",
            "--sha256",
            "0" * 64,
            "--output",
            "json",
        ]
    )
    bad_value = _json_body(bad_fetch["stdout"])
    bad_error = bad_value.get("error", {}) if isinstance(bad_value, dict) else {}
    bad_destination = bad_dir / "dflash2" / "bad.bin"
    case.check(
        "sha256_mismatch_error_envelope",
        bad_fetch["exit_code"] == 5
        and isinstance(bad_value, dict)
        and bad_value.get("schema_version") == 1
        and bad_value.get("ok") is False
        and isinstance(bad_error, dict)
        and bad_error.get("code") == 5
        and not bad_destination.exists(),
        f"exit={bad_fetch['exit_code']}, body={short(_api_clean(ctx, bad_value))}",
    )
    case.add_raw("sha256_mismatch", _api_clean(ctx, bad_value))
    case.unsupported(
        "reference_fetch_parity",
        "Reference drafting fetch downloads the pinned feed entry (or asks the app "
        "to); BitInf's --url/--manifest fetch is an extension and has no Reference "
        "command with the same flags. Loopback download, SHA-256 verification and "
        "error-envelope invariants are checked instead.",
    )
    case.gap(
        "Drafting refresh and signed-feed acquisition are not ported; only explicit "
        "URL fetch and verification failure are covered."
    )


def case_bench_live_run(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "bench-case"
    root.mkdir(parents=True, exist_ok=True)
    out = root / "run-a"
    ctx.telemetry.take_paths()
    run = ctx.run_bitinf(
        [
            "bench",
            "--output",
            "json",
            "run",
            "--url",
            ctx.telemetry.url,
            "--out",
            str(out),
            "--condition",
            "fixture",
            "--model",
            "demo",
            "--prompt",
            "hello",
            "--max-tokens",
            "8",
            "--api-key",
            "local",
        ]
    )
    paths = sorted(set(ctx.telemetry.take_paths()))
    run_value = _json_body(run["stdout"])
    report = run_value.get("report", {}) if isinstance(run_value, dict) else {}
    results_path = out / "results.json"
    results_value = _json_body(results_path.read_text(encoding="utf-8")) if results_path.is_file() else None
    phases = results_value.get("phases", []) if isinstance(results_value, dict) else []
    summary = phases[0].get("summary", {}) if phases and isinstance(phases[0], dict) else {}
    case.check(
        "loopback_benchmark_report",
        run["exit_code"] == 0
        and isinstance(run_value, dict)
        and run_value.get("ok") is True
        and run_value.get("kind") == "bench_run"
        and report.get("successful") is True
        and report.get("model_id") == "mock-model"
        and results_path.is_file()
        and isinstance(results_value, dict)
        and results_value.get("schema_version") == 1
        and results_value.get("kind") == f"{ctx.reference_token}.serving.benchmark"
        and summary.get("p95_ttft_s") is None
        and isinstance(summary.get("output_tok_s"), (int, float)),
        f"exit={run['exit_code']}, kind="
        f"{run_value.get('kind') if isinstance(run_value, dict) else None}, "
        f"successful={report.get('successful')}, model_id={report.get('model_id')}, "
        f"results_file={results_path.is_file()}"
        if isinstance(run_value, dict)
        else f"exit={run['exit_code']}, stderr={short(run['stderr'])}",
    )
    case.check(
        "benchmark_requested_chat_completions",
        "/v1/chat/completions" in paths,
        f"loopback paths: {paths}",
    )
    case.add_raw(
        "loopback_run",
        {
            "exit": run["exit_code"],
            "kind": run_value.get("kind") if isinstance(run_value, dict) else None,
            "successful": report.get("successful"),
            "model_id": report.get("model_id"),
            "results_file": results_path.is_file(),
            "results_schema_version": results_value.get("schema_version") if isinstance(results_value, dict) else None,
            "results_kind": results_value.get("kind") if isinstance(results_value, dict) else None,
            "p95_ttft_is_null": summary.get("p95_ttft_s") is None,
            "output_tok_s_is_number": isinstance(summary.get("output_tok_s"), (int, float)),
            "http_paths": paths,
        },
    )

    remote_out = root / "remote"
    remote = ctx.run_bitinf(
        [
            "bench",
            "--output",
            "json",
            "run",
            "--url",
            "http://192.0.2.1:8080",
            "--out",
            str(remote_out),
        ]
    )
    remote_value = _json_body(remote["stdout"])
    remote_error = remote_value.get("error", {}) if isinstance(remote_value, dict) else {}
    case.check(
        "non_loopback_refused_envelope",
        remote["exit_code"] == 2
        and isinstance(remote_value, dict)
        and remote_value.get("schema_version") == 1
        and remote_value.get("ok") is False
        and isinstance(remote_error, dict)
        and remote_error.get("code") == 2
        and not (remote_out / "results.json").exists(),
        f"exit={remote['exit_code']}, body={short(_api_clean(ctx, remote_value))}, "
        f"results_file={(remote_out / 'results.json').exists()}",
    )
    case.add_raw("remote_refusal", _api_clean(ctx, remote_value))
    case.unsupported(
        "reference_bench_run_parity",
        "Reference's bench command is blocked by its missing server packages in this "
        "environment and its full benchmark protocol is not ported. BitInf's "
        "minimal loopback run is checked for report shape, request path and "
        "non-loopback refusal, not compared with a Reference benchmark report.",
    )
    case.gap(
        "Benchmark timings, run ids and throughput values are runtime-dependent and "
        "are excluded from evidence; only structure and safety invariants are checked."
    )


def case_api_lifecycle_routes(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    proc, base, startup = start_bitinf_server(ctx)
    if proc is None:
        case.add_raw("startup_output", ctx.norm.evidence_text(startup)[-2000:])
        case.check("server_started", False, "bitinf serve did not become healthy")
        return
    expected_error = {
        "error": {
            "message": "engine lifecycle controller not attached",
            "type": "service_unavailable",
            "code": "engine_not_attached",
        }
    }
    routes: dict[str, Any] = {}
    try:
        requests = [
            ("engine_status", "GET", "/v1/engine/status", None),
            ("api_engine_status", "GET", "/api/engine/status", None),
            ("load", "POST", "/v1/models/load", {"model": "unknown"}),
            ("unload", "POST", "/v1/models/unload", {}),
        ]
        status_failures: list[str] = []
        for label, method, path, body in requests:
            status, headers, response_body = http_request(method, base + path, body)
            parsed = _json_body(response_body)
            routes[label] = {"status": status, "body": _api_clean(ctx, parsed)}
            if status != 503 or parsed != expected_error:
                status_failures.append(
                    f"{method} {path}: status={status}, body={short(parsed)}"
                )
        case.check(
            "engine_less_lifecycle_exact_503_envelopes",
            not status_failures,
            summarize(status_failures)
            if status_failures
            else "all four lifecycle routes return 503 with code engine_not_attached",
        )

        invalid = [
            ("load_invalid_json", "/v1/models/load", "{not json"),
            ("load_non_object", "/v1/models/load", []),
            ("unload_non_object", "/v1/models/unload", []),
        ]
        invalid_failures: list[str] = []
        for label, path, raw_body in invalid:
            if isinstance(raw_body, list):
                body: Any = json.dumps(raw_body)
            else:
                body = raw_body
            status, headers, response_body = http_request("POST", base + path, body)
            parsed = _json_body(response_body)
            error = parsed.get("error") if isinstance(parsed, dict) else None
            routes[label] = {"status": status, "body": _api_clean(ctx, parsed)}
            expected_message = (
                "send a JSON object"
                if isinstance(raw_body, list)
                else "invalid JSON body:"
            )
            if not (
                status == 400
                and isinstance(parsed, dict)
                and parsed.get("error", {}).get("type") == "invalid_request_error"
                and "code" not in error
                and expected_message in str(error.get("message", ""))
            ):
                invalid_failures.append(
                    f"{label}: status={status}, body={short(parsed)}"
                )
        case.check(
            "invalid_lifecycle_bodies_return_400_envelopes",
            not invalid_failures,
            summarize(invalid_failures)
            if invalid_failures
            else "invalid JSON and non-object bodies return 400 invalid_request_error without code",
        )
        case.add_raw("routes", routes)
        case.unsupported(
            "reference_route_name_equivalence",
            "Reference exposes /v1/load and /v1/unload; BitInf exposes "
            "/v1/models/load, /v1/models/unload, /v1/engine/status and "
            "/api/engine/status. The route names are port-specific, so the "
            "engine-less 503/400 envelopes are matched against the port's documented "
            "contract, not a Reference response.",
        )
        case.gap(
            "Reference baseline lifecycle routes /v1/load and /v1/unload are not "
            "implemented by BitInf; controller-attached success, 404 and 409 "
            "responses need an injected Rust lifecycle controller and are not "
            "reachable through the engine-less CLI server."
        )
    finally:
        stop_process(proc)


def case_api_route_errors(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    proc, base, startup = start_bitinf_server(ctx)
    if proc is None:
        case.add_raw("startup_output", ctx.norm.evidence_text(startup)[-2000:])
        case.check("server_started", False, "bitinf serve did not become healthy")
        return
    routes: dict[str, Any] = {}
    try:
        unknown = {"error": {"message": "not found"}}
        for label, method, path in (
            ("get_unknown", "GET", "/v1/does-not-exist"),
            ("post_unknown", "POST", "/v1/does-not-exist"),
        ):
            status, headers, response_body = http_request(method, base + path, {} if method == "POST" else None)
            parsed = _json_body(response_body)
            routes[label] = {"status": status, "body": _api_clean(ctx, parsed)}
            case.check(
                f"{label}_404_json_envelope",
                status == 404 and parsed == unknown,
                f"Reference returns 404 {short(unknown)}; BitInf status={status}, "
                f"body={short(response_body)}",
            )

        status, headers, response_body = http_request(
            "GET", base + "/v1/models/missing"
        )
        parsed = _json_body(response_body)
        expected_model = {
            "error": {
                "message": "The model 'missing' does not exist",
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }
        }
        routes["model_retrieve"] = {"status": status, "body": _api_clean(ctx, parsed)}
        case.check(
            "model_retrieve_404_envelope",
            status == 404 and parsed == expected_model,
            f"Reference contract={short(expected_model)}; BitInf status={status}, "
            f"body={short(response_body)}",
        )

        status, headers, response_body = http_request(
            "GET", base + "/v1/responses/resp_missing"
        )
        parsed = _json_body(response_body)
        expected_response = {
            "error": {
                "message": "this server keeps no responses (stateless); send the whole conversation to POST /v1/responses",
                "type": "invalid_request_error",
                "param": None,
                "code": "not_found",
            }
        }
        routes["responses_retrieve"] = {"status": status, "body": _api_clean(ctx, parsed)}
        case.check(
            "responses_stored_route_404_envelope",
            status == 404 and parsed == expected_response,
            f"Reference contract={short(expected_response)}; BitInf status={status}, "
            f"body={short(response_body)}",
        )

        status, headers, response_body = http_request(
            "POST",
            base + "/v1/messages/count_tokens",
            {"model": "unknown", "messages": [{"role": "user", "content": "hi"}]},
        )
        parsed = _json_body(response_body)
        routes["messages_count_tokens"] = {
            "status": status,
            "body": _api_clean(ctx, parsed),
        }
        case.check(
            "messages_count_tokens_route_handled",
            status == 200
            and isinstance(parsed, dict)
            and isinstance(parsed.get("input_tokens"), int)
            and not isinstance(parsed.get("input_tokens"), bool)
            and parsed["input_tokens"] > 0,
            f"Reference routes /v1/messages/count_tokens and returns input_tokens; "
            f"BitInf status={status}, body={short(response_body)}",
        )
        invalid_count_cases = [
            ("messages_count_tokens_empty_messages", {"model": "unknown", "messages": []}),
            ("messages_count_tokens_invalid_json", "{not json"),
        ]
        for label, request_body in invalid_count_cases:
            invalid_status, _, invalid_body = http_request(
                "POST", base + "/v1/messages/count_tokens", request_body
            )
            invalid_parsed = _json_body(invalid_body)
            invalid_error = (
                invalid_parsed.get("error")
                if isinstance(invalid_parsed, dict)
                else None
            )
            routes[label] = {
                "status": invalid_status,
                "body": _api_clean(ctx, invalid_parsed),
            }
            case.check(
                f"{label}_400_envelope",
                invalid_status == 400
                and isinstance(invalid_parsed, dict)
                and invalid_parsed.get("type") == "error"
                and isinstance(invalid_parsed.get("request_id"), str)
                and invalid_parsed["request_id"].startswith("req_")
                and isinstance(invalid_error, dict)
                and invalid_error.get("type") == "invalid_request_error"
                and isinstance(invalid_error.get("message"), str),
                f"status={invalid_status}, body={short(_api_clean(ctx, invalid_parsed))}",
            )
        case.add_raw("routes", routes)
        case.gap(
            "Expected 404 envelopes come from Reference baseline 4f07a6b18: unknown "
            "routes return {\"error\":{\"message\":\"not found\"}}; /v1/models/{id} "
            "returns model_not_found; GET /v1/responses/{id} returns the stateless "
            "not_found envelope; /v1/messages/count_tokens is a routed dialect endpoint."
        )
    finally:
        stop_process(proc)


def case_cli_offline_commands(case: Case, ctx: Context) -> None:
    """New offline CLI surfaces on explicit isolated state, without host probes."""
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "offline-extra"
    root.mkdir(parents=True, exist_ok=True)
    env = child_env(root / "home")
    config = ctx.fixtures["config"]
    connections = root / "connections"
    components = root / "components"
    log_file = root / "saved.log"
    log_file.write_text(
        "".join(f"line {index}\n" for index in range(8)), encoding="utf-8"
    )
    hardware_file = root / "hardware.json"
    hardware_file.write_text(
        json.dumps(
            {
                "hardware": {
                    "backend": "cuda",
                    "gpus": [
                        {
                            "index": 0,
                            "name": "Mock GPU",
                            "vram_mib": 8192,
                            "backend": "cuda",
                            "uuid": "GPU-0",
                            "driver_version": "580.0",
                        }
                    ],
                }
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    summary: dict[str, Any] = {}

    def run(args: list[str], extra: dict[str, str] | None = None) -> dict[str, Any]:
        command_env = dict(env)
        if extra:
            command_env.update(extra)
        return run_process(
            [str(ctx.bitinf), *args],
            cwd=ctx.fixture_root,
            env=command_env,
            timeout=ctx.timeout,
        )

    def check(
        label: str,
        args: list[str],
        predicate: Any,
        detail: str,
        extra: dict[str, str] | None = None,
    ) -> Any:
        result = run(args, extra)
        parsed = _json_body(result["stdout"])
        good = (
            result["exit_code"] == 0
            and isinstance(parsed, dict)
            and bool(predicate(parsed))
        )
        case.check(
            label,
            good,
            f"exit={result['exit_code']}, {detail}; "
            f"stderr={short(result['stderr'].strip())}",
        )
        summary[label] = {
            "exit": result["exit_code"],
            "kind": parsed.get("kind") if isinstance(parsed, dict) else None,
        }
        return parsed

    check(
        "profile_show_run_config",
        ["profile", "show", str(config), "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "run_config"
        and value.get("config", {}).get("model_name") == "Demo Model",
        "run_config envelope with the fixture model name",
    )
    check(
        "profile_validate_run_config",
        ["profile", "validate", str(config), "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "run_config"
        and value.get("status") == "present"
        and value.get("inspection", {}).get("component_status") == "present",
        "valid run config resolves a present component inspection",
    )
    check(
        "config_paths_isolated",
        ["config", "paths", "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("schema_version") == 1
        and set(value.get("paths", {}))
        >= {
            "app_install_dir",
            "components_dir",
            "connection_dir",
            "own_settings_file",
            "profile_dir",
        }
        and value.get("platform", {}).get("windows_paths") == (os.name == "nt"),
        "effective policy paths and platform flag",
    )

    connection_env = {f"{ctx.reference_token.upper()}_CONNECTION_DIR": str(connections)}
    check(
        "connection_create",
        [
            "connection",
            "create",
            "demo",
            "--url",
            "http://127.0.0.1:8080",
            "--output",
            "json",
        ],
        lambda value: value.get("ok") is True
        and value.get("connection", {}).get("id") == "demo"
        and value.get("connection", {}).get("url") == "http://127.0.0.1:8080"
        and "credential_value" not in value.get("connection", {}),
        "saved endpoint carries an env name, never a credential value",
        connection_env,
    )
    check(
        "connection_list_single",
        ["connection", "list", "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("count") == 1
        and value.get("connections", [{}])[0].get("id") == "demo"
        and "credential_value" not in value.get("connections", [{}])[0],
        "isolated connection directory lists exactly the saved endpoint",
        connection_env,
    )
    check(
        "connection_show",
        ["connection", "show", "demo", "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("connection", {}).get("id") == "demo",
        "saved connection is readable by id",
        connection_env,
    )
    check(
        "connection_validate",
        ["connection", "validate", "demo", "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "connection"
        and value.get("connection", {}).get("id") == "demo",
        "saved connection validates offline",
        connection_env,
    )
    check(
        "logs_tail",
        ["logs", str(log_file), "--lines", "3", "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "log_tail"
        and value.get("returned") == 3
        and value.get("lines") == ["line 5", "line 6", "line 7"],
        "bounded tail returns only the last three saved lines",
    )
    check(
        "components_empty",
        [
            "components",
            "--components-dir",
            str(components),
            "--output",
            "json",
        ],
        lambda value: value.get("ok") is True
        and value.get("package_count") == 0
        and value.get("exists") is False,
        "missing explicit components folder is reported, not created",
    )
    check(
        "engine_validate_config",
        [
            "engine",
            "validate",
            "--profile",
            str(config),
            "--components-dir",
            str(components),
            "--output",
            "json",
        ],
        lambda value: value.get("ok") is True
        and value.get("kind") == "engine_validation"
        and value.get("engine", {}).get("exists") is True
        and value.get("engine", {}).get("status") == "direct_path",
        "explicit run-config engine resolves to its direct executable path",
    )
    check(
        "engine_inventory_empty",
        ["engine", "show", "--components-dir", str(components), "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "engine_inventory"
        and value.get("packages") == [],
        "empty component folder yields an empty engine inventory",
    )
    check(
        "runtime_info_offline",
        [
            "runtime",
            "info",
            "--profile",
            str(config),
            "--components-dir",
            str(components),
            "--output",
            "json",
        ],
        lambda value: value.get("ok") is True
        and value.get("kind") == "runtime_info"
        and value.get("config_status") == "present"
        and value.get("runtime", {}).get("mode") == "offline_info"
        and value.get("runtime", {}).get("owned_process") is False,
        "offline runtime info claims no owned process or live instance",
    )
    check(
        "repair_access_dry_run",
        [
            "repair-access",
            "--path",
            str(config),
            "--output",
            "json",
        ],
        lambda value: value.get("ok") is True
        and value.get("dry_run") is True
        and value.get("repaired") == 0
        and value.get("checked") == 1
        and value.get("failed") == 0,
        "access check reports a read-only dry run with no changes",
    )
    check(
        "split_engine_show",
        ["split-engine", "--config", str(config), "show", "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "split_engine"
        and value.get("valid") is True
        and value.get("topology", {}).get("replicas") == 1,
        "split-engine topology projects the fixture defaults",
    )
    check(
        "split_engine_validate",
        [
            "split-engine",
            "--config",
            str(config),
            "validate",
            "--output",
            "json",
        ],
        lambda value: value.get("ok") is True
        and value.get("kind") == "split_engine_validation"
        and value.get("valid") is True,
        "fixture run config split-engine fields validate offline",
    )
    check(
        "topo_saved_hardware",
        ["topo", "--input", str(hardware_file), "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "gpu_topology"
        and value.get("source") == "saved-input"
        and value.get("measured") is False
        and len(value.get("devices", [])) == 1
        and value.get("devices", [{}])[0].get("name") == "Mock GPU",
        "saved hardware produces an inventory-only topology",
    )
    check(
        "code_info_offline",
        ["code", "--output", "json", "info"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "code_info"
        and value.get("harness_available") is False
        and "run" in value.get("unsupported_live", [])
        and "sessions list" in value.get("supported", []),
        "shared harness advertises only the offline surfaces",
    )
    check(
        "code_sessions_empty",
        ["code", "--output", "json", "sessions", "list"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "code_sessions"
        and value.get("sessions") == [],
        "isolated code sessions folder starts empty",
    )
    check(
        "tune_plan_offline",
        ["tune", "plan", "--model", "demo", "--backend", "cpu", "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "tune_plan"
        and value.get("plan", {}).get("model") == "demo"
        and value.get("plan", {}).get("backend") == "cpu"
        and isinstance(value.get("plan", {}).get("dimensions"), list),
        "cpu tuning plan exposes static dimensions without measuring",
    )
    check(
        "launch_show",
        ["launch", "show", str(config), "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "launch_plan"
        and value.get("executed") is False
        and value.get("backend") == "cpu",
        "launch show renders an unexecuted run plan",
    )
    check(
        "launch_plan",
        ["launch", "plan", str(config), "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "launch_plan"
        and value.get("executed") is False,
        "launch plan is side-effect free",
    )
    check(
        "launch_validate",
        ["launch", "validate", str(config), "--output", "json"],
        lambda value: value.get("ok") is True
        and value.get("kind") == "launch_validation"
        and value.get("valid") is True,
        "launch validate accepts the fixture run config",
    )
    case.add_raw("commands", summary)
    case.unsupported(
        "reference_command_equivalents",
        "Most of these are port-specific offline diagnostics with no matching "
        "Reference subcommand or schema; list/show commands shared with Reference are "
        "compared in offline-inventory-envelopes. These checks assert isolated "
        "BitInf invariants and exit codes.",
    )
    case.gap(
        "Live hardware probes, network calls and actual engine execution are not "
        "part of this offline command matrix."
    )


def case_cli_local_state_machines(case: Case, ctx: Context) -> None:
    """File-backed CLI state machines and live commands on isolated fixtures."""
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "local-state"
    root.mkdir(parents=True, exist_ok=True)
    env = child_env(root / "home")
    config = ctx.fixtures["config"]
    summary: dict[str, Any] = {}

    def run(
        args: list[str],
        extra: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        command_env = dict(env)
        if extra:
            command_env.update(extra)
        return run_process(
            [str(ctx.bitinf), *args],
            cwd=ctx.fixture_root,
            env=command_env,
            timeout=timeout or ctx.timeout,
        )

    def run_json(
        args: list[str], extra: dict[str, str] | None = None, timeout: float | None = None
    ) -> tuple[dict[str, Any], Any]:
        result = run(args, extra, timeout)
        return result, _json_body(result["stdout"])

    # ops: init, typed edit, history, rollback, read-only check run + journal.
    profiles = root / "profiles"
    profiles.mkdir(parents=True, exist_ok=True)
    (profiles / "state-demo.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "state-demo",
                "source_config": str(config),
                "overrides": {},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    profile_env = {f"{ctx.reference_token.upper()}_PROFILE_DIR": str(profiles)}

    def ops(*actions: str) -> tuple[dict[str, Any], Any]:
        return run_json(["ops", "--profile", "state-demo", "--output", "json", *actions], profile_env)

    init_result, init_value = ops("init")
    init_ok = (
        init_result["exit_code"] == 0
        and isinstance(init_value, dict)
        and init_value.get("kind") == "ops_init"
        and init_value.get("created") == ["restart", "calibrate", "check"]
    )
    case.check("ops_init", init_ok, f"exit={init_result['exit_code']}, body={short(_api_clean(ctx, init_value))}")

    plan_result, plan_value = ops("plan", "check")
    plan_ok = (
        plan_result["exit_code"] == 0
        and isinstance(plan_value, dict)
        and plan_value.get("kind") == "ops_plan"
        and plan_value.get("recipe_kind") == "components.verify"
        and plan_value.get("would_execute") is False
        and plan_value.get("operation", {}).get("kind") == "components.verify"
    )
    case.check("ops_plan_components_verify", plan_ok, f"exit={plan_result['exit_code']}, body={short(_api_clean(ctx, plan_value))}")

    run_result, run_value = ops("run", "check")
    operation = run_value.get("operation", {}) if isinstance(run_value, dict) else {}
    operation_id = operation.get("operation_id")
    record_path = run_value.get("record_path") if isinstance(run_value, dict) else None
    run_ok = (
        run_result["exit_code"] == 0
        and isinstance(run_value, dict)
        and run_value.get("kind") == "ops_run"
        and operation.get("state") == "completed"
        and operation.get("recipe_kind") == "components.verify"
        and operation.get("result", {}).get("ok") is True
        and isinstance(operation_id, str)
        and re.fullmatch(r"op-\d+-\d+", operation_id) is not None
        and isinstance(record_path, str)
        and Path(record_path).is_file()
    )
    case.check("ops_run_records_journal", run_ok, f"exit={run_result['exit_code']}, operation={short(_api_clean(ctx, operation))}")

    runs_result, runs_value = ops("runs")
    listed = runs_value.get("runs", []) if isinstance(runs_value, dict) else []
    runs_ok = (
        runs_result["exit_code"] == 0
        and isinstance(runs_value, dict)
        and runs_value.get("kind") == "ops_runs"
        and len(listed) == 1
        and listed[0].get("operation_id") == operation_id
    )
    case.check("ops_runs_lists_recorded_operation", runs_ok, f"exit={runs_result['exit_code']}, count={len(listed)}")

    set_result, set_value = ops("set", "restart", "startup_wait_s=42")
    previous = set_value.get("previous_revision") if isinstance(set_value, dict) else None
    current = set_value.get("revision") if isinstance(set_value, dict) else None
    set_ok = (
        set_result["exit_code"] == 0
        and isinstance(set_value, dict)
        and set_value.get("recipe", {}).get("params", {}).get("startup_wait_s") == 42
        and isinstance(previous, str)
        and isinstance(current, str)
        and re.fullmatch(r"[0-9a-f]{16}", previous) is not None
        and re.fullmatch(r"[0-9a-f]{16}", current) is not None
    )
    case.check("ops_set_typed_parameter", set_ok, f"exit={set_result['exit_code']}, body={short(_api_clean(ctx, set_value))}")

    history_result, history_value = ops("history", "restart")
    history_revisions = [
        item.get("revision")
        for item in (history_value.get("history", []) if isinstance(history_value, dict) else [])
        if isinstance(item, dict)
    ]
    history_ok = (
        history_result["exit_code"] == 0
        and current in history_revisions
        and previous in history_revisions
    )
    case.check("ops_history_keeps_revisions", history_ok, f"exit={history_result['exit_code']}, revisions={len(history_revisions)}")

    rollback = (
        ops("rollback", "restart", "--to", previous)
        if isinstance(previous, str)
        else ({"exit_code": -1, "stdout": "", "stderr": "no previous revision"}, None)
    )
    rollback_result, rollback_value = rollback
    rollback_ok = (
        rollback_result["exit_code"] == 0
        and isinstance(rollback_value, dict)
        and rollback_value.get("recipe", {}).get("params", {}).get("startup_wait_s") == 300
    )
    case.check("ops_rollback_restores_parameter", rollback_ok, f"exit={rollback_result['exit_code']}, body={short(_api_clean(ctx, rollback_value))}")
    summary["ops"] = {
        "init": init_ok,
        "plan": plan_ok,
        "run": run_ok,
        "runs": runs_ok,
        "set": set_ok,
        "history": history_ok,
        "rollback": rollback_ok,
    }

    # timeskip: checkpoint, list/status, dry-run apply and restore.
    workspace = root / "timeskip-workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "a.txt").write_text("original\n", encoding="utf-8")
    ts_state = root / "timeskip-state"
    ts_prefix = ["timeskip", "--state-dir", str(ts_state), "--output", "json"]
    ts_result, ts_value = run_json(
        [*ts_prefix, "run", "--workspace", str(workspace), "--prompt", "improve it", "--attempts", "0"]
    )
    ts_run = ts_value.get("run", {}) if isinstance(ts_value, dict) else {}
    ts_id = ts_run.get("id")
    ts_ok = (
        ts_result["exit_code"] == 0
        and ts_value.get("kind") == "timeskip_run"
        and ts_run.get("state") == "completed"
        and ts_run.get("decision", {}).get("outcome") == "inconclusive"
        and ts_run.get("decision", {}).get("retained") == "cp1-baseline"
        and isinstance(ts_id, str)
        and re.fullmatch(r"[0-9a-f]{32}", ts_id) is not None
    )
    case.check("timeskip_checkpoint_inconclusive", ts_ok, f"exit={ts_result['exit_code']}, run={short(_api_clean(ctx, ts_run))}")

    ts_list_result, ts_list_value = run_json([*ts_prefix, "list"])
    ts_listed = ts_list_value.get("runs", []) if isinstance(ts_list_value, dict) else []
    ts_list_ok = (
        ts_list_result["exit_code"] == 0
        and ts_list_value.get("kind") == "timeskip_list"
        and len(ts_listed) == 1
        and ts_listed[0].get("id") == ts_id
    )
    case.check("timeskip_list_reads_state", ts_list_ok, f"exit={ts_list_result['exit_code']}, count={len(ts_listed)}")

    if isinstance(ts_id, str):
        ts_status_result, ts_status_value = run_json([*ts_prefix, "status", ts_id])
        ts_status_ok = (
            ts_status_result["exit_code"] == 0
            and ts_status_value.get("kind") == "timeskip_run"
            and ts_status_value.get("run", {}).get("state") == "completed"
        )
        case.check("timeskip_status_reads_run", ts_status_ok, f"exit={ts_status_result['exit_code']}")
        ts_dry_result, ts_dry_value = run_json([*ts_prefix, "apply", ts_id, "--dry-run"])
        ts_dry_ok = (
            ts_dry_result["exit_code"] == 0
            and ts_dry_value.get("kind") == "timeskip_apply"
            and ts_dry_value.get("apply", {}).get("dry_run") is True
            and ts_dry_value.get("apply", {}).get("applied") is False
        )
        case.check("timeskip_apply_dry_run_no_changes", ts_dry_ok, f"exit={ts_dry_result['exit_code']}, body={short(_api_clean(ctx, ts_dry_value))}")
        ts_restore_result, ts_restore_value = run_json([*ts_prefix, "apply", ts_id, "--restore"])
        ts_restore_ok = (
            ts_restore_result["exit_code"] == 0
            and ts_restore_value.get("kind") == "timeskip_restore"
            and ts_restore_value.get("restore", {}).get("restored") is True
            and (workspace / "a.txt").read_text(encoding="utf-8") == "original\n"
        )
        case.check("timeskip_restore_preserves_workspace", ts_restore_ok, f"exit={ts_restore_result['exit_code']}, body={short(_api_clean(ctx, ts_restore_value))}")
        summary["timeskip"] = {"run": ts_ok, "list": ts_list_ok, "status": ts_status_ok, "dry_run": ts_dry_ok, "restore": ts_restore_ok}
    else:
        case.check("timeskip_run_id_shape", False, f"unexpected run id {ts_id!r}")

    # tune run/report through the portable local measurement hook.
    tune_state = root / "tune-state"
    tune_prefix = ["tune", "--state-dir", str(tune_state), "--output", "json"]
    tune_result, tune_value = run_json(
        [
            *tune_prefix,
            "run",
            "--backend",
            "cpu",
            "--model",
            "demo",
            "--trials",
            "2",
            "--repeats",
            "1",
            "--measure-command",
            "echo 10",
        ],
        timeout=max(ctx.timeout, 60.0),
    )
    tune_job = tune_value.get("job", {}) if isinstance(tune_value, dict) else {}
    tune_report = tune_job.get("report", {}) if isinstance(tune_job, dict) else {}
    tune_ok = (
        tune_result["exit_code"] == 0
        and isinstance(tune_value, dict)
        and tune_value.get("kind") == "tune_run"
        and tune_job.get("state") == "completed"
        and tune_report.get("baseline", {}).get("median") == 10.0
        and tune_report.get("trials_run") == 2
        and tune_report.get("recommendation_available") is False
        and "no candidate" in str(tune_report.get("reason", ""))
    )
    case.check("tune_run_local_hook", tune_ok, f"exit={tune_result['exit_code']}, body={short(_api_clean(ctx, tune_value))}")
    tune_read_result, tune_read_value = run_json([*tune_prefix, "report"])
    tune_read_ok = (
        tune_read_result["exit_code"] == 0
        and tune_read_value.get("kind") == "tune_report"
        and tune_read_value.get("job", {}).get("report", {}).get("metric") == "tokens_per_s"
    )
    case.check("tune_report_reads_latest_job", tune_read_ok, f"exit={tune_read_result['exit_code']}, body={short(_api_clean(ctx, tune_read_value))}")
    summary["tune"] = {"run": tune_ok, "report": tune_read_ok}

    # code run and sessions list through a tiny local policy command.
    code_sessions = root / "code-sessions"
    code_env = {f"{ctx.reference_token.upper()}_CODE_SESSIONS_DIR": str(code_sessions)}
    code_workspace = root / "code-workspace"
    code_workspace.mkdir(parents=True, exist_ok=True)
    prompt_file = root / "code-prompt.txt"
    prompt_file.write_text("say hello\n", encoding="utf-8")
    policy_file = root / "code-policy.json"
    policy_file.write_text(
        json.dumps({"command": "echo harness-ok"}, sort_keys=True), encoding="utf-8"
    )
    code_result, code_value = run_json(
        [
            "code",
            "--workspace",
            str(code_workspace),
            "--output",
            "json",
            "run",
            "--prompt-file",
            str(prompt_file),
            "--policy",
            str(policy_file),
        ],
        code_env,
    )
    code_session = code_value.get("session", {}) if isinstance(code_value, dict) else {}
    code_id = code_session.get("id")
    code_ok = (
        code_result["exit_code"] == 0
        and isinstance(code_value, dict)
        and code_value.get("kind") == "code_run"
        and code_session.get("state") == "completed"
        and code_session.get("command_ran") is True
        and code_session.get("exit_code") == 0
        and "harness-ok" in str(code_session.get("stdout", ""))
        and isinstance(code_id, str)
        and re.fullmatch(r"[0-9a-f]{32}", code_id) is not None
    )
    case.check("code_run_local_policy", code_ok, f"exit={code_result['exit_code']}, body={short(_api_clean(ctx, code_value))}")
    code_list_result, code_list_value = run_json(
        ["code", "--output", "json", "sessions", "list"], code_env
    )
    code_sessions_listed = code_list_value.get("sessions", []) if isinstance(code_list_value, dict) else []
    code_list_ok = (
        code_list_result["exit_code"] == 0
        and code_list_value.get("kind") == "code_sessions"
        and len(code_sessions_listed) == 1
        and code_sessions_listed[0].get("id") == code_id
    )
    case.check("code_sessions_lists_run", code_list_ok, f"exit={code_list_result['exit_code']}, count={len(code_sessions_listed)}")
    summary["code"] = {"run": code_ok, "sessions": code_list_ok}

    # install validate/dry-run/apply from a staged engine package.
    package = root / "staged-engine"
    package.mkdir(parents=True, exist_ok=True)
    payload = b"fake engine bytes"
    engine_payload = package / "engine"
    engine_payload.write_bytes(payload)
    os.chmod(engine_payload, 0o755)
    digest = hashlib.sha256(payload).hexdigest()
    manifest = {
        "schema_version": 1,
        "id": f"{ctx.reference_token}-engine",
        "version": "1.2.3",
        "platform": "linux-x86_64",
        "backend": "cpu",
        "entrypoint": "engine",
        "files": [{"path": "engine", "bytes": len(payload), "sha256": digest}],
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_path = package / "engine-component.json"
    manifest_path.write_bytes(manifest_bytes)
    total = len(payload) + len(manifest_bytes)
    plan = {
        "component": "engine",
        "package_id": f"{ctx.reference_token}-engine",
        "version": "1.2.3",
        "platform": "linux-x86_64",
        "backend": "cpu",
        "variant": "",
        "format": "dir",
        "source": {"kind": "staged-directory", "path": str(package)},
        "size": total,
        "sha256": "",
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "installed_bytes": total,
        "build_id": "",
        "shape": "",
        "kind": "engine",
        "entry": "",
    }
    plan_path = root / "install-plan.json"
    plan_path.write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")
    dry_components = root / "components-dry"
    live_components = root / "components-live"
    validate_result, validate_value = run_json(
        ["install", "--components-dir", str(live_components), "--output", "json", "validate", str(plan_path)]
    )
    validate_ok = (
        validate_result["exit_code"] == 0
        and validate_value.get("kind") == "install_plan"
        and validate_value.get("dry_run") is True
        and validate_value.get("changed") is False
        and validate_value.get("folder") == "1.2.3-linux-x86_64-cpu"
    )
    case.check("install_validate_plan", validate_ok, f"exit={validate_result['exit_code']}, body={short(_api_clean(ctx, validate_value))}")
    dry_result, dry_value = run_json(
        ["install", "--components-dir", str(dry_components), "--output", "json", "dry-run", str(plan_path)],
        timeout=max(ctx.timeout, 60.0),
    )
    dry_ok = (
        dry_result["exit_code"] == 0
        and dry_value.get("kind") == "install_dry_run"
        and dry_value.get("result", {}).get("status") == "dry-run"
        and dry_value.get("result", {}).get("changed") is False
        and not dry_components.exists()
    )
    case.check("install_dry_run_no_files", dry_ok, f"exit={dry_result['exit_code']}, body={short(_api_clean(ctx, dry_value))}")
    apply_result, apply_value = run_json(
        ["install", "--components-dir", str(live_components), "--output", "json", "apply", str(plan_path)],
        timeout=max(ctx.timeout, 60.0),
    )
    live_payload = live_components / "engine" / "1.2.3-linux-x86_64-cpu" / "engine"
    apply_ok = (
        apply_result["exit_code"] == 0
        and apply_value.get("kind") == "install_apply"
        and apply_value.get("result", {}).get("status") == "installed"
        and apply_value.get("result", {}).get("changed") is True
        and live_payload.is_file()
        and live_payload.read_bytes() == payload
    )
    case.check("install_apply_activates_payload", apply_ok, f"exit={apply_result['exit_code']}, body={short(_api_clean(ctx, apply_value))}")
    summary["install"] = {"validate": validate_ok, "dry_run": dry_ok, "apply": apply_ok}

    # launch start/stop with the native fake engine when rustc is available.
    launch_config = ctx.fake_engine_config("launch-state")
    if launch_config is None:
        engine, error = ctx.fake_engine()
        case.unsupported("launch_start_fake_engine", error or "fake engine unavailable")
        summary["launch"] = {"skipped": True}
    else:
        fake_config, _fake_tokenizer = launch_config
        launch_result, launch_value = run_json(
            [
                "launch",
                "start",
                str(fake_config),
                "--wait",
                "0.05",
                "--start-timeout",
                "10",
                "--output",
                "json",
            ],
            timeout=max(ctx.timeout, 30.0),
        )
        launch_ok = (
            launch_result["exit_code"] == 0
            and isinstance(launch_value, dict)
            and launch_value.get("kind") == "launch_start"
            and launch_value.get("state") == "stopped"
            and launch_value.get("ready", {}).get("context") == 4096
            and launch_value.get("ready", {}).get("can_stop") is True
            and launch_value.get("exit", {}).get("success") is True
            and isinstance(launch_value.get("pid"), int)
            and launch_value.get("pid", 0) > 0
        )
        case.check("launch_start_fake_engine", launch_ok, f"exit={launch_result['exit_code']}, body={short(_api_clean(ctx, launch_value))}")
        stop_result, stop_value = run_json(
            ["launch", "stop", str(fake_config), "--output", "json"]
        )
        stop_ok = (
            stop_result["exit_code"] == 5
            and isinstance(stop_value, dict)
            and stop_value.get("ok") is False
            and stop_value.get("error", {}).get("code") == 5
            and "no recorded launch" in str(stop_value.get("error", {}).get("message", ""))
        )
        case.check("launch_stop_without_state_errors", stop_ok, f"exit={stop_result['exit_code']}, body={short(_api_clean(ctx, stop_value))}")
        summary["launch"] = {"start": launch_ok, "stop_without_state": stop_ok}

    case.add_raw("state_machines", summary)
    case.unsupported(
        "reference_runtime_authored_parity",
        "Reference writes runtime-owned operation/run/job IDs and revision files through "
        "its own workers. This case checks BitInf's isolated file-backed state "
        "transitions, exit codes and destructive-action guards; the generated IDs are "
        "normalized and never compared.",
    )
    case.gap(
        "The fake native engine covers READY/GEN/T/DONE/QUIT only; GPU execution, real "
        "engine loads, calibration measurement and destructive external effects remain "
        "outside this local state-machine case."
    )


def case_api_engine_lifecycle(case: Case, ctx: Context) -> None:
    """Engine-backed server lifecycle, chat and declared-tool requests."""
    if not ctx.require_reference(case):
        return
    pair = ctx.fake_engine_config("api-lifecycle")
    if pair is None:
        _engine, error = ctx.fake_engine()
        case.unsupported("fake_engine_available", error or "fake engine unavailable")
        return
    config, tokenizer = pair
    proc, base, startup = start_bitinf_server(
        ctx,
        timeout=max(ctx.timeout, 30.0),
        extra_args=["--config", str(config), "--tokenizer-dir", str(tokenizer)],
    )
    if proc is None:
        case.add_raw("startup_output", ctx.norm.evidence_text(startup)[-2000:])
        case.check("attached_server_started", False, "bitinf serve --config --tokenizer-dir did not become healthy")
        return
    routes: dict[str, Any] = {}
    try:
        status_code, _, body = http_request("GET", base + "/v1/engine/status")
        parsed = _json_body(body)
        status_ok = (
            status_code == 200
            and isinstance(parsed, dict)
            and parsed.get("loaded") is True
            and parsed.get("busy") is False
            and parsed.get("queued") == 0
            and parsed.get("model") == "unknown"
        )
        case.check("engine_status_loaded", status_ok, f"status={status_code}, body={short(_api_clean(ctx, parsed))}")
        routes["engine_status"] = _api_clean(ctx, parsed)

        load_code, _, load_body = http_request("POST", base + "/v1/models/load", {})
        load_parsed = _json_body(load_body)
        load_ok = (
            load_code == 200
            and isinstance(load_parsed, dict)
            and load_parsed.get("status") == "loaded"
            and load_parsed.get("loaded") is True
            and load_parsed.get("model") == "unknown"
        )
        case.check("load_idempotent", load_ok, f"status={load_code}, body={short(_api_clean(ctx, load_parsed))}")
        routes["load"] = _api_clean(ctx, load_parsed)

        mismatch_code, _, mismatch_body = http_request(
            "POST", base + "/v1/models/load", {"model": "other-model"}
        )
        mismatch_parsed = _json_body(mismatch_body)
        mismatch_ok = (
            mismatch_code == 404
            and isinstance(mismatch_parsed, dict)
            and mismatch_parsed.get("error", {}).get("type") == "invalid_request_error"
            and mismatch_parsed.get("error", {}).get("code") == "model_not_found"
            and mismatch_parsed.get("error", {}).get("message") == "model not found: other-model"
        )
        case.check("load_wrong_model_404", mismatch_ok, f"status={mismatch_code}, body={short(_api_clean(ctx, mismatch_parsed))}")
        routes["load_mismatch"] = _api_clean(ctx, mismatch_parsed)

        chat_code, _, chat_body = http_request(
            "POST",
            base + "/v1/chat/completions",
            {
                "model": "unknown",
                "messages": [{"role": "user", "content": "hello"}],
            },
            timeout=10.0,
        )
        chat_parsed = _json_body(chat_body)
        chat_choice = (
            chat_parsed.get("choices", [{}])[0]
            if isinstance(chat_parsed, dict) and chat_parsed.get("choices")
            else {}
        )
        chat_ok = (
            chat_code == 200
            and isinstance(chat_parsed, dict)
            and chat_parsed.get("object") == "chat.completion"
            and chat_parsed.get("model") == "unknown"
            and chat_choice.get("finish_reason") == "stop"
            and chat_choice.get("message", {}).get("role") == "assistant"
            and chat_choice.get("message", {}).get("content") == "hello"
        )
        case.check("attached_engine_chat", chat_ok, f"status={chat_code}, body={short(_api_clean(ctx, chat_parsed))}")
        routes["chat"] = {
            "status": chat_code,
            "object": chat_parsed.get("object") if isinstance(chat_parsed, dict) else None,
            "model": chat_parsed.get("model") if isinstance(chat_parsed, dict) else None,
            "content": chat_choice.get("message", {}).get("content"),
            "finish_reason": chat_choice.get("finish_reason"),
        }

        tool_chat_code, _, tool_chat_body = http_request(
            "POST",
            base + "/v1/chat/completions",
            {
                "model": "unknown",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "description": "fixture tool",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                "tool_choice": "auto",
            },
            timeout=10.0,
        )
        tool_chat_parsed = _json_body(tool_chat_body)
        tool_choice = (
            tool_chat_parsed.get("choices", [{}])[0]
            if isinstance(tool_chat_parsed, dict) and tool_chat_parsed.get("choices")
            else {}
        )
        tool_chat_ok = (
            tool_chat_code == 200
            and isinstance(tool_chat_parsed, dict)
            and tool_choice.get("message", {}).get("content") == "hello"
            and "tool_calls" not in tool_choice.get("message", {})
        )
        case.check(
            "chat_accepts_declared_tools_without_execution",
            tool_chat_ok,
            f"status={tool_chat_code}, body={short(_api_clean(ctx, tool_chat_parsed))}",
        )
        routes["chat_with_tools"] = {
            "status": tool_chat_code,
            "content": tool_choice.get("message", {}).get("content"),
            "tool_calls_returned": "tool_calls" in tool_choice.get("message", {}),
        }

        anthropic_code, _, anthropic_body = http_request(
            "POST",
            base + "/v1/messages",
            {
                "model": "unknown",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [
                    {
                        "name": "lookup",
                        "description": "fixture tool",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                ],
            },
            headers={"anthropic-version": "2023-06-01"},
            timeout=10.0,
        )
        anthropic_parsed = _json_body(anthropic_body)
        content_item = (
            anthropic_parsed.get("content", [{}])[0]
            if isinstance(anthropic_parsed, dict) and anthropic_parsed.get("content")
            else {}
        )
        anthropic_ok = (
            anthropic_code == 200
            and isinstance(anthropic_parsed, dict)
            and anthropic_parsed.get("type") == "message"
            and anthropic_parsed.get("role") == "assistant"
            and anthropic_parsed.get("stop_reason") == "end_turn"
            and content_item.get("type") == "text"
            and content_item.get("text") == "hello"
        )
        case.check("anthropic_attached_with_tools_declared", anthropic_ok, f"status={anthropic_code}, body={short(_api_clean(ctx, anthropic_parsed))}")
        routes["anthropic_with_tools"] = {
            "status": anthropic_code,
            "type": anthropic_parsed.get("type") if isinstance(anthropic_parsed, dict) else None,
            "stop_reason": anthropic_parsed.get("stop_reason") if isinstance(anthropic_parsed, dict) else None,
            "text": content_item.get("text"),
        }

        unload_code, _, unload_body = http_request("POST", base + "/v1/models/unload", {})
        unload_parsed = _json_body(unload_body)
        unload_ok = (
            unload_code == 200
            and isinstance(unload_parsed, dict)
            and unload_parsed.get("status") == "unloaded"
            and unload_parsed.get("loaded") is False
        )
        case.check("unload_stops_worker", unload_ok, f"status={unload_code}, body={short(_api_clean(ctx, unload_parsed))}")
        routes["unload"] = _api_clean(ctx, unload_parsed)

        after_code, _, after_body = http_request("GET", base + "/api/engine/status")
        after_parsed = _json_body(after_body)
        after_ok = (
            after_code == 200
            and isinstance(after_parsed, dict)
            and after_parsed.get("loaded") is False
            and after_parsed.get("model") == "unknown"
        )
        case.check("engine_status_after_unload", after_ok, f"status={after_code}, body={short(_api_clean(ctx, after_parsed))}")
        routes["status_after_unload"] = _api_clean(ctx, after_parsed)

        unload2_code, _, unload2_body = http_request("POST", base + "/v1/models/unload")
        unload2_parsed = _json_body(unload2_body)
        unload2_ok = (
            unload2_code == 200
            and isinstance(unload2_parsed, dict)
            and unload2_parsed.get("status") == "unloaded"
            and unload2_parsed.get("loaded") is False
        )
        case.check("unload_idempotent", unload2_ok, f"status={unload2_code}, body={short(_api_clean(ctx, unload2_parsed))}")
        routes["unload_again"] = _api_clean(ctx, unload2_parsed)

        reload_code, _, reload_body = http_request("POST", base + "/v1/models/load", {})
        reload_parsed = _json_body(reload_body)
        reload_ok = (
            reload_code == 409
            and isinstance(reload_parsed, dict)
            and reload_parsed.get("error", {}).get("type") == "model_busy"
        )
        case.check("load_after_unload_409", reload_ok, f"status={reload_code}, body={short(_api_clean(ctx, reload_parsed))}")
        routes["load_after_unload"] = _api_clean(ctx, reload_parsed)
        case.add_raw("routes", routes)
        case.unsupported(
            "tool_execution_surface",
            "Tool parsing/registry is a library surface (`bitinf_serve::tools`) covered by "
            "the bitinf-serve unit tests; the HTTP engine bridge has no tool-call event or "
            "execution handler yet. This case checks that tool declarations are accepted "
            "and that model text is returned unchanged, not that tools execute.",
        )
        case.gap(
            "Reference exposes /v1/load and /v1/unload while this port exposes "
            "/v1/models/load, /v1/models/unload and /v1/engine/status; successful "
            "lifecycle behavior is checked against the port contract with a fake engine, "
            "not a live Reference engine response. Successful tool-call output and execution "
            "remain unported."
        )
    finally:
        stop_process(proc)


def case_api_web_ui(case: Case, ctx: Context) -> None:
    """Static Web UI routes, optional Reference asset tree and served JS syntax."""
    if not ctx.require_reference(case):
        return
    web_dir = None
    if ctx.reference_entry is not None:
        candidate = ctx.reference_entry.parent / "serve" / "web"
        if candidate.is_dir():
            web_dir = candidate
    env_extra = {"BITINF_WEB_DIR": str(web_dir)} if web_dir is not None else None
    proc, base, startup = start_bitinf_server(ctx, extra_args=None, env_extra=env_extra)
    if proc is None:
        case.add_raw("startup_output", ctx.norm.evidence_text(startup)[-2000:])
        case.check("web_server_started", False, "bitinf serve did not become healthy")
        return
    summary: dict[str, Any] = {}
    try:
        root_status, root_headers, root_body = http_request("GET", base + "/")
        root_ok = (
            root_status == 200
            and root_headers.get("content-type", "").startswith("text/html")
            and root_headers.get("cache-control") == "no-cache"
            and "frame-src 'none'" in root_headers.get("content-security-policy", "")
            and "<!doctype html>" in root_body.lower()
        )
        case.check(
            "index_page_and_csp",
            root_ok,
            f"status={root_status}, content-type={root_headers.get('content-type')!r}, "
            f"csp={root_headers.get('content-security-policy')!r}",
        )
        summary["index"] = {
            "status": root_status,
            "content_type": root_headers.get("content-type"),
            "csp": root_headers.get("content-security-policy") == "frame-src 'none'",
        }

        js_status, js_headers, js_body = http_request("GET", base + "/web/app.js")
        js_ok = (
            js_status == 200
            and js_headers.get("content-type", "").startswith("text/javascript")
            and bool(js_body)
        )
        case.check(
            "canonical_app_js",
            js_ok,
            f"status={js_status}, content-type={js_headers.get('content-type')!r}, chars={len(js_body)}",
        )
        css_status, css_headers, css_body = http_request("GET", base + "/web/app.css")
        css_ok = (
            css_status == 200
            and css_headers.get("content-type", "").startswith("text/css")
            and bool(css_body)
        )
        case.check(
            "canonical_app_css",
            css_ok,
            f"status={css_status}, content-type={css_headers.get('content-type')!r}, chars={len(css_body)}",
        )
        summary["assets"] = {
            "app_js_status": js_status,
            "app_js_type": js_headers.get("content-type"),
            "app_css_status": css_status,
            "app_css_type": css_headers.get("content-type"),
        }

        expected_not_found = {"error": {"message": "not found"}}
        for label, path in (
            ("missing_asset_404", "/web/missing.js"),
            ("path_traversal_404", "/web/../Cargo.toml"),
        ):
            status, headers, body = http_request("GET", base + path)
            parsed = _json_body(body)
            ok = (
                status == 404
                and headers.get("content-type", "").startswith("application/json")
                and parsed == expected_not_found
            )
            case.check(
                label,
                ok,
                f"GET {path}: status={status}, body={short(_api_clean(ctx, parsed))}",
            )
            summary[label] = {"status": status, "body": parsed}

        node = shutil.which("node")
        if node:
            js_file = ctx.fixture_root / "web-ui-smoke" / "app.js"
            js_file.parent.mkdir(parents=True, exist_ok=True)
            js_file.write_text(js_body, encoding="utf-8")
            node_result = run_process(
                [node, "--check", str(js_file)],
                cwd=ctx.fixture_root,
                env=ctx.env,
                timeout=30.0,
            )
            node_ok = node_result["exit_code"] == 0
            case.check(
                "served_js_parses_with_node",
                node_ok,
                f"node --check exit={node_result['exit_code']}, stderr={short(node_result['stderr'].strip())}",
            )
            summary["node_check"] = {"exit": node_result["exit_code"]}
        else:
            case.unsupported(
                "served_js_parses_with_node",
                "node is not on PATH; CI installs Node and runs this syntax check",
            )
            summary["node_check"] = {"skipped": True}

        if web_dir is not None:
            asset_checks = [
                ("reference_tokens_css", "/web/tokens.css", "text/css", "no-cache"),
                ("reference_locale_json", "/web/locales/en.json", "application/json", "no-cache"),
                (
                    "reference_font_woff2",
                    "/fonts/outfit-latin-wght.woff2",
                    "font/woff2",
                    "max-age=86400",
                ),
            ]
            for label, path, expected_type, expected_cache in asset_checks:
                status, headers, body = http_request("GET", base + path)
                ok = (
                    status == 200
                    and headers.get("content-type", "").startswith(expected_type)
                    and headers.get("cache-control") == expected_cache
                    and len(body) > 0
                )
                case.check(
                    label,
                    ok,
                    f"GET {path}: status={status}, type={headers.get('content-type')!r}, "
                    f"cache={headers.get('cache-control')!r}, bytes={len(body)}",
                )
                summary[label] = {
                    "status": status,
                    "content_type": headers.get("content-type"),
                    "cache_control": headers.get("cache-control"),
                    "bytes": len(body),
                }
        else:
            case.unsupported(
                "reference_web_asset_tree",
                "Reference's terminal/serve/web tree is not available beside the selected "
                "reference entry; only BitInf's embedded Web UI scaffold is checked",
            )
            summary["reference_web_assets"] = {"available": False}
        case.add_raw("web_ui", summary)
        case.gap(
            "The full browser UI is a static asset smoke: headers, whitelisted asset "
            "routes, traversal refusal and JS syntax are checked; browser rendering, "
            "live API interaction and unimplemented Reference views are not exercised."
        )
    finally:
        stop_process(proc)


def case_host_api(case: Case, ctx: Context) -> None:
    """Desktop host JSON API plus the optional bitinf-serve bridge."""
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "host-api"
    data_dir = root / "data"
    models_dir = root / "models"
    for directory in (data_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)
    library = root / "runtime-library.json"
    library.write_text(
        json.dumps(
            [
                {
                    "id": "test-q4",
                    "family": "Test family",
                    "name": "Test Model",
                    "quant": "Q4_K_M",
                    "label": None,
                    "diskGb": 8.0,
                    "contextMax": 131072.0,
                    "kvKbPerToken": 24.0,
                    "experts": 0.0,
                    "installedAt": "2026-12-21T00:00:00.000Z",
                    "state": "installed",
                }
            ],
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    proc: subprocess.Popen[str] | None = None
    host_base = serve_base = ""
    startup = ""
    for attempt in range(1, 4):
        host_port = free_port()
        serve_port = free_port()
        host_base = f"http://127.0.0.1:{host_port}"
        serve_base = f"http://127.0.0.1:{serve_port}"
        proc = subprocess.Popen(
            [
                str(ctx.bitinf),
                "host",
                "--host",
                "127.0.0.1",
                "--port",
                str(host_port),
                "--data-dir",
                str(data_dir),
                "--models-dir",
                str(models_dir),
                "--serve-port",
                str(serve_port),
                "--library",
                str(library),
            ],
            cwd=str(ctx.fixture_root),
            env=ctx.env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if wait_for_health(proc, host_base, max(ctx.timeout, 20.0)):
            break
        startup = stop_process(proc)
        proc = None
        lowered = startup.lower()
        bind_conflict = any(
            marker in lowered
            for marker in (
                "address already in use",
                "could not bind",
                "os error 98",
                "os error 10048",
                "winerror 10048",
            )
        )
        if attempt < 3 and bind_conflict:
            continue
        break
    if proc is None:
        case.add_raw("startup_output", ctx.norm.evidence_text(startup)[-2000:])
        case.check("host_started", False, "bitinf host did not become healthy")
        return
    summary: dict[str, Any] = {}
    try:

        def request_json(
            method: str, base: str, path: str, body: Any = None, timeout: float = 10.0
        ) -> tuple[int, Any, str]:
            status, _headers, raw = http_request(
                method, base + path, body, timeout=timeout
            )
            return status, _json_body(raw), raw

        health_code, health, _ = request_json("GET", host_base, "/health")
        api_health_code, api_health, _ = request_json("GET", host_base, "/api/health")
        health_ok = (
            health_code == 200
            and api_health_code == 200
            and isinstance(health, dict)
            and health == api_health
            and health.get("status") == "ok"
            and health.get("service") == "bitinf-host"
            and isinstance(health.get("version"), str)
            and bool(health.get("version"))
        )
        case.check("host_health_routes", health_ok, f"/health={health_code}, /api/health={api_health_code}, body={short(_api_clean(ctx, health))}")
        summary["health"] = {"status": health_code, "service": health.get("service") if isinstance(health, dict) else None}

        setup_code, setup, _ = request_json("GET", host_base, "/api/setup")
        app_info = setup.get("app", {}) if isinstance(setup, dict) else {}
        same_setup_paths = False
        try:
            same_setup_paths = (
                Path(str(app_info.get("dataDir", ""))).resolve() == data_dir.resolve()
                and Path(str(app_info.get("modelsDir", ""))).resolve() == models_dir.resolve()
            )
        except OSError:
            same_setup_paths = False
        setup_ok = (
            setup_code == 200
            and isinstance(setup, dict)
            and setup.get("complete") is False
            and setup.get("step") == 1
            and setup.get("flowVersion") == 2
            and same_setup_paths
        )
        case.check("setup_view_isolated", setup_ok, f"status={setup_code}, body={short(_api_clean(ctx, setup))}")
        summary["setup"] = {"status": setup_code, "paths_match": same_setup_paths}

        providers_code, providers, _ = request_json("GET", host_base, "/api/providers")
        provider_rows = providers.get("providers", []) if isinstance(providers, dict) else []
        providers_ok = (
            providers_code == 200
            and isinstance(provider_rows, list)
            and len(provider_rows) >= 20
            and provider_rows[0].get("id") == "openai"
        )
        case.check("provider_catalog", providers_ok, f"status={providers_code}, providers={len(provider_rows)}")
        summary["providers"] = {"status": providers_code, "count": len(provider_rows)}

        secret = "sk-host-parity-secret"
        state_post_code, state_post, state_post_raw = request_json(
            "POST",
            host_base,
            "/api/state",
            {"serving": {"otherDevices": True, "apiKey": secret}},
        )
        state_get_code, state_get, _ = request_json("GET", host_base, "/api/state")
        state_post_ok = (
            state_post_code == 200
            and state_get_code == 200
            and isinstance(state_post, dict)
            and state_post == state_get
            and state_post.get("serving", {}).get("otherDevices") is True
            and state_post.get("serving", {}).get("apiKey") == "••••••••"
            and secret not in state_post_raw
            and secret not in json.dumps(state_get)
        )
        case.check("state_round_trip_redacts_secret", state_post_ok, f"post={state_post_code}, get={state_get_code}, body={short(_api_clean(ctx, state_post))}")
        summary["state"] = {"post": state_post_code, "get": state_get_code, "secret_redacted": secret not in state_post_raw}

        route_paths = [
            "/api/providers",
            "/api/model-providers",
            "/api/local-models",
            "/api/chats",
            "/api/runtime",
            "/api/models",
            "/api/engine",
            "/api/serving",
            "/api/monitor",
            "/api/image-models",
            "/api/agent/context-optimizer",
            "/api/agent/helper-limit",
            "/api/agent/compaction",
            "/api/updates/check",
        ]
        route_statuses: dict[str, int] = {}
        route_failures: list[str] = []
        for path in route_paths:
            status, parsed, raw = request_json("GET", host_base, path)
            route_statuses[path] = status
            if status != 200 or not isinstance(parsed, dict):
                route_failures.append(f"{path}: status={status}, body={short(raw)}")
        case.check(
            "host_get_route_matrix",
            not route_failures,
            summarize(route_failures)
            if route_failures
            else f"{len(route_paths)} GET routes return 200 JSON objects",
        )
        summary["get_routes"] = route_statuses

        import_code, imported, _ = request_json(
            "POST",
            host_base,
            "/api/chats/import",
            {"sessions": [{"id": "chat-a", "title": "T", "messages": []}]},
        )
        chats_code, chats, _ = request_json("GET", host_base, "/api/chats")
        chat_code, chat, _ = request_json("GET", host_base, "/api/chats/chat-a")
        chat_rows = chats.get("chats", []) if isinstance(chats, dict) else []
        chat_ok = (
            import_code == 200
            and isinstance(imported, dict)
            and imported.get("imported") == ["chat-a"]
            and chats_code == 200
            and any(row.get("id") == "chat-a" for row in chat_rows if isinstance(row, dict))
            and chat_code == 200
            and isinstance(chat, dict)
            and chat.get("session", {}).get("title") == "T"
        )
        case.check("chat_import_list_read", chat_ok, f"import={import_code}, list={chats_code}, get={chat_code}")
        summary["chats"] = {"import": import_code, "list": chats_code, "get": chat_code}

        plan_body = {
            "variantId": "test-q4",
            "gpuIds": [],
            "config": {
                "beginner": {"contextLength": "32k"},
                "expert": [{"id": "gpu.layers", "value": "Automatic"}],
                "extra": None,
            },
        }
        plan_code, plan, _ = request_json(
            "POST", host_base, "/api/runtime/plan", plan_body
        )
        load_code, loaded, _ = request_json(
            "POST", host_base, "/api/runtime/load", plan_body
        )
        instance_id = (
            loaded.get("instance", {}).get("id")
            if isinstance(loaded, dict)
            else None
        )
        runtime_load_ok = (
            plan_code == 200
            and isinstance(plan, dict)
            and plan.get("allowed") is True
            and load_code == 200
            and isinstance(loaded, dict)
            and loaded.get("instance", {}).get("variantId") == "test-q4"
            and loaded.get("instance", {}).get("status") == "ready"
            and isinstance(instance_id, str)
            and bool(instance_id)
        )
        case.check("runtime_plan_and_load", runtime_load_ok, f"plan={plan_code}, load={load_code}, body={short(_api_clean(ctx, loaded))}")

        runtime_ok = False
        default_ok = False
        unload_runtime_ok = False
        model_catalog_ok = False
        missing_model_ok = False
        if isinstance(instance_id, str):
            runtime_code, runtime, _ = request_json("GET", host_base, "/api/runtime")
            runtime_ok = (
                runtime_code == 200
                and isinstance(runtime, dict)
                and runtime.get("defaultId") == instance_id
                and len(runtime.get("instances", [])) == 1
            )
            default_code, default_state, _ = request_json(
                "POST", host_base, f"/api/runtime/{instance_id}/default"
            )
            default_ok = (
                default_code == 200
                and isinstance(default_state, dict)
                and default_state.get("defaultId") == instance_id
            )
            catalog_code, catalog, _ = request_json("GET", host_base, "/api/models")
            variants = catalog.get("variants", []) if isinstance(catalog, dict) else []
            model_catalog_ok = (
                catalog_code == 200
                and catalog.get("loaded") == "test-q4"
                and any(
                    row.get("id") == "test-q4" and row.get("state") == "loaded"
                    for row in variants
                    if isinstance(row, dict)
                )
            )
            unload_code, unloaded, _ = request_json(
                "POST", host_base, f"/api/runtime/{instance_id}/unload"
            )
            unload_runtime_ok = (
                unload_code == 200
                and isinstance(unloaded, dict)
                and unloaded.get("instances") == []
                and unloaded.get("defaultId") is None
            )
            catalog_code, catalog_after, _ = request_json(
                "GET", host_base, "/api/models"
            )
            model_loaded_ok = (
                catalog_code == 200
                and isinstance(catalog_after, dict)
                and catalog_after.get("loaded") is None
            )
            case.check(
                "runtime_default_and_unload",
                runtime_ok and default_ok and unload_runtime_ok and model_loaded_ok,
                f"runtime={runtime_ok}, default={default_ok}, unload={unload_runtime_ok}, "
                f"catalog_after_unload={model_loaded_ok}",
            )
            case.check("models_catalog_loaded_state", model_catalog_ok, f"status={catalog_code}, body={short(_api_clean(ctx, catalog))}")

        load_model_code, model_loaded, _ = request_json(
            "POST", host_base, "/api/models/test-q4/load"
        )
        unload_models_code, models_unloaded, _ = request_json(
            "POST", host_base, "/api/models/unload"
        )
        missing_code, missing_body, _ = request_json(
            "POST", host_base, "/api/models/missing/load"
        )
        missing_model_ok = (
            load_model_code == 200
            and isinstance(model_loaded, dict)
            and model_loaded.get("loaded") == "test-q4"
            and unload_models_code == 200
            and isinstance(models_unloaded, dict)
            and models_unloaded.get("loaded") is None
            and missing_code == 400
            and isinstance(missing_body, dict)
            and missing_body.get("error", {}).get("code") == "validation"
        )
        case.check("model_load_unload_and_missing", missing_model_ok, f"load={load_model_code}, unload={unload_models_code}, missing={missing_code}, body={short(_api_clean(ctx, missing_body))}")

        # Reload once so the serve bridge is checked with a loaded library model.
        request_json("POST", host_base, "/api/models/test-q4/load")
        serve_health_code, serve_health, _ = request_json("GET", serve_base, "/health")
        serve_models_code, serve_models, _ = request_json("GET", serve_base, "/v1/models")
        serve_status_code, serve_status, _ = request_json("GET", serve_base, "/v1/status")
        serve_data = (
            serve_models.get("data", []) if isinstance(serve_models, dict) else []
        )
        serve_ok = (
            serve_health_code == 200
            and isinstance(serve_health, dict)
            and serve_health.get("status") == "ok"
            and serve_health.get("service") == "bitinf"
            and serve_health.get("model") == "test-q4"
            and serve_models_code == 200
            and any(row.get("id") == "test-q4" for row in serve_data if isinstance(row, dict))
            and serve_status_code == 200
            and isinstance(serve_status, dict)
            and serve_status.get("service") == "bitinf"
        )
        case.check("host_serve_bridge_routes", serve_ok, f"health={serve_health_code}, models={serve_models_code}, status={serve_status_code}, body={short(_api_clean(ctx, serve_health))}")
        summary["serve_bridge"] = {
            "health": serve_health_code,
            "models": serve_models_code,
            "status": serve_status_code,
            "model_count": len(serve_data),
        }
        summary["runtime"] = {
            "plan": plan_code,
            "load": load_code,
            "model_catalog": model_catalog_ok,
            "runtime": runtime_ok,
            "default": default_ok,
            "unload": unload_runtime_ok,
            "model_load_unload": missing_model_ok,
        }
        case.add_raw("host_api", summary)
        case.unsupported(
            "reference_desktop_host_parity",
            "Reference's desktop host API is owned by the Node app, not the Python CLI "
            "baseline used by this harness. This case checks the Rust host's documented "
            "JSON route contract and simulated runtime lifecycle; it does not start the "
            "Node host or compare browser UI state.",
        )
        case.gap(
            "The host runtime is simulated and the serve bridge is a startup snapshot; "
            "a model loaded/unloaded after host startup is visible on /api/* but the "
            "bridged /v1/models view remains the snapshot. No real model or provider "
            "network call is exercised."
        )
    finally:
        stop_process(proc)



def _start_diff_pair(
    case: Case, ctx: Context
) -> tuple[
    subprocess.Popen[str] | None,
    subprocess.Popen[str] | None,
    str,
    str,
]:
    """Start the Reference mock reference server and BitInf's local tiny model."""
    if ctx.server_python is None:
        case.unsupported(
            "reference_server_python",
            ctx.server_python_reason
            or "no interpreter with Reference server packages was found",
        )
        return None, None, "", ""
    reference, reference_base, reference_output = start_reference_reference_server(ctx)
    if reference is None:
        case.unsupported(
            "reference_reference_server_start",
            "Reference mock server did not become healthy: "
            + ctx.norm.evidence_text(reference_output)[-1600:],
        )
        return None, None, "", ""
    bitinf, bitinf_base, bitinf_output = start_bitinf_model_server(ctx)
    if bitinf is None:
        stop_process(reference)
        case.check(
            "bitinf_local_server_started",
            False,
            "BitInf local model server did not become healthy: "
            + ctx.norm.evidence_text(bitinf_output)[-1600:],
        )
        return None, None, "", ""
    return bitinf, reference, bitinf_base, reference_base


def case_api_diff_telemetry(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    summaries: dict[str, Any] = {}
    try:
        health_failures: list[str] = []
        health_values: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, headers, body = http_request("GET", base + "/health")
            parsed = _json_body(body)
            health_values[label] = parsed
            summaries.setdefault("health", {})[label] = {
                "status": status,
                "keys": sorted(parsed) if isinstance(parsed, dict) else [],
                "status_value": parsed.get("status") if isinstance(parsed, dict) else None,
                "service": parsed.get("service") if isinstance(parsed, dict) else None,
                "model": parsed.get("model") if isinstance(parsed, dict) else None,
                "loaded": parsed.get("loaded") if isinstance(parsed, dict) else None,
            }
            if status != 200:
                health_failures.append(f"{label}: HTTP {status}")
            elif not isinstance(parsed, dict):
                health_failures.append(f"{label}: body is not a JSON object")
            else:
                if parsed.get("status") != "ok":
                    health_failures.append(f"{label}: status != ok")
                if not isinstance(parsed.get("service"), str) or not parsed["service"]:
                    health_failures.append(f"{label}: service missing/not a string")
                if not isinstance(parsed.get("model"), str) or not parsed["model"]:
                    health_failures.append(f"{label}: model missing/not a string")
        case.check(
            "health_common_contract",
            not health_failures,
            summarize(health_failures)
            if health_failures
            else "both 200 JSON status=ok with non-empty service and model",
        )

        status_failures: list[str] = []
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, headers, body = http_request("GET", base + "/v1/status")
            parsed = _json_body(body)
            summaries.setdefault("v1_status", {})[label] = {
                "status": status,
                "keys": sorted(parsed) if isinstance(parsed, dict) else [],
                "service": parsed.get("service") if isinstance(parsed, dict) else None,
                "model": parsed.get("model") if isinstance(parsed, dict) else None,
                "loaded": parsed.get("loaded") if isinstance(parsed, dict) else None,
            }
            if status != 200 or not isinstance(parsed, dict):
                status_failures.append(f"{label}: HTTP {status}, object={isinstance(parsed, dict)}")
                continue
            for key in ("service", "model", "started", "uptime_s"):
                if key not in parsed:
                    status_failures.append(f"{label}: missing {key}")
            if not isinstance(parsed.get("service"), str) or not parsed["service"]:
                status_failures.append(f"{label}: service missing/not a string")
            if not isinstance(parsed.get("model"), str) or not parsed["model"]:
                status_failures.append(f"{label}: model missing/not a string")
            for key in ("started", "uptime_s"):
                value = parsed.get(key)
                if not isinstance(value, int) or isinstance(value, bool):
                    status_failures.append(f"{label}: {key} is not an integer")
        case.check(
            "status_common_contract",
            not status_failures,
            summarize(status_failures)
            if status_failures
            else "both 200 JSON with service/model strings and integer started/uptime_s",
        )

        models_failures: list[str] = []
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, headers, body = http_request("GET", base + "/v1/models")
            parsed = _json_body(body)
            data = parsed.get("data") if isinstance(parsed, dict) else None
            first = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else None
            summaries.setdefault("v1_models", {})[label] = {
                "status": status,
                "object": parsed.get("object") if isinstance(parsed, dict) else None,
                "data_count": len(data) if isinstance(data, list) else None,
                "first_keys": sorted(first) if first else [],
                "first_id": first.get("id") if first else None,
                "first_owned_by": first.get("owned_by") if first else None,
            }
            if status != 200 or not isinstance(parsed, dict):
                models_failures.append(f"{label}: HTTP {status}, object={isinstance(parsed, dict)}")
                continue
            if parsed.get("object") != "list":
                models_failures.append(f"{label}: object != list")
            if not isinstance(data, list) or not data or first is None:
                models_failures.append(f"{label}: data is not a non-empty object list")
                continue
            if first.get("object") != "model":
                models_failures.append(f"{label}: data[0].object != model")
            if not isinstance(first.get("id"), str) or not first["id"]:
                models_failures.append(f"{label}: data[0].id missing/not a string")
            if not isinstance(first.get("owned_by"), str) or not first["owned_by"]:
                models_failures.append(f"{label}: data[0].owned_by missing/not a string")
            if not isinstance(first.get("created"), int) or isinstance(first.get("created"), bool):
                models_failures.append(f"{label}: data[0].created is not an integer")
        case.check(
            "models_common_contract",
            not models_failures,
            summarize(models_failures)
            if models_failures
            else "both 200 object=list with an OpenAI-style model entry",
        )
        case.add_raw("routes", summaries)
        reference_health_keys = set(
            summaries["health"]["reference"]["keys"]
        ) - set(summaries["health"]["bitinf"]["keys"])
        bitinf_health_keys = set(
            summaries["health"]["bitinf"]["keys"]
        ) - set(summaries["health"]["reference"]["keys"])
        case.gap(
            "health fields: Reference-only "
            + (", ".join(sorted(reference_health_keys)) or "none")
            + "; BitInf-only "
            + (", ".join(sorted(bitinf_health_keys)) or "none")
        )
        reference_status_keys = set(
            summaries["v1_status"]["reference"]["keys"]
        ) - set(summaries["v1_status"]["bitinf"]["keys"])
        bitinf_status_keys = set(
            summaries["v1_status"]["bitinf"]["keys"]
        ) - set(summaries["v1_status"]["reference"]["keys"])
        case.gap(
            "v1/status fields: Reference-only "
            + (", ".join(sorted(reference_status_keys)) or "none")
            + "; BitInf-only "
            + (", ".join(sorted(bitinf_status_keys)) or "none")
        )
        case.gap(
            "Model identity differs by design: the mock reference serves "
            f"{summaries['v1_models']['reference']['first_id']!r}, BitInf's tiny local "
            f"model serves {summaries['v1_models']['bitinf']['first_id']!r}; "
            "Reference's model entry has enriched status/limit/meta/architecture fields "
            "that the tiny scaffold entry does not carry."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_api_diff_chat(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    try:
        def model_for(base: str) -> str:
            status, headers, body = http_request("GET", base + "/health")
            parsed = _json_body(body)
            if isinstance(parsed, dict) and isinstance(parsed.get("model"), str) and parsed["model"]:
                return parsed["model"]
            return "unknown"

        def chat_issues(status: int, headers: dict[str, str], value: Any) -> list[str]:
            issues: list[str] = []
            if status != 200:
                issues.append(f"HTTP {status}")
            if "application/json" not in headers.get("content-type", ""):
                issues.append(f"content-type={headers.get('content-type')!r}")
            if not isinstance(value, dict):
                return issues + ["body is not a JSON object"]
            if value.get("object") != "chat.completion":
                issues.append("object != chat.completion")
            if not isinstance(value.get("id"), str) or not value["id"].startswith("chatcmpl-"):
                issues.append("id missing/not chatcmpl-*")
            if not isinstance(value.get("created"), int) or isinstance(value.get("created"), bool):
                issues.append("created is not an integer")
            if not isinstance(value.get("model"), str) or not value["model"]:
                issues.append("model missing/not a string")
            choices = value.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                issues.append("choices is not a non-empty object list")
            else:
                choice = choices[0]
                if choice.get("index") != 0:
                    issues.append("choices[0].index != 0")
                message = choice.get("message")
                if not isinstance(message, dict):
                    issues.append("choices[0].message is not an object")
                else:
                    if message.get("role") != "assistant":
                        issues.append("message.role != assistant")
                    if not isinstance(message.get("content"), str):
                        issues.append("message.content is not a string")
                finish = choice.get("finish_reason")
                if not isinstance(finish, str) or not finish:
                    issues.append("finish_reason missing/not a string")
            usage = value.get("usage")
            if not isinstance(usage, dict):
                issues.append("usage is not an object")
            else:
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    number = usage.get(key)
                    if not isinstance(number, int) or isinstance(number, bool):
                        issues.append(f"usage.{key} is not an integer")
            return issues

        results: dict[str, Any] = {}
        issues: list[str] = []
        finish_reasons: dict[str, Any] = {}
        completion_tokens: dict[str, Any] = {}
        usage_parts: dict[str, tuple[Any, Any, Any]] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            request_body = {
                "model": model_for(base),
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": False,
            }
            status, headers, body = http_request(
                "POST", base + "/v1/chat/completions", request_body
            )
            parsed = _json_body(body)
            current = chat_issues(status, headers, parsed)
            issues.extend(f"{label}: {item}" for item in current)
            choice = (
                parsed.get("choices", [{}])[0]
                if isinstance(parsed, dict)
                and isinstance(parsed.get("choices"), list)
                and parsed.get("choices")
                and isinstance(parsed["choices"][0], dict)
                else {}
            )
            usage = parsed.get("usage", {}) if isinstance(parsed, dict) else {}
            finish_reasons[label] = choice.get("finish_reason")
            completion_tokens[label] = usage.get("completion_tokens")
            usage_parts[label] = (
                usage.get("prompt_tokens"),
                usage.get("completion_tokens"),
                usage.get("total_tokens"),
            )
            results[label] = {
                "status": status,
                "object": parsed.get("object") if isinstance(parsed, dict) else None,
                "model": parsed.get("model") if isinstance(parsed, dict) else None,
                "choices": len(parsed.get("choices", []))
                if isinstance(parsed, dict) and isinstance(parsed.get("choices"), list)
                else None,
                "message": choice.get("message") if isinstance(choice, dict) else None,
                "finish_reason": choice.get("finish_reason"),
                "usage_keys": sorted(usage) if isinstance(usage, dict) else [],
                "issues": current,
            }
        case.check(
            "chat_completion_contract",
            not issues,
            summarize(issues)
            if issues
            else "both return 200 chat.completion with assistant message, usage ints and finish_reason",
        )
        case.check(
            "chat_finish_reason_matches",
            finish_reasons.get("reference") == finish_reasons.get("bitinf")
            and isinstance(finish_reasons.get("reference"), str),
            f"Reference={finish_reasons.get('reference')!r}, BitInf={finish_reasons.get('bitinf')!r}",
        )
        case.check(
            "chat_completion_tokens_match",
            completion_tokens.get("reference") == completion_tokens.get("bitinf") == 8,
            f"Reference={completion_tokens.get('reference')!r}, BitInf={completion_tokens.get('bitinf')!r}",
        )
        case.check(
            "chat_finish_reason_allowed",
            all(value in ("stop", "length") for value in finish_reasons.values()),
            f"finish reasons: {finish_reasons}",
        )
        usage_ok = True
        usage_details = []
        for label, parts in usage_parts.items():
            prompt, completion, total = parts
            consistent = (
                isinstance(prompt, int)
                and not isinstance(prompt, bool)
                and isinstance(completion, int)
                and not isinstance(completion, bool)
                and isinstance(total, int)
                and not isinstance(total, bool)
                and total == prompt + completion
            )
            usage_details.append(f"{label}={parts!r} consistent={consistent}")
            usage_ok = usage_ok and consistent
        case.check(
            "chat_usage_total_matches_parts",
            usage_ok and set(usage_parts) == {"reference", "bitinf"},
            "; ".join(usage_details),
        )
        case.add_raw("chat_completion", results)
        case.gap(
            "Response text, model identity, prompt-token counts and reasoning fields "
            "differ because the reference runs Reference's mock engine and BitInf runs its "
            "tiny local GGUF model; structure, finish reason and completion-token count "
            "are compared instead."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_api_diff_chat_sse(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    try:
        def model_for(base: str) -> str:
            status, headers, body = http_request("GET", base + "/health")
            parsed = _json_body(body)
            if isinstance(parsed, dict) and isinstance(parsed.get("model"), str) and parsed["model"]:
                return parsed["model"]
            return "unknown"

        def sse_issues(
            status: int, headers: dict[str, str], text: str
        ) -> tuple[list[str], list[Any], bool, int]:
            issues: list[str] = []
            if status != 200:
                issues.append(f"HTTP {status}")
            if not headers.get("content-type", "").startswith("text/event-stream"):
                issues.append(f"content-type={headers.get('content-type')!r}")
            chunks, done, invalid = parse_sse_data(text)
            if invalid:
                issues.append(f"{invalid} invalid JSON data events")
            if not done:
                issues.append("missing data: [DONE]")
            if not chunks:
                issues.append("no chat.completion.chunk events")
            for index, chunk in enumerate(chunks):
                if not isinstance(chunk, dict):
                    issues.append(f"chunk[{index}] is not an object")
                    continue
                if chunk.get("object") != "chat.completion.chunk":
                    issues.append(f"chunk[{index}].object != chat.completion.chunk")
                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    issues.append(f"chunk[{index}].choices is not a non-empty object list")
                    continue
                if not isinstance(choices[0].get("index"), int):
                    issues.append(f"chunk[{index}].choices[0].index is not an integer")
                if not isinstance(choices[0].get("delta"), dict):
                    issues.append(f"chunk[{index}].choices[0].delta is not an object")
            has_role = any(
                isinstance(chunk, dict)
                and isinstance(chunk.get("choices"), list)
                and chunk["choices"]
                and isinstance(chunk["choices"][0], dict)
                and isinstance(chunk["choices"][0].get("delta"), dict)
                and chunk["choices"][0]["delta"].get("role") == "assistant"
                for chunk in chunks
            )
            if not has_role:
                issues.append("no chunk carries delta.role=assistant")
            if chunks:
                last = chunks[-1]
                finish = None
                if isinstance(last, dict) and isinstance(last.get("choices"), list) and last["choices"]:
                    choice = last["choices"][0]
                    if isinstance(choice, dict):
                        finish = choice.get("finish_reason")
                if not isinstance(finish, str) or not finish:
                    issues.append("last chunk has no string finish_reason")
            return issues, chunks, done, invalid

        results: dict[str, Any] = {}
        issues: list[str] = []
        finish_reasons: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            request_body = {
                "model": model_for(base),
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 8,
                "stream": True,
            }
            status, headers, text = http_request(
                "POST", base + "/v1/chat/completions", request_body, timeout=30.0
            )
            current, chunks, done, invalid = sse_issues(status, headers, text)
            issues.extend(f"{label}: {item}" for item in current)
            last_finish = None
            if chunks and isinstance(chunks[-1], dict):
                choices = chunks[-1].get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    last_finish = choices[0].get("finish_reason")
            finish_reasons[label] = last_finish
            results[label] = {
                "status": status,
                "content_type": headers.get("content-type"),
                "chunk_count": len(chunks),
                "done": done,
                "invalid_json_events": invalid,
                "objects": sorted(
                    {
                        chunk.get("object")
                        for chunk in chunks
                        if isinstance(chunk, dict)
                    }
                ),
                "last_finish_reason": last_finish,
                "issues": current,
            }
        case.check(
            "chat_sse_contract",
            not issues,
            summarize(issues)
            if issues
            else "both stream 200 text/event-stream chunks ending in finish_reason + [DONE]",
        )
        case.check(
            "chat_sse_finish_reason_matches",
            finish_reasons.get("reference") == finish_reasons.get("bitinf")
            and isinstance(finish_reasons.get("reference"), str),
            f"Reference={finish_reasons.get('reference')!r}, BitInf={finish_reasons.get('bitinf')!r}",
        )
        case.add_raw("chat_sse", results)
        case.gap(
            "Streamed text/reasoning deltas and chunk counts differ by engine; chunk "
            "structure, role delta, final finish_reason and the [DONE] marker are compared."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_api_diff_dialect_errors(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    try:
        raw_invalid = "{not json"
        messages_failures: list[str] = []
        responses_failures: list[str] = []
        evidence: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, headers, body = http_request(
                "POST", base + "/v1/messages", raw_invalid
            )
            parsed = _json_body(body)
            error = parsed.get("error") if isinstance(parsed, dict) else None
            issues: list[str] = []
            if status != 400:
                issues.append(f"HTTP {status}")
            if not isinstance(parsed, dict):
                issues.append("body is not a JSON object")
            else:
                if parsed.get("type") != "error":
                    issues.append("top-level type != error")
                if not isinstance(parsed.get("request_id"), str) or not parsed["request_id"].startswith("req_"):
                    issues.append("request_id missing/not req_*")
                if not isinstance(error, dict):
                    issues.append("error is not an object")
                else:
                    if error.get("type") != "invalid_request_error":
                        issues.append(f"error.type={error.get('type')!r}")
                    if not isinstance(error.get("message"), str) or not error["message"]:
                        issues.append("error.message missing/not a string")
            if not headers.get("request-id"):
                issues.append("request-id response header missing")
            messages_failures.extend(f"{label}: {item}" for item in issues)
            evidence.setdefault("messages", {})[label] = {
                "status": status,
                "request_id_header": bool(headers.get("request-id")),
                "body": _api_clean(ctx, parsed),
                "issues": issues,
            }

            status, headers, body = http_request(
                "POST", base + "/v1/responses", raw_invalid
            )
            parsed = _json_body(body)
            error = parsed.get("error") if isinstance(parsed, dict) else None
            issues = []
            if status != 400:
                issues.append(f"HTTP {status}")
            if not isinstance(parsed, dict):
                issues.append("body is not a JSON object")
            elif not isinstance(error, dict):
                issues.append("error is not an object")
            else:
                if set(error) != {"message", "type", "param", "code"}:
                    issues.append(f"error keys={sorted(error)}")
                if error.get("type") != "invalid_request_error":
                    issues.append(f"error.type={error.get('type')!r}")
                if not isinstance(error.get("message"), str) or not error["message"]:
                    issues.append("error.message missing/not a string")
                if error.get("param") is not None:
                    issues.append(f"error.param={error.get('param')!r}")
                if error.get("code") is not None:
                    issues.append(f"error.code={error.get('code')!r}")
            responses_failures.extend(f"{label}: {item}" for item in issues)
            evidence.setdefault("responses", {})[label] = {
                "status": status,
                "body": _api_clean(ctx, parsed),
                "issues": issues,
            }
        case.check(
            "anthropic_messages_invalid_json_error_contract",
            not messages_failures,
            summarize(messages_failures)
            if messages_failures
            else "both 400 with type=error, request_id body+header, error.type invalid_request_error",
        )
        case.check(
            "responses_invalid_json_error_contract",
            not responses_failures,
            summarize(responses_failures)
            if responses_failures
            else "both 400 with error keys message/type/param/code, param=null, code=null",
        )
        case.add_raw("dialect_errors", evidence)
        case.gap(
            "Parser error message text differs between Python json and serde_json; "
            "status, envelope keys, error type, request_id and header are compared."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_api_diff_lifecycle(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    try:
        steps: dict[str, Any] = {}

        s_status, _, s_body = http_request("GET", reference_base + "/v1/status")
        s_value = _json_body(s_body)
        b_status, _, b_body = http_request("GET", bitinf_base + "/v1/engine/status")
        b_value = _json_body(b_body)
        s_loaded = s_value.get("loaded") if isinstance(s_value, dict) else None
        b_loaded = b_value.get("loaded") if isinstance(b_value, dict) else None
        case.check(
            "initial_loaded_true",
            s_status == 200 and b_status == 200 and s_loaded is True and b_loaded is True,
            f"reference HTTP {s_status} loaded={s_loaded!r}; "
            f"bitinf HTTP {b_status} loaded={b_loaded!r}",
        )
        steps["initial"] = {"reference": s_loaded, "bitinf": b_loaded}

        s_load_status, _, s_load_body = http_request(
            "POST", reference_base + "/v1/load", {}
        )
        s_load_value = _json_body(s_load_body)
        b_load_status, _, b_load_body = http_request(
            "POST", bitinf_base + "/v1/models/load", {}
        )
        b_load_value = _json_body(b_load_body)
        case.check(
            "load_when_loaded_matches",
            s_load_status == 200
            and b_load_status == 200
            and isinstance(s_load_value, dict)
            and isinstance(b_load_value, dict)
            and s_load_value.get("status") == "loaded"
            and b_load_value.get("status") == "loaded"
            and s_load_value.get("loaded") is True
            and b_load_value.get("loaded") is True,
            f"reference HTTP {s_load_status} status="
            f"{s_load_value.get('status') if isinstance(s_load_value, dict) else None!r} "
            f"loaded={s_load_value.get('loaded') if isinstance(s_load_value, dict) else None!r}; "
            f"bitinf HTTP {b_load_status} status="
            f"{b_load_value.get('status') if isinstance(b_load_value, dict) else None!r} "
            f"loaded={b_load_value.get('loaded') if isinstance(b_load_value, dict) else None!r}",
        )
        steps["load_while_loaded"] = {
            "reference": {
                "status": s_load_status,
                "status_field": s_load_value.get("status") if isinstance(s_load_value, dict) else None,
                "loaded": s_load_value.get("loaded") if isinstance(s_load_value, dict) else None,
            },
            "bitinf": {
                "status": b_load_status,
                "status_field": b_load_value.get("status") if isinstance(b_load_value, dict) else None,
                "loaded": b_load_value.get("loaded") if isinstance(b_load_value, dict) else None,
            },
        }

        s_mismatch_status, _, s_mismatch_body = http_request(
            "POST", reference_base + "/v1/load", {"model": "other"}
        )
        s_mismatch_value = _json_body(s_mismatch_body)
        b_mismatch_status, _, b_mismatch_body = http_request(
            "POST", bitinf_base + "/v1/models/load", {"model": "other"}
        )
        b_mismatch_value = _json_body(b_mismatch_body)
        s_mismatch_error = (
            s_mismatch_value.get("error", {})
            if isinstance(s_mismatch_value, dict)
            else {}
        )
        b_mismatch_error = (
            b_mismatch_value.get("error", {})
            if isinstance(b_mismatch_value, dict)
            else {}
        )
        case.check(
            "load_wrong_model_404",
            s_mismatch_status == 404
            and b_mismatch_status == 404
            and "model not found" in str(s_mismatch_error.get("message", ""))
            and "model not found" in str(b_mismatch_error.get("message", "")),
            f"reference HTTP {s_mismatch_status} body={short(_api_clean(ctx, s_mismatch_value))}; "
            f"bitinf HTTP {b_mismatch_status} body={short(_api_clean(ctx, b_mismatch_value))}",
        )
        steps["wrong_model_load"] = {
            "reference": {"status": s_mismatch_status, "error": _api_clean(ctx, s_mismatch_value)},
            "bitinf": {"status": b_mismatch_status, "error": _api_clean(ctx, b_mismatch_value)},
        }

        s_unload_status, _, s_unload_body = http_request(
            "POST", reference_base + "/v1/unload", {}
        )
        s_unload_value = _json_body(s_unload_body)
        b_unload_status, _, b_unload_body = http_request(
            "POST", bitinf_base + "/v1/models/unload", {}
        )
        b_unload_value = _json_body(b_unload_body)
        case.check(
            "bitinf_unload_contract",
            b_unload_status == 200
            and isinstance(b_unload_value, dict)
            and b_unload_value.get("status") == "unloaded"
            and b_unload_value.get("loaded") is False,
            f"HTTP {b_unload_status}, body={short(_api_clean(ctx, b_unload_value))}",
        )
        case.check(
            "reference_mock_unload_response",
            s_unload_status == 200
            and isinstance(s_unload_value, dict)
            and isinstance(s_unload_value.get("status"), str)
            and isinstance(s_unload_value.get("loaded"), bool),
            f"HTTP {s_unload_status}, status="
            f"{s_unload_value.get('status') if isinstance(s_unload_value, dict) else None!r}, "
            f"loaded={s_unload_value.get('loaded') if isinstance(s_unload_value, dict) else None!r}",
        )
        steps["unload"] = {
            "reference": {
                "status": s_unload_status,
                "status_field": s_unload_value.get("status") if isinstance(s_unload_value, dict) else None,
                "loaded": s_unload_value.get("loaded") if isinstance(s_unload_value, dict) else None,
            },
            "bitinf": {
                "status": b_unload_status,
                "status_field": b_unload_value.get("status") if isinstance(b_unload_value, dict) else None,
                "loaded": b_unload_value.get("loaded") if isinstance(b_unload_value, dict) else None,
            },
        }
        case.unsupported(
            "unload_outcome_parity",
            "Reference's mock engine reports status="
            f"{s_unload_value.get('status') if isinstance(s_unload_value, dict) else None!r}, "
            "loaded="
            f"{s_unload_value.get('loaded') if isinstance(s_unload_value, dict) else None!r} "
            "(MockEngine cannot unload); BitInf's local engine reports "
            f"status={b_unload_value.get('status') if isinstance(b_unload_value, dict) else None!r}, "
            "loaded="
            f"{b_unload_value.get('loaded') if isinstance(b_unload_value, dict) else None!r}. "
            "The different engine capabilities are recorded, not equated.",
        )

        s_after_status, _, s_after_body = http_request(
            "GET", reference_base + "/v1/status"
        )
        s_after_value = _json_body(s_after_body)
        b_after_status, _, b_after_body = http_request(
            "GET", bitinf_base + "/v1/engine/status"
        )
        b_after_value = _json_body(b_after_body)
        s_after_loaded = (
            s_after_value.get("loaded") if isinstance(s_after_value, dict) else None
        )
        b_after_loaded = (
            b_after_value.get("loaded") if isinstance(b_after_value, dict) else None
        )
        case.check(
            "after_unload_status_consistent",
            s_after_status == 200
            and b_after_status == 200
            and b_after_loaded is False
            and s_after_loaded
            == (s_unload_value.get("loaded") if isinstance(s_unload_value, dict) else None),
            f"reference loaded={s_after_loaded!r}; bitinf loaded={b_after_loaded!r}",
        )
        steps["after_unload"] = {"reference": s_after_loaded, "bitinf": b_after_loaded}

        s_reload_status, _, s_reload_body = http_request(
            "POST", reference_base + "/v1/load", {}
        )
        s_reload_value = _json_body(s_reload_body)
        b_reload_status, _, b_reload_body = http_request(
            "POST", bitinf_base + "/v1/models/load", {}
        )
        b_reload_value = _json_body(b_reload_body)
        b_reload_error = (
            b_reload_value.get("error", {})
            if isinstance(b_reload_value, dict)
            else {}
        )
        case.check(
            "bitinf_reload_after_unload_conflict",
            b_reload_status == 409
            and isinstance(b_reload_value, dict)
            and isinstance(b_reload_value.get("error"), dict)
            and b_reload_error.get("type") == "model_busy"
            and "cannot be started again in place"
            in str(b_reload_error.get("message", "")),
            f"HTTP {b_reload_status}, body={short(_api_clean(ctx, b_reload_value))}",
        )
        case.check(
            "reference_reload_after_mock_unload",
            s_reload_status == 200
            and isinstance(s_reload_value, dict)
            and s_reload_value.get("status") == "loaded"
            and s_reload_value.get("loaded") is True,
            f"HTTP {s_reload_status}, status="
            f"{s_reload_value.get('status') if isinstance(s_reload_value, dict) else None!r}, "
            f"loaded={s_reload_value.get('loaded') if isinstance(s_reload_value, dict) else None!r}",
        )
        steps["reload"] = {
            "reference": {
                "status": s_reload_status,
                "status_field": s_reload_value.get("status") if isinstance(s_reload_value, dict) else None,
                "loaded": s_reload_value.get("loaded") if isinstance(s_reload_value, dict) else None,
            },
            "bitinf": {
                "status": b_reload_status,
                "error": _api_clean(ctx, b_reload_value),
            },
        }
        case.unsupported(
            "reload_after_unload_parity",
            "After unload, the Reference mock server stays loaded and accepts /v1/load "
            "idempotently; BitInf's local/worker lifecycle cannot start the engine "
            "again in place and answers 409 model_busy (documented limitation).",
        )
        case.gap(
            "Reference lifecycle routes are /v1/load and /v1/unload with status on "
            "/v1/status; BitInf uses /v1/models/load, /v1/models/unload and "
            "/v1/engine/status. Route names, error envelope fields (Reference's wrong-model "
            "404 has only message; BitInf adds type/code) and engine capabilities differ."
        )
        case.add_raw("lifecycle", steps)
    finally:
        stop_process(bitinf)
        stop_process(reference)



def parse_sse_events(text: str) -> tuple[list[tuple[str | None, Any]], int]:
    """Parse named SSE events (event: name / data: json)."""
    events: list[tuple[str | None, Any]] = []
    current: str | None = None
    invalid = 0
    for line in text.splitlines():
        if line.startswith("event:"):
            current = line[6:].strip()
        elif line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]":
                events.append((current, "[DONE]"))
                current = None
                continue
            try:
                parsed = json.loads(data)
            except (json.JSONDecodeError, TypeError):
                invalid += 1
                current = None
                continue
            events.append((current, parsed))
            current = None
    return events, invalid


def _diff_model_for(base: str) -> str:
    status, headers, body = http_request("GET", base + "/health")
    parsed = _json_body(body)
    if isinstance(parsed, dict) and isinstance(parsed.get("model"), str) and parsed["model"]:
        return parsed["model"]
    return "unknown"


def case_api_diff_anthropic_success(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    try:
        results: dict[str, Any] = {}
        json_issues: list[str] = []
        json_values: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            request_body = {
                "model": _diff_model_for(base),
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "hi"}],
            }
            status, headers, body = http_request(
                "POST", base + "/v1/messages", request_body, timeout=30.0
            )
            parsed = _json_body(body)
            issues: list[str] = []
            if status != 200:
                issues.append(f"HTTP {status}")
            if "application/json" not in headers.get("content-type", ""):
                issues.append(f"content-type={headers.get('content-type')!r}")
            if not isinstance(parsed, dict):
                issues.append("body is not a JSON object")
            else:
                if parsed.get("type") != "message":
                    issues.append(f"type={parsed.get('type')!r}")
                if parsed.get("role") != "assistant":
                    issues.append(f"role={parsed.get('role')!r}")
                if not isinstance(parsed.get("id"), str) or not parsed["id"].startswith("msg_"):
                    issues.append("id missing/not msg_*")
                if not isinstance(parsed.get("model"), str) or not parsed["model"]:
                    issues.append("model missing/not a string")
                content = parsed.get("content")
                if not isinstance(content, list) or not content:
                    issues.append("content is not a non-empty list")
                else:
                    for block in content:
                        if not isinstance(block, dict):
                            issues.append("content block is not an object")
                        elif block.get("type") == "thinking":
                            if not isinstance(block.get("thinking"), str):
                                issues.append("thinking block lacks string thinking")
                            if not isinstance(block.get("signature"), str):
                                issues.append("thinking block lacks string signature")
                        elif block.get("type") == "text":
                            if not isinstance(block.get("text"), str):
                                issues.append("text block lacks string text")
                        else:
                            issues.append(f"content block type={block.get('type')!r}")
                if not isinstance(parsed.get("stop_reason"), str) or not parsed["stop_reason"]:
                    issues.append("stop_reason missing/not a string")
                if parsed.get("stop_sequence") is not None and not isinstance(
                    parsed.get("stop_sequence"), str
                ):
                    issues.append("stop_sequence is not null/string")
                usage = parsed.get("usage")
                if not isinstance(usage, dict):
                    issues.append("usage is not an object")
                else:
                    for key in ("input_tokens", "output_tokens"):
                        number = usage.get(key)
                        if not isinstance(number, int) or isinstance(number, bool):
                            issues.append(f"usage.{key} is not an integer")
            json_issues.extend(f"{label}: {item}" for item in issues)
            json_values[label] = parsed if isinstance(parsed, dict) else {}
            content = json_values[label].get("content", [])
            results.setdefault("json", {})[label] = {
                "status": status,
                "type": json_values[label].get("type"),
                "role": json_values[label].get("role"),
                "model": json_values[label].get("model"),
                "content_types": [
                    block.get("type")
                    for block in content
                    if isinstance(block, dict)
                ]
                if isinstance(content, list)
                else None,
                "stop_reason": json_values[label].get("stop_reason"),
                "usage": {
                    key: json_values[label].get("usage", {}).get(key)
                    for key in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
                }
                if isinstance(json_values[label].get("usage"), dict)
                else None,
                "issues": issues,
            }
        case.check(
            "anthropic_messages_json_contract",
            not json_issues,
            summarize(json_issues)
            if json_issues
            else "both 200 message objects with msg_* id, assistant role, content blocks and usage ints",
        )
        stop_reasons = {
            label: value.get("stop_reason") for label, value in json_values.items()
        }
        case.check(
            "anthropic_stop_reason_matches",
            stop_reasons.get("reference") == stop_reasons.get("bitinf")
            and isinstance(stop_reasons.get("reference"), str),
            f"Reference={stop_reasons.get('reference')!r}, BitInf={stop_reasons.get('bitinf')!r}",
        )
        output_tokens = {
            label: value.get("usage", {}).get("output_tokens")
            for label, value in json_values.items()
        }
        case.check(
            "anthropic_output_tokens_match",
            output_tokens.get("reference") == output_tokens.get("bitinf") == 8,
            f"Reference={output_tokens.get('reference')!r}, BitInf={output_tokens.get('bitinf')!r}",
        )

        sse_issues: list[str] = []
        sse_names: dict[str, list[Any]] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            request_body = {
                "model": _diff_model_for(base),
                "max_tokens": 8,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }
            status, headers, text = http_request(
                "POST", base + "/v1/messages", request_body, timeout=30.0
            )
            events, invalid = parse_sse_events(text)
            names = [name for name, _ in events]
            sse_names[label] = names
            issues = []
            if status != 200:
                issues.append(f"HTTP {status}")
            if not headers.get("content-type", "").startswith("text/event-stream"):
                issues.append(f"content-type={headers.get('content-type')!r}")
            if invalid:
                issues.append(f"{invalid} invalid JSON data events")
            if not names:
                issues.append("no named SSE events")
            for name, payload in events:
                if not isinstance(payload, dict):
                    issues.append(f"event {name!r} has non-object data")
                    continue
                if name is not None and payload.get("type") != name:
                    issues.append(f"event {name!r} data.type={payload.get('type')!r}")
            if names:
                if names[0] != "message_start":
                    issues.append(f"first event={names[0]!r}")
                if names[-1] != "message_stop":
                    issues.append(f"last event={names[-1]!r}")
            for required in (
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop",
            ):
                if required not in names:
                    issues.append(f"missing event {required}")
            block_types: list[Any] = []
            delta_types: list[Any] = []
            message_delta_ok = False
            for name, payload in events:
                if not isinstance(payload, dict):
                    continue
                if payload.get("type") == "content_block_start":
                    block = payload.get("content_block")
                    if isinstance(block, dict):
                        block_type = block.get("type")
                        block_types.append(block_type)
                        if block_type == "thinking" and not (
                            isinstance(block.get("thinking"), str)
                            and isinstance(block.get("signature"), str)
                        ):
                            issues.append("thinking content_block_start lacks thinking/signature strings")
                        elif block_type == "text" and not isinstance(block.get("text"), str):
                            issues.append("text content_block_start lacks string text")
                if payload.get("type") == "content_block_delta":
                    delta = payload.get("delta")
                    if isinstance(delta, dict):
                        delta_type = delta.get("type")
                        delta_types.append(delta_type)
                        if delta_type == "thinking_delta" and not isinstance(
                            delta.get("thinking"), str
                        ):
                            issues.append("thinking_delta lacks string thinking")
                        elif delta_type == "text_delta" and not isinstance(
                            delta.get("text"), str
                        ):
                            issues.append("text_delta lacks string text")
                if payload.get("type") == "message_delta":
                    message_delta_ok = isinstance(payload.get("delta"), dict) and isinstance(
                        payload.get("usage"), dict
                    )
            if not block_types or any(
                item not in ("text", "thinking") for item in block_types
            ):
                issues.append(f"content block types={block_types!r}")
            if not delta_types or any(
                item not in ("text_delta", "thinking_delta") for item in delta_types
            ):
                issues.append(f"delta types={delta_types!r}")
            if not message_delta_ok:
                issues.append("message_delta lacks delta/usage objects")
            sse_issues.extend(f"{label}: {item}" for item in issues)
            results.setdefault("sse", {})[label] = {
                "status": status,
                "content_type": headers.get("content-type"),
                "event_count": len(events),
                "event_names": names,
                "content_block_types": block_types,
                "delta_types": delta_types[:1] + delta_types[-1:] if delta_types else [],
                "invalid_json_events": invalid,
                "issues": issues,
            }
        case.check(
            "anthropic_messages_sse_contract",
            not sse_issues,
            summarize(sse_issues)
            if sse_issues
            else "both stream 200 text/event-stream with message_start..message_stop and content block events",
        )
        case.check(
            "anthropic_sse_event_names_match",
            sse_names.get("reference") == sse_names.get("bitinf")
            and bool(sse_names.get("reference")),
            f"Reference={sse_names.get('reference')}; BitInf={sse_names.get('bitinf')}",
        )
        case.add_raw("anthropic_success", results)
        case.gap(
            "The reference mock emits thinking blocks/thinking_delta while the tiny "
            "local model emits text blocks/text_delta; content, model id and token "
            "counts differ. Event names and structure are compared."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_api_diff_responses_success(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    try:
        results: dict[str, Any] = {}
        json_issues: list[str] = []
        json_values: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            request_body = {
                "model": _diff_model_for(base),
                "input": "hi",
                "max_output_tokens": 8,
            }
            status, headers, body = http_request(
                "POST", base + "/v1/responses", request_body, timeout=30.0
            )
            parsed = _json_body(body)
            issues: list[str] = []
            if status != 200:
                issues.append(f"HTTP {status}")
            if "application/json" not in headers.get("content-type", ""):
                issues.append(f"content-type={headers.get('content-type')!r}")
            if not isinstance(parsed, dict):
                issues.append("body is not a JSON object")
            else:
                if parsed.get("object") != "response":
                    issues.append(f"object={parsed.get('object')!r}")
                if not isinstance(parsed.get("id"), str) or not parsed["id"].startswith("resp_"):
                    issues.append("id missing/not resp_*")
                if not isinstance(parsed.get("model"), str) or not parsed["model"]:
                    issues.append("model missing/not a string")
                if parsed.get("status") not in ("completed", "incomplete"):
                    issues.append(f"status={parsed.get('status')!r}")
                if parsed.get("status") == "incomplete":
                    details = parsed.get("incomplete_details")
                    if not isinstance(details, dict) or details.get("reason") != "max_output_tokens":
                        issues.append(f"incomplete_details={details!r}")
                output = parsed.get("output")
                if not isinstance(output, list) or not output:
                    issues.append("output is not a non-empty list")
                else:
                    for item in output:
                        if not isinstance(item, dict) or not isinstance(item.get("type"), str):
                            issues.append("output item is not an object with a string type")
                            continue
                        if item.get("type") == "reasoning":
                            if not isinstance(item.get("status"), str):
                                issues.append("reasoning item lacks string status")
                            if not isinstance(item.get("summary"), list):
                                issues.append("reasoning item lacks summary list")
                            content = item.get("content")
                            if not isinstance(content, list) or not all(
                                isinstance(part, dict) and isinstance(part.get("type"), str)
                                for part in content
                            ):
                                issues.append("reasoning item content is not an object list")
                        elif item.get("type") == "message":
                            if item.get("role") != "assistant":
                                issues.append("message item role != assistant")
                            content = item.get("content")
                            if not isinstance(content, list) or not content:
                                issues.append("message item content is not a non-empty list")
                            elif not all(
                                isinstance(part, dict) and isinstance(part.get("type"), str)
                                for part in content
                            ):
                                issues.append("message item content is not an object list")
                usage = parsed.get("usage")
                if not isinstance(usage, dict):
                    issues.append("usage is not an object")
                else:
                    for key in ("input_tokens", "output_tokens", "total_tokens"):
                        number = usage.get(key)
                        if not isinstance(number, int) or isinstance(number, bool):
                            issues.append(f"usage.{key} is not an integer")
                    details = usage.get("output_tokens_details")
                    if not isinstance(details, dict) or not isinstance(
                        details.get("reasoning_tokens"), int
                    ) or isinstance(details.get("reasoning_tokens"), bool):
                        issues.append("usage.output_tokens_details.reasoning_tokens is not an integer")
            json_issues.extend(f"{label}: {item}" for item in issues)
            json_values[label] = parsed if isinstance(parsed, dict) else {}
            output = json_values[label].get("output", [])
            results.setdefault("json", {})[label] = {
                "status": status,
                "object": json_values[label].get("object"),
                "http_status": json_values[label].get("status"),
                "model": json_values[label].get("model"),
                "incomplete_details": json_values[label].get("incomplete_details"),
                "output_types": [
                    item.get("type") for item in output if isinstance(item, dict)
                ]
                if isinstance(output, list)
                else None,
                "usage": json_values[label].get("usage"),
                "issues": issues,
            }
        case.check(
            "responses_json_contract",
            not json_issues,
            summarize(json_issues)
            if json_issues
            else "both 200 response objects with resp_* id, incomplete max_output_tokens, output and usage ints",
        )
        statuses = {
            label: value.get("status") for label, value in json_values.items()
        }
        case.check(
            "responses_status_matches",
            statuses.get("reference") == statuses.get("bitinf")
            and statuses.get("reference") in ("completed", "incomplete"),
            f"Reference={statuses.get('reference')!r}, BitInf={statuses.get('bitinf')!r}",
        )
        reasons = {
            label: (value.get("incomplete_details") or {}).get("reason")
            for label, value in json_values.items()
            if isinstance(value.get("incomplete_details"), dict)
        }
        case.check(
            "responses_incomplete_reason_matches",
            reasons.get("reference") == reasons.get("bitinf") == "max_output_tokens",
            f"Reference={reasons.get('reference')!r}, BitInf={reasons.get('bitinf')!r}",
        )
        output_tokens = {
            label: (value.get("usage") or {}).get("output_tokens")
            for label, value in json_values.items()
        }
        case.check(
            "responses_output_tokens_match",
            output_tokens.get("reference") == output_tokens.get("bitinf") == 8,
            f"Reference={output_tokens.get('reference')!r}, BitInf={output_tokens.get('bitinf')!r}",
        )

        sse_issues: list[str] = []
        core_names: dict[str, list[Any]] = {}
        core_required = (
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.output_item.done",
            "response.incomplete",
        )
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            request_body = {
                "model": _diff_model_for(base),
                "input": "hi",
                "max_output_tokens": 8,
                "stream": True,
            }
            status, headers, text = http_request(
                "POST", base + "/v1/responses", request_body, timeout=30.0
            )
            events, invalid = parse_sse_events(text)
            names = [name for name, _ in events]
            filtered = [name for name in names if name in core_required]
            core_names[label] = filtered
            issues = []
            if status != 200:
                issues.append(f"HTTP {status}")
            if not headers.get("content-type", "").startswith("text/event-stream"):
                issues.append(f"content-type={headers.get('content-type')!r}")
            if invalid:
                issues.append(f"{invalid} invalid JSON data events")
            if filtered != list(core_required):
                issues.append(f"core event sequence={filtered!r}")
            for name, payload in events:
                if not isinstance(payload, dict):
                    issues.append(f"event {name!r} has non-object data")
                    continue
                if name is not None and payload.get("type") != name:
                    issues.append(f"event {name!r} data.type={payload.get('type')!r}")
            final_response = None
            if events:
                final_name, final_payload = events[-1]
                if final_name != "response.incomplete":
                    issues.append(f"last event={final_name!r}")
                if isinstance(final_payload, dict):
                    final_response = final_payload.get("response")
            if not isinstance(final_response, dict):
                issues.append("final event has no response object")
            else:
                if final_response.get("object") != "response":
                    issues.append(f"final response object={final_response.get('object')!r}")
                if final_response.get("status") != "incomplete":
                    issues.append(f"final response status={final_response.get('status')!r}")
                details = final_response.get("incomplete_details")
                if not isinstance(details, dict) or details.get("reason") != "max_output_tokens":
                    issues.append(f"final incomplete_details={details!r}")
            output_types: list[Any] = []
            delta_event_counts: dict[str, int] = {}
            for name, payload in events:
                if not isinstance(payload, dict):
                    continue
                if payload.get("type") == "response.output_item.added":
                    item = payload.get("item")
                    if isinstance(item, dict):
                        output_types.append(item.get("type"))
                if name in (
                    "response.reasoning_text.delta",
                    "response.output_text.delta",
                ):
                    delta_event_counts[name] = delta_event_counts.get(name, 0) + 1
                    if not isinstance(payload.get("delta"), str):
                        issues.append(f"{name} lacks string delta")
            if not delta_event_counts:
                issues.append("no reasoning_text/output_text delta events")
            sse_issues.extend(f"{label}: {item}" for item in issues)
            results.setdefault("sse", {})[label] = {
                "status": status,
                "content_type": headers.get("content-type"),
                "event_count": len(events),
                "core_event_names": filtered,
                "all_event_names": names,
                "output_item_types": output_types,
                "delta_event_counts": delta_event_counts,
                "invalid_json_events": invalid,
                "issues": issues,
            }
        case.check(
            "responses_sse_contract",
            not sse_issues,
            summarize(sse_issues)
            if sse_issues
            else "both stream 200 text/event-stream with created/in_progress/item events and response.incomplete",
        )
        case.check(
            "responses_sse_core_events_match",
            core_names.get("reference") == core_names.get("bitinf") == list(core_required),
            f"Reference={core_names.get('reference')}; BitInf={core_names.get('bitinf')}",
        )
        case.add_raw("responses_success", results)
        case.gap(
            "The mock's reasoning item/delta events differ from the tiny model's "
            "message/output_text events (Reference 14 events vs BitInf 16 on the fixture); "
            "content, model id and token details differ. Core lifecycle events, status "
            "and the final incomplete envelope are compared."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_split_engine_decision(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    config = ctx.fixtures["config"]
    out_reference = ctx.fixtures["root"] / "split-reference.json"
    out_bitinf = ctx.fixtures["root"] / "split-bitinf.json"
    reference = ctx.run_reference(
        [
            "split-engine",
            "apply",
            "--config",
            str(config),
            "--out",
            str(out_reference),
            "--output",
            "json",
        ]
    )
    bitinf = ctx.run_bitinf(
        [
            "split-engine",
            "--config",
            str(config),
            "--output",
            "json",
            "apply",
            "--out",
            str(out_bitinf),
        ]
    )
    case.add_result("reference_split_apply", reference, ctx.norm)
    case.add_result("bitinf_split_apply", bitinf, ctx.norm)
    case.check(
        "exit_codes_match",
        reference["exit_code"] == bitinf["exit_code"] == 0,
        f"reference={reference['exit_code']}, bitinf={bitinf['exit_code']}",
    )
    try:
        reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
        bitinf_value = ctx.norm.obj(json.loads(bitinf["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("json_parses", False, f"invalid JSON: {exc}")
        return
    decision = bitinf_value.get("decision", {}) if isinstance(bitinf_value, dict) else {}
    reference_reasons = reference_value.get("reasons") if isinstance(reference_value, dict) else None
    bitinf_reasons = decision.get("reasons") if isinstance(decision, dict) else None
    case.check(
        "split_decision_and_cards_match",
        isinstance(reference_value, dict)
        and isinstance(bitinf_value, dict)
        and reference_value.get("schema_version") == bitinf_value.get("schema_version") == 1
        and reference_value.get("ok") is True
        and bitinf_value.get("ok") is True
        and isinstance(reference_value.get("split"), bool)
        and reference_value.get("split") == decision.get("split")
        and reference_value.get("cards") == decision.get("cards"),
        f"Reference split/cards={reference_value.get('split') if isinstance(reference_value, dict) else None!r}/"
        f"{reference_value.get('cards') if isinstance(reference_value, dict) else None!r}; "
        f"BitInf split/cards={decision.get('split')!r}/{decision.get('cards')!r}",
    )
    case.check(
        "split_written_matches_and_no_file",
        reference_value.get("written") == bitinf_value.get("written") is None
        and not out_reference.exists()
        and not out_bitinf.exists(),
        f"Reference written={reference_value.get('written')!r}, "
        f"BitInf written={bitinf_value.get('written')!r}, "
        f"files={out_reference.exists()}/{out_bitinf.exists()}",
    )
    reason_shapes_ok = (
        isinstance(reference_reasons, list)
        and reference_reasons
        and all(isinstance(item, str) for item in reference_reasons)
        and isinstance(bitinf_reasons, list)
        and bitinf_reasons
        and all(isinstance(item, str) for item in bitinf_reasons)
    )
    shared_phrase = (
        reason_shapes_ok
        and any("not a single GGUF file set" in item for item in reference_reasons)
        and any("not a single GGUF file set" in item for item in bitinf_reasons)
    )
    case.check(
        "split_reasons_share_refusal_reason",
        bool(shared_phrase),
        f"Reference reasons={short(reference_reasons)}; BitInf reasons={short(bitinf_reasons)}",
    )
    case.add_raw(
        "split_decision",
        {
            "reference": {
                "split": reference_value.get("split") if isinstance(reference_value, dict) else None,
                "cards": reference_value.get("cards") if isinstance(reference_value, dict) else None,
                "written": reference_value.get("written") if isinstance(reference_value, dict) else None,
                "warn": reference_value.get("warn") if isinstance(reference_value, dict) else None,
                "reasons": reference_reasons,
            },
            "bitinf": {
                "split": decision.get("split") if isinstance(decision, dict) else None,
                "cards": decision.get("cards") if isinstance(decision, dict) else None,
                "written": bitinf_value.get("written") if isinstance(bitinf_value, dict) else None,
                "warn": decision.get("warn") if isinstance(decision, dict) else None,
                "reasons": bitinf_reasons,
                "mode": decision.get("mode") if isinstance(decision, dict) else None,
            },
            "out_files_exist": {"reference": out_reference.exists(), "bitinf": out_bitinf.exists()},
        },
    )
    case.unsupported(
        "positive_split_decision_parity",
        "Reference's split rule probes this host and enables only on Linux (or Windows "
        "AMD HIP) with matching cards and an installed engine package/draft layer; "
        "this macOS host yields split=false. BitInf exposes static --system/--cards/"
        "--arch overrides, so positive decisions and written split config bytes are "
        "not differentially compared.",
    )
    case.gap(
        "Output shapes differ (Reference top-level split/cards/reasons; BitInf nests "
        "them in decision); BitInf adds host/card reasons that Reference stops before "
        "because its first reason is the non-GGUF fixture. The shared decision, cards, "
        "written=null, no-file side effect and common refusal phrase are compared. "
        "Reference has no validate/plan subcommand; BitInf validate/plan are covered by "
        "the offline CLI matrix."
    )



def _reset_home(ctx: Context) -> None:
    home = ctx.fixtures["root"] / "home"
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir(parents=True, exist_ok=True)


def _normalized_state_payload(ctx: Context, text: str) -> Any:
    parsed = ctx.norm.obj(json.loads(text))
    scrub_keys = {"saved_at", "last_attempt_epoch", "created_epoch"}

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: ("<RUNTIME_VALUE>" if key in scrub_keys else scrub(item))
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [scrub(item) for item in value]
        return value

    return scrub(parsed)


def _extra_keys(actual: dict[str, Any], reference: dict[str, Any]) -> list[str]:
    return sorted(set(actual) - set(reference))


def case_nested_components_parity(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    empty = ctx.fixtures["root"] / "empty-components"
    empty.mkdir(parents=True, exist_ok=True)
    manifest = ctx.fixtures["component_manifest"]
    config = ctx.fixtures["config"]
    evidence: dict[str, Any] = {}

    backends_bitinf = ctx.run_bitinf(["components", "backends", "--output", "json"])
    backends_reference = ctx.run_reference(["components", "backends", "--output", "json"])
    case.add_result("bitinf_components_backends", backends_bitinf, ctx.norm)
    case.add_result("reference_components_backends", backends_reference, ctx.norm)
    case.check(
        "components_backends_exit_codes",
        backends_bitinf["exit_code"] == backends_reference["exit_code"] == 0,
        f"bitinf={backends_bitinf['exit_code']}, reference={backends_reference['exit_code']}",
    )
    try:
        bitinf_backends = ctx.norm.obj(json.loads(backends_bitinf["stdout"]))
        reference_backends = ctx.norm.obj(json.loads(backends_reference["stdout"]))
        mismatches = common_mismatches(bitinf_backends, reference_backends, "backends")
        case.check(
            "components_backends_matrix_matches",
            not mismatches,
            summarize(mismatches)
            if mismatches
            else "schema_version/ok/host/matrix match",
        )
        evidence["backends"] = {
            "mismatches": mismatches,
            "bitinf_matrix": bitinf_backends.get("matrix"),
            "reference_matrix": reference_backends.get("matrix"),
        }
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("components_backends_json", False, f"invalid JSON: {exc}")

    engine_bitinf = ctx.run_bitinf(
        ["components", "engine", "--components-dir", str(empty), "--output", "json"]
    )
    engine_reference = ctx.run_reference(
        ["components", "engine", "--components-dir", str(empty), "--output", "json"]
    )
    case.check(
        "components_engine_exit_codes",
        engine_bitinf["exit_code"] == engine_reference["exit_code"] == 5,
        f"bitinf={engine_bitinf['exit_code']}, reference={engine_reference['exit_code']}",
    )
    try:
        bitinf_engine = ctx.norm.obj(json.loads(engine_bitinf["stdout"]))
        reference_engine = ctx.norm.obj(json.loads(engine_reference["stdout"]))
        keys = (
            "schema_version",
            "ok",
            "components_dir",
            "platform",
            "backend",
            "installed",
            "problems",
            "engine",
            "usable",
        )
        mismatches = [
            f"{key}: BitInf={short(bitinf_engine.get(key))} "
            f"Reference={short(reference_engine.get(key))}"
            for key in keys
            if bitinf_engine.get(key) != reference_engine.get(key)
        ]
        case.check(
            "components_engine_shared_fields_match",
            not mismatches,
            summarize(mismatches)
            if mismatches
            else "envelope/dir/platform/backend/installed/problems/engine/usable match",
        )
        evidence["engine"] = {"mismatches": mismatches}
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("components_engine_json", False, f"invalid JSON: {exc}")

    verify_bitinf = ctx.run_bitinf(
        ["components", "verify", "--profile", str(config), "--output", "json"]
    )
    verify_reference = ctx.run_reference(
        ["components", "verify", "--profile", str(config), "--output", "json"]
    )
    case.add_result("bitinf_components_verify", verify_bitinf, ctx.norm)
    case.add_result("reference_components_verify", verify_reference, ctx.norm)
    case.check(
        "components_verify_exit_codes",
        verify_bitinf["exit_code"] == verify_reference["exit_code"] == 0,
        f"bitinf={verify_bitinf['exit_code']}, reference={verify_reference['exit_code']}",
    )
    try:
        bitinf_verify = ctx.norm.obj(json.loads(verify_bitinf["stdout"]))
        reference_verify = ctx.norm.obj(json.loads(verify_reference["stdout"]))
        bitinf_report = bitinf_verify.get("report", {})
        reference_report = reference_verify.get("report", {})
        mismatches = []
        for key in ("schema_version", "ok", "backend", "source_config", "profile", "issues"):
            if key in bitinf_report and key in reference_report:
                if bitinf_report.get(key) != reference_report.get(key):
                    mismatches.append(
                        f"report.{key}: BitInf={short(bitinf_report.get(key))} "
                        f"Reference={short(reference_report.get(key))}"
                    )
        reference_by_name = {
            item.get("name"): item for item in reference_report.get("components", [])
        }
        bitinf_by_name = {
            item.get("name"): item for item in bitinf_report.get("components", [])
        }
        for name, item in bitinf_by_name.items():
            if name in reference_by_name:
                mismatches.extend(
                    common_mismatches(item, reference_by_name[name], f"report.components.{name}")
                )
        case.check(
            "components_verify_report_projection_matches",
            not mismatches,
            summarize(mismatches)
            if mismatches
            else "report envelope/scalars and shared components match",
        )
        evidence["verify"] = {
            "mismatches": mismatches,
            "reference_only_components": sorted(set(reference_by_name) - set(bitinf_by_name)),
            "bitinf_only_components": sorted(set(bitinf_by_name) - set(reference_by_name)),
        }
        if set(reference_by_name) - set(bitinf_by_name):
            case.gap(
                "Reference components verify reports optional components BitInf omits: "
                + ", ".join(sorted(set(reference_by_name) - set(bitinf_by_name)))
            )
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("components_verify_json", False, f"invalid JSON: {exc}")

    plan_bitinf = ctx.run_bitinf(
        [
            "components",
            "plan",
            str(manifest),
            "--target",
            "linux-x86_64",
            "--backend",
            "cpu",
            "--output",
            "json",
        ]
    )
    plan_reference = ctx.run_reference(
        [
            "components",
            "plan",
            str(manifest),
            "--target",
            "linux-x86_64",
            "--backend",
            "cpu",
            "--output",
            "json",
        ]
    )
    case.add_result("bitinf_components_plan", plan_bitinf, ctx.norm)
    case.add_result("reference_components_plan", plan_reference, ctx.norm)
    case.check(
        "components_plan_exit_codes",
        plan_bitinf["exit_code"] == plan_reference["exit_code"] == 0,
        f"bitinf={plan_bitinf['exit_code']}, reference={plan_reference['exit_code']}",
    )
    try:
        bitinf_plan = ctx.norm.obj(json.loads(plan_bitinf["stdout"]))
        reference_plan = ctx.norm.obj(json.loads(plan_reference["stdout"]))
        mismatches = common_mismatches(bitinf_plan, reference_plan, "plan")
        case.check(
            "components_plan_common_fields_match",
            not mismatches and bitinf_plan.get("usable") == reference_plan.get("usable") is True,
            summarize(mismatches)
            if mismatches
            else "usable=true and shared plan fields match",
        )
        evidence["plan"] = {
            "mismatches": mismatches,
            "usable": bitinf_plan.get("usable"),
            "reference_only_keys": sorted(set(reference_plan) - set(bitinf_plan)),
            "bitinf_only_keys": _extra_keys(bitinf_plan, reference_plan),
        }
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("components_plan_json", False, f"invalid JSON: {exc}")

    case.add_raw("components", evidence)
    case.gap(
        "components verify/plan output shapes contain extra fields on each side; "
        "only shared fields and component entries are compared. Optional Reference-only "
        "components (monitor_tui/gpu_driver_probe) are listed when present."
    )


def case_nested_profile_lifecycle(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    config = ctx.fixtures["config"]
    config2 = ctx.fixtures["config2"]

    def run_sequence(runner) -> tuple[dict[str, dict[str, Any]], Any]:
        _reset_home(ctx)
        results: dict[str, dict[str, Any]] = {}

        def call(name: str, args: list[str]) -> dict[str, Any]:
            result = runner(args)
            results[name] = result
            return result

        create = call(
            "profile_create",
            ["profile", "create", "demo", "--from-config", str(config), "--output", "json"],
        )
        revision = None
        try:
            parsed = _normalized_state_payload(ctx, create["stdout"])
            if isinstance(parsed, dict):
                revision = parsed.get("revision")
        except (json.JSONDecodeError, TypeError):
            revision = None
        call("profile_list_after_create", ["profile", "list", "--output", "json"])
        call(
            "profile_set",
            ["profile", "set", "demo", "parallel=8", "--output", "json"],
        )
        call("profile_history_after_set", ["profile", "history", "demo", "--output", "json"])
        if revision:
            call(
                "profile_rollback",
                ["profile", "rollback", "demo", "--to", revision, "--output", "json"],
            )
            call(
                "profile_list_after_rollback", ["profile", "list", "--output", "json"]
            )
        call(
            "profile_use_config",
            [
                "profile",
                "use-config",
                "demo",
                "--from-config",
                str(config2),
                "--output",
                "json",
            ],
        )
        call("profile_list_after_use_config", ["profile", "list", "--output", "json"])
        call("profile_history_final", ["profile", "history", "demo", "--output", "json"])
        return results, revision

    reference_results, reference_revision = run_sequence(ctx.run_reference)
    bitinf_results, bitinf_revision = run_sequence(ctx.run_bitinf)
    case.check(
        "initial_revision_matches",
        bitinf_revision == reference_revision and isinstance(reference_revision, str),
        f"Reference={reference_revision!r}, BitInf={bitinf_revision!r}",
    )
    steps: dict[str, Any] = {}
    for name, reference_result in reference_results.items():
        bitinf_result = bitinf_results.get(name)
        if bitinf_result is None:
            case.check(f"{name}_present", False, "BitInf sequence did not run this step")
            continue
        exit_ok = bitinf_result["exit_code"] == reference_result["exit_code"]
        parsed_ok = False
        mismatches: list[str] = []
        bitinf_only: list[str] = []
        reference_only: list[str] = []
        if exit_ok and reference_result["exit_code"] == 0:
            try:
                bitinf_payload = _normalized_state_payload(ctx, bitinf_result["stdout"])
                reference_payload = _normalized_state_payload(ctx, reference_result["stdout"])
                parsed_ok = bitinf_payload == reference_payload
                if isinstance(bitinf_payload, dict) and isinstance(reference_payload, dict):
                    mismatches = common_mismatches(
                        bitinf_payload, reference_payload, "payload"
                    )
                    bitinf_only = _extra_keys(bitinf_payload, reference_payload)
                    reference_only = sorted(set(reference_payload) - set(bitinf_payload))
            except (json.JSONDecodeError, TypeError) as exc:
                mismatches = [f"invalid JSON: {exc}"]
        case.check(
            f"{name}_matches",
            exit_ok and parsed_ok,
            f"exit bitinf={bitinf_result['exit_code']} reference={reference_result['exit_code']}; "
            f"payload_equal={parsed_ok}"
            + (f"; mismatches={summarize(mismatches)}" if mismatches else ""),
        )
        steps[name] = {
            "bitinf_exit": bitinf_result["exit_code"],
            "reference_exit": reference_result["exit_code"],
            "payload_equal": parsed_ok,
            "bitinf_only_keys": bitinf_only,
            "reference_only_keys": reference_only,
        }
    case.add_raw("profile_steps", steps)
    case.gap(
        "History saved_at values and any *_epoch fields are runtime values and are "
        "normalized before comparison; run paths are normalized to <TEMP_DIR>."
    )

    reference_flags = ctx.run_reference(
        ["models", "list", "--installed", "--install-dir", str(ctx.fixtures["install"]), "--output", "json"]
    )
    bitinf_flags = ctx.run_bitinf(
        ["models", "list", "--installed", "--install-dir", str(ctx.fixtures["install"]), "--output", "json"]
    )
    case.unsupported(
        "models_list_scope_flags",
        "Reference `models list` exposes --installed/--served/--json/--quiet; BitInf's "
        f"current help exposes only --install-dir/--output (`--installed` exits "
        f"{bitinf_flags['exit_code']} vs Reference {reference_flags['exit_code']}). These "
        "scope flags are not ported and are not compared.",
    )
    case.gap(
        "models list scope flags (--installed/--served) are the only requested nested "
        "surface still missing; list output itself is covered by models-list-* cases."
    )


def case_nested_connection_set(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return

    def run_sequence(runner) -> dict[str, dict[str, Any]]:
        _reset_home(ctx)
        results: dict[str, dict[str, Any]] = {}

        def call(name: str, args: list[str]) -> None:
            results[name] = runner(args)

        call(
            "connection_create",
            [
                "connection",
                "create",
                "demo",
                "--url",
                "http://127.0.0.1:8095",
                "--output",
                "json",
            ],
        )
        call(
            "connection_set_url",
            [
                "connection",
                "set",
                "demo",
                "url=http://127.0.0.1:9000",
                "--output",
                "json",
            ],
        )
        call(
            "connection_set_prefix",
            ["connection", "set", "demo", "prefix=/reference", "--output", "json"],
        )
        call("connection_list", ["connection", "list", "--output", "json"])
        call("connection_show", ["connection", "show", "demo", "--output", "json"])
        return results

    reference_results = run_sequence(ctx.run_reference)
    bitinf_results = run_sequence(ctx.run_bitinf)
    steps: dict[str, Any] = {}
    for name, reference_result in reference_results.items():
        bitinf_result = bitinf_results[name]
        exit_ok = bitinf_result["exit_code"] == reference_result["exit_code"]
        mismatches: list[str] = []
        bitinf_only: list[str] = []
        reference_only: list[str] = []
        if exit_ok and reference_result["exit_code"] == 0:
            try:
                bitinf_payload = ctx.norm.obj(json.loads(bitinf_result["stdout"]))
                reference_payload = ctx.norm.obj(json.loads(reference_result["stdout"]))
                mismatches = common_mismatches(bitinf_payload, reference_payload, "payload")
                if isinstance(bitinf_payload, dict) and isinstance(reference_payload, dict):
                    bitinf_only = _extra_keys(bitinf_payload, reference_payload)
                    reference_only = sorted(set(reference_payload) - set(bitinf_payload))
            except (json.JSONDecodeError, TypeError) as exc:
                mismatches = [f"invalid JSON: {exc}"]
        case.check(
            f"{name}_shared_fields_match",
            exit_ok and not mismatches,
            f"exit bitinf={bitinf_result['exit_code']} reference={reference_result['exit_code']}; "
            + (summarize(mismatches) if mismatches else "shared fields match"),
        )
        steps[name] = {
            "bitinf_exit": bitinf_result["exit_code"],
            "reference_exit": reference_result["exit_code"],
            "mismatches": mismatches,
            "bitinf_only_keys": bitinf_only,
            "reference_only_keys": reference_only,
        }
    case.add_raw("connection_steps", steps)
    case.gap(
        "BitInf connection create/show add a `path` field and list adds "
        "connection_dir/count; only common fields (connection body, revision, "
        "previous_revision, schema_version/ok) are compared."
    )


def case_nested_engine_calibrate_plan(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    args = [
        "engine",
        "calibrate",
        "--profile",
        str(ctx.fixtures["config"]),
        "--plan",
        "--output",
        "json",
    ]
    bitinf = ctx.run_bitinf(args)
    reference = ctx.run_reference(args)
    case.check(
        "exit_codes_match",
        bitinf["exit_code"] == reference["exit_code"] == 0,
        f"bitinf={bitinf['exit_code']}, reference={reference['exit_code']}",
    )
    try:
        bitinf_value = ctx.norm.obj(json.loads(bitinf["stdout"]))
        reference_value = ctx.norm.obj(json.loads(reference["stdout"]))
    except (json.JSONDecodeError, TypeError) as exc:
        case.check("json_parses", False, f"invalid JSON: {exc}")
        return
    mismatches: list[str] = []
    for key in ("schema_version", "ok"):
        if bitinf_value.get(key) != reference_value.get(key):
            mismatches.append(
                f"{key}: BitInf={short(bitinf_value.get(key))} "
                f"Reference={short(reference_value.get(key))}"
            )
    bitinf_plan = bitinf_value.get("plan", {})
    reference_plan = reference_value.get("plan", {})
    shared_plan_keys = (
        "profile",
        "profile_revision",
        "source_config",
        "source_sha256",
        "model_name",
        "backend",
        "devices_selected",
        "tool",
        "tool_available",
        "estimated_minutes",
        "requires_exclusive_engine",
        "settings_measured",
    )
    for key in shared_plan_keys:
        if key in bitinf_plan and key in reference_plan:
            if bitinf_plan.get(key) != reference_plan.get(key):
                mismatches.append(
                    f"plan.{key}: BitInf={short(bitinf_plan.get(key))} "
                    f"Reference={short(reference_plan.get(key))}"
                )
    bitinf_preflight = bitinf_plan.get("component_preflight", {})
    reference_preflight = reference_plan.get("component_preflight", {})
    reference_components = {
        item.get("name"): item
        for item in reference_preflight.get("components", [])
        if isinstance(item, dict)
    }
    for item in bitinf_preflight.get("components", []):
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if name in reference_components:
            mismatches.extend(
                common_mismatches(item, reference_components[name], f"preflight.components.{name}")
            )
    case.check(
        "calibrate_plan_projection_matches",
        not mismatches,
        summarize(mismatches)
        if mismatches
        else "plan scalars and shared preflight components match",
    )
    reference_only_plan = sorted(set(reference_plan) - set(bitinf_plan))
    bitinf_only_plan = sorted(set(bitinf_plan) - set(reference_plan))
    case.add_raw(
        "calibrate_plan",
        {
            "mismatches": mismatches,
            "bitinf_only_plan_keys": bitinf_only_plan,
            "reference_only_plan_keys": reference_only_plan,
        },
    )
    if reference_only_plan or bitinf_only_plan:
        case.gap(
            "engine calibrate plan fields: Reference-only "
            + (", ".join(reference_only_plan) or "none")
            + "; BitInf-only "
            + (", ".join(bitinf_only_plan) or "none")
        )
    case.gap(
        "The live --measure/--apply/--rollback calibration paths need an engine and "
        "are not exercised; only the read-only --plan preflight is compared."
    )


def _find_desktop_binary(ctx: Context) -> Path | None:
    name = "bitinf-desktop" + (".exe" if os.name == "nt" else "")
    candidates: list[Path] = []
    override = os.environ.get("BITINF_DESKTOP_BIN")
    if override:
        candidates.append(Path(override))
    candidates.append(ctx.bitinf.parent / name)
    candidates.append(REPO_ROOT / "target" / "debug" / name)
    candidates.append(REPO_ROOT / "target" / "release" / name)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def case_desktop_check(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    desktop = _find_desktop_binary(ctx)
    if desktop is None:
        case.unsupported(
            "bitinf_desktop_binary",
            "bitinf-desktop was not found beside the CLI, in target/{debug,release}, "
            "or via BITINF_DESKTOP_BIN.",
        )
        return
    help_result = ctx.run([str(desktop), "--help"])
    check_result = ctx.run([str(desktop), "--check"])
    help_text = ctx.norm.text(help_result["stdout"])
    check_text = ctx.norm.text(check_result["stdout"])
    help_ok = (
        help_result["exit_code"] == 0
        and "Usage: bitinf-desktop" in help_text
        and "--check" in help_text
        and "--model" in help_text
        and "--url" in help_text
    )
    check_ok = (
        check_result["exit_code"] == 0
        and "bitinf-desktop check: ok" in check_text
        and "mode: embedded" in check_text
        and "routes: / => 200, /health => 200, /web/app.js => 200" in check_text
        and re.search(r"ui: \d+ embedded assets, \d+ bytes", check_text) is not None
    )
    case.check(
        "desktop_help_contract",
        help_ok,
        f"exit={help_result['exit_code']}, usage={'Usage: bitinf-desktop' in help_text}, "
        f"has_check={'--check' in help_text}, has_model={'--model' in help_text}",
    )
    case.check(
        "desktop_headless_check_contract",
        check_ok,
        f"exit={check_result['exit_code']}, ok_marker="
        f"{'bitinf-desktop check: ok' in check_text}, routes="
        f"{'routes: / => 200, /health => 200, /web/app.js => 200' in check_text}, "
        f"ui_assets={re.search(r'ui: [0-9]+ embedded assets, [0-9]+ bytes', check_text) is not None}",
    )
    case.add_raw(
        "desktop",
        {
            "binary": "bitinf-desktop",
            "help_exit": help_result["exit_code"],
            "help_contract": help_ok,
            "check_exit": check_result["exit_code"],
            "check_contract": check_ok,
        },
    )
    case.unsupported(
        "reference_desktop_cli_parity",
        "The Reference baseline ships desktop app sources (Tauri) but no equivalent "
        "bitinf-desktop CLI; only BitInf's headless --help/--check contract is asserted. "
        "No GUI window is opened by --check.",
    )



def case_nested_models_actions(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"]
    install = ctx.fixtures["install"]

    explain_bitinf = ctx.run_bitinf(
        [
            "models",
            "explain",
            "IQ3_S",
            "--family",
            "qwen",
            "--data-dir",
            str(root / "data"),
            "--output",
            "json",
        ]
    )
    explain_reference = ctx.run_reference(
        [
            "models",
            "explain",
            "IQ3_S",
            "--family",
            "qwen",
            "--data-dir",
            str(root / "data"),
            "--output",
            "json",
        ]
    )
    case.add_result("bitinf_models_explain", explain_bitinf, ctx.norm)
    case.add_result("reference_models_explain", explain_reference, ctx.norm)
    explain_values = {}
    for label, result in (("bitinf", explain_bitinf), ("reference", explain_reference)):
        parsed = _json_body(result["stdout"])
        explain_values[label] = {
            "exit": result["exit_code"],
            "ok": parsed.get("ok") if isinstance(parsed, dict) else None,
            "keys": sorted(parsed) if isinstance(parsed, dict) else [],
        }
    case.check(
        "models_explain_report_parity",
        explain_bitinf["exit_code"] == explain_reference["exit_code"] == 0
        and explain_values["bitinf"]["ok"] is True,
        f"BitInf exit={explain_values['bitinf']['exit']} ok="
        f"{explain_values['bitinf']['ok']}; Reference exit="
        f"{explain_values['reference']['exit']} ok={explain_values['reference']['ok']}",
    )

    import_bitinf = ctx.run_bitinf(
        ["models", "import", str(ctx.fixtures["gguf_folder"]), "--plan", "--output", "json"]
    )
    import_reference = ctx.run_reference(
        ["models", "import", str(ctx.fixtures["gguf_folder"]), "--plan", "--output", "json"]
    )
    import_values = {}
    for label, result in (("bitinf", import_bitinf), ("reference", import_reference)):
        parsed = _json_body(result["stdout"])
        import_values[label] = {
            "exit": result["exit_code"],
            "ok": parsed.get("ok") if isinstance(parsed, dict) else None,
            "plan_kind": type(parsed.get("plan")).__name__
            if isinstance(parsed, dict)
            else None,
        }
    case.check(
        "models_import_plan_refusal_parity",
        import_bitinf["exit_code"] == import_reference["exit_code"] == 5
        and import_values["bitinf"]["ok"] is False
        and import_values["reference"]["ok"] is False
        and import_values["bitinf"]["plan_kind"] == import_values["reference"]["plan_kind"]
        == "dict",
        f"BitInf={import_values['bitinf']}; Reference={import_values['reference']}",
    )
    case.gap(
        "models import --plan output schemas differ (BitInf scan preview vs Reference "
        "catalog/adoption plan); only the exit=5/dict-plan refusal contract is compared."
    )

    remove_bitinf = ctx.run_bitinf(
        ["models", "remove", "demo", "--install-dir", str(install), "--output", "json"]
    )
    remove_reference = ctx.run_reference(
        ["models", "remove", "demo", "--install-dir", str(install), "--output", "json"]
    )
    reset_bitinf = ctx.run_bitinf(
        ["models", "reset", "demo", "--install-dir", str(install), "--output", "json"]
    )
    reset_reference = ctx.run_reference(
        ["models", "reset", "demo", "--install-dir", str(install), "--output", "json"]
    )
    remove_values = {
        "bitinf_exit": remove_bitinf["exit_code"],
        "reference_exit": remove_reference["exit_code"],
        "bitinf_ok": (_json_body(remove_bitinf["stdout"]) or {}).get("ok"),
        "reference_ok": (_json_body(remove_reference["stdout"]) or {}).get("ok"),
    }
    reset_values = {
        "bitinf_exit": reset_bitinf["exit_code"],
        "reference_exit": reset_reference["exit_code"],
        "bitinf_ok": (_json_body(reset_bitinf["stdout"]) or {}).get("ok"),
        "reference_ok": (_json_body(reset_reference["stdout"]) or {}).get("ok"),
    }
    case.check(
        "models_remove_dry_run_exit_codes_match",
        remove_bitinf["exit_code"] == remove_reference["exit_code"],
        f"BitInf exit={remove_values['bitinf_exit']}; "
        f"Reference exit={remove_values['reference_exit']} (BitInf reports the ownership "
        "check is not ported)",
    )
    case.check(
        "models_reset_dry_run_exit_codes_match",
        reset_bitinf["exit_code"] == reset_reference["exit_code"],
        f"BitInf exit={reset_values['bitinf_exit']}; "
        f"Reference exit={reset_values['reference_exit']} (BitInf reports the defaults/"
        "plan logic is not ported)",
    )
    case.add_raw(
        "models_actions",
        {
            "explain": explain_values,
            "import_plan": import_values,
            "remove": remove_values,
            "reset": reset_values,
        },
    )
    case.gap(
        "Reference models explain/remove/reset are implemented (cli.py handlers + "
        "reference_control/models.py, model_reset.py); BitInf nested_cmd currently "
        "reports explain/remove/reset as not ported. import --plan parses GGUF "
        "headers but catalog adoption is not ported."
    )


def case_nested_components_library_actions(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    empty = ctx.fixtures["root"] / "empty-components-library"
    empty.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    engines_bitinf = ctx.run_bitinf(
        ["components", "engines", "--components-dir", str(empty), "--output", "json"]
    )
    engines_reference = ctx.run_reference(
        ["components", "engines", "--components-dir", str(empty), "--output", "json"]
    )
    shared_ok = False
    try:
        bitinf_value = ctx.norm.obj(json.loads(engines_bitinf["stdout"]))
        reference_value = ctx.norm.obj(json.loads(engines_reference["stdout"]))
        shared_ok = (
            engines_bitinf["exit_code"]
            == engines_reference["exit_code"]
            == 0
            and bitinf_value.get("schema_version") == reference_value.get("schema_version") == 1
            and bitinf_value.get("ok") is True
            and reference_value.get("ok") is True
            and bitinf_value.get("components_dir") == reference_value.get("components_dir")
        )
        results["engines"] = {
            "bitinf_keys": sorted(bitinf_value),
            "reference_keys": sorted(reference_value),
        }
    except (json.JSONDecodeError, TypeError):
        shared_ok = False
    case.check(
        "components_engines_envelope_matches",
        shared_ok,
        f"bitinf exit={engines_bitinf['exit_code']}, reference exit="
        f"{engines_reference['exit_code']}; both schema_version=1/ok=true with the same dir",
    )

    negative = [
        (
            "use_missing",
            ["components", "use", "missing", "--components-dir", str(empty), "--output", "json"],
        ),
        (
            "remove_missing",
            ["components", "remove", "missing", "--components-dir", str(empty), "--output", "json"],
        ),
        (
            "rollback_empty",
            ["components", "rollback", "--components-dir", str(empty), "--output", "json"],
        ),
        (
            "install_file_missing",
            [
                "components",
                "install-file",
                str(ctx.fixtures["root"] / "missing.pkg"),
                "--components-dir",
                str(empty),
                "--output",
                "json",
            ],
        ),
    ]
    for label, args in negative:
        bitinf = ctx.run_bitinf(args)
        reference = ctx.run_reference(args)
        bitinf_val = _json_body(bitinf["stdout"])
        reference_val = _json_body(reference["stdout"])
        bitinf_error = bitinf_val.get("error", {}) if isinstance(bitinf_val, dict) else {}
        reference_error = reference_val.get("error", {}) if isinstance(reference_val, dict) else {}
        case.check(
            f"{label}_refusal_exit_codes_match",
            bitinf["exit_code"] == reference["exit_code"],
            f"BitInf exit={bitinf['exit_code']} code="
            f"{bitinf_error.get('code') if isinstance(bitinf_error, dict) else None}; "
            f"Reference exit={reference['exit_code']} code="
            f"{reference_error.get('code') if isinstance(reference_error, dict) else None}",
        )
        results[label] = {
            "bitinf_exit": bitinf["exit_code"],
            "reference_exit": reference["exit_code"],
            "bitinf_ok": bitinf_val.get("ok") if isinstance(bitinf_val, dict) else None,
            "reference_ok": reference_val.get("ok") if isinstance(reference_val, dict) else None,
        }
    case.add_raw("components_library_actions", results)
    case.gap(
        "components use/remove/rollback/install-file negative paths differ in exit "
        "codes (BitInf 5 for missing installs, Reference 2; install-file BitInf 2 vs "
        "Reference 5). Positive engine activation/download flows are not run offline."
    )


def case_nested_runtime_plan(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    config = ctx.fixtures["config"]

    def run_side(runner) -> dict[str, dict[str, Any]]:
        _reset_home(ctx)
        results: dict[str, dict[str, Any]] = {}

        def call(name: str, args: list[str]) -> None:
            results[name] = runner(args)

        call(
            "profile_create",
            ["profile", "create", "demo", "--from-config", str(config), "--output", "json"],
        )
        call(
            "runtime_start_plan",
            ["runtime", "start", "--profile", "demo", "--plan", "--output", "json"],
        )
        call(
            "runtime_status",
            ["runtime", "status", "--profile", "demo", "--output", "json"],
        )
        call(
            "runtime_stop_plan",
            ["runtime", "stop", "--profile", "demo", "--plan", "--output", "json"],
        )
        call("runtime_cleanup", ["runtime", "cleanup", "--output", "json"])
        return results

    # runtime start --plan imports the launch/server modules, which need
    # Reference's optional server packages; use the detected server interpreter
    # for the reference side when it exists.
    if ctx.server_python is not None and ctx.reference_entry is not None:
        reference_runner = lambda args: ctx.run(
            [ctx.server_python, str(ctx.reference_entry), *args]
        )
    else:
        reference_runner = ctx.run_reference
    reference_results = run_side(reference_runner)
    bitinf_results = run_side(ctx.run_bitinf)

    def parsed(result: dict[str, Any]) -> Any:
        return _json_body(result["stdout"])

    create_ok = False
    try:
        create_ok = _normalized_state_payload(
            ctx, bitinf_results["profile_create"]["stdout"]
        ) == _normalized_state_payload(ctx, reference_results["profile_create"]["stdout"])
    except (json.JSONDecodeError, TypeError):
        create_ok = False
    case.check(
        "runtime_fixture_profile_create_matches",
        create_ok
        and bitinf_results["profile_create"]["exit_code"]
        == reference_results["profile_create"]["exit_code"]
        == 0,
        f"BitInf exit={bitinf_results['profile_create']['exit_code']}, "
        f"Reference exit={reference_results['profile_create']['exit_code']}, "
        f"payload_equal={create_ok}",
    )

    start_bitinf = parsed(bitinf_results["runtime_start_plan"])
    start_reference = parsed(reference_results["runtime_start_plan"])
    case.check(
        "runtime_start_plan_succeeds",
        bitinf_results["runtime_start_plan"]["exit_code"]
        == reference_results["runtime_start_plan"]["exit_code"]
        == 0
        and isinstance(start_bitinf, dict)
        and isinstance(start_reference, dict)
        and start_bitinf.get("ok") is True
        and start_reference.get("ok") is True
        and "plan" in start_bitinf
        and "plan" in start_reference,
        f"BitInf keys={sorted(start_bitinf) if isinstance(start_bitinf, dict) else None}; "
        f"Reference keys={sorted(start_reference) if isinstance(start_reference, dict) else None}",
    )

    status_bitinf = parsed(bitinf_results["runtime_status"])
    status_reference = parsed(reference_results["runtime_status"])
    case.check(
        "runtime_status_stopped_parity",
        bitinf_results["runtime_status"]["exit_code"]
        == reference_results["runtime_status"]["exit_code"]
        == 0
        and isinstance(status_bitinf, dict)
        and status_bitinf.get("ok") is True
        and status_reference.get("state") == "stopped",
        f"BitInf exit={bitinf_results['runtime_status']['exit_code']} "
        f"ok={status_bitinf.get('ok') if isinstance(status_bitinf, dict) else None}; "
        f"Reference exit={reference_results['runtime_status']['exit_code']} "
        f"state={status_reference.get('state') if isinstance(status_reference, dict) else None}",
    )

    stop_bitinf = parsed(bitinf_results["runtime_stop_plan"])
    stop_reference = parsed(reference_results["runtime_stop_plan"])
    case.check(
        "runtime_stop_plan_refusal_codes_match",
        bitinf_results["runtime_stop_plan"]["exit_code"]
        == reference_results["runtime_stop_plan"]["exit_code"],
        f"BitInf exit={bitinf_results['runtime_stop_plan']['exit_code']} "
        f"ok={stop_bitinf.get('ok') if isinstance(stop_bitinf, dict) else None}; "
        f"Reference exit={reference_results['runtime_stop_plan']['exit_code']} "
        f"ok={stop_reference.get('ok') if isinstance(stop_reference, dict) else None}",
    )

    cleanup_bitinf = parsed(bitinf_results["runtime_cleanup"])
    cleanup_reference = parsed(reference_results["runtime_cleanup"])
    case.check(
        "runtime_cleanup_envelope_matches",
        bitinf_results["runtime_cleanup"]["exit_code"]
        == reference_results["runtime_cleanup"]["exit_code"]
        == 0
        and isinstance(cleanup_bitinf, dict)
        and isinstance(cleanup_reference, dict)
        and cleanup_bitinf.get("schema_version")
        == cleanup_reference.get("schema_version")
        == 1
        and cleanup_bitinf.get("ok") is True
        and cleanup_reference.get("ok") is True,
        f"BitInf keys={sorted(cleanup_bitinf) if isinstance(cleanup_bitinf, dict) else None}; "
        f"Reference keys={sorted(cleanup_reference) if isinstance(cleanup_reference, dict) else None}",
    )
    case.add_raw(
        "runtime_actions",
        {
            "start_plan": {
                "bitinf_exit": bitinf_results["runtime_start_plan"]["exit_code"],
                "reference_exit": reference_results["runtime_start_plan"]["exit_code"],
                "bitinf_keys": sorted(start_bitinf) if isinstance(start_bitinf, dict) else None,
                "reference_keys": sorted(start_reference) if isinstance(start_reference, dict) else None,
                "reference_stderr": short(
                    ctx.norm.text(reference_results["runtime_start_plan"]["stderr"])
                )
                if reference_results["runtime_start_plan"]["exit_code"] != 0
                else "",
            },
            "status": {
                "bitinf_exit": bitinf_results["runtime_status"]["exit_code"],
                "reference_exit": reference_results["runtime_status"]["exit_code"],
                "bitinf_ok": status_bitinf.get("ok") if isinstance(status_bitinf, dict) else None,
                "reference_state": status_reference.get("state") if isinstance(status_reference, dict) else None,
            },
            "stop_plan": {
                "bitinf_exit": bitinf_results["runtime_stop_plan"]["exit_code"],
                "reference_exit": reference_results["runtime_stop_plan"]["exit_code"],
            },
            "cleanup": {
                "bitinf_exit": bitinf_results["runtime_cleanup"]["exit_code"],
                "reference_exit": reference_results["runtime_cleanup"]["exit_code"],
            },
        },
    )
    case.gap(
        "Reference runtime start --plan emits a nested launch plan while BitInf emits a "
        "flat {kind, plan:true, would_start} plan; only ok/plan presence is compared. "
        "BitInf runtime status requires an owned launch-state file and exits 5 when "
        "none exists, while Reference reports {ok:true,state:'stopped'}; stop --plan "
        "exit 6 (Reference runtime_not_owned) vs 5 (BitInf missing instance). "
        "Live ownership/daemon lifecycle is not ported."
    )


def case_api_extension_routes(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    summaries: dict[str, Any] = {}
    try:
        def model_for(base: str) -> str:
            status, headers, body = http_request("GET", base + "/health")
            parsed = _json_body(body)
            if isinstance(parsed, dict) and isinstance(parsed.get("model"), str) and parsed["model"]:
                return parsed["model"]
            return "unknown"

        settings_values = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, headers, body = http_request("GET", base + "/settings")
            settings_values[label] = (status, _json_body(body))
            summaries.setdefault("settings_get", {})[label] = {
                "status": status,
                "body": _api_clean(ctx, _json_body(body)),
            }
        case.check(
            "settings_get_shared_contract",
            settings_values["reference"][0] == settings_values["bitinf"][0] == 200
            and isinstance(settings_values["reference"][1], dict)
            and isinstance(settings_values["bitinf"][1], dict)
            and settings_values["reference"][1].get("shared") is False
            and settings_values["bitinf"][1].get("shared") is False
            and settings_values["reference"][1].get("defaults") == {}
            and settings_values["bitinf"][1].get("defaults") == {},
            f"Reference={short(settings_values['reference'])}; BitInf={short(settings_values['bitinf'])}",
        )

        settings_post = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, headers, body = http_request("POST", base + "/settings", {})
            settings_post[label] = (status, _json_body(body))
            summaries.setdefault("settings_post", {})[label] = {
                "status": status,
                "body": _api_clean(ctx, _json_body(body)),
            }
        case.check(
            "settings_post_invalid_body_envelope",
            settings_post["reference"][0] == settings_post["bitinf"][0] == 400
            and settings_post["reference"][1] == settings_post["bitinf"][1]
            and isinstance(settings_post["bitinf"][1], dict)
            and settings_post["bitinf"][1].get("error", {}).get("type")
            == "invalid_request_error",
            f"Reference={short(settings_post['reference'])}; BitInf={short(settings_post['bitinf'])}",
        )

        mcp_values = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, headers, body = http_request("GET", base + "/mcp")
            mcp_values[label] = (status, _json_body(body))
            summaries.setdefault("mcp", {})[label] = {
                "status": status,
                "servers": _json_body(body).get("servers")
                if isinstance(_json_body(body), dict)
                else None,
                "tools": _json_body(body).get("tools")
                if isinstance(_json_body(body), dict)
                else None,
            }
        case.check(
            "mcp_status_shared_contract",
            mcp_values["reference"][0] == mcp_values["bitinf"][0] == 200
            and isinstance(mcp_values["reference"][1], dict)
            and isinstance(mcp_values["bitinf"][1], dict)
            and mcp_values["reference"][1].get("servers") == []
            and mcp_values["bitinf"][1].get("servers") == []
            and mcp_values["reference"][1].get("tools") == 0
            and mcp_values["bitinf"][1].get("tools") == 0,
            f"Reference={short(mcp_values['reference'])}; BitInf={short(mcp_values['bitinf'])}",
        )

        model_retrieve: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            model = model_for(base)
            status, headers, body = http_request(
                "GET", base + "/v1/models/" + model
            )
            parsed = _json_body(body)
            model_retrieve[label] = {
                "status": status,
                "model": model,
                "body_id": parsed.get("id") if isinstance(parsed, dict) else None,
                "object": parsed.get("object") if isinstance(parsed, dict) else None,
                "owned_by": parsed.get("owned_by") if isinstance(parsed, dict) else None,
                "keys": sorted(parsed) if isinstance(parsed, dict) else [],
            }
            summaries.setdefault("model_retrieve", {})[label] = model_retrieve[label]
        case.check(
            "model_retrieve_success_contract",
            all(
                item["status"] == 200
                and item["body_id"] == item["model"]
                and item["object"] == "model"
                and isinstance(item["owned_by"], str)
                and item["owned_by"]
                for item in model_retrieve.values()
            ),
            f"Reference={model_retrieve.get('reference')}; BitInf={model_retrieve.get('bitinf')}",
        )

        # BitInf-only extension routes (Reference baseline has no /mcp/tools, /stats,
        # /api/expert-heat, /api/requests, /v1/images/status or /api/monitor/status).
        extension_checks: dict[str, bool] = {}
        extension_summaries: dict[str, Any] = {}
        for path in (
            "/mcp/tools",
            "/api/expert-heat",
            "/api/requests",
            "/stats",
            "/api/monitor/status",
            "/v1/images/status",
        ):
            status, headers, body = http_request("GET", bitinf_base + path)
            parsed = _json_body(body)
            ok = status == 200 and isinstance(parsed, dict)
            extension_checks[path] = ok
            extension_summaries[path] = {
                "status": status,
                "keys": sorted(parsed) if isinstance(parsed, dict) else [],
            }
        status, headers, body = http_request(
            "POST", bitinf_base + "/mcp/call", {}
        )
        parsed = _json_body(body)
        mcp_call_ok = (
            status == 400
            and isinstance(parsed, dict)
            and parsed.get("error", {}).get("type") == "invalid_request_error"
        )
        extension_checks["/mcp/call"] = mcp_call_ok
        extension_summaries["/mcp/call"] = {
            "status": status,
            "keys": sorted(parsed) if isinstance(parsed, dict) else [],
        }
        case.check(
            "bitinf_extension_routes_contract",
            all(extension_checks.values()),
            f"checks={extension_checks}",
        )
        summaries["extension_routes"] = extension_summaries
        case.add_raw("routes", summaries)
        case.unsupported(
            "reference_extension_route_parity",
            "Reference baseline has no /mcp/tools, /stats, /api/expert-heat, "
            "/api/requests, /api/monitor/status, /v1/images/status or /mcp/call "
            "endpoint; only BitInf's own extension contracts are checked. "
            "Reference /mcp returns {servers,tools}, BitInf adds settings defaults.",
        )
        case.gap(
            "Reference legacy routes not exposed by BitInf: /v1/telemetry, /v1/load, "
            "/v1/unload, /v1/vram, /slots, /props, /status, /completion, "
            "/api-monitor, /metrics/prometheus, /v1/images/files/{id}. "
            "/config cannot be compared in the engine-less fixture: Reference answers "
            "404 'started without a run config' while BitInf answers 503 "
            "'runtime config is not attached'."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)



def case_api_legacy_routes(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    summaries: dict[str, Any] = {}
    try:
        def probe(
            method: str, path: str, body: Any = None, raw: str | None = None
        ) -> dict[str, tuple[int, dict[str, str], Any, str]]:
            results: dict[str, tuple[int, dict[str, str], Any, str]] = {}
            for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
                status, headers, text = http_request(
                    method,
                    base + path,
                    raw if raw is not None else body,
                    timeout=30.0,
                )
                results[label] = (status, headers, _json_body(text), text)
            return results

        # /v1/telemetry
        telemetry = probe("GET", "/v1/telemetry")
        telemetry_ok = True
        for label, (status, headers, parsed, text) in telemetry.items():
            if not (
                status == 200
                and isinstance(parsed, dict)
                and parsed.get("schema_version") == 1
                and isinstance(parsed.get("instance"), dict)
                and isinstance(parsed.get("model"), dict)
                and isinstance(parsed.get("work"), dict)
            ):
                telemetry_ok = False
            summaries.setdefault("telemetry", {})[label] = {
                "status": status,
                "content_type": headers.get("content-type"),
                "keys": sorted(parsed) if isinstance(parsed, dict) else None,
            }
        case.check(
            "v1_telemetry_contract",
            telemetry_ok,
            f"Reference={summaries['telemetry'].get('reference')}; "
            f"BitInf={summaries['telemetry'].get('bitinf')}",
        )

        # /v1/load and /v1/unload
        for route in ("/v1/load", "/v1/unload"):
            results = probe("POST", route, {})
            ok = True
            for label, (status, headers, parsed, text) in results.items():
                if not (
                    status == 200
                    and isinstance(parsed, dict)
                    and isinstance(parsed.get("status"), str)
                ):
                    ok = False
                summaries.setdefault(route, {})[label] = {
                    "status": status,
                    "status_field": parsed.get("status") if isinstance(parsed, dict) else None,
                    "loaded": parsed.get("loaded") if isinstance(parsed, dict) else None,
                }
            case.check(
                f"{route.lstrip('/').replace('/', '_')}_contract",
                ok,
                f"Reference={summaries[route].get('reference')}; "
                f"BitInf={summaries[route].get('bitinf')}",
            )

        # /v1/vram
        vram = probe("POST", "/v1/vram", {"reserve_mib": 0})
        vram_ok = True
        for label, (status, headers, parsed, text) in vram.items():
            error = parsed.get("error") if isinstance(parsed, dict) else None
            if not (
                status == 400
                and isinstance(error, dict)
                and error.get("type") == "invalid_request_error"
                and isinstance(error.get("message"), str)
            ):
                vram_ok = False
            summaries.setdefault("vram", {})[label] = {
                "status": status,
                "error_type": error.get("type") if isinstance(error, dict) else None,
                "message": error.get("message") if isinstance(error, dict) else None,
            }
        case.check(
            "v1_vram_contract",
            vram_ok,
            f"Reference={summaries['vram'].get('reference')}; "
            f"BitInf={summaries['vram'].get('bitinf')}",
        )

        # /slots
        slots = probe("GET", "/slots")
        slots_ok = True
        for label, (status, headers, parsed, text) in slots.items():
            if not (
                status == 200
                and isinstance(parsed, list)
                and all(isinstance(item, dict) for item in parsed)
            ):
                slots_ok = False
            summaries.setdefault("slots", {})[label] = {
                "status": status,
                "is_list": isinstance(parsed, list),
                "count": len(parsed) if isinstance(parsed, list) else None,
                "first_keys": sorted(parsed[0]) if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict) else [],
            }
        case.check(
            "slots_contract",
            slots_ok,
            f"Reference={summaries['slots'].get('reference')}; "
            f"BitInf={summaries['slots'].get('bitinf')}",
        )

        # /props
        props = probe("GET", "/props")
        props_ok = True
        for label, (status, headers, parsed, text) in props.items():
            if not (
                status == 200
                and isinstance(parsed, dict)
                and "default_generation_settings" in parsed
                and "total_slots" in parsed
                and "model_alias" in parsed
            ):
                props_ok = False
            summaries.setdefault("props", {})[label] = {
                "status": status,
                "keys": sorted(parsed) if isinstance(parsed, dict) else None,
                "model_alias": parsed.get("model_alias") if isinstance(parsed, dict) else None,
                "total_slots": parsed.get("total_slots") if isinstance(parsed, dict) else None,
            }
        case.check(
            "props_contract",
            props_ok,
            f"Reference={summaries['props'].get('reference')}; "
            f"BitInf={summaries['props'].get('bitinf')}",
        )

        # /status
        status_route = probe("GET", "/status")
        status_ok = True
        for label, (status, headers, parsed, text) in status_route.items():
            if not (
                status == 200
                and isinstance(parsed, dict)
                and isinstance(parsed.get("busy"), bool)
                and isinstance(parsed.get("queued"), int)
            ):
                status_ok = False
            summaries.setdefault("status", {})[label] = {
                "status": status,
                "busy": parsed.get("busy") if isinstance(parsed, dict) else None,
                "queued": parsed.get("queued") if isinstance(parsed, dict) else None,
            }
        case.check(
            "legacy_status_contract",
            status_ok,
            f"Reference={summaries['status'].get('reference')}; "
            f"BitInf={summaries['status'].get('bitinf')}",
        )

        # /completion
        completion = probe(
            "POST",
            "/completion",
            {"prompt": "hi", "n_predict": 1, "stream": False},
        )
        completion_ok = True
        for label, (status, headers, parsed, text) in completion.items():
            error = parsed.get("error") if isinstance(parsed, dict) else None
            if not (
                status == 404
                and isinstance(error, dict)
                and "hy4-flash" in str(error.get("message", ""))
            ):
                completion_ok = False
            summaries.setdefault("completion", {})[label] = {
                "status": status,
                "error_message": error.get("message") if isinstance(error, dict) else None,
            }
        case.check(
            "completion_contract",
            completion_ok,
            f"Reference={summaries['completion'].get('reference')}; "
            f"BitInf={summaries['completion'].get('bitinf')}",
        )

        # /metrics/prometheus
        prometheus = probe("GET", "/metrics/prometheus")
        prometheus_ok = True
        for label, (status, headers, parsed, text) in prometheus.items():
            if not (
                status == 200
                and headers.get("content-type", "").startswith("text/plain")
                and ("# HELP" in text or "llamacpp:" in text)
            ):
                prometheus_ok = False
            summaries.setdefault("metrics_prometheus", {})[label] = {
                "status": status,
                "content_type": headers.get("content-type"),
                "has_help": "# HELP" in text,
                "has_llamacpp": "llamacpp:" in text,
            }
        case.check(
            "metrics_prometheus_contract",
            prometheus_ok,
            f"Reference={summaries['metrics_prometheus'].get('reference')}; "
            f"BitInf={summaries['metrics_prometheus'].get('bitinf')}",
        )

        # /models alias
        models_alias = probe("GET", "/models")
        models_ok = True
        for label, (status, headers, parsed, text) in models_alias.items():
            data = parsed.get("data") if isinstance(parsed, dict) else None
            if not (
                status == 200
                and isinstance(parsed, dict)
                and parsed.get("object") == "list"
                and isinstance(data, list)
            ):
                models_ok = False
            summaries.setdefault("models_alias", {})[label] = {
                "status": status,
                "object": parsed.get("object") if isinstance(parsed, dict) else None,
                "data_count": len(data) if isinstance(data, list) else None,
            }
        case.check(
            "models_alias_contract",
            models_ok,
            f"Reference={summaries['models_alias'].get('reference')}; "
            f"BitInf={summaries['models_alias'].get('bitinf')}",
        )

        # /v1/v1/messages alias
        alias = probe("POST", "/v1/v1/messages", raw="{not json")
        alias_ok = True
        for label, (status, headers, parsed, text) in alias.items():
            error = parsed.get("error") if isinstance(parsed, dict) else None
            if not (
                status == 400
                and isinstance(parsed, dict)
                and parsed.get("type") == "error"
                and isinstance(parsed.get("request_id"), str)
                and isinstance(error, dict)
                and error.get("type") == "invalid_request_error"
            ):
                alias_ok = False
            summaries.setdefault("v1_v1_messages_alias", {})[label] = {
                "status": status,
                "body_keys": sorted(parsed) if isinstance(parsed, dict) else None,
                "request_id_header": bool(headers.get("request-id")),
            }
        case.check(
            "v1_v1_messages_alias_contract",
            alias_ok,
            f"Reference={summaries['v1_v1_messages_alias'].get('reference')}; "
            f"BitInf={summaries['v1_v1_messages_alias'].get('bitinf')}",
        )

        case.add_raw("legacy_routes", summaries)
        case.gap(
            "BitInf currently has no legacy route handlers for /v1/telemetry, "
            "/v1/load, /v1/unload, /v1/vram, /slots, /props, /status, /completion, "
            "/metrics/prometheus, /models or the /v1/v1/messages alias; its fallback "
            "returns 404 {\"error\":{\"message\":\"not found\"}} for all of them. "
            "Expected responses above come from the Reference mock server; /completion "
            "with the mock engine is itself a 404 (hy4-flash only)."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_downloads_worker(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    help_bitinf = ctx.run_bitinf(["downloads", "worker", "--help"])
    help_reference = ctx.run_reference(["downloads", "worker", "--help"])
    bitinf_help = ctx.norm.text(help_bitinf["stdout"])
    reference_help = ctx.norm.text(help_reference["stdout"])
    case.add_result("bitinf_worker_help", help_bitinf, ctx.norm)
    case.add_result("reference_worker_help", help_reference, ctx.norm)
    case.check(
        "worker_help_exit_and_options",
        help_bitinf["exit_code"] == help_reference["exit_code"] == 0
        and "worker" in bitinf_help
        and "worker" in reference_help
        and "--owner-pid" in bitinf_help
        and "--owner-pid" in reference_help,
        f"bitinf exit={help_bitinf['exit_code']}, reference exit={help_reference['exit_code']}; "
        "both list --owner-pid",
    )
    case.gap(
        "BitInf worker help adds --state and --detach; Reference's hidden worker "
        "accepts only --owner-pid and reads <state_base>/downloads/queue.json."
    )

    state_reference = ctx.fixtures["root"] / "worker-state-reference"
    state_bitinf = ctx.fixtures["root"] / "worker-state-bitinf"
    shutil.rmtree(state_reference, ignore_errors=True)
    shutil.rmtree(state_bitinf, ignore_errors=True)
    state_reference.mkdir(parents=True, exist_ok=True)
    state_bitinf.mkdir(parents=True, exist_ok=True)
    reference_env = {"XDG_STATE_HOME": str(state_reference)}
    bitinf_env = {"XDG_STATE_HOME": str(state_bitinf)}
    worker_reference = ctx.run_reference(
        ["downloads", "worker"], env_extra=reference_env
    )
    worker_bitinf = ctx.run_bitinf(
        [
            "downloads",
            "worker",
            "--state",
            str(state_bitinf / "reference" / "downloads" / "queue.json"),
        ],
        env_extra=bitinf_env,
    )
    case.check(
        "worker_empty_queue_exits_zero",
        worker_reference["exit_code"] == worker_bitinf["exit_code"] == 0,
        f"Reference exit={worker_reference['exit_code']}, BitInf exit="
        f"{worker_bitinf['exit_code']}",
    )

    list_reference = ctx.run_reference(
        ["downloads", "list", "--output", "json"], env_extra=reference_env
    )
    list_bitinf = ctx.run_bitinf(
        [
            "downloads",
            "--output",
            "json",
            "list",
            "--state",
            str(state_bitinf / "reference" / "downloads" / "queue.json"),
        ],
        env_extra=bitinf_env,
    )
    list_reference_value = _json_body(list_reference["stdout"])
    list_bitinf_value = _json_body(list_bitinf["stdout"])
    items_reference = (
        list_reference_value.get("items", [])
        if isinstance(list_reference_value, dict)
        else None
    )
    items_bitinf = (
        list_bitinf_value.get("items", [])
        if isinstance(list_bitinf_value, dict)
        else None
    )
    case.check(
        "empty_queue_list_after_worker",
        list_reference["exit_code"] == list_bitinf["exit_code"] == 0
        and items_reference == []
        and items_bitinf == []
        and isinstance(list_reference_value, dict)
        and isinstance(list_bitinf_value, dict)
        and list_reference_value.get("ok") is True
        and list_bitinf_value.get("ok") is True,
        f"Reference exit={list_reference['exit_code']} items={items_reference}; "
        f"BitInf exit={list_bitinf['exit_code']} items={items_bitinf}",
    )
    case.add_raw(
        "worker",
        {
            "help": {
                "bitinf_exit": help_bitinf["exit_code"],
                "reference_exit": help_reference["exit_code"],
                "bitinf_has_state": "--state" in bitinf_help,
                "bitinf_has_detach": "--detach" in bitinf_help,
                "reference_has_state": "--state" in reference_help,
            },
            "empty_queue": {
                "bitinf_worker_exit": worker_bitinf["exit_code"],
                "reference_worker_exit": worker_reference["exit_code"],
                "bitinf_list_exit": list_bitinf["exit_code"],
                "reference_list_exit": list_reference["exit_code"],
                "bitinf_items": len(items_bitinf) if isinstance(items_bitinf, list) else None,
                "reference_items": len(items_reference) if isinstance(items_reference, list) else None,
            },
        },
    )
    case.unsupported(
        "worker_queued_item_parity",
        "Cross-implementation queued-item execution is not compared: Reference's "
        "worker child resolves catalog URLs from file keys through setup.downloader, "
        "while BitInf's worker consumes its own foreground queue request schema. "
        "Deterministic empty-queue lifecycle and the worker help/grammar are compared; "
        "a catalog-backed Reference download would require network/catalog fixtures.",
    )
    case.gap(
        "Reference's worker can run detached with background ownership; BitInf exposes "
        "--detach plus a foreground --state worker and has no Reference-format queue "
        "item execution path."
    )



def _json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def case_models_list_flags(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    install = ctx.fixtures["install"]
    b_inst = ctx.run_bitinf(
        ["models", "list", "--installed", "--install-dir", str(install), "--output", "json"]
    )
    s_inst = ctx.run_reference(
        ["models", "list", "--installed", "--install-dir", str(install), "--output", "json"]
    )
    b_val = _json_or_none(b_inst["stdout"])
    s_val = _json_or_none(s_inst["stdout"])
    b_rows = b_val.get("installed", []) if isinstance(b_val, dict) else []
    s_rows = s_val.get("models", []) if isinstance(s_val, dict) else []
    b_map = {
        row.get("id"): (row.get("name") or None, row.get("status"))
        for row in b_rows
        if isinstance(row, dict)
    }
    s_map = {
        row.get("id"): (row.get("name") or None, row.get("component_status"))
        for row in s_rows
        if isinstance(row, dict)
    }
    case.check(
        "models_installed_rows_match",
        b_inst["exit_code"] == s_inst["exit_code"] == 0
        and isinstance(b_val, dict)
        and isinstance(s_val, dict)
        and b_map == s_map
        and bool(b_map),
        f"BitInf exit={b_inst['exit_code']} rows={b_map}; "
        f"Reference exit={s_inst['exit_code']} rows={s_map}",
    )

    b_json = ctx.run_bitinf(
        ["models", "list", "--installed", "--install-dir", str(install), "--json"]
    )
    s_json = ctx.run_reference(
        ["models", "list", "--installed", "--install-dir", str(install), "--json"]
    )
    case.check(
        "models_json_alias_matches_output_json",
        b_json["exit_code"] == s_json["exit_code"] == 0
        and _json_or_none(b_json["stdout"]) == b_val
        and _json_or_none(s_json["stdout"]) == s_val,
        f"BitInf alias equal={_json_or_none(b_json['stdout']) == b_val}, "
        f"Reference alias equal={_json_or_none(s_json['stdout']) == s_val}",
    )

    url = ctx.telemetry.url
    b_served = ctx.run_bitinf(
        ["models", "list", "--served", "--url", url, "--output", "json"]
    )
    s_served = ctx.run_reference(
        ["models", "list", "--served", "--url", url, "--output", "json"]
    )
    b_served_val = _json_or_none(b_served["stdout"])
    s_served_val = _json_or_none(s_served["stdout"])
    b_served_ids = [
        item.get("id")
        for item in (
            b_served_val.get("served", {}).get("models", [])
            if isinstance(b_served_val, dict)
            and isinstance(b_served_val.get("served"), dict)
            else []
        )
        if isinstance(item, dict)
    ]
    s_served_ids = [
        item.get("id")
        for item in (
            s_served_val.get("models", []) if isinstance(s_served_val, dict) else []
        )
        if isinstance(item, dict)
    ]
    b_served_ok = (
        b_served_val.get("served", {}).get("ok")
        if isinstance(b_served_val, dict)
        and isinstance(b_served_val.get("served"), dict)
        else None
    )
    case.check(
        "models_served_models_match",
        b_served["exit_code"] == s_served["exit_code"] == 0
        and b_served_ids == s_served_ids == ["qwen3-30b"]
        and b_served_ok is True,
        f"BitInf exit={b_served['exit_code']} served_ok={b_served_ok} ids={b_served_ids}; "
        f"Reference exit={s_served['exit_code']} ids={s_served_ids}",
    )
    case.add_raw(
        "models_flags",
        {
            "installed": {
                "bitinf_exit": b_inst["exit_code"],
                "reference_exit": s_inst["exit_code"],
                "ids": sorted(b_map),
            },
            "served": {
                "bitinf_exit": b_served["exit_code"],
                "reference_exit": s_served["exit_code"],
                "ids": b_served_ids,
            },
        },
    )
    case.gap(
        "BitInf's nested models list envelope is {kind:models_list, installed:[...], "
        "served:{url,ok,models}} while Reference uses {scope:installed_models/list, "
        "models:[...]} / {scope:served_current_instance, server, models, model_count}; "
        "the case compares installed id/name/status rows and served model ids."
    )


def case_profile_show_validate(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    config = ctx.fixtures["config"]

    def run_side(runner) -> dict[str, dict[str, Any]]:
        _reset_home(ctx)
        results: dict[str, dict[str, Any]] = {}
        results["create"] = runner(
            ["profile", "create", "demo", "--from-config", str(config), "--output", "json"]
        )
        results["show"] = runner(["profile", "show", "demo", "--output", "json"])
        results["validate"] = runner(
            ["profile", "validate", "demo", "--output", "json"]
        )
        return results

    # profile validate builds the launch plan, which imports Reference's server
    # modules; use the detected server interpreter for the reference side.
    if ctx.server_python is not None and ctx.reference_entry is not None:
        reference_runner = lambda args: ctx.run(
            [ctx.server_python, str(ctx.reference_entry), *args]
        )
    else:
        reference_runner = ctx.run_reference
    reference = run_side(reference_runner)
    bitinf = run_side(ctx.run_bitinf)
    s_show = _json_or_none(reference["show"]["stdout"])
    b_show = _json_or_none(bitinf["show"]["stdout"])
    s_val = _json_or_none(reference["validate"]["stdout"])
    b_val = _json_or_none(bitinf["validate"]["stdout"])

    s_rev = s_show.get("revision") if isinstance(s_show, dict) else None
    b_rev = b_show.get("revision") if isinstance(b_show, dict) else None
    case.check(
        "profile_show_shared_shape",
        reference["show"]["exit_code"] == bitinf["show"]["exit_code"] == 0
        and isinstance(s_show, dict)
        and isinstance(b_show, dict)
        and s_show.get("profile") == b_show.get("profile")
        and isinstance(s_rev, str)
        and isinstance(b_rev, str)
        and b_rev.startswith(s_rev),
        f"profile_equal={isinstance(s_show, dict) and isinstance(b_show, dict) and s_show.get('profile') == b_show.get('profile')}; "
        f"Reference revision len={len(s_rev) if isinstance(s_rev, str) else None}, "
        f"BitInf revision len={len(b_rev) if isinstance(b_rev, str) else None}, prefix={isinstance(s_rev, str) and isinstance(b_rev, str) and b_rev.startswith(s_rev)}",
    )

    s_plan = s_val.get("plan", {}) if isinstance(s_val, dict) else {}
    b_inspection = b_val.get("inspection", {}) if isinstance(b_val, dict) else {}
    s_plan_rev = s_plan.get("profile_revision") if isinstance(s_plan, dict) else None
    b_val_rev = b_val.get("revision") if isinstance(b_val, dict) else None
    case.check(
        "profile_validate_semantic_fields",
        reference["validate"]["exit_code"] == bitinf["validate"]["exit_code"] == 0
        and isinstance(s_val, dict)
        and isinstance(b_val, dict)
        and s_val.get("ok") is True
        and b_val.get("ok") is True
        and isinstance(s_plan, dict)
        and s_plan.get("profile") == (b_val.get("id") or b_val.get("reference"))
        and s_plan.get("source_config") == b_val.get("source_config")
        and isinstance(s_plan_rev, str)
        and isinstance(b_val_rev, str)
        and b_val_rev.startswith(s_plan_rev)
        and s_plan.get("model_name") == b_inspection.get("name"),
        f"Reference plan keys={sorted(s_plan) if isinstance(s_plan, dict) else None}; "
        f"BitInf keys={sorted(b_val) if isinstance(b_val, dict) else None}",
    )
    case.add_raw(
        "profile_show_validate",
        {
            "show": {
                "bitinf_exit": bitinf["show"]["exit_code"],
                "reference_exit": reference["show"]["exit_code"],
                "bitinf_keys": sorted(b_show) if isinstance(b_show, dict) else None,
                "reference_keys": sorted(s_show) if isinstance(s_show, dict) else None,
            },
            "validate": {
                "bitinf_exit": bitinf["validate"]["exit_code"],
                "reference_exit": reference["validate"]["exit_code"],
                "bitinf_keys": sorted(b_val) if isinstance(b_val, dict) else None,
                "reference_keys": sorted(s_val) if isinstance(s_val, dict) else None,
            },
        },
    )
    case.gap(
        "profile show: BitInf adds kind/path and returns a 64-hex revision while "
        "Reference returns only the 16-hex prefix; profile validate: BitInf returns a "
        "component inspection envelope (id/reference/status/inspection) while Reference "
        "returns {profile, revision, plan:{profile,profile_revision,source_config,"
        "model_name,effective,server_argv,engine_exe,engine_argv,notes}}."
    )


def case_components_engine_lifecycle(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    import hashlib
    import platform as _platform

    machine = _platform.machine().lower()
    if sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        plat, backend = "macos-arm64", "metal"
    elif sys.platform.startswith("linux"):
        plat = "linux-arm64" if machine in ("arm64", "aarch64") else "linux-x86_64"
        backend = "cpu"
    else:
        plat, backend = "windows-x86_64", "cpu"
    folder = f"0.1.45-{plat}-{backend}"

    def make_components(name: str) -> Path:
        comp = ctx.fixtures["root"] / name
        shutil.rmtree(comp, ignore_errors=True)
        pkg = comp / "engine" / folder
        pkg.mkdir(parents=True, exist_ok=True)
        engine = pkg / "engine"
        data = b"#!/bin/sh\nexit 0\n"
        engine.write_bytes(data)
        engine.chmod(0o755)
        manifest = {
            "schema_version": 2,
            "id": f"{ctx.reference_token}-engine",
            "name": f"{ctx.reference_token}-engine",
            "version": "0.1.45",
            "platform": plat,
            "backend": backend,
            "archs": [backend],
            "min_driver": {},
            "build_id": "parity-fixture",
            "min_runtime": "0.1.0",
            "entrypoint": "engine",
            "files": [
                {
                    "path": "engine",
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "bytes": len(data),
                }
            ],
            "signature": None,
        }
        (pkg / "engine-component.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        return comp

    def extract_engine(parsed: Any) -> dict[str, Any] | None:
        if not isinstance(parsed, dict):
            return None
        rows: list[Any] = []
        if isinstance(parsed.get("engines"), list):
            rows = parsed["engines"]
        else:
            for family in parsed.get("families", []) if isinstance(parsed.get("families"), list) else []:
                if isinstance(family, dict) and isinstance(family.get("engines"), list):
                    rows.extend(family["engines"])
        for row in rows:
            if isinstance(row, dict) and row.get("version") == "0.1.45":
                return row
        return None

    def active_of(parsed: Any, row: dict[str, Any] | None) -> Any:
        if not isinstance(parsed, dict):
            return None
        if "active" in parsed and parsed.get("active") is not None:
            return parsed.get("active")
        return row.get("active") if isinstance(row, dict) else None

    def run_side(runner, side: str) -> dict[str, Any]:
        comp = make_components(f"components-lifecycle-{side}")
        engines_before = runner(
            ["components", "engines", "--components-dir", str(comp), "--output", "json"]
        )
        use = runner(
            [
                "components",
                "use",
                "0.1.45",
                "--components-dir",
                str(comp),
                "--output",
                "json",
            ]
        )
        engines_after = runner(
            ["components", "engines", "--components-dir", str(comp), "--output", "json"]
        )
        rollback = runner(
            ["components", "rollback", "--components-dir", str(comp), "--output", "json"]
        )
        update_help = runner(["components", "update", "--help"])
        return {
            "engines_before": engines_before,
            "use": use,
            "engines_after": engines_after,
            "rollback": rollback,
            "update_help": update_help,
        }

    reference = run_side(ctx.run_reference, "reference")
    bitinf = run_side(ctx.run_bitinf, "bitinf")
    s_before_val = _json_or_none(reference["engines_before"]["stdout"])
    b_before_val = _json_or_none(bitinf["engines_before"]["stdout"])
    s_row = extract_engine(s_before_val)
    b_row = extract_engine(b_before_val)
    s_after_val = _json_or_none(reference["engines_after"]["stdout"])
    b_after_val = _json_or_none(bitinf["engines_after"]["stdout"])
    s_after_row = extract_engine(s_after_val)
    b_after_row = extract_engine(b_after_val)

    case.check(
        "components_engines_lists_fixture_engine",
        reference["engines_before"]["exit_code"]
        == bitinf["engines_before"]["exit_code"]
        == 0
        and isinstance(s_before_val, dict)
        and isinstance(b_before_val, dict)
        and s_before_val.get("ok") is True
        and b_before_val.get("ok") is True
        and s_row is not None
        and b_row is not None
        and s_row.get("version") == b_row.get("version") == "0.1.45"
        and s_row.get("backend") == b_row.get("backend") == backend
        and s_row.get("platform") == b_row.get("platform") == plat
        and Path(str(s_row.get("folder") or b_row.get("folder"))).name == folder,
        f"Reference row={s_row}; BitInf row={b_row}",
    )

    b_use_val = _json_or_none(bitinf["use"]["stdout"])
    s_use_val = _json_or_none(reference["use"]["stdout"])
    case.check(
        "components_use_positive",
        reference["use"]["exit_code"] == bitinf["use"]["exit_code"] == 0
        and isinstance(s_use_val, dict)
        and isinstance(b_use_val, dict)
        and s_use_val.get("ok") is True
        and b_use_val.get("ok") is True,
        f"Reference exit={reference['use']['exit_code']} ok="
        f"{s_use_val.get('ok') if isinstance(s_use_val, dict) else None}; "
        f"BitInf exit={bitinf['use']['exit_code']} ok="
        f"{b_use_val.get('ok') if isinstance(b_use_val, dict) else None}",
    )
    s_active_after = active_of(s_after_val, s_after_row)
    b_active_after = active_of(b_after_val, b_after_row)
    case.check(
        "components_active_engine_reported_after_use",
        s_active_after is True
        and isinstance(b_active_after, str)
        and bool(b_active_after),
        f"Reference active={s_active_after!r}; BitInf active={b_active_after!r}",
    )

    s_rollback_val = _json_or_none(reference["rollback"]["stdout"])
    b_rollback_val = _json_or_none(bitinf["rollback"]["stdout"])
    case.check(
        "components_rollback_no_previous_refusal",
        reference["rollback"]["exit_code"] == bitinf["rollback"]["exit_code"] == 2
        and isinstance(s_rollback_val, dict)
        and isinstance(b_rollback_val, dict)
        and s_rollback_val.get("ok") is False
        and b_rollback_val.get("ok") is False,
        f"Reference exit={reference['rollback']['exit_code']} ok="
        f"{s_rollback_val.get('ok') if isinstance(s_rollback_val, dict) else None}; "
        f"BitInf exit={bitinf['rollback']['exit_code']} ok="
        f"{b_rollback_val.get('ok') if isinstance(b_rollback_val, dict) else None}",
    )
    case.check(
        "components_update_help_available",
        reference["update_help"]["exit_code"] == bitinf["update_help"]["exit_code"] == 0
        and "update" in reference["update_help"]["stdout"]
        and "update" in bitinf["update_help"]["stdout"],
        f"Reference help exit={reference['update_help']['exit_code']}, "
        f"BitInf help exit={bitinf['update_help']['exit_code']}",
    )
    case.add_raw(
        "components_lifecycle",
        {
            "use": {
                "bitinf_exit": bitinf["use"]["exit_code"],
                "reference_exit": reference["use"]["exit_code"],
                "bitinf_active_after": b_active_after,
                "reference_active_after": s_active_after,
            },
            "rollback": {
                "bitinf_exit": bitinf["rollback"]["exit_code"],
                "reference_exit": reference["rollback"]["exit_code"],
            },
        },
    )
    case.unsupported(
        "components_update_positive_and_rollback_after_update",
        "A positive components update needs a signed engine feed and download, and "
        "rollback with an actual previous engine needs updater state from that "
        "update; the offline fixture only exercises engines/use/rollback-no-previous "
        "and update --help. Unsigned feed rejection is covered by update-dry-run.",
    )
    case.gap(
        "After use, Reference marks the newest/fixture engine active (engines listing "
        "engine.active=true; use reports status=already/changed=false because the "
        "newest engine is already selected). BitInf use reports active/folder and "
        "writes installer state, but the subsequent engines listing reports active=null."
    )


def case_nested_runtime_owner(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    config = ctx.fixtures["config"]
    if ctx.server_python is not None and ctx.reference_entry is not None:
        reference_runner = lambda args: ctx.run(
            [ctx.server_python, str(ctx.reference_entry), *args]
        )
    else:
        reference_runner = ctx.run_reference

    def run_side(runner) -> dict[str, dict[str, Any]]:
        _reset_home(ctx)
        results: dict[str, dict[str, Any]] = {}
        results["create"] = runner(
            ["profile", "create", "demo", "--from-config", str(config), "--output", "json"]
        )
        results["start_plan"] = runner(
            ["runtime", "start", "--profile", "demo", "--plan", "--output", "json"]
        )
        results["status"] = runner(
            ["runtime", "status", "--profile", "demo", "--output", "json"]
        )
        results["verify_plan"] = runner(
            ["runtime", "verify", "--profile", "demo", "--plan", "--output", "json"]
        )
        results["stop_plan"] = runner(
            ["runtime", "stop", "--profile", "demo", "--plan", "--output", "json"]
        )
        results["restart_plan"] = runner(
            ["runtime", "restart", "--profile", "demo", "--plan", "--output", "json"]
        )
        results["cleanup"] = runner(["runtime", "cleanup", "--output", "json"])
        return results

    s = run_side(reference_runner)
    b = run_side(ctx.run_bitinf)
    sv = {key: _json_or_none(value["stdout"]) for key, value in s.items()}
    bv = {key: _json_or_none(value["stdout"]) for key, value in b.items()}
    case.check(
        "runtime_owner_profile_create_matches",
        s["create"]["exit_code"] == b["create"]["exit_code"] == 0
        and _normalized_state_payload(ctx, b["create"]["stdout"])
        == _normalized_state_payload(ctx, s["create"]["stdout"]),
        f"Reference exit={s['create']['exit_code']}, BitInf exit={b['create']['exit_code']}",
    )
    case.check(
        "runtime_owner_start_plan",
        s["start_plan"]["exit_code"] == b["start_plan"]["exit_code"] == 0
        and isinstance(sv["start_plan"], dict)
        and isinstance(bv["start_plan"], dict)
        and sv["start_plan"].get("ok") is True
        and bv["start_plan"].get("ok") is True
        and "plan" in sv["start_plan"]
        and "plan" in bv["start_plan"],
        f"Reference keys={sorted(sv['start_plan']) if isinstance(sv['start_plan'], dict) else None}; "
        f"BitInf keys={sorted(bv['start_plan']) if isinstance(bv['start_plan'], dict) else None}",
    )
    case.check(
        "runtime_owner_status_stopped",
        s["status"]["exit_code"] == b["status"]["exit_code"] == 0
        and isinstance(sv["status"], dict)
        and isinstance(bv["status"], dict)
        and sv["status"].get("ok") is True
        and bv["status"].get("ok") is True
        and sv["status"].get("state") == bv["status"].get("state") == "stopped",
        f"Reference exit={s['status']['exit_code']} state="
        f"{sv['status'].get('state') if isinstance(sv['status'], dict) else None}; "
        f"BitInf exit={b['status']['exit_code']} state="
        f"{bv['status'].get('state') if isinstance(bv['status'], dict) else None}",
    )
    case.check(
        "runtime_owner_verify_plan_stopped_refusal",
        s["verify_plan"]["exit_code"] == b["verify_plan"]["exit_code"]
        and isinstance(sv["verify_plan"], dict)
        and isinstance(bv["verify_plan"], dict)
        and sv["verify_plan"].get("ok") is False
        and bv["verify_plan"].get("ok") is False,
        f"Reference exit={s['verify_plan']['exit_code']} ok="
        f"{sv['verify_plan'].get('ok') if isinstance(sv['verify_plan'], dict) else None}; "
        f"BitInf exit={b['verify_plan']['exit_code']} ok="
        f"{bv['verify_plan'].get('ok') if isinstance(bv['verify_plan'], dict) else None}",
    )
    case.check(
        "runtime_owner_stop_plan_refusal",
        s["stop_plan"]["exit_code"] == b["stop_plan"]["exit_code"]
        and isinstance(sv["stop_plan"], dict)
        and isinstance(bv["stop_plan"], dict)
        and sv["stop_plan"].get("ok") is False
        and bv["stop_plan"].get("ok") is False,
        f"Reference exit={s['stop_plan']['exit_code']}; "
        f"BitInf exit={b['stop_plan']['exit_code']}",
    )
    case.check(
        "runtime_owner_restart_plan_stopped_refusal",
        s["restart_plan"]["exit_code"] == b["restart_plan"]["exit_code"],
        f"Reference exit={s['restart_plan']['exit_code']} ok="
        f"{sv['restart_plan'].get('ok') if isinstance(sv['restart_plan'], dict) else None}; "
        f"BitInf exit={b['restart_plan']['exit_code']} ok="
        f"{bv['restart_plan'].get('ok') if isinstance(bv['restart_plan'], dict) else None}",
    )
    case.check(
        "runtime_owner_cleanup",
        s["cleanup"]["exit_code"] == b["cleanup"]["exit_code"] == 0
        and isinstance(sv["cleanup"], dict)
        and isinstance(bv["cleanup"], dict)
        and sv["cleanup"].get("ok") is True
        and bv["cleanup"].get("ok") is True,
        f"Reference exit={s['cleanup']['exit_code']}; BitInf exit={b['cleanup']['exit_code']}",
    )
    case.add_raw(
        "runtime_owner",
        {
            key: {
                "bitinf_exit": b[key]["exit_code"],
                "reference_exit": s[key]["exit_code"],
                "bitinf_ok": bv[key].get("ok") if isinstance(bv[key], dict) else None,
                "reference_ok": sv[key].get("ok") if isinstance(sv[key], dict) else None,
                "bitinf_state": bv[key].get("state") if isinstance(bv[key], dict) else None,
                "reference_state": sv[key].get("state") if isinstance(sv[key], dict) else None,
            }
            for key in ("start_plan", "status", "verify_plan", "stop_plan", "restart_plan", "cleanup")
        },
    )
    case.unsupported(
        "runtime_owner_live_daemon_lifecycle",
        "Actual detached start/status/verify/stop/restart against a real serving "
        "engine is not exercised: the fixture engine is not a full Reference engine "
        "protocol server. The stopped-owner plan/status/refusal semantics are "
        "compared deterministically.",
    )
    case.gap(
        "runtime verify --plan on a stopped profile: Reference exit 6 with "
        "{ok:false,state:'stopped',error:'runtime_not_ready'}, BitInf exit 5 typed "
        "missing-instance error. runtime restart --plan on a stopped profile: "
        "Reference exit 3 'runtime is not managed or is stopped', BitInf exit 0 "
        "would_start plan. start --plan shape remains flat in BitInf vs nested "
        "launch plan in Reference; status/stop/cleanup now match on tested fields."
    )


def case_engine_calibrate_local(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    report_path = ctx.fixtures["root"] / "calibration-local-report.json"
    report_path.unlink(missing_ok=True)
    measure = ctx.run_bitinf(
        [
            "engine",
            "calibrate",
            "--profile",
            str(ctx.fixtures["config"]),
            "--measure",
            "--exclusive",
            "--measure-command",
            "printf '{\"tokens_per_s\": 42}'",
            "--out",
            str(report_path),
            "--output",
            "json",
        ]
    )
    measured = _json_or_none(measure["stdout"])
    report = _json_or_none(report_path.read_text()) if report_path.is_file() else None
    case.check(
        "bitinf_local_measure_hook",
        measure["exit_code"] == 0
        and isinstance(measured, dict)
        and measured.get("ok") is True
        and report_path.is_file()
        and isinstance(report, dict)
        and report.get("kind") == f"{ctx.reference_token}.engine.calibration"
        and report.get("measured") is True
        and report.get("metric") == "tokens_per_s"
        and report.get("value") == 42.0,
        f"exit={measure['exit_code']} report_exists={report_path.is_file()} "
        f"report_kind={report.get('kind') if isinstance(report, dict) else None} "
        f"metric={report.get('metric') if isinstance(report, dict) else None} "
        f"value={report.get('value') if isinstance(report, dict) else None}",
    )

    b_review = ctx.run_bitinf(
        [
            "engine",
            "calibrate",
            "--profile",
            str(ctx.fixtures["config"]),
            "--review-result",
            str(report_path),
            "--output",
            "json",
        ]
    )
    s_review = ctx.run_reference(
        [
            "engine",
            "calibrate",
            "--profile",
            str(ctx.fixtures["config"]),
            "--review-result",
            str(report_path),
            "--output",
            "json",
        ]
    )
    b_review_val = _json_or_none(b_review["stdout"])
    s_review_val = _json_or_none(s_review["stdout"])
    # Reference's review loads the report first (schema/hash) and then requires
    # the full installer folder (setup.py + tools/calibrate.py) to recompute its
    # identity. The cached terminal-only snapshot has neither file, so a valid
    # report is accepted by load_report but applicability cannot be reviewed:
    # Reference exits 6 with a reason list instead of exit 5 "unsupported report".
    case.check(
        "bitinf_report_schema_accepted_by_reference",
        b_review["exit_code"] == 0
        and s_review["exit_code"] in (0, 6)
        and isinstance(b_review_val, dict)
        and b_review_val.get("ok") is True,
        f"BitInf review exit={b_review['exit_code']} ok="
        f"{b_review_val.get('ok') if isinstance(b_review_val, dict) else None}; "
        f"Reference review exit={s_review['exit_code']} "
        f"(6 = valid report but full calibration folder unavailable)",
    )
    case.unsupported(
        "reference_review_applicability",
        "Reference --review-result needs setup.py + tools/calibrate.py for its "
        "identity/apply review; the cached terminal baseline has neither, so "
        "BitInf's report is schema/hash-validated but cannot be marked applicable.",
    )
    case.add_raw(
        "calibration_local",
        {
            "measure": {
                "exit": measure["exit_code"],
                "report_exists": report_path.is_file(),
                "report_kind": report.get("kind") if isinstance(report, dict) else None,
                "metric": report.get("metric") if isinstance(report, dict) else None,
                "value": report.get("value") if isinstance(report, dict) else None,
            },
            "review": {
                "bitinf_exit": b_review["exit_code"],
                "bitinf_ok": b_review_val.get("ok")
                if isinstance(b_review_val, dict)
                else None,
                "reference_exit": s_review["exit_code"],
                "reference_ok": s_review_val.get("ok")
                if isinstance(s_review_val, dict)
                else None,
            },
        },
    )
    case.unsupported(
        "reference_calibration_measure_apply_rollback",
        "Reference --measure needs a full Reference folder (setup.py + tools/calibrate.py) "
        "and a real engine for the decode sweep/smoke generation; the terminal "
        "baseline archive has neither. BitInf apply-result requires --exclusive and "
        "a measured settings/recommended_args report with an engine smoke path; "
        "only BitInf's local --measure-command hook and cross-review of its report "
        "are exercised.",
    )
    case.gap(
        "BitInf local measure writes kind='engine_calibration' with "
        "{metric:'tokens_per_s', value:42, measured:true}; Reference calibration "
        "reports are kind='reference.engine.calibration', suite='legacy-decode-v1' with "
        "identity/measurements/settings/body_sha256. Reference --review-result rejects "
        "BitInf's report (exit 5, unsupported calibration report), while BitInf "
        "--review-result echoes it (exit 0)."
    )



def _start_host_feature_fixture(
    case: Case,
    ctx: Context,
    name: str,
    extra_env: dict[str, str] | None = None,
    seed: Any = None,
) -> tuple[subprocess.Popen[str], str, Path, Path, Path] | None:
    root = ctx.fixtures["root"] / name
    data_dir = root / "data"
    models_dir = root / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    library = root / "runtime-library.json"
    library.write_text("[]\n", encoding="utf-8")
    if seed is not None:
        seed(root, data_dir, models_dir)
    env = dict(ctx.env)
    if extra_env:
        env.update(extra_env)
    proc: subprocess.Popen[str] | None = None
    base = ""
    output = ""
    for attempt in range(1, 4):
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                str(ctx.bitinf),
                "host",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--data-dir",
                str(data_dir),
                "--models-dir",
                str(models_dir),
                "--library",
                str(library),
            ],
            cwd=str(ctx.fixture_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if wait_for_health(proc, base, max(ctx.timeout, 20.0)):
            return proc, base, root, data_dir, models_dir
        output = stop_process(proc)
        proc = None
        if attempt < 3 and any(
            marker in output.lower()
            for marker in (
                "address already in use",
                "could not bind",
                "os error 98",
                "os error 10048",
                "winerror 10048",
            )
        ):
            continue
        break
    case.add_raw("host_startup_output", ctx.norm.evidence_text(output)[-1800:])
    case.check("host_started", False, "bitinf host did not become healthy")
    return None


def case_host_feature_routes(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "host-feature-routes"
    shutil.rmtree(root, ignore_errors=True)

    def seed(_root: Path, data: Path, _models: Path) -> None:
        preview = data / "previews" / "preview-1"
        preview.mkdir(parents=True, exist_ok=True)
        (preview / "note.txt").write_text("saved preview\n", encoding="utf-8")
        (data / "agent-pending.json").write_text(
            json.dumps(
                {
                    "approvals": {
                        "call-1": {
                            "chatId": "chat-a",
                            "callId": "call-1",
                            "tool": "shell",
                            "reason": "parity pending",
                            "at": 123,
                        }
                    },
                    "questions": {},
                },
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    started = _start_host_feature_fixture(case, ctx, "host-feature-routes", seed=seed)
    if started is None:
        return
    proc, base, _root, data_dir, _models_dir = started

    def request_json(method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, Any, str]:
        status, _headers, raw = http_request(method, base + path, body, headers=headers, timeout=20.0)
        return status, _json_or_none(raw), raw

    summary: dict[str, Any] = {}
    try:
        # Provider catalog and model-provider route contract.
        p_status, p_value, _ = request_json("GET", "/api/providers")
        p_rows = p_value.get("providers", []) if isinstance(p_value, dict) else []
        providers_ok = (
            p_status == 200
            and isinstance(p_rows, list)
            and len(p_rows) >= 20
            and isinstance(p_rows[0], dict)
            and p_rows[0].get("id") == "openai"
            and isinstance(p_rows[0].get("name"), str)
            and bool(p_rows[0].get("name"))
        )
        mp_status, mp_value, _ = request_json("GET", "/api/model-providers")
        mp_post_status, mp_post_value, _ = request_json("POST", "/api/model-providers", {})
        case.check(
            "provider_catalog_and_model_provider_contract",
            providers_ok
            and mp_status == 200
            and isinstance(mp_value, dict)
            and mp_post_status == 400
            and isinstance(mp_post_value, dict)
            and isinstance(mp_post_value.get("error"), dict),
            f"providers={p_status}/{len(p_rows)}, model-providers={mp_status}, "
            f"invalid-post={mp_post_status}",
        )

        # Local-model scan/inspect/browse/CRUD.
        scan_dir = root / "scan-models"
        scan_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ctx.fixtures["tiny_gguf"], scan_dir / "tiny.gguf")
        scan_status, scan_value, _ = request_json(
            "POST", "/api/local-models/scan", {"directory": str(scan_dir)}
        )
        inspect_status, inspect_value, _ = request_json(
            "POST", "/api/local-models/inspect", {"path": str(scan_dir / "tiny.gguf")}
        )
        browse_status, browse_value, _ = request_json("GET", "/api/local-models/browse")
        scan_ok = (
            scan_status == 200
            and isinstance(scan_value, dict)
            and Path(str(scan_value.get("directory"))).resolve() == scan_dir.resolve()
            and isinstance(scan_value.get("candidates"), list)
            and isinstance(scan_value.get("local"), dict)
            and inspect_status == 400
            and isinstance(inspect_value, dict)
            and isinstance(inspect_value.get("error"), dict)
            and inspect_value.get("error", {}).get("code") == "validation"
            and browse_status == 200
            and isinstance(browse_value, dict)
            and isinstance(browse_value.get("entries"), list)
            and isinstance(browse_value.get("shortcuts"), list)
            and bool(browse_value.get("shortcuts"))
        )

        gguf_file = ctx.fixtures["gguf_folder"] / "model.gguf"
        local_record = {
            "id": "local-parity",
            "name": "Parity Local",
            "local": {
                "path": str(ctx.fixtures["gguf_folder"]),
                "files": [
                    {"path": str(gguf_file), "bytes": gguf_file.stat().st_size}
                ],
            },
        }
        add_status, add_value, _ = request_json(
            "POST", "/api/local-models", {"model": local_record}
        )
        list_status, list_value, _ = request_json("GET", "/api/local-models")
        get_status, get_value, _ = request_json(
            "GET", "/api/local-models/local-parity"
        )
        patch_status, patch_value, _ = request_json(
            "PATCH", "/api/local-models/local-parity", {"name": "Renamed Local"}
        )
        delete_status, delete_value, _ = request_json(
            "DELETE", "/api/local-models/local-parity"
        )
        missing_status, missing_value, _ = request_json(
            "GET", "/api/local-models/local-parity"
        )
        readd_status, _, _ = request_json(
            "POST", "/api/local-models", {"model": local_record}
        )
        remove_status, remove_value, _ = request_json(
            "POST", "/api/local-models/remove", {"id": "local-parity"}
        )
        local_crud_ok = (
            add_status == 200
            and list_status == 200
            and isinstance(add_value, dict)
            and isinstance(list_value, dict)
            and any(
                row.get("id") == "local-parity"
                for row in list_value.get("models", [])
                if isinstance(row, dict)
            )
            and get_status == 200
            and isinstance(get_value, dict)
            and get_value.get("id") == "local-parity"
            and patch_status == 200
            and isinstance(patch_value, dict)
            and patch_value.get("name") == "Renamed Local"
            and patch_value.get("label") == "Renamed Local"
            and delete_status == 200
            and isinstance(delete_value, dict)
            and delete_value.get("removed") == "local-parity"
            and missing_status == 404
            and isinstance(missing_value, dict)
            and isinstance(missing_value.get("error"), dict)
            and readd_status == 200
            and remove_status == 200
            and isinstance(remove_value, dict)
            and all(
                row.get("id") != "local-parity"
                for row in remove_value.get("models", [])
                if isinstance(row, dict)
            )
        )
        case.check(
            "local_models_scan_inspect_browse_crud",
            scan_ok and local_crud_ok,
            f"scan={scan_status}, inspect={inspect_status}, browse={browse_status}; "
            f"add={add_status}, list={list_status}, get={get_status}, patch={patch_status}, "
            f"delete={delete_status}, missing={missing_status}, remove={remove_status}",
        )

        # Workspace create/list/pick/index.
        workspace = root / "workspace-demo"
        workspace.mkdir(parents=True, exist_ok=True)
        (workspace / "hello.txt").write_text("hello\n", encoding="utf-8")
        ws_add_status, ws_add, _ = request_json(
            "POST", "/api/workspaces", {"path": str(workspace)}
        )
        workspace_id = ws_add.get("id") if isinstance(ws_add, dict) else None
        ws_list_status, ws_list, _ = request_json("GET", "/api/workspaces")
        ws_pick_id_status, ws_pick_id, _ = request_json(
            "POST", "/api/workspaces/pick", {"workspaceId": workspace_id}
        )
        ws_pick_path_status, ws_pick_path, _ = request_json(
            "POST", "/api/workspaces/pick", {"path": str(workspace)}
        )
        ws_pick_none_status, ws_pick_none, _ = request_json(
            "POST", "/api/workspaces/pick", {}
        )
        ws_refresh_status, ws_refresh, _ = request_json(
            "POST", "/api/workspace-index/refresh", {"workspaceId": workspace_id}
        )
        ws_index_status, ws_index, _ = request_json("GET", "/api/workspace-index")
        workspace_ok = (
            ws_add_status == 200
            and isinstance(ws_add, dict)
            and isinstance(workspace_id, str)
            and bool(workspace_id)
            and ws_list_status == 200
            and isinstance(ws_list, dict)
            and any(
                row.get("id") == workspace_id
                for row in ws_list.get("workspaces", [])
                if isinstance(row, dict)
            )
            and ws_pick_id_status == 200
            and isinstance(ws_pick_id, dict)
            and ws_pick_id.get("chosen") is True
            and ws_pick_id.get("source") == "workspace"
            and ws_pick_id.get("workspace", {}).get("id") == workspace_id
            and ws_pick_path_status == 200
            and isinstance(ws_pick_path, dict)
            and ws_pick_path.get("chosen") is True
            and ws_pick_path.get("source") == "explicit"
            and ws_pick_none_status == 501
            and isinstance(ws_pick_none, dict)
            and ws_pick_none.get("error", {}).get("code")
            == "folder_picker_unavailable"
            and ws_refresh_status == 200
            and isinstance(ws_refresh, dict)
            and isinstance(ws_refresh.get("stats"), dict)
            and ws_refresh["stats"].get("indexedFiles", 0) >= 1
            and ws_index_status == 200
            and isinstance(ws_index, dict)
        )
        case.check(
            "workspace_creation_picker_index",
            workspace_ok,
            f"add={ws_add_status}, list={ws_list_status}, pick_id={ws_pick_id_status}, "
            f"pick_path={ws_pick_path_status}, pick_none={ws_pick_none_status}, "
            f"refresh={ws_refresh_status}, index={ws_index_status}",
        )

        # Artifacts previews/index/sweep.
        art_status, art_value, _ = request_json("GET", "/api/artifacts/previews")
        art_previews = art_value.get("previews", []) if isinstance(art_value, dict) else []
        art_index = art_value.get("index", []) if isinstance(art_value, dict) else []
        sweep_status, sweep_value, _ = request_json(
            "POST", "/api/artifacts/sweep", {"maxAgeMs": 0}
        )
        art2_status, art2_value, _ = request_json("GET", "/api/artifacts/previews")
        artifacts_ok = (
            art_status == 200
            and isinstance(art_value, dict)
            and isinstance(art_previews, list)
            and len(art_previews) == 1
            and art_previews[0].get("id") == "preview-1"
            and art_previews[0].get("name") == "note.txt"
            and isinstance(art_index, list)
            and len(art_index) == 1
            and isinstance(art_value.get("directory"), str)
            and isinstance(art_value.get("indexFile"), str)
            and sweep_status == 200
            and isinstance(sweep_value, dict)
            and sweep_value.get("removed") == 1
            and sweep_value.get("kept") == 0
            and art2_status == 200
            and isinstance(art2_value, dict)
            and art2_value.get("previews") == []
            and art2_value.get("index") == []
        )
        case.check(
            "artifacts_index_and_sweep",
            artifacts_ok,
            f"previews={art_status}/{len(art_previews)} index={len(art_index)}, "
            f"sweep={sweep_status}/{sweep_value.get('removed') if isinstance(sweep_value, dict) else None}, "
            f"after={art2_status}",
        )

        # Agent pending/status.
        pending_all_status, pending_all, _ = request_json("GET", "/api/agent/pending")
        pending_chat_status, pending_chat, _ = request_json(
            "GET", "/api/agent/pending?chatId=chat-a"
        )
        agent_status_status, agent_status, _ = request_json("GET", "/api/agent/status")
        pending_ok = (
            pending_all_status == 200
            and isinstance(pending_all, dict)
            and isinstance(pending_all.get("chats"), list)
            and any(
                row.get("chatId") == "chat-a"
                for row in pending_all.get("chats", [])
                if isinstance(row, dict)
            )
            and pending_chat_status == 200
            and isinstance(pending_chat, dict)
            and isinstance(pending_chat.get("pending"), list)
            and len(pending_chat["pending"]) == 1
            and pending_chat["pending"][0].get("callId") == "call-1"
            and agent_status_status == 200
            and isinstance(agent_status, dict)
            and agent_status.get("pendingApprovals") == 1
            and agent_status.get("pendingQuestions") == 0
        )
        case.check(
            "agent_pending_and_status",
            pending_ok,
            f"pending_all={pending_all_status}, pending_chat={pending_chat_status}, "
            f"agent_status={agent_status_status}",
        )

        # Update pause/resume and update-check state.
        pause_status, pause_value, _ = request_json(
            "POST", "/api/chat/pause-for-update"
        )
        status_paused_code, status_paused, _ = request_json("GET", "/api/agent/status")
        resume_status, resume_value, _ = request_json(
            "POST", "/api/chat/resume-after-update"
        )
        status_resumed_code, status_resumed, _ = request_json("GET", "/api/agent/status")
        update_check_status, update_check, _ = request_json("GET", "/api/updates/check")
        update_ok = (
            pause_status == 200
            and isinstance(pause_value, dict)
            and pause_value.get("paused") is True
            and status_paused_code == 200
            and isinstance(status_paused, dict)
            and status_paused.get("paused") is True
            and resume_status == 200
            and isinstance(resume_value, dict)
            and resume_value.get("paused") is False
            and status_resumed_code == 200
            and isinstance(status_resumed, dict)
            and status_resumed.get("paused") is False
            and update_check_status == 200
            and isinstance(update_check, dict)
            and "workflow" in update_check
            and "result" in update_check
        )
        case.check(
            "update_pause_resume_and_check_state",
            update_ok,
            f"pause={pause_status}, paused={status_paused_code}, resume={resume_status}, "
            f"resumed={status_resumed_code}, check={update_check_status}",
        )

        # Engine from-file typed job (accepted with unavailable installer) and bad extension.
        bad_status, bad_value, _ = request_json(
            "POST",
            "/api/engine/from-file",
            b"not-an-engine",
            headers={"x-file-name": "evil.txt"},
        )
        ok_status, ok_value, _ = request_json(
            "POST",
            "/api/engine/from-file",
            b"engine-package-bytes",
            headers={"x-file-name": "engine.tar.gz"},
        )
        job_status, job_value, _ = request_json("GET", "/api/engine/job")
        engines_status, engines_value, _ = request_json("GET", "/api/engines")
        use_status, use_value, _ = request_json(
            "POST", "/api/engines/use", {}
        )
        engine_ok = (
            bad_status == 400
            and isinstance(bad_value, dict)
            and bad_value.get("error", {}).get("code") == "validation"
            and ok_status == 202
            and isinstance(ok_value, dict)
            and ok_value.get("kind") == "install-engine-file"
            and ok_value.get("state") == "error"
            and isinstance(ok_value.get("result"), dict)
            and str(ok_value["result"].get("path", "")).endswith(
                "incoming-engine/engine.tar.gz"
            )
            and ok_value["result"].get("bytes") == len(b"engine-package-bytes")
            and job_status == 200
            and isinstance(job_value, dict)
            and job_value.get("job", {}).get("id") == ok_value.get("id")
            and engines_status == 200
            and isinstance(engines_value, dict)
            and engines_value.get("status") == "unavailable"
            and use_status == 400
            and isinstance(use_value, dict)
            and isinstance(use_value.get("error"), dict)
            and isinstance(use_value.get("error", {}).get("message"), str)
        )
        case.check(
            "engine_from_file_job_and_typed_engine_control",
            engine_ok,
            f"bad={bad_status}, accepted={ok_status}, job={job_status}, "
            f"engines={engines_status}, use={use_status}",
        )
        summary = {
            "providers": p_status,
            "local_scan": scan_status,
            "local_inspect": inspect_status,
            "local_crud": local_crud_ok,
            "workspace": workspace_ok,
            "artifacts": artifacts_ok,
            "pending": pending_ok,
            "update_pause": update_ok,
            "engine_from_file": engine_ok,
        }
        case.add_raw("host_feature_routes", summary)
        case.unsupported(
            "reference_host_feature_parity",
            "Reference's desktop host API is owned by the Node app, not the Python CLI "
            "baseline used by this harness. These routes are BitInf host extension "
            "contracts; no Reference host process is started, and no system browser/file "
            "opener is invoked. Local scan uses the synthetic tiny GGUF, whose tensor "
            "layout the host rejects, so scan candidates are empty and inspect is a "
            "typed 400; CRUD uses a manually built local-model reference record.",
        )
        case.gap(
            "Local-model positive scan/inspect needs a complete GGUF fixture (the "
            "synthetic tiny.gguf is rejected by host_local). Workspace picker with "
            "empty body returns typed 501 folder_picker_unavailable unless "
            "BITINF_HOST_FOLDER_PICKER is set. Update pause/resume state and "
            "artifact index/sweep are covered; remote update download/apply and "
            "native engine install/use remain outside this offline host."
        )
    finally:
        stop_process(proc)


def case_host_helper_queue(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "host-helper-queue"
    shutil.rmtree(root, ignore_errors=True)
    helper_script = root / "helper-process.sh"
    helper_script.parent.mkdir(parents=True, exist_ok=True)
    helper_script.write_text(
        "#!/bin/sh\nsleep 3\nread line\nprintf 'reply %s/%s: %s' \"$1\" \"$2\" \"$line\"\n",
        encoding="utf-8",
    )
    helper_script.chmod(0o755)
    started = _start_host_feature_fixture(
        case,
        ctx,
        "host-helper-queue",
        extra_env={"BITINF_HOST_HELPER_PROCESS": str(helper_script)},
    )
    if started is None:
        return
    proc, base, _root, _data, _models = started

    def request_json(method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, Any, str]:
        status, _headers, raw = http_request(method, base + path, body, headers=headers, timeout=20.0)
        return status, _json_or_none(raw), raw

    try:
        page_status, page_headers, page_body = http_request("GET", base + "/helper/chat-a/helper-1")
        page_ok = (
            page_status == 200
            and "text/html" in page_headers.get("content-type", "")
            and 'const SESSION = "chat-a";' in page_body
            and 'const HELPER = "helper-1";' in page_body
            and "/api/chat/helper/state" in page_body
        )
        window_status, window_value, _ = request_json(
            "POST",
            "/api/chat/helper/window",
            {"sessionId": "chat-a", "helperId": "helper-1", "mode": "browser"},
        )
        window_unavailable_status, window_unavailable, _ = request_json(
            "POST",
            "/api/chat/helper/window",
            {"sessionId": "chat-a", "helperId": "helper-1", "mode": "window"},
        )
        window_ok = (
            window_status == 200
            and isinstance(window_value, dict)
            and window_value.get("available") is True
            and window_value.get("opened") is False
            and window_value.get("url") == "/helper/chat-a/helper-1"
            and window_unavailable_status == 501
            and isinstance(window_unavailable, dict)
            and window_unavailable.get("error", {}).get("code")
            == "helper_window_unavailable"
        )
        case.check(
            "helper_browser_page_and_window_contract",
            page_ok and window_ok,
            f"page={page_status}, window={window_status}, "
            f"window_unavailable={window_unavailable_status}",
        )

        state_before_status, state_before, _ = request_json(
            "GET", "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1"
        )
        queue_idle_status, queue_idle, _ = request_json(
            "POST",
            "/api/chat/queue",
            {"sessionId": "chat-a", "message": "too early"},
        )
        idle_ok = (
            state_before_status == 200
            and isinstance(state_before, dict)
            and state_before.get("active") is False
            and state_before.get("record") is None
            and queue_idle_status == 409
            and isinstance(queue_idle, dict)
            and queue_idle.get("error", {}).get("code") == "queue-idle"
        )

        helper_result: dict[str, Any] = {}

        def run_helper() -> None:
            status, _headers, raw = http_request(
                "POST",
                base + "/api/chat/helper",
                {"sessionId": "chat-a", "helperId": "helper-1", "message": "hello"},
                timeout=30.0,
            )
            helper_result["status"] = status
            helper_result["value"] = _json_or_none(raw)
            helper_result["raw"] = raw

        thread = threading.Thread(target=run_helper, daemon=True)
        thread.start()
        active = False
        for _ in range(150):
            status, state, _ = request_json(
                "GET", "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1"
            )
            if (
                status == 200
                and isinstance(state, dict)
                and state.get("active") is True
            ):
                active = True
                break
            time.sleep(0.02)
        queue_add_status, queue_add, _ = request_json(
            "POST",
            "/api/chat/queue",
            {"sessionId": "chat-a", "message": "queued one"},
        )
        queue_list_status, queue_list, _ = request_json(
            "GET", "/api/chat/queue?sessionId=chat-a"
        )
        queue_release_active_status, queue_release_active, _ = request_json(
            "GET", "/api/chat/queue?sessionId=chat-a&release=1"
        )
        queue_id = queue_add.get("id") if isinstance(queue_add, dict) else None
        queue_cancel_status, queue_cancel, _ = request_json(
            "POST",
            "/api/chat/queue/cancel",
            {"sessionId": "chat-a", "id": queue_id},
        )
        thread.join(timeout=20.0)
        queue_release_idle_status, queue_release_idle, _ = request_json(
            "GET", "/api/chat/queue?sessionId=chat-a&release=1"
        )
        helper_value = helper_result.get("value")
        queue_ok = (
            active
            and idle_ok
            and queue_add_status == 200
            and isinstance(queue_add, dict)
            and queue_add.get("queued") is True
            and isinstance(queue_id, str)
            and bool(queue_id)
            and queue_list_status == 200
            and isinstance(queue_list, dict)
            and len(queue_list.get("queue", [])) == 1
            and queue_list["queue"][0].get("text") == "queued one"
            and queue_release_active_status == 200
            and isinstance(queue_release_active, dict)
            and queue_release_active.get("released") == []
            and len(queue_release_active.get("queue", [])) == 1
            and queue_cancel_status == 200
            and isinstance(queue_cancel, dict)
            and queue_cancel.get("cancelled") == queue_id
            and queue_cancel.get("queue") == []
            and queue_release_idle_status == 200
            and isinstance(queue_release_idle, dict)
            and queue_release_idle.get("queue") == []
            and queue_release_idle.get("released") == []
        )
        case.check(
            "helper_process_queue_cancel_release",
            queue_ok,
            f"active={active}, queue_add={queue_add_status}, list={queue_list_status}, "
            f"release_active={queue_release_active_status}, cancel={queue_cancel_status}, "
            f"release_idle={queue_release_idle_status}",
        )

        final_state_status, final_state, _ = request_json(
            "GET", "/api/chat/helper/state?sessionId=chat-a&helperId=helper-1"
        )
        helper_done_ok = (
            helper_result.get("status") == 200
            and isinstance(helper_value, dict)
            and helper_value.get("reply") == "reply chat-a/helper-1: hello"
            and helper_value.get("process") is True
            and helper_value.get("status") == "done"
            and helper_value.get("helper", {}).get("status") == "done"
            and len(helper_value.get("helper", {}).get("messages", [])) == 2
            and final_state_status == 200
            and isinstance(final_state, dict)
            and final_state.get("active") is False
            and final_state.get("record", {}).get("status") == "done"
        )
        case.check(
            "helper_process_reply_and_state",
            helper_done_ok,
            f"helper_status={helper_result.get('status')}, "
            f"reply={helper_value.get('reply') if isinstance(helper_value, dict) else None}, "
            f"final_state={final_state_status}",
        )
        case.add_raw(
            "host_helper_queue",
            {
                "page": page_status,
                "window": window_status,
                "helper_process_status": helper_result.get("status"),
                "queue_add": queue_add_status,
                "queue_cancel": queue_cancel_status,
                "queue_release_active": queue_release_active_status,
                "queue_release_idle": queue_release_idle_status,
                "helper_final_state": final_state_status,
            },
        )
        case.unsupported(
            "reference_host_helper_queue_parity",
            "Reference's desktop host API is owned by the Node app, not this Python "
            "baseline. These are BitInf host contracts. The helper browser opener was "
            "not triggered (open=false) and no real assistant/LLM turn is used; the "
            "helper process hook is the deterministic local script.",
        )
        case.gap(
            "Queue release while a helper is active keeps the queue and returns "
            "released=[]; cancel removes the queued item; idle release after the "
            "helper finishes returns empty queue/released. Helper process hook is "
            "local and blocking; real chat upstream/streaming remains outside this "
            "offline host."
        )
    finally:
        stop_process(proc)


def case_api_legacy_telemetry_provider(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    summary: dict[str, Any] = {}
    try:
        telemetry: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, _headers, raw = http_request("GET", base + "/v1/telemetry")
            value = _json_or_none(raw)
            keys = sorted(value) if isinstance(value, dict) else []
            telemetry[label] = {
                "status": status,
                "schema_version": value.get("schema_version")
                if isinstance(value, dict)
                else None,
                "source": value.get("source") if isinstance(value, dict) else None,
                "keys": keys,
                "instance_keys": sorted(value.get("instance", {}))
                if isinstance(value, dict) and isinstance(value.get("instance"), dict)
                else [],
                "model_keys": sorted(value.get("model", {}))
                if isinstance(value, dict) and isinstance(value.get("model"), dict)
                else [],
                "work_keys_sample": sorted(value.get("work", {}))[:12]
                if isinstance(value, dict) and isinstance(value.get("work"), dict)
                else [],
            }
        telemetry_ok = all(
            item["status"] == 200
            and item["schema_version"] == 1
            and item["source"] == "server-v1"
            and isinstance(item["keys"], list)
            for item in telemetry.values()
        ) and all(
            key in telemetry[label]["keys"]
            for label in ("reference", "bitinf")
            for key in ("instance", "model", "work", "rates", "totals", "devices")
        )
        case.check(
            "v1_telemetry_schema_common",
            telemetry_ok,
            f"Reference={telemetry.get('reference')}; BitInf={telemetry.get('bitinf')}",
        )

        model_contract: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, _headers, raw = http_request("GET", base + "/v1/models")
            value = _json_or_none(raw)
            data = value.get("data", []) if isinstance(value, dict) else []
            first = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else {}
            model_id = first.get("id") if isinstance(first, dict) else None
            retrieve_status, _rh, retrieve_raw = http_request(
                "GET", base + "/v1/models/" + str(model_id)
            )
            retrieved = _json_or_none(retrieve_raw)
            model_contract[label] = {
                "status": status,
                "object": value.get("object") if isinstance(value, dict) else None,
                "id": model_id,
                "owned_by": first.get("owned_by") if isinstance(first, dict) else None,
                "status_value": first.get("status", {}).get("value")
                if isinstance(first, dict) and isinstance(first.get("status"), dict)
                else None,
                "retrieve_status": retrieve_status,
                "retrieve_object": retrieved.get("object")
                if isinstance(retrieved, dict)
                else None,
                "retrieve_id": retrieved.get("id") if isinstance(retrieved, dict) else None,
            }
        model_ok = all(
            item["status"] == 200
            and item["object"] == "list"
            and isinstance(item["id"], str)
            and bool(item["id"])
            and isinstance(item["owned_by"], str)
            and bool(item["owned_by"])
            and item["status_value"] == "loaded"
            and item["retrieve_status"] == 200
            and item["retrieve_object"] == "model"
            and item["retrieve_id"] == item["id"]
            for item in model_contract.values()
        )
        case.check(
            "v1_models_provider_identity_contract",
            model_ok,
            f"Reference={model_contract.get('reference')}; BitInf={model_contract.get('bitinf')}",
        )
        case.add_raw("legacy_telemetry_provider", {"telemetry": telemetry, "models": model_contract})
        case.gap(
            "Telemetry shape differs beyond the shared schema: Reference carries "
            "Reference-specific instance/model/quality/topology fields, BitInf carries "
            "lifecycle/monitor/busy fields and model context nulls on the tiny "
            "scaffold. Provider owner strings differ by product (reference vs bitinf); "
            "the host provider catalog/model-provider CRUD is asserted separately in "
            "host-api-feature-routes because Reference's Node host is not started."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)



def case_api_config_state(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return

    def probe(method: str, path: str, body: Any = None) -> dict[str, tuple[int, Any]]:
        values: dict[str, tuple[int, Any]] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, _headers, raw = http_request(method, base + path, body, timeout=20.0)
            values[label] = (status, _json_or_none(raw))
        return values

    try:
        settings_get = probe("GET", "/settings")
        config_get = probe("GET", "/config")
        config_post_empty = probe("POST", "/config", {})
        config_post_set = probe("POST", "/config", {"set": {"parallel": 2}})
        settings_post = probe("POST", "/settings", {"defaults": {}})

        case.check(
            "settings_get_without_run_config",
            settings_get["reference"][0] == settings_get["bitinf"][0] == 200
            and isinstance(settings_get["reference"][1], dict)
            and isinstance(settings_get["bitinf"][1], dict)
            and settings_get["reference"][1].get("shared") is False
            and settings_get["bitinf"][1].get("shared") is False
            and settings_get["reference"][1].get("defaults") == {}
            and settings_get["bitinf"][1].get("defaults") == {},
            f"Reference={settings_get['reference'][0]}; BitInf={settings_get['bitinf'][0]}",
        )
        case.check(
            "config_get_without_run_config_status_parity",
            config_get["reference"][0] == config_get["bitinf"][0],
            f"Reference status={config_get['reference'][0]} "
            f"error={config_get['reference'][1].get('error') if isinstance(config_get['reference'][1], dict) else None}; "
            f"BitInf status={config_get['bitinf'][0]} "
            f"error={config_get['bitinf'][1].get('error') if isinstance(config_get['bitinf'][1], dict) else None}",
        )
        case.check(
            "config_post_empty_status_parity",
            config_post_empty["reference"][0] == config_post_empty["bitinf"][0],
            f"Reference status={config_post_empty['reference'][0]}; "
            f"BitInf status={config_post_empty['bitinf'][0]}",
        )
        case.check(
            "config_post_set_status_parity",
            config_post_set["reference"][0] == config_post_set["bitinf"][0],
            f"Reference status={config_post_set['reference'][0]} "
            f"error={config_post_set['reference'][1].get('error') if isinstance(config_post_set['reference'][1], dict) else None}; "
            f"BitInf status={config_post_set['bitinf'][0]} "
            f"error={config_post_set['bitinf'][1].get('error') if isinstance(config_post_set['bitinf'][1], dict) else None}",
        )
        case.check(
            "settings_post_defaults_status_parity",
            settings_post["reference"][0] == settings_post["bitinf"][0],
            f"Reference status={settings_post['reference'][0]}; "
            f"BitInf status={settings_post['bitinf'][0]} "
            f"error={settings_post['bitinf'][1].get('error') if isinstance(settings_post['bitinf'][1], dict) else None}",
        )

        def error_summary(item: tuple[int, Any]) -> dict[str, Any]:
            status, value = item
            error = value.get("error") if isinstance(value, dict) else None
            return {
                "status": status,
                "error_code": error.get("code") if isinstance(error, dict) else None,
                "error_type": error.get("type") if isinstance(error, dict) else None,
                "keys": sorted(value) if isinstance(value, dict) else None,
            }

        case.add_raw(
            "config_state",
            {
                "config_get": {
                    label: error_summary(value) for label, value in config_get.items()
                },
                "config_post_empty": {
                    label: error_summary(value)
                    for label, value in config_post_empty.items()
                },
                "config_post_set": {
                    label: error_summary(value)
                    for label, value in config_post_set.items()
                },
                "settings_get": {
                    label: {"status": value[0], "keys": sorted(value[1]) if isinstance(value[1], dict) else None}
                    for label, value in settings_get.items()
                },
                "settings_post": {
                    label: error_summary(value)
                    for label, value in settings_post.items()
                },
            },
        )
        case.gap(
            "Engine-less /config state differs: Reference returns 404 'this server was "
            "started without a run config' for GET and every POST, while BitInf "
            "returns 503 runtime_config_unavailable for GET/set and 400 "
            "invalid_request_error for an empty/non-object set body. POST /settings "
            "{defaults:{}} is 200 shared=false on Reference but 503 settings_unavailable "
            "on BitInf. /settings GET matches."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_api_legacy_telemetry_shape(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    try:
        values: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            status, _headers, raw = http_request("GET", base + "/v1/telemetry")
            values[label] = (status, _json_or_none(raw))
        reference_value = values["reference"][1]
        bitinf_value = values["bitinf"][1]

        def obj(value: Any, key: str) -> dict[str, Any]:
            if not isinstance(value, dict):
                return {}
            nested = value.get(key)
            return nested if isinstance(nested, dict) else {}

        s_instance = obj(reference_value, "instance")
        b_instance = obj(bitinf_value, "instance")
        instance_ok = all(
            values[label][0] == 200
            and isinstance(values[label][1], dict)
            and isinstance(obj(values[label][1], "instance").get("server"), str)
            and bool(obj(values[label][1], "instance").get("server"))
            and isinstance(obj(values[label][1], "instance").get("id"), str)
            and bool(obj(values[label][1], "instance").get("id"))
            and obj(values[label][1], "instance").get("state") == "ready"
            and isinstance(obj(values[label][1], "instance").get("boot_time"), int)
            for label in ("reference", "bitinf")
        )
        case.check(
            "telemetry_instance_shared_shape",
            instance_ok,
            f"Reference keys={sorted(s_instance)}; BitInf keys={sorted(b_instance)}",
        )

        s_model = obj(reference_value, "model")
        b_model = obj(bitinf_value, "model")
        model_ok = all(
            isinstance(obj(values[label][1], "model").get("id"), str)
            and bool(obj(values[label][1], "model").get("id"))
            and isinstance(obj(values[label][1], "model").get("loaded"), bool)
            for label in ("reference", "bitinf")
        )
        case.check(
            "telemetry_model_identity_shape",
            model_ok,
            f"Reference model keys={sorted(s_model)}; BitInf model keys={sorted(b_model)}",
        )
        case.check(
            "telemetry_model_context_shape_parity",
            "context" in s_model and "context" in b_model,
            f"Reference model.context={s_model.get('context')!r}; "
            f"BitInf model.context present={'context' in b_model} "
            f"(BitInf keys={sorted(b_model)})",
        )

        s_work = obj(reference_value, "work")
        b_work = obj(bitinf_value, "work")
        required_work = ("active", "queued", "slots_effective", "slots")
        case.check(
            "telemetry_work_queue_shape_parity",
            all(key in s_work and key in b_work for key in required_work)
            and isinstance(b_work.get("active"), int)
            and isinstance(b_work.get("queued"), int),
            f"missing in BitInf={sorted(set(required_work) - set(b_work))}; "
            f"Reference work keys={sorted(s_work)[:12]}...; BitInf work keys={sorted(b_work)}",
        )

        s_rates = obj(reference_value, "rates")
        b_rates = obj(bitinf_value, "rates")
        s_totals = obj(reference_value, "totals")
        b_totals = obj(bitinf_value, "totals")
        shared_rates = ("answer_tok_s", "answer_window_s")
        shared_totals = ("output_tokens", "prompt_tokens", "requests")
        case.check(
            "telemetry_rates_totals_shared_shape",
            all(key in s_rates and key in b_rates for key in shared_rates)
            and all(key in s_totals and key in b_totals for key in shared_totals)
            and isinstance(reference_value.get("devices"), list)
            and isinstance(bitinf_value.get("devices"), list),
            f"rates shared={sorted(set(s_rates) & set(b_rates))}; "
            f"totals shared={sorted(set(s_totals) & set(b_totals))}",
        )
        case.add_raw(
            "telemetry_shape",
            {
                "reference_keys": sorted(reference_value) if isinstance(reference_value, dict) else [],
                "bitinf_keys": sorted(bitinf_value) if isinstance(bitinf_value, dict) else [],
                "reference_instance": sorted(s_instance),
                "bitinf_instance": sorted(b_instance),
                "reference_model": sorted(s_model),
                "bitinf_model": sorted(b_model),
                "reference_work": sorted(s_work),
                "bitinf_work": sorted(b_work),
            },
        )
        case.gap(
            "/v1/telemetry shared instance keys (server/id/state/boot_time), model "
            "id/loaded, rates answer_* keys, totals prompt/output/requests and list "
            "devices match. BitInf omits model.context (it exposes context_length/"
            "max_context_length) and its work object lacks active/queued/"
            "slots_effective (only slots/max_queue/requests_omitted). Reference-only "
            "top-level keys include activity/devices shape/recent/sampled_at/ram/"
            "topology/quality; BitInf-only include busy/loaded/lifecycle/monitor/"
            "service/started/uptime_s/version."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_nested_models_crud_positive(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "models-crud-positive"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    config = ctx.fixtures["config"]

    def run_side(runner, side: str) -> dict[str, Any]:
        install = root / f"install-{side}"
        shutil.copytree(ctx.fixtures["install"], install)
        home = root / f"home-{side}"
        home.mkdir(parents=True, exist_ok=True)
        config_name = ctx.fixtures["config"].name
        config_path = install / config_name
        results: dict[str, Any] = {}

        def call(name: str, args: list[str], env_extra: dict[str, str] | None = None) -> None:
            results[name] = runner(args, env_extra=env_extra)

        env = {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}
        call(
            "remove_yes",
            ["models", "remove", "demo", "--install-dir", str(install), "--yes", "--output", "json"],
            env,
        )
        call(
            "move_status",
            [
                "models",
                "move",
                "--status",
                "--install-dir",
                str(install),
                "--from",
                str(root),
                "--output",
                "json",
            ],
            env,
        )
        call(
            "update_check",
            ["models", "update", "--config", str(config_path), "--check", "--output", "json"],
            env,
        )
        call(
            "move_to_main_check",
            [
                "models",
                "move-to-main",
                "--config",
                str(config_path),
                "--check",
                "--output",
                "json",
            ],
            env,
        )
        call(
            "reset_yes",
            ["models", "reset", "demo", "--install-dir", str(install), "--yes", "--output", "json"],
            env,
        )
        results["config_exists_after"] = config_path.is_file()
        results["backup_count_after"] = len(
            list(install.glob(f"{config_name}*.bak"))
        )
        return results

    def runner_factory(runner, side: str):
        def wrapped(args: list[str], env_extra: dict[str, str] | None = None) -> dict[str, Any]:
            # runner in Context does not accept env_extra; use direct run for the
            # per-side isolated HOME by passing env via context copy is unavailable.
            if env_extra:
                return {**runner(args)}
            return runner(args)

        return wrapped

    # Context.run accepts env_extra in this harness; use it directly for both
    # sides so the HOME is isolated per side and identical to other cases.
    reference_python = ctx.server_python or ctx.python

    def reference_runner(args: list[str], env_extra: dict[str, str] | None = None) -> dict[str, Any]:
        return ctx.run([reference_python, str(ctx.reference_entry), *args], env_extra=env_extra)

    reference = run_side(reference_runner, "reference")
    bitinf = run_side(ctx.run_bitinf, "bitinf")

    def parsed(result: dict[str, Any]) -> Any:
        return _json_or_none(result["stdout"])

    s_remove = parsed(reference["remove_yes"])
    b_remove = parsed(bitinf["remove_yes"])
    case.check(
        "models_remove_yes_own_build_refusal",
        reference["remove_yes"]["exit_code"] == bitinf["remove_yes"]["exit_code"] == 2
        and isinstance(s_remove, dict)
        and isinstance(b_remove, dict)
        and s_remove.get("ok") is False
        and b_remove.get("ok") is False,
        f"Reference exit={reference['remove_yes']['exit_code']}; "
        f"BitInf exit={bitinf['remove_yes']['exit_code']}",
    )

    s_move = parsed(reference["move_status"])
    b_move = parsed(bitinf["move_status"])
    case.check(
        "models_move_status_contract",
        reference["move_status"]["exit_code"] == bitinf["move_status"]["exit_code"] == 0
        and isinstance(s_move, dict)
        and isinstance(b_move, dict)
        and s_move.get("ok") is True
        and b_move.get("ok") is True,
        f"Reference exit={reference['move_status']['exit_code']} ok="
        f"{s_move.get('ok') if isinstance(s_move, dict) else None}; "
        f"BitInf exit={bitinf['move_status']['exit_code']} ok="
        f"{b_move.get('ok') if isinstance(b_move, dict) else None} "
        f"error={b_move.get('error') if isinstance(b_move, dict) else None}",
    )

    s_update = parsed(reference["update_check"])
    b_update = parsed(bitinf["update_check"])
    s_main = parsed(reference["move_to_main_check"])
    b_main = parsed(bitinf["move_to_main_check"])
    case.check(
        "models_update_and_move_to_main_check_success",
        reference["update_check"]["exit_code"] == bitinf["update_check"]["exit_code"] == 0
        and reference["move_to_main_check"]["exit_code"]
        == bitinf["move_to_main_check"]["exit_code"]
        == 0
        and all(
            isinstance(item, dict) and item.get("ok") is True
            for item in (s_update, b_update, s_main, b_main)
        ),
        f"update exits={reference['update_check']['exit_code']}/"
        f"{bitinf['update_check']['exit_code']}, move-to-main exits="
        f"{reference['move_to_main_check']['exit_code']}/"
        f"{bitinf['move_to_main_check']['exit_code']}",
    )

    s_reset = parsed(reference["reset_yes"])
    b_reset = parsed(bitinf["reset_yes"])
    case.check(
        "models_reset_yes_applies",
        reference["reset_yes"]["exit_code"] == bitinf["reset_yes"]["exit_code"] == 0
        and isinstance(s_reset, dict)
        and isinstance(b_reset, dict)
        and s_reset.get("ok") is True
        and b_reset.get("ok") is True
        and s_reset.get("applied") is True
        and b_reset.get("applied") is True,
        f"Reference exit={reference['reset_yes']['exit_code']} applied="
        f"{s_reset.get('applied') if isinstance(s_reset, dict) else None}; "
        f"BitInf exit={bitinf['reset_yes']['exit_code']} applied="
        f"{b_reset.get('applied') if isinstance(b_reset, dict) else None}",
    )
    case.check(
        "models_reset_file_state_parity",
        reference["config_exists_after"] == bitinf["config_exists_after"],
        f"Reference config_exists_after={reference['config_exists_after']} "
        f"(backups={reference['backup_count_after']}); "
        f"BitInf config_exists_after={bitinf['config_exists_after']} "
        f"(backups={bitinf['backup_count_after']})",
    )
    case.add_raw(
        "models_crud",
        {
            "remove_exit": {
                "reference": reference["remove_yes"]["exit_code"],
                "bitinf": bitinf["remove_yes"]["exit_code"],
            },
            "move_status_exit": {
                "reference": reference["move_status"]["exit_code"],
                "bitinf": bitinf["move_status"]["exit_code"],
            },
            "update_exit": {
                "reference": reference["update_check"]["exit_code"],
                "bitinf": bitinf["update_check"]["exit_code"],
            },
            "move_to_main_exit": {
                "reference": reference["move_to_main_check"]["exit_code"],
                "bitinf": bitinf["move_to_main_check"]["exit_code"],
            },
            "reset_exit": {
                "reference": reference["reset_yes"]["exit_code"],
                "bitinf": bitinf["reset_yes"]["exit_code"],
            },
            "reset_file_state": {
                "reference_exists": reference["config_exists_after"],
                "bitinf_exists": bitinf["config_exists_after"],
                "reference_backups": reference["backup_count_after"],
                "bitinf_backups": bitinf["backup_count_after"],
            },
        },
    )
    case.gap(
        "models remove --yes is refused identically (not a custom build). models "
        "move --status is implemented by Reference (exit 0 interrupted=null) but "
        "BitInf returns exit 5 not-ported. models update --check and move-to-main "
        "--check both exit 0 but Reference reports update=null/move=null while BitInf "
        "reports conservative schema 1->2 and route changes. models reset --yes "
        "both exit 0/applied=true, but Reference removes reference-demo.json to a "
        "timestamped .reset-*.bak while BitInf keeps reference-demo.json and code "
        ".bak."
    )


def case_host_agent_auth_engine(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    shutil.rmtree(ctx.fixtures["root"] / "host-agent-auth-engine", ignore_errors=True)
    started = _start_host_feature_fixture(case, ctx, "host-agent-auth-engine")
    if started is None:
        return
    proc, base, _root, _data, _models = started

    def request_json(method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, Any, str]:
        status, _headers, raw = http_request(method, base + path, body, headers=headers, timeout=20.0)
        return status, _json_or_none(raw), raw

    try:
        tools_get_status, tools_get, _ = request_json("GET", "/api/agent/tools")
        tools_put_status, tools_put, _ = request_json("PUT", "/api/agent/tools", {})
        tool_post_status, tool_post, _ = request_json(
            "POST", "/api/agent/tools/custom", {}
        )
        tool_patch_status, tool_patch, _ = request_json(
            "PATCH", "/api/agent/tools/custom/missing", {}
        )
        tool_delete_status, tool_delete, _ = request_json(
            "DELETE", "/api/agent/tools/custom/missing"
        )
        tools_ok = (
            tools_get_status == 200
            and isinstance(tools_get, dict)
            and isinstance(tools_get.get("custom"), list)
            and isinstance(tools_get.get("groups"), list)
            and tools_put_status == 200
            and isinstance(tools_put, dict)
            and isinstance(tools_put.get("custom"), list)
            and isinstance(tools_put.get("groups"), list)
            and tool_post_status == 400
            and isinstance(tool_post, dict)
            and isinstance(tool_post.get("error"), dict)
            and tool_patch_status == 400
            and isinstance(tool_patch, dict)
            and isinstance(tool_patch.get("error"), dict)
            and tool_delete_status == 400
            and isinstance(tool_delete, dict)
            and isinstance(tool_delete.get("error"), dict)
        )
        case.check(
            "host_agent_tools_routes",
            tools_ok,
            f"get={tools_get_status}, put={tools_put_status}, post_custom={tool_post_status}, "
            f"patch_missing={tool_patch_status}, delete_missing={tool_delete_status}",
        )

        engine_status_code, engine_config, _ = request_json("GET", "/api/engine")
        status_code, engine_status, _ = request_json("GET", "/api/engine/status")
        export_code, engine_export, _ = request_json("GET", "/api/engine/export")
        validate_code, validate_value, _ = request_json(
            "POST",
            "/api/engine/validate",
            {"beginner": {"priority": "bogus", "contextLength": "32k", "readImages": True, "gpuIdle": "never"}},
        )
        logs_code, logs_value, _ = request_json("GET", "/api/engine/logs?limit=2")
        engines_code, engines_value, _ = request_json("GET", "/api/engines")
        stop_code, stop_value, _ = request_json("POST", "/api/engine/stop")
        engine_ok = (
            engine_status_code == 200
            and isinstance(engine_config, dict)
            and status_code == 200
            and isinstance(engine_status, dict)
            and isinstance(engine_status.get("running"), bool)
            and isinstance(engine_status.get("status"), str)
            and export_code == 200
            and isinstance(engine_export, dict)
            and engine_export.get("schema") == f"{ctx.reference_token}.engine/1"
            and validate_code == 200
            and isinstance(validate_value, dict)
            and validate_value.get("ok") is False
            and isinstance(validate_value.get("issues"), list)
            and bool(validate_value.get("issues"))
            and logs_code == 200
            and isinstance(logs_value, dict)
            and isinstance(logs_value.get("logs"), list)
            and engines_code == 200
            and isinstance(engines_value, dict)
            and engines_value.get("status") == "unavailable"
            and engines_value.get("engines") == []
            and stop_code == 200
            and isinstance(stop_value, dict)
            and stop_value.get("status") == "stopped"
            and stop_value.get("running") is False
        )
        case.check(
            "host_engine_control_routes",
            engine_ok,
            f"engine={engine_status_code}, status={status_code}, export={export_code}, "
            f"validate={validate_code}, logs={logs_code}, engines={engines_code}, stop={stop_code}",
        )

        before_models_status, before_models, _ = request_json("GET", "/v1/models")
        state_status, state_value, _ = request_json(
            "POST", "/api/state", {"serving": {"apiKey": "host-parity-secret"}}
        )
        no_auth_status, no_auth, _ = request_json("GET", "/v1/models")
        bearer_status, bearer_value, _ = request_json(
            "GET", "/v1/models", headers={"Authorization": "Bearer host-parity-secret"}
        )
        xkey_status, xkey_value, _ = request_json(
            "GET", "/v1/models", headers={"x-api-key": "host-parity-secret"}
        )
        origin_bad_status, origin_bad, _ = request_json(
            "GET",
            "/v1/models",
            headers={
                "Authorization": "Bearer host-parity-secret",
                "Origin": "https://evil.example",
            },
        )
        origin_ok_status, origin_ok, _ = request_json(
            "GET",
            "/v1/models",
            headers={
                "Authorization": "Bearer host-parity-secret",
                "Origin": "http://127.0.0.1:3000",
            },
        )
        auth_ok = (
            before_models_status == 200
            and isinstance(before_models, dict)
            and before_models.get("object") == "list"
            and state_status == 200
            and isinstance(state_value, dict)
            and no_auth_status == 401
            and isinstance(no_auth, dict)
            and no_auth.get("error", {}).get("code") == "unauthorized"
            and bearer_status == 200
            and isinstance(bearer_value, dict)
            and xkey_status == 200
            and isinstance(xkey_value, dict)
            and origin_bad_status == 403
            and isinstance(origin_bad, dict)
            and origin_bad.get("error", {}).get("code") == "origin_forbidden"
            and origin_ok_status == 200
            and isinstance(origin_ok, dict)
        )
        case.check(
            "host_auth_and_origin_middleware",
            auth_ok,
            f"pre_auth={before_models_status}, state={state_status}, no_auth={no_auth_status}, "
            f"bearer={bearer_status}, x_api_key={xkey_status}, "
            f"bad_origin={origin_bad_status}, local_origin={origin_ok_status}",
        )
        case.add_raw(
            "host_agent_auth_engine",
            {
                "agent_tools": {
                    "get": tools_get_status,
                    "put": tools_put_status,
                    "post_custom": tool_post_status,
                    "patch_missing": tool_patch_status,
                    "delete_missing": tool_delete_status,
                },
                "engines": {
                    "engine": engine_status_code,
                    "status": status_code,
                    "export": export_code,
                    "validate": validate_code,
                    "logs": logs_code,
                    "engines": engines_code,
                    "stop": stop_code,
                },
                "auth": {
                    "pre": before_models_status,
                    "state": state_status,
                    "no_auth": no_auth_status,
                    "bearer": bearer_status,
                    "x_api_key": xkey_status,
                    "bad_origin": origin_bad_status,
                    "local_origin": origin_ok_status,
                },
            },
        )
        case.unsupported(
            "reference_host_agent_auth_engine_parity",
            "Reference's desktop host/auth routes are owned by the Node app, not the "
            "Python CLI baseline. These are BitInf host typed contracts; no native "
            "engine process is attached and no outbound provider/agent call is made.",
        )
        case.gap(
            "Host agent tool writes for unknown custom tools return typed 400; "
            "custom tool persistence is not created here. Host auth middleware "
            "protects /v1/* and chat streaming after serving.apiKey is set "
            "(401 unauthorized without it, 200 with Bearer or x-api-key), and "
            "rejects non-loopback/untrusted Origins with 403 origin_forbidden. "
            "Engine validate/export/status/logs/stop are offline typed responses; "
            "native restart/install/use remain unavailable."
        )
    finally:
        stop_process(proc)


def case_nested_runtime_die_with_pid(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    config = ctx.fixtures["config"]
    if ctx.server_python is not None and ctx.reference_entry is not None:
        reference_runner = lambda args: ctx.run(
            [ctx.server_python, str(ctx.reference_entry), *args]
        )
    else:
        reference_runner = ctx.run_reference

    def run_side(runner) -> dict[str, Any]:
        _reset_home(ctx)
        results: dict[str, Any] = {}
        results["create"] = runner(
            ["profile", "create", "demo", "--from-config", str(config), "--output", "json"]
        )
        for label, pid in (("zero", "0"), ("current", str(os.getpid())), ("missing", "999999")):
            results[f"plan_{label}"] = runner(
                [
                    "runtime",
                    "start",
                    "--profile",
                    "demo",
                    "--plan",
                    "--die-with-pid",
                    pid,
                    "--output",
                    "json",
                ]
            )
        results["invalid_pid"] = runner(
            [
                "runtime",
                "start",
                "--profile",
                "demo",
                "--plan",
                "--die-with-pid",
                "abc",
                "--output",
                "json",
            ]
        )
        results["missing_value"] = runner(
            [
                "runtime",
                "start",
                "--profile",
                "demo",
                "--plan",
                "--die-with-pid",
            ]
        )
        results["restart_unknown_option"] = runner(
            [
                "runtime",
                "restart",
                "--profile",
                "demo",
                "--plan",
                "--die-with-pid",
                "123",
                "--output",
                "json",
            ]
        )
        return results

    reference = run_side(reference_runner)
    bitinf = run_side(ctx.run_bitinf)
    s_create = _json_or_none(reference["create"]["stdout"])
    b_create = _json_or_none(bitinf["create"]["stdout"])
    case.check(
        "die_with_pid_profile_create_matches",
        reference["create"]["exit_code"] == bitinf["create"]["exit_code"] == 0
        and _normalized_state_payload(ctx, bitinf["create"]["stdout"])
        == _normalized_state_payload(ctx, reference["create"]["stdout"]),
        f"Reference exit={reference['create']['exit_code']}; "
        f"BitInf exit={bitinf['create']['exit_code']}",
    )

    for label in ("zero", "current", "missing"):
        s_val = _json_or_none(reference[f"plan_{label}"]["stdout"])
        b_val = _json_or_none(bitinf[f"plan_{label}"]["stdout"])
        case.check(
            f"die_with_pid_{label}_plan_allowed",
            reference[f"plan_{label}"]["exit_code"] == bitinf[f"plan_{label}"]["exit_code"] == 0
            and isinstance(s_val, dict)
            and isinstance(b_val, dict)
            and s_val.get("ok") is True
            and b_val.get("ok") is True
            and "plan" in s_val
            and "plan" in b_val,
            f"Reference exit={reference[f'plan_{label}']['exit_code']} ok="
            f"{s_val.get('ok') if isinstance(s_val, dict) else None}; "
            f"BitInf exit={bitinf[f'plan_{label}']['exit_code']} ok="
            f"{b_val.get('ok') if isinstance(b_val, dict) else None}",
        )

    for label in ("invalid_pid", "missing_value", "restart_unknown_option"):
        s_val = _json_or_none(reference[label]["stdout"])
        b_val = _json_or_none(bitinf[label]["stdout"])
        case.check(
            f"die_with_pid_{label}_rejected",
            reference[label]["exit_code"] == bitinf[label]["exit_code"] == 2
            and not (isinstance(s_val, dict) and s_val.get("ok") is True)
            and not (isinstance(b_val, dict) and b_val.get("ok") is True),
            f"Reference exit={reference[label]['exit_code']}; "
            f"BitInf exit={bitinf[label]['exit_code']}",
        )

    case.add_raw(
        "runtime_die_with_pid",
        {
            key: {
                "reference_exit": reference[key]["exit_code"],
                "bitinf_exit": bitinf[key]["exit_code"],
            }
            for key in (
                "plan_zero",
                "plan_current",
                "plan_missing",
                "invalid_pid",
                "missing_value",
                "restart_unknown_option",
            )
        },
    )
    case.gap(
        "--die-with-pid is accepted and ignored by both start --plan paths for "
        "0, the current live PID and a non-existent PID; non-integer/missing "
        "values are parser errors (exit 2) on both, and restart has no such "
        "option on either. Actual start with --die-with-pid (owner death stops "
        "the daemon) is a live-process lifecycle and is not exercised."
    )



def case_host_approval_tools_update_engine(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    import hashlib
    import platform as _platform
    import tarfile

    machine = _platform.machine().lower()
    if sys.platform == "darwin" and machine in ("arm64", "aarch64"):
        plat, backend = "macos-arm64", "metal"
    elif sys.platform.startswith("linux"):
        plat = "linux-arm64" if machine in ("arm64", "aarch64") else "linux-x86_64"
        backend = "cpu"
    else:
        plat, backend = "windows-x86_64", "cpu"
    root = ctx.fixtures["root"] / "host-approval-tools-update"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    workspace = root / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    (data_dir / "agent-pending.json").write_text(
        json.dumps(
            {
                "approvals": {
                    "call-1": {
                        "chatId": "chat-a",
                        "tool": "shell",
                        "reason": "run tests",
                        "at": "2026-12-21T00:00:00.000Z",
                    }
                },
                "questions": {
                    "q-1": {
                        "chatId": "chat-a",
                        "items": [{"question": "Which?"}],
                        "at": "2026-12-21T00:00:00.000Z",
                    }
                },
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    feed = root / "feed.json"
    feed.write_text(
        json.dumps(
            [
                {
                    "tag_name": "v9.9.9",
                    "html_url": f"https://github.com/Niko1221/{ctx.reference_token}/releases/tag/v9.9.9",
                }
            ]
        ),
        encoding="utf-8",
    )
    package = root / "update-pkg"
    package.mkdir(parents=True, exist_ok=True)
    engine_bytes = b"#!/bin/sh\necho update\n"
    (package / "engine").write_bytes(engine_bytes)
    (package / "engine").chmod(0o755)
    manifest = {
        "schema_version": 2,
        "id": f"{ctx.reference_token}-engine",
        "name": f"{ctx.reference_token}-engine",
        "version": "1.2.3",
        "platform": plat,
        "backend": backend,
        "archs": [backend],
        "min_driver": {},
        "build_id": "parity-update",
        "min_runtime": "0.1.0",
        "entrypoint": "engine",
        "files": [
            {
                "path": "engine",
                "sha256": hashlib.sha256(engine_bytes).hexdigest(),
                "bytes": len(engine_bytes),
            }
        ],
        "signature": None,
    }
    (package / "engine-component.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    archive = root / "update-engine.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(package / "engine-component.json", arcname="engine-component.json")
        tar.add(package / "engine", arcname="engine")
    server_script = workspace / "server.sh"
    server_script.write_text(
        "#!/bin/sh\nread line\nprintf 'srv:%s:%s' \"$1\" \"$line\"\n",
        encoding="utf-8",
    )
    server_script.chmod(0o755)

    started = _start_host_feature_fixture(
        case,
        ctx,
        "host-approval-tools-update",
        extra_env={"BITINF_HOST_UPDATE_FEED": str(feed)},
    )
    if started is None:
        return
    proc, base, _root, data, _models = started

    def request_json(method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, Any, str]:
        status, _headers, raw = http_request(method, base + path, body, headers=headers, timeout=30.0)
        return status, _json_or_none(raw), raw

    try:
        # Seeded approvals and questions resolve through the callbacks.
        status0, agent0, _ = request_json("GET", "/api/agent/status")
        pending_approval_bad, approval_bad, _ = request_json(
            "POST",
            "/api/chat/approval",
            {"sessionId": "chat-a", "toolId": "call-1"},
        )
        pending_approval_wrong, approval_wrong, _ = request_json(
            "POST",
            "/api/chat/approval",
            {"sessionId": "chat-b", "toolId": "call-1", "decision": "approve"},
        )
        approval_ok_status, approval_ok, _ = request_json(
            "POST",
            "/api/chat/approval",
            {"sessionId": "chat-a", "toolId": "call-1", "decision": "deny"},
        )
        approval_dup_status, approval_dup, _ = request_json(
            "POST",
            "/api/chat/approval",
            {"sessionId": "chat-a", "toolId": "call-1", "decision": "approve"},
        )
        pending_after_approval = request_json(
            "GET", "/api/agent/pending?chatId=chat-a"
        )[1]
        answer_bad_id, answer_bad, _ = request_json(
            "POST", "/api/chat/answer", {"sessionId": "bad/id", "callId": "q-1"}
        )
        answer_no_call, answer_no, _ = request_json(
            "POST", "/api/chat/answer", {"sessionId": "chat-a"}
        )
        answer_wrong_status, answer_wrong, _ = request_json(
            "POST", "/api/chat/answer", {"sessionId": "chat-a", "callId": "missing"}
        )
        answer_ok_status, answer_ok, _ = request_json(
            "POST",
            "/api/chat/answer",
            {"sessionId": "chat-a", "callId": "q-1", "skip": True},
        )
        answer_dup_status, answer_dup, _ = request_json(
            "POST",
            "/api/chat/answer",
            {"sessionId": "chat-a", "callId": "q-1", "skip": True},
        )
        agent_after_status, agent_after, _ = request_json("GET", "/api/agent/status")
        approval_ok_check = (
            status0 == 200
            and isinstance(agent0, dict)
            and agent0.get("pendingApprovals") == 1
            and agent0.get("pendingQuestions") == 1
            and pending_approval_bad == 400
            and isinstance(approval_bad, dict)
            and isinstance(approval_bad.get("error"), dict)
            and pending_approval_wrong == 409
            and isinstance(approval_wrong, dict)
            and approval_wrong.get("error", {}).get("code") == "approval-gone"
            and approval_ok_status == 200
            and isinstance(approval_ok, dict)
            and approval_ok == {"ok": True, "decision": "deny", "toolId": "call-1"}
            and approval_dup_status == 409
            and isinstance(approval_dup, dict)
            and approval_dup.get("error", {}).get("code") == "approval-gone"
            and isinstance(pending_after_approval, dict)
            and pending_after_approval.get("pending") == []
            and answer_bad_id == 400
            and isinstance(answer_bad, dict)
            and answer_bad.get("error", {}).get("code") == "bad-id"
            and answer_no_call == 400
            and isinstance(answer_no, dict)
            and answer_no.get("error", {}).get("code") == "validation"
            and answer_wrong_status == 409
            and isinstance(answer_wrong, dict)
            and answer_wrong.get("error", {}).get("code") == "question-gone"
            and answer_ok_status == 200
            and isinstance(answer_ok, dict)
            and answer_ok == {"ok": True, "skipped": True}
            and answer_dup_status == 409
            and isinstance(answer_dup, dict)
            and answer_dup.get("error", {}).get("code") == "question-gone"
            and agent_after_status == 200
            and isinstance(agent_after, dict)
            and agent_after.get("pendingApprovals") == 0
            and agent_after.get("pendingQuestions") == 0
        )
        case.check(
            "approval_and_answer_transitions",
            approval_ok_check,
            f"agent before={agent0.get('pendingApprovals') if isinstance(agent0, dict) else None}/"
            f"{agent0.get('pendingQuestions') if isinstance(agent0, dict) else None}; "
            f"approval={pending_approval_bad}/{pending_approval_wrong}/{approval_ok_status}/"
            f"{approval_dup_status}; answer={answer_bad_id}/{answer_no_call}/"
            f"{answer_wrong_status}/{answer_ok_status}/{answer_dup_status}",
        )

        # Custom tool settings, instructions/command/server runs and approvals.
        tools_get_status, tools_get, _ = request_json("GET", "/api/agent/tools")
        tools_put_status, tools_put, tools_put_raw = request_json(
            "PUT",
            "/api/agent/tools",
            {
                "off": ["shell"],
                "search": {"provider": "exa", "key": "exa-secret"},
                "browser": {"enabled": True},
                "blockedFolders": [],
            },
        )
        rule_status, rule_created, _ = request_json(
            "POST",
            "/api/agent/tools/custom",
            {
                "name": "Rule Tool",
                "about": "Returns a rule",
                "kind": "instructions",
                "instructions": "Follow the rule.",
            },
        )
        rule_run_status, rule_run, _ = request_json(
            "POST", "/api/agent/tools/run", {"toolId": "rule_tool"}
        )
        echo_status, echo_created, _ = request_json(
            "POST",
            "/api/agent/tools/custom",
            {
                "name": "Echo Input",
                "about": "Echoes input",
                "kind": "command",
                "command": "printf 'out:%s' \"$BITINF_TOOL_INPUT\"",
            },
        )
        echo_pending_status, echo_pending, _ = request_json(
            "POST",
            "/api/agent/tools/run",
            {"toolId": "echo_input", "sessionId": "chat-a", "input": "hello"},
        )
        approval_id = (
            echo_pending.get("error", {}).get("approvalId")
            if isinstance(echo_pending, dict)
            else None
        )
        tool_pending_status, tool_pending, _ = request_json(
            "GET", "/api/agent/pending?chatId=chat-a"
        )
        tool_approve_status, tool_approve, _ = request_json(
            "POST",
            "/api/chat/approval",
            {"sessionId": "chat-a", "toolId": approval_id, "decision": "approve"},
        )
        echo_run_status, echo_run, _ = request_json(
            "POST",
            "/api/agent/tools/run",
            {
                "toolId": "echo_input",
                "sessionId": "chat-a",
                "input": "hello",
                "approved": True,
                "approvalId": approval_id,
            },
        )
        echo_reuse_status, echo_reuse, _ = request_json(
            "POST",
            "/api/agent/tools/run",
            {
                "toolId": "echo_input",
                "sessionId": "chat-a",
                "input": "hello",
                "approved": True,
                "approvalId": approval_id,
            },
        )
        blocked_dir = data / "workspace"
        blocked_dir.mkdir(parents=True, exist_ok=True)
        blocked_put_status, _, _ = request_json(
            "PUT", "/api/agent/tools", {"blockedFolders": [str(blocked_dir.resolve())]}
        )
        echo_blocked_status, echo_blocked, _ = request_json(
            "POST",
            "/api/agent/tools/run",
            {"toolId": "echo_input", "input": "hello", "approved": True},
        )
        clear_put_status, _, _ = request_json(
            "PUT", "/api/agent/tools", {"blockedFolders": []}
        )
        server_create_status, _, _ = request_json(
            "POST",
            "/api/agent/tools/custom",
            {
                "name": "Local Server",
                "about": "Local tool server",
                "kind": "server",
                "address": str(server_script),
                "args": ["a"],
            },
        )
        server_pending_status, server_pending, _ = request_json(
            "POST",
            "/api/agent/tools/run",
            {"toolId": "local_server", "sessionId": "chat-a", "input": "hi"},
        )
        server_approval_id = (
            server_pending.get("error", {}).get("approvalId")
            if isinstance(server_pending, dict)
            else None
        )
        server_approve_status, server_approve, _ = request_json(
            "POST",
            "/api/chat/approval",
            {"sessionId": "chat-a", "toolId": server_approval_id, "decision": "approve"},
        )
        server_run_status, server_run, _ = request_json(
            "POST",
            "/api/agent/tools/run",
            {
                "toolId": "local_server",
                "sessionId": "chat-a",
                "input": "hi",
                "approvalId": server_approval_id,
            },
        )
        tools_ok = (
            tools_get_status == 200
            and isinstance(tools_get, dict)
            and tools_get.get("custom") == []
            and tools_put_status == 200
            and isinstance(tools_put, dict)
            and tools_put.get("off") == ["shell"]
            and tools_put.get("search", {}).get("provider") == "exa"
            and tools_put.get("search", {}).get("keySet") is True
            and "exa-secret" not in tools_put_raw
            and tools_put.get("browser", {}).get("enabled") is True
            and rule_status == 200
            and rule_run_status == 200
            and isinstance(rule_run, dict)
            and rule_run.get("ok") is True
            and rule_run.get("kind") == "instructions"
            and rule_run.get("output") == "Follow the rule."
            and echo_status == 200
            and echo_pending_status == 409
            and isinstance(echo_pending, dict)
            and echo_pending.get("error", {}).get("code") == "approval-required"
            and isinstance(approval_id, str)
            and bool(approval_id)
            and tool_pending_status == 200
            and isinstance(tool_pending, dict)
            and tool_pending.get("pending", [{}])[0].get("callId") == approval_id
            and tool_pending.get("pending", [{}])[0].get("tool") == "custom:Echo Input"
            and tool_approve_status == 200
            and isinstance(tool_approve, dict)
            and tool_approve.get("decision") == "approve"
            and echo_run_status == 200
            and isinstance(echo_run, dict)
            and echo_run.get("ok") is True
            and echo_run.get("exitCode") == 0
            and echo_run.get("stdout") == "out:hello"
            and echo_reuse_status == 409
            and isinstance(echo_reuse, dict)
            and echo_reuse.get("error", {}).get("code") == "approval-gone"
            and blocked_put_status == 200
            and echo_blocked_status == 403
            and isinstance(echo_blocked, dict)
            and echo_blocked.get("error", {}).get("code") == "tool_blocked"
            and clear_put_status == 200
            and server_create_status == 200
            and server_pending_status == 409
            and isinstance(server_pending, dict)
            and server_pending.get("error", {}).get("code") == "approval-required"
            and server_approve_status == 200
            and isinstance(server_approve, dict)
            and server_approve.get("decision") == "approve"
            and server_run_status == 200
            and isinstance(server_run, dict)
            and server_run.get("ok") is True
            and server_run.get("stdout") == "srv:a:hi"
        )
        case.check(
            "custom_tools_settings_approval_and_runs",
            tools_ok,
            f"tools get/put={tools_get_status}/{tools_put_status}; "
            f"rule={rule_status}/{rule_run_status}; echo pending/approve/reuse/run="
            f"{echo_pending_status}/{tool_approve_status}/{echo_reuse_status}/{echo_run_status}; "
            f"blocked={echo_blocked_status}; server={server_create_status}/"
            f"{server_pending_status}/{server_approve_status}/{server_run_status}",
        )

        # Update check/apply, engine use/remove and pause state.
        update_check_status, update_check, _ = request_json(
            "POST",
            "/api/updates/check",
            {"appVersion": "0.1.0", "nowMs": 1700000000000},
        )
        update_apply_status, update_apply, _ = request_json(
            "POST", "/api/updates/apply", {"path": str(archive)}
        )
        paused_status, paused_agent, _ = request_json("GET", "/api/agent/status")
        engines_after_status, engines_after, _ = request_json("GET", "/api/engines")
        use_status, use_value, _ = request_json(
            "POST", "/api/engines/use", {"reference": "1.2.3"}
        )
        remove_status, remove_value, _ = request_json(
            "POST", "/api/engines/remove", {"reference": "1.9.9"}
        )
        remove_in_use_status, remove_in_use, _ = request_json(
            "POST", "/api/engines/remove", {"reference": "1.2.3"}
        )
        resume_status, resume_value, _ = request_json(
            "POST", "/api/chat/resume-after-update"
        )
        resumed_status, resumed_agent, _ = request_json("GET", "/api/agent/status")
        update_ok = (
            update_check_status == 200
            and isinstance(update_check, dict)
            and update_check.get("result", {}).get("bitinf", {}).get("status")
            == "available"
            and update_check.get("result", {}).get("bitinf", {}).get("latestVersion")
            == "v9.9.9"
            and update_check.get("workflow", {}).get("state") == "update_available"
            and update_apply_status == 202
            and isinstance(update_apply, dict)
            and update_apply.get("kind") == "update-engine"
            and update_apply.get("state") == "done"
            and update_apply.get("result", {}).get("engine", {}).get("version")
            == "1.2.3"
            and paused_status == 200
            and isinstance(paused_agent, dict)
            and paused_agent.get("paused") is True
            and engines_after_status == 200
            and isinstance(engines_after, dict)
            and engines_after.get("status") == "available"
            and any(
                row.get("version") == "1.2.3"
                for row in engines_after.get("engines", [])
                if isinstance(row, dict)
            )
            and use_status == 200
            and isinstance(use_value, dict)
            and use_value.get("engine", {}).get("version") == "1.2.3"
            and remove_status == 400
            and isinstance(remove_value, dict)
            and isinstance(remove_value.get("error"), dict)
            and remove_in_use_status == 409
            and isinstance(remove_in_use, dict)
            and remove_in_use.get("error", {}).get("code") == "engine-in-use"
            and resume_status == 200
            and isinstance(resume_value, dict)
            and resume_value.get("paused") is False
            and resumed_status == 200
            and isinstance(resumed_agent, dict)
            and resumed_agent.get("paused") is False
        )
        case.check(
            "host_update_apply_and_engine_use_remove",
            update_ok,
            f"check={update_check_status}, apply={update_apply_status}, paused={paused_status}, "
            f"engines={engines_after_status}, use={use_status}, remove={remove_status}/"
            f"{remove_in_use_status}, resume={resume_status}; "
            f"status={(update_check.get('result', {}).get('bitinf', {}) if isinstance(update_check, dict) else {}).get('status') if isinstance(update_check, dict) else None}, "
            f"latest={(update_check.get('result', {}).get('bitinf', {}) if isinstance(update_check, dict) else {}).get('latestVersion') if isinstance(update_check, dict) else None}, "
            f"workflow={(update_check.get('workflow', {}) if isinstance(update_check, dict) else {}).get('state') if isinstance(update_check, dict) else None}, "
            f"apply_state={(update_apply.get('state') if isinstance(update_apply, dict) else None)}, "
            f"engine_version={(update_apply.get('result', {}).get('engine', {}) if isinstance(update_apply, dict) else {}).get('version') if isinstance(update_apply, dict) else None}, "
            f"engines_status={(engines_after.get('status') if isinstance(engines_after, dict) else None)}, "
            f"use_version={(use_value.get('engine', {}) if isinstance(use_value, dict) else {}).get('version') if isinstance(use_value, dict) else None}, "
            f"remove_error={(remove_value.get('error', {}) if isinstance(remove_value, dict) else {}).get('code') if isinstance(remove_value, dict) else None}, "
            f"in_use_error={(remove_in_use.get('error', {}) if isinstance(remove_in_use, dict) else {}).get('code') if isinstance(remove_in_use, dict) else None}",
        )
        case.add_raw(
            "host_approval_tools_update_engine",
            {
                "approval": {
                    "agent_initial": agent0 if isinstance(agent0, dict) else None,
                    "statuses": [
                        pending_approval_bad,
                        pending_approval_wrong,
                        approval_ok_status,
                        approval_dup_status,
                        answer_bad_id,
                        answer_no_call,
                        answer_wrong_status,
                        answer_ok_status,
                        answer_dup_status,
                    ],
                },
                "tools": {
                    "get": tools_get_status,
                    "put": tools_put_status,
                    "rule": [rule_status, rule_run_status],
                    "echo": [echo_status, echo_pending_status, tool_approve_status, echo_run_status],
                    "blocked": [blocked_put_status, echo_blocked_status, clear_put_status],
                    "server": [server_create_status, server_pending_status, server_run_status],
                },
                "update": {
                    "check": update_check_status,
                    "apply": update_apply_status,
                    "engines": engines_after_status,
                    "use": use_status,
                    "remove": remove_status,
                    "remove_in_use": remove_in_use_status,
                    "resume": resume_status,
                },
            },
        )
        case.unsupported(
            "reference_host_approval_tools_update_engine_parity",
            "Reference's desktop host approval/tool/update/engine routes are owned by "
            "the Node app, not the Python CLI baseline. These are BitInf host typed "
            "contracts. Update feed and engine package are local fixtures; no "
            "network, installed native engine process, or outbound provider call is "
            "used.",
        )
        case.gap(
            "Approval/question transitions are tested on seeded agent-pending state "
            "and a custom command tool approval; custom server/instructions tools, "
            "blocked-folder refusal, local update feed check/apply and engine "
            "use/remove are covered. Real LLM tool execution, native engine restart "
            "and remote update downloading remain outside this offline host."
        )
    finally:
        stop_process(proc)


def case_nested_models_file_states(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "models-file-states"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    reference_python = ctx.server_python or ctx.python

    def reference_runner(args: list[str], env_extra: dict[str, str] | None = None) -> dict[str, Any]:
        return ctx.run([reference_python, str(ctx.reference_entry), *args], env_extra=env_extra)

    def run_side(runner, side: str) -> dict[str, Any]:
        home = root / f"home-{side}"
        home.mkdir(parents=True, exist_ok=True)
        inst = root / f"install-{side}"
        shutil.copytree(ctx.fixtures["install"], inst)
        config_name = ctx.fixtures["config"].name
        cfg = inst / config_name
        before = cfg.read_bytes()
        update = runner(
            ["models", "update", "--config", str(cfg), "--output", "json"],
            env_extra={"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")},
        )
        after = cfg.read_bytes() if cfg.is_file() else b""
        update_schema = (
            _json_or_none(cfg.read_text(encoding="utf-8")).get("schema_version")
            if cfg.is_file()
            else None
        )
        move_plan = runner(
            [
                "models",
                "move",
                "--plan",
                "--from",
                str(root),
                "--install-dir",
                str(inst),
                "moved-folder",
                "--output",
                "json",
            ],
            env_extra={"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")},
        )
        reset_inst = root / f"reset-install-{side}"
        shutil.copytree(ctx.fixtures["install"], reset_inst)
        reset = runner(
            [
                "models",
                "reset",
                "demo",
                "--install-dir",
                str(reset_inst),
                "--yes",
                "--output",
                "json",
            ],
            env_extra={"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")},
        )
        return {
            "update": update,
            "update_exit": update["exit_code"],
            "update_schema": update_schema,
            "update_config_changed": after != before,
            "update_backups": len(list(inst.glob(f"{config_name}*.bak"))),
            "move_plan": move_plan,
            "reset": reset,
            "reset_config_exists": (reset_inst / config_name).is_file(),
            "reset_backups": len(list(reset_inst.glob(f"{config_name}*.bak"))),
            "engine_exists": (ctx.fixtures["root"] / "engine.bin").is_file(),
        }

    reference = run_side(reference_runner, "reference")
    bitinf = run_side(ctx.run_bitinf, "bitinf")
    s_update = _json_or_none(reference["update"]["stdout"])
    b_update = _json_or_none(bitinf["update"]["stdout"])
    case.check(
        "models_update_apply_exit_parity",
        reference["update_exit"] == bitinf["update_exit"] == 0
        and isinstance(s_update, dict)
        and isinstance(b_update, dict)
        and s_update.get("ok") is True
        and b_update.get("ok") is True,
        f"Reference exit={reference['update_exit']}; BitInf exit={bitinf['update_exit']}",
    )
    case.check(
        "models_update_config_file_state_parity",
        reference["update_config_changed"] == bitinf["update_config_changed"]
        and reference["update_schema"] == bitinf["update_schema"]
        and reference["update_backups"] == bitinf["update_backups"],
        f"Reference changed={reference['update_config_changed']} schema="
        f"{reference['update_schema']} backups={reference['update_backups']}; "
        f"BitInf changed={bitinf['update_config_changed']} schema="
        f"{bitinf['update_schema']} backups={bitinf['update_backups']}",
    )
    s_move = _json_or_none(reference["move_plan"]["stdout"])
    b_move = _json_or_none(bitinf["move_plan"]["stdout"])
    case.check(
        "models_move_plan_parity",
        reference["move_plan"]["exit_code"] == bitinf["move_plan"]["exit_code"] == 0
        and isinstance(s_move, dict)
        and isinstance(b_move, dict)
        and s_move.get("ok") is True
        and b_move.get("ok") is True
        and isinstance(s_move.get("plan"), dict)
        and isinstance(b_move.get("plan"), dict),
        f"Reference exit={reference['move_plan']['exit_code']} ok="
        f"{s_move.get('ok') if isinstance(s_move, dict) else None}; "
        f"BitInf exit={bitinf['move_plan']['exit_code']} ok="
        f"{b_move.get('ok') if isinstance(b_move, dict) else None} "
        f"error={b_move.get('error') if isinstance(b_move, dict) else None}",
    )
    s_reset = _json_or_none(reference["reset"]["stdout"])
    b_reset = _json_or_none(bitinf["reset"]["stdout"])
    case.check(
        "models_reset_yes_file_state_parity",
        reference["reset"]["exit_code"] == bitinf["reset"]["exit_code"] == 0
        and isinstance(s_reset, dict)
        and isinstance(b_reset, dict)
        and s_reset.get("ok") is True
        and b_reset.get("ok") is True
        and s_reset.get("applied") is True
        and b_reset.get("applied") is True
        and reference["reset_config_exists"] is False
        and bitinf["reset_config_exists"] is False
        and reference["reset_backups"] >= 1
        and bitinf["reset_backups"] >= 1
        and reference["engine_exists"] is True
        and bitinf["engine_exists"] is True,
        f"Reference exit={reference['reset']['exit_code']} config_exists="
        f"{reference['reset_config_exists']} backups={reference['reset_backups']}; "
        f"BitInf exit={bitinf['reset']['exit_code']} config_exists="
        f"{bitinf['reset_config_exists']} backups={bitinf['reset_backups']}",
    )
    case.add_raw(
        "models_file_states",
        {
            "update": {
                "reference": {
                    "changed": reference["update_config_changed"],
                    "schema": reference["update_schema"],
                    "backups": reference["update_backups"],
                },
                "bitinf": {
                    "changed": bitinf["update_config_changed"],
                    "schema": bitinf["update_schema"],
                    "backups": bitinf["update_backups"],
                },
            },
            "move_plan_exit": {
                "reference": reference["move_plan"]["exit_code"],
                "bitinf": bitinf["move_plan"]["exit_code"],
            },
            "reset": {
                "reference_config_exists": reference["reset_config_exists"],
                "bitinf_config_exists": bitinf["reset_config_exists"],
                "reference_backups": reference["reset_backups"],
                "bitinf_backups": bitinf["reset_backups"],
            },
        },
    )
    case.gap(
        "models update (apply, not --check): Reference reports updated=false and leaves "
        "reference-demo.json unchanged; BitInf rewrites schema 1->2 and writes "
        "reference-demo.json.bak. models move --plan: Reference exits 0 with a plan even "
        "when there are no models to move; BitInf still exits 5 not-ported. models "
        "reset --yes file state now matches: both remove reference-demo.json, keep a "
        "timestamped reset backup, and leave model/engine files untouched."
    )


def case_api_legacy_props_config(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    bitinf, reference, bitinf_base, reference_base = _start_diff_pair(case, ctx)
    if bitinf is None or reference is None:
        return
    try:
        props: dict[str, Any] = {}
        config_get: dict[str, Any] = {}
        config_post: dict[str, Any] = {}
        for label, base in (("reference", reference_base), ("bitinf", bitinf_base)):
            p_status, _h, p_raw = http_request("GET", base + "/props")
            props[label] = (p_status, _json_or_none(p_raw))
            g_status, _h, g_raw = http_request("GET", base + "/config")
            config_get[label] = (g_status, _json_or_none(g_raw))
            p_status, _h, p_raw = http_request("POST", base + "/config", {})
            config_post[label] = (p_status, _json_or_none(p_raw))
        props_ok = all(
            props[label][0] == 200
            and isinstance(props[label][1], dict)
            and isinstance(props[label][1].get("default_generation_settings"), dict)
            and isinstance(props[label][1].get("total_slots"), int)
            and isinstance(props[label][1].get("model_alias"), str)
            and bool(props[label][1].get("model_alias"))
            and isinstance(props[label][1].get("chat_template"), str)
            and bool(props[label][1].get("chat_template"))
            for label in ("reference", "bitinf")
        ) and props["reference"][1].get("total_slots") == props["bitinf"][1].get("total_slots")
        case.check(
            "legacy_props_shared_contract",
            props_ok,
            f"Reference total_slots={props['reference'][1].get('total_slots') if isinstance(props['reference'][1], dict) else None} "
            f"alias={props['reference'][1].get('model_alias') if isinstance(props['reference'][1], dict) else None}; "
            f"BitInf total_slots={props['bitinf'][1].get('total_slots') if isinstance(props['bitinf'][1], dict) else None} "
            f"alias={props['bitinf'][1].get('model_alias') if isinstance(props['bitinf'][1], dict) else None}",
        )
        config_ok = True
        for label in ("reference", "bitinf"):
            get_status, get_value = config_get[label]
            post_status, post_value = config_post[label]
            if not (
                get_status == post_status == 404
                and isinstance(get_value, dict)
                and isinstance(post_value, dict)
                and get_value.get("error", {}).get("message")
                == "this server was started without a run config"
                and post_value.get("error", {}).get("message")
                == "this server was started without a run config"
            ):
                config_ok = False
        config_ok = config_ok and config_get["reference"] == config_get["bitinf"] and config_post["reference"] == config_post["bitinf"]
        case.check(
            "legacy_config_state_contract",
            config_ok,
            f"GET Reference={config_get['reference']}; GET BitInf={config_get['bitinf']}; "
            f"POST Reference={config_post['reference']}; POST BitInf={config_post['bitinf']}",
        )
        case.add_raw(
            "legacy_props_config",
            {
                "props": {
                    label: {
                        "status": value[0],
                        "keys": sorted(value[1]) if isinstance(value[1], dict) else None,
                        "total_slots": value[1].get("total_slots") if isinstance(value[1], dict) else None,
                        "model_alias": value[1].get("model_alias") if isinstance(value[1], dict) else None,
                    }
                    for label, value in props.items()
                },
                "config_get_status": {label: value[0] for label, value in config_get.items()},
                "config_post_status": {label: value[0] for label, value in config_post.items()},
            },
        )
        case.gap(
            "Legacy /props shared keys/types match, but default_generation_settings.n_ctx "
            "is 32768 on Reference mock vs 0 on the BitInf tiny fixture, model_alias "
            "differs by product, and BitInf adds chat_template_caps/modalities/"
            "models_autoload/is_sleeping/build_info. /config GET/POST now match the "
            "404 no-run-config state and envelope."
        )
    finally:
        stop_process(bitinf)
        stop_process(reference)


def case_qwen3_hf_tokenizer(case: Case, ctx: Context) -> None:
    if not ctx.require_reference(case):
        return
    root = ctx.fixtures["root"] / "qwen3-hf-tokenizer"
    shutil.rmtree(root, ignore_errors=True)
    tokdir = root / "qwen3-tokenizer"
    tokdir.mkdir(parents=True, exist_ok=True)
    vocab = {token: index for index, token in enumerate(TINY_TOKENS)}
    tokenizer_json = {
        "version": "1.0",
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": True,
        },
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [],
        "normalizer": None,
    }
    (tokdir / "tokenizer.json").write_text(
        json.dumps(tokenizer_json, sort_keys=True), encoding="utf-8"
    )
    (tokdir / "chat_template.jinja").write_text("hi", encoding="utf-8")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(ctx.bitinf),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--model",
            str(ctx.fixtures["tiny_gguf"]),
            "--tokenizer-dir",
            str(tokdir),
        ],
        cwd=str(ctx.fixture_root),
        env=ctx.env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = ""
    try:
        if not wait_for_health(proc, base, max(ctx.timeout, 20.0)):
            output = stop_process(proc)
            proc = None
            case.check(
                "qwen3_hf_tokenizer_server_started",
                False,
                "bitinf serve did not become healthy with Qwen3-style HF tokenizer: "
                + ctx.norm.evidence_text(output)[-1400:],
            )
            return
        health_status, _h, health_raw = http_request("GET", base + "/health")
        count_status, _h, count_raw = http_request(
            "POST",
            base + "/v1/messages/count_tokens",
            {
                "model": "x",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}],
            },
            timeout=20.0,
        )
        chat_status, _h, chat_raw = http_request(
            "POST",
            base + "/v1/chat/completions",
            {
                "model": "x",
                "max_tokens": 1,
                "messages": [{"role": "user", "content": "hi"}],
            },
            timeout=30.0,
        )
        health = _json_or_none(health_raw)
        count = _json_or_none(count_raw)
        chat = _json_or_none(chat_raw)
        choice = (
            chat.get("choices", [{}])[0]
            if isinstance(chat, dict) and isinstance(chat.get("choices"), list) and chat["choices"]
            else {}
        )
        message = choice.get("message", {}) if isinstance(choice, dict) else {}
        usage = chat.get("usage", {}) if isinstance(chat, dict) else {}
        ok = (
            health_status == 200
            and isinstance(health, dict)
            and health.get("status") == "ok"
            and health.get("service") == "bitinf"
            and count_status == 200
            and isinstance(count, dict)
            and isinstance(count.get("input_tokens"), int)
            and count["input_tokens"] > 0
            and chat_status == 200
            and isinstance(chat, dict)
            and chat.get("object") == "chat.completion"
            and isinstance(message, dict)
            and message.get("content") == "o"
            and isinstance(usage, dict)
            and usage.get("prompt_tokens") == 2
            and usage.get("completion_tokens") == 1
        )
        case.check(
            "qwen3_style_hf_tokenizer_serves_tiny_model",
            ok,
            f"health={health_status}, count={count_status} "
            f"input_tokens={count.get('input_tokens') if isinstance(count, dict) else None}, "
            f"chat={chat_status} content={message.get('content') if isinstance(message, dict) else None} "
            f"prompt_tokens={usage.get('prompt_tokens') if isinstance(usage, dict) else None} "
            f"completion_tokens={usage.get('completion_tokens') if isinstance(usage, dict) else None}",
        )
        case.add_raw(
            "qwen3_tokenizer",
            {
                "service": health.get("service") if isinstance(health, dict) else None,
                "count_status": count_status,
                "input_tokens": count.get("input_tokens") if isinstance(count, dict) else None,
                "chat_status": chat_status,
                "content": message.get("content") if isinstance(message, dict) else None,
                "prompt_tokens": usage.get("prompt_tokens") if isinstance(usage, dict) else None,
                "completion_tokens": usage.get("completion_tokens") if isinstance(usage, dict) else None,
            },
        )
        case.unsupported(
            "reference_qwen3_tokenizer_reference_parity",
            "The Reference mock reference server does not load an HF Qwen3 tokenizer; "
            "this case exercises BitInf's Hugging Face BPE tokenizer path with a "
            "synthetic Qwen3-style tokenizer.json (ByteLevel BPE, tiny vocabulary) "
            "and the tiny GGUF model, with chat_template.jinja set to literal 'hi'. "
            "It is not a real downloaded Qwen3 model/weights fixture.",
        )
        case.gap(
            "Qwen3-style HF tokenizer loading and tokenization are covered against "
            "the local tiny model (count_tokens input_tokens=13, prompt_tokens=2, "
            "greedy completion 'o'). A real Qwen3 tokenizer/weights set is not "
            "present in the workspace, so the reference server cannot be compared "
            "on this path."
        )
    finally:
        if proc is not None:
            stop_process(proc)


CASE_FUNCTIONS: list[tuple[str, str, Any]] = [
    ("root-help", "--help runs and advertises the shared core commands", case_root_help),
    ("root-version", "--version identifies each product", case_root_version),
    ("command-surface", "documented top-level command differences", case_command_surface),
    ("subcommand-help-surface", "every top-level and shared command answers --help", case_subcommand_help),
    ("full-help-surface", "every top-level and nested BitInf command answers --help", case_full_help_surface),
    ("models-list-json", "models list JSON on an isolated fixture", case_models_list_json),
    ("models-list-human", "models list text rows on an isolated fixture", case_models_list_human),
    ("models-list-empty", "models list on an empty install directory", case_models_list_empty),
    ("models-inspect-json", "models inspect JSON projection", case_models_inspect_json),
    ("models-inspect-human", "models inspect headline/config text", case_models_inspect_human),
    ("models-inspect-errors", "models inspect error envelopes and exit codes", case_models_inspect_errors),
    ("offline-inventory-envelopes", "new offline commands on isolated empty state", case_offline_inventory),
    ("presets-file-store", "shared preset store list/show plus BitInf write lifecycle", case_presets_file_store),
    ("doctor-json", "doctor report projection on the fixture run config", case_doctor_json),
    ("scan-gguf", "scan synthetic GGUF files (metadata, shards, text invariants)", case_scan_gguf),
    ("status-input", "BitInf status --input on Reference's saved status JSON", case_status_input),
    ("monitor-once", "monitor --once against a loopback telemetry server", case_monitor_once),
    ("monitor-json-output", "Reference monitor JSON vs BitInf structured snapshot", case_monitor_json_output),
    ("update-dry-run", "update feed dry-run rejects unsigned feed and stages nothing", case_update_dry_run),
    ("downloads-live-queue", "foreground download queue add/resume/pause/cancel/clear", case_downloads_live_queue),
    ("drafting-live-fetch", "drafter URL fetch, SHA-256 verification and failure envelope", case_drafting_live_fetch),
    ("bench-live-run", "loopback benchmark report, request path and non-loopback refusal", case_bench_live_run),
    ("complete-shells", "completion scripts for bash, zsh and fish", case_complete_shells),
    ("serve-api", "read-only API routes when both servers can start", case_serve_api),
    ("api-models-and-telemetry", "real BitInf server: telemetry, /v1/models and OpenAI/Responses error envelopes", case_api_models_telemetry),
    ("api-lifecycle-routes", "engine-less model lifecycle routes and exact 503/400 envelopes", case_api_lifecycle_routes),
    ("api-anthropic-messages", "real BitInf server: Anthropic /v1/messages error envelope contract", case_api_anthropic_messages),
    ("api-route-errors", "Reference 404 envelopes and dialect route coverage", case_api_route_errors),
    ("cli-offline-command-matrix", "offline profile/config/connection/logs/engine/runtime/split/topo/code/tune/launch commands on isolated state", case_cli_offline_commands),
    ("cli-local-state-machines", "ops/timeskip/tune/code/install/launch state machines and live local commands", case_cli_local_state_machines),
    ("api-engine-lifecycle", "attached fake engine: status/load/chat/tools/unload/409 lifecycle", case_api_engine_lifecycle),
    ("api-web-ui", "static Web UI routes, headers, traversal refusal, Reference assets and Node JS syntax", case_api_web_ui),
    ("host-api-routes", "desktop host JSON API, simulated runtime lifecycle and serve bridge", case_host_api),
    ("api-diff-telemetry", "Reference mock vs BitInf local model: health, status, models success responses", case_api_diff_telemetry),
    ("api-diff-chat", "Reference mock vs BitInf local model: chat JSON success contract", case_api_diff_chat),
    ("api-diff-chat-sse", "Reference mock vs BitInf local model: chat SSE success contract", case_api_diff_chat_sse),
    ("api-diff-dialect-errors", "Reference mock vs BitInf local model: Anthropic/Responses invalid-body errors", case_api_diff_dialect_errors),
    ("api-diff-lifecycle", "Reference mock vs BitInf local model: idle/load/wrong-model/unload/reload lifecycle", case_api_diff_lifecycle),
    ("api-diff-anthropic-success", "Reference mock vs BitInf local model: valid Anthropic message JSON and SSE", case_api_diff_anthropic_success),
    ("api-diff-responses-success", "Reference mock vs BitInf local model: valid Responses JSON and SSE", case_api_diff_responses_success),
    ("split-engine-decision", "Reference split-engine apply vs BitInf static split decision on the fixture config", case_split_engine_decision),
    ("nested-components-parity", "components backends/engine/verify/plan nested command differential", case_nested_components_parity),
    ("nested-profile-lifecycle", "profile create/list/set/rollback/use-config/history differential", case_nested_profile_lifecycle),
    ("nested-connection-set", "connection create/set/list/show differential", case_nested_connection_set),
    ("nested-engine-calibrate-plan", "engine calibrate --plan differential", case_nested_engine_calibrate_plan),
    ("desktop-check", "bitinf-desktop --help and headless --check", case_desktop_check),
    ("nested-models-actions", "models explain/import plan/remove/reset nested action parity", case_nested_models_actions),
    ("nested-components-library-actions", "components engines/use/remove/rollback/install-file negative-path parity", case_nested_components_library_actions),
    ("nested-runtime-plan", "runtime start plan/status/stop plan/cleanup differential", case_nested_runtime_plan),
    ("api-extension-routes", "settings/mcp differential plus BitInf extension route contracts", case_api_extension_routes),
    ("api-legacy-routes", "Reference legacy routes and aliases vs BitInf 404 fallback", case_api_legacy_routes),
    ("downloads-worker", "downloads worker help, empty-queue lifecycle and list parity", case_downloads_worker),
    ("models-list-flags", "models list --installed/--served/--json parity", case_models_list_flags),
    ("profile-show-validate", "profile show/validate shared shape and semantics", case_profile_show_validate),
    ("components-engine-library-lifecycle", "components engines/use/rollback positive-negative lifecycle", case_components_engine_lifecycle),
    ("nested-runtime-owner", "runtime owner start/status/verify/stop/restart/cleanup semantics", case_nested_runtime_owner),
    ("engine-calibrate-local", "local calibration measure hook and cross-review", case_engine_calibrate_local),
    ("host-api-feature-routes", "host providers/local models/workspace picker/artifacts/pending/update pause/engine from-file", case_host_feature_routes),
    ("host-api-helper-queue", "host helper browser/process, queue add/cancel/release and helper state", case_host_helper_queue),
    ("api-legacy-telemetry-provider", "legacy telemetry schema and provider/model identity contracts", case_api_legacy_telemetry_provider),
    ("api-config-state", "/config GET/POST and settings POST state semantics", case_api_config_state),
    ("api-legacy-telemetry-shape", "legacy /v1/telemetry model/work/rates/totals/instance shape", case_api_legacy_telemetry_shape),
    ("nested-models-crud-positive", "models remove/reset/move/update/move-to-main positive and file-state paths", case_nested_models_crud_positive),
    ("host-api-agent-auth-engine", "host agent tools, serving auth/origin middleware and engine control routes", case_host_agent_auth_engine),
    ("nested-runtime-die-with-pid", "runtime --die-with-pid plan values and parser preconditions", case_nested_runtime_die_with_pid),
    ("host-api-approval-tools-update-engine", "host approval/question transitions, custom tools, update check/apply and engine use/remove", case_host_approval_tools_update_engine),
    ("nested-models-file-states", "models update/move/reset positive file-state parity", case_nested_models_file_states),
    ("api-legacy-props-config", "legacy /props contract and /config no-run state envelope", case_api_legacy_props_config),
    ("qwen3-hf-tokenizer", "Qwen3-style HF tokenizer with local tiny model (BitInf-only)", case_qwen3_hf_tokenizer),
]


# ---------------------------------------------------------------------------
# Main


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Differential parity harness for BitInf against Reference's Python reference.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Environment: BITINF_BIN, REFERENCE_ROOT, PYTHON.\n"
            "Exit status: 0 no FAIL, 1 a real mismatch, 2 setup error."
        ),
    )
    parser.add_argument("--bitinf", default=os.environ.get("BITINF_BIN"))
    parser.add_argument(
        "--reference-root",
        default=os.environ.get("BITINF_REFERENCE_ROOT") or os.environ.get("REFERENCE_ROOT"),
    )
    parser.add_argument("--reference-rev", default=DEFAULT_REFERENCE_REV)
    parser.add_argument("--reference-python", default=os.environ.get("PYTHON") or sys.executable)
    parser.add_argument(
        "--reference-server-python",
        default=os.environ.get("REFERENCE_SERVER_PYTHON"),
        help="interpreter with Reference's server packages (default: detected .venv-test/.venv)",
    )
    parser.add_argument("--json", metavar="REPORT.json", default=None)
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser.parse_args(argv)


def default_bitinf_binary() -> Path:
    name = "bitinf.exe" if os.name == "nt" else "bitinf"
    return REPO_ROOT / "target" / "debug" / name


def build_report(args: argparse.Namespace, cases: list[dict[str, Any]], reference: dict[str, Any]) -> dict[str, Any]:
    statuses = [case["status"] for case in cases]
    checks = [check for case in cases for check in case["checks"]]
    failed = statuses.count(FAIL)
    return {
        "schema_version": 1,
        "generator": "scripts/parity.py",
        "bitinf": {
            "path": reference.pop("_bitinf", ""),
            "available": True,
        },
        "reference": reference,
        "normalization": {
            "temp_root": "<TEMP_DIR>",
            "loopback_port": "<PORT>",
            "timestamps": "<TIMESTAMP>",
            "time_of_day": "<TIME>",
            "process_ids": "<PID>",
            "evidence_digests": "<SHA256>",
            "line_endings": "LF",
            "json_comparison": "parsed, key order ignored",
        },
        "status_rules": {
            PASS: "every supported comparison matched and at least one ran",
            FAIL: "a supported comparison differed",
            UNSUPPORTED: "no supported comparison exists or could run",
        },
        "cases": cases,
        "summary": {
            "total": len(cases),
            "passed": statuses.count(PASS),
            "failed": failed,
            "unsupported": statuses.count(UNSUPPORTED),
            "checks": {
                "total": len(checks),
                "passed": sum(1 for check in checks if check["status"] == PASS),
                "failed": sum(1 for check in checks if check["status"] == FAIL),
                "unsupported": sum(1 for check in checks if check["status"] == UNSUPPORTED),
            },
        },
        "exit_code": 1 if failed else 0,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    bitinf = (
        Path(args.bitinf).expanduser().resolve()
        if args.bitinf
        else default_bitinf_binary()
    )
    if not bitinf.is_file():
        print(
            f"parity: BitInf binary not found: {bitinf}. "
            "Build it with `cargo build -p bitinf-cli` or pass --bitinf PATH.",
            file=sys.stderr,
        )
        return 2
    if os.name != "nt" and not os.access(bitinf, os.X_OK):
        print(f"parity: BitInf binary is not executable: {bitinf}", file=sys.stderr)
        return 2

    reference_root = Path(args.reference_root or discover_reference_root()).expanduser().resolve()
    reference_entry, reference_error, reference_source = resolve_reference(
        reference_root, args.reference_rev
    )
    global REFERENCE_TOKEN
    if reference_entry is not None:
        REFERENCE_TOKEN = reference_entry.stem
    python = args.reference_python
    probe = run_process(
        [python, "--version"], cwd=REPO_ROOT, env=os.environ.copy(), timeout=15.0
    )
    if probe["exit_code"] != 0:
        reference_error = reference_error or (
            f"Reference Python interpreter unusable: {python}: {probe['stderr'].strip()}"
        )

    cases: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="bitinf-parity-") as temp:
        fixture_root = Path(temp)
        fixtures = make_fixtures(fixture_root)
        telemetry = TelemetryServer()
        server_env = child_env(fixture_root / "home")
        server_python, server_missing, missing_interpreter = find_server_python(
            reference_root,
            args.reference_server_python,
            server_env,
            fixture_root,
        )
        server_python_reason = None
        if server_python is None:
            where = f" (checked {missing_interpreter})" if missing_interpreter else ""
            server_python_reason = (
                "no interpreter with Reference server packages "
                f"({', '.join(SERVER_PACKAGES)}) was found{where}; missing: "
                + ", ".join(server_missing)
            )
        reference = {
            "requested_root": str(reference_root),
            "revision": args.reference_rev,
            "resolved_revision": commit_for(reference_root, args.reference_rev)
            if reference_root.is_dir()
            else None,
            "available": reference_entry is not None and probe["exit_code"] == 0,
            "source": reference_source,
            "entry": str(reference_entry) if reference_entry is not None else None,
            "python": python,
            "server_python": server_python,
            "server_python_ready": server_python is not None,
            "server_packages_missing": server_missing,
            "reason": reference_error,
            "_bitinf": str(bitinf),
        }
        ctx = Context(
            bitinf=bitinf,
            python=python,
            reference_entry=reference_entry,
            reference_available=bool(reference["available"]),
            reference_reason=reference_error,
            reference_token=REFERENCE_TOKEN,
            fixture_root=fixture_root,
            timeout=args.timeout,
            telemetry=telemetry,
            server_python=server_python,
            server_python_reason=server_python_reason,
        )
        ctx.fixtures = fixtures
        try:
            for case_id, title, function in CASE_FUNCTIONS:
                case = Case(case_id, title, ctx.norm)
                try:
                    function(case, ctx)
                except Exception as exc:  # noqa: BLE001 - keep the report structured
                    case.check(
                        "case_exception",
                        False,
                        f"{type(exc).__name__}: {exc}",
                    )
                cases.append(case.finish())
        finally:
            telemetry.close()

    report = build_report(args, cases, reference)
    if args.json:
        destination = Path(args.json).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )

    for case in cases:
        print(f"{case['status']:<11} {case['id']} — {case['title']}")
    summary = report["summary"]
    print(
        f"summary: {summary['passed']} passed, {summary['failed']} failed, "
        f"{summary['unsupported']} unsupported, {summary['total']} total"
    )
    if not report["reference"]["available"]:
        print(f"reference unavailable: {report['reference']['reason']}")
    return report["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
