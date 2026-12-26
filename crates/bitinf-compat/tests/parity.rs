//! End-to-end gate for the differential parity harness in `scripts/parity.py`.
//!
//! The Python harness drives the real `bitinf` binary and the reference Python
//! implementation at baseline `4f07a6b18`, then writes a structured report with per
//! case `PASS` / `FAIL` / `UNSUPPORTED` statuses. These tests:
//!
//! 1. validate the report schema, case set, per-case status derivation and the
//!    exit code, and require the compared core cases to PASS when the reference
//!    is available;
//! 2. prove the report and console output are byte-for-byte deterministic
//!    across two runs (fixture paths, ports, timestamps and digests are
//!    normalised by the harness);
//! 3. prove a real mismatch makes the harness exit non-zero and marks the
//!    affected case FAIL (negative control through a wrapper binary).
//!
//! The `api-anthropic-messages` case is a real contract check whose expected
//! value comes from the reference baseline. It may be PASS or FAIL depending on
//! another slice (`bitinf-serve`), so this gate requires it to run but does not
//! require it to pass; the harness exit code is asserted to match the report's
//! real failures.
//!
//! Build the CLI first:
//!
//! ```text
//! cargo build -p bitinf-cli && cargo test -p bitinf-compat --test parity
//! ```
//!
//! Missing prerequisites (the `bitinf` binary or a Python interpreter) print a
//! `SKIP` line and return, matching the other compat end-to-end tests.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Mutex;

/// Both tests start loopback servers and compile the fake engine. Keep their
/// parity harness runs serial so port allocation and temp caches cannot race.
static PARITY_RUN_LOCK: Mutex<()> = Mutex::new(());

use serde_json::Value;

const BITINF_REV: &str = "4f07a6b18";

const EXPECTED_CASES: &[&str] = &[
    "root-help",
    "root-version",
    "command-surface",
    "subcommand-help-surface",
    "full-help-surface",
    "models-list-json",
    "models-list-human",
    "models-list-empty",
    "models-inspect-json",
    "models-inspect-human",
    "models-inspect-errors",
    "offline-inventory-envelopes",
    "presets-file-store",
    "doctor-json",
    "scan-gguf",
    "status-input",
    "monitor-once",
    "monitor-json-output",
    "update-dry-run",
    "downloads-live-queue",
    "drafting-live-fetch",
    "bench-live-run",
    "complete-shells",
    "serve-api",
    "api-models-and-telemetry",
    "api-lifecycle-routes",
    "api-anthropic-messages",
    "api-route-errors",
    "cli-offline-command-matrix",
    "cli-local-state-machines",
    "api-engine-lifecycle",
    "api-web-ui",
    "host-api-routes",
    "api-diff-telemetry",
    "api-diff-chat",
    "api-diff-chat-sse",
    "api-diff-dialect-errors",
    "api-diff-lifecycle",
    "api-diff-anthropic-success",
    "api-diff-responses-success",
    "split-engine-decision",
    "nested-components-parity",
    "nested-profile-lifecycle",
    "nested-connection-set",
    "nested-engine-calibrate-plan",
    "desktop-check",
    "nested-models-actions",
    "nested-components-library-actions",
    "nested-runtime-plan",
    "api-extension-routes",
    "api-legacy-routes",
    "downloads-worker",
    "models-list-flags",
    "profile-show-validate",
    "components-engine-library-lifecycle",
    "nested-runtime-owner",
    "engine-calibrate-local",
    "host-api-feature-routes",
    "host-api-helper-queue",
    "api-legacy-telemetry-provider",
    "api-config-state",
    "api-legacy-telemetry-shape",
    "nested-models-crud-positive",
    "host-api-agent-auth-engine",
    "nested-runtime-die-with-pid",
    "host-api-approval-tools-update-engine",
    "nested-models-file-states",
    "api-legacy-props-config",
    "qwen3-hf-tokenizer",
];

/// Cases that must actually run and PASS whenever the reference checkout is
/// available. Most compare directly with the reference; the newer lifecycle,
/// state-machine and Web UI cases assert isolated port contracts alongside the
/// pinned reference.
const CORE_CASES: &[&str] = &[
    "root-help",
    "root-version",
    "subcommand-help-surface",
    "full-help-surface",
    "models-list-json",
    "models-list-human",
    "models-list-empty",
    "models-inspect-json",
    "models-inspect-human",
    "models-inspect-errors",
    "offline-inventory-envelopes",
    "presets-file-store",
    "doctor-json",
    "scan-gguf",
    "status-input",
    "monitor-once",
    "monitor-json-output",
    "update-dry-run",
    "downloads-live-queue",
    "drafting-live-fetch",
    "bench-live-run",
    "complete-shells",
    "api-models-and-telemetry",
    "api-lifecycle-routes",
    "cli-offline-command-matrix",
    "cli-local-state-machines",
    "api-engine-lifecycle",
    "api-web-ui",
    "host-api-routes",
    "api-diff-telemetry",
    "api-diff-chat",
    "api-diff-chat-sse",
    "api-diff-dialect-errors",
    "api-diff-lifecycle",
    "api-diff-anthropic-success",
    "api-diff-responses-success",
    "split-engine-decision",
    "nested-profile-lifecycle",
    "nested-connection-set",
    "api-extension-routes",
    "downloads-worker",
    "models-list-flags",
    "profile-show-validate",
    "host-api-feature-routes",
    "host-api-helper-queue",
    "api-legacy-telemetry-provider",
    "host-api-agent-auth-engine",
    "nested-runtime-die-with-pid",
    "host-api-approval-tools-update-engine",
    "api-legacy-props-config",
    "qwen3-hf-tokenizer",
];

/// Differential server cases need a Python interpreter with the reference server
/// packages. When the report says none was found they must be UNSUPPORTED,
/// not FAIL; every other core case is still required to PASS.
const SERVER_CASES: &[&str] = &[
    "api-legacy-props-config",
    "api-diff-telemetry",
    "api-diff-chat",
    "api-diff-chat-sse",
    "api-diff-dialect-errors",
    "api-diff-lifecycle",
    "api-diff-anthropic-success",
    "api-diff-responses-success",
];

/// Cases owned by another slice that must run (not be UNSUPPORTED) but are
/// allowed to report a real FAIL. Their status is part of the report, not a
/// reason for this harness gate to fail.
const OTHER_SLICE_CASES: &[&str] = &[
    "api-anthropic-messages",
    "api-route-errors",
    "command-surface",
    "nested-components-parity",
    "nested-engine-calibrate-plan",
    "nested-models-actions",
    "nested-components-library-actions",
    "nested-runtime-plan",
    "components-engine-library-lifecycle",
    "nested-runtime-owner",
    "engine-calibrate-local",
    "nested-models-crud-positive",
    "nested-models-file-states",
];

/// Known-unimplemented surfaces documented by the harness. `serve-api` may be
/// PASS or UNSUPPORTED depending on the interpreter's server packages.
const ALWAYS_UNSUPPORTED: &[&str] = &[];

fn workspace_root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    manifest.canonicalize().unwrap_or(manifest)
}

fn parity_script() -> PathBuf {
    workspace_root().join("scripts/parity.py")
}

fn bitinf_root() -> PathBuf {
    env::var_os("BITINF_REFERENCE_ROOT")
        .or_else(|| env::var_os("REFERENCE_ROOT"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            workspace_root()
                .parent()
                .expect("workspace root has a parent")
                .join(bitinf_compat::legacy_command_name())
        })
}

fn python_interpreter() -> Option<String> {
    let python = env::var("PYTHON").unwrap_or_else(|_| "python3".to_string());
    let probe = Command::new(&python).arg("--version").output().ok()?;
    probe.status.success().then_some(python)
}

fn bitinf_binary() -> Option<PathBuf> {
    if let Some(value) = env::var_os("BITINF_BIN") {
        let candidate = PathBuf::from(value);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let name = format!("bitinf{}", env::consts::EXE_SUFFIX);
    if let Ok(exe) = env::current_exe() {
        for directory in exe.ancestors().skip(1) {
            let candidate = directory.join(&name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let fallback = workspace_root().join("target/debug").join(name);
    fallback.is_file().then_some(fallback)
}

fn snapshot_bitinf(bitinf: &Path, directory: &Path) -> PathBuf {
    let name = format!("bitinf-snapshot{}", env::consts::EXE_SUFFIX);
    let destination = directory.join(name);
    fs::copy(bitinf, &destination).unwrap_or_else(|error| {
        panic!(
            "copy bitinf {} to {}: {error}",
            bitinf.display(),
            destination.display()
        )
    });
    destination
}

fn run_parity(python: &str, bitinf: &Path, bitinf_root: &Path, report_path: &Path) -> Output {
    Command::new(python)
        .arg(parity_script())
        .args(["--bitinf"])
        .arg(bitinf)
        .arg("--reference-root")
        .arg(bitinf_root)
        .arg("--reference-rev")
        .arg(BITINF_REV)
        .arg("--reference-python")
        .arg(python)
        .args(["--json"])
        .arg(report_path)
        .current_dir(workspace_root())
        .output()
        .expect("run scripts/parity.py")
}

fn failure_details(output: &Output, report_path: &Path) -> String {
    let mut details = String::new();
    details.push_str("scripts/parity.py failed\n");
    details.push_str(&format!("status: {:?}\n", output.status.code()));
    details.push_str(&format!(
        "stdout:\n{}\nstderr:\n{}\n",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    ));
    if let Ok(text) = fs::read_to_string(report_path) {
        if let Ok(report) = serde_json::from_str::<Value>(&text) {
            details.push_str(&format!("report summary: {}\n", report["summary"]));
            if let Some(cases) = report["cases"].as_array() {
                for case in cases {
                    if case["status"] != "PASS" && case["status"] != "UNSUPPORTED" {
                        details
                            .push_str(&format!("failed case {}: {}\n", case["id"], case["checks"]));
                    }
                }
            }
        }
    }
    if details.len() > 12_000 {
        details.truncate(12_000);
        details.push_str("\n... [truncated]");
    }
    details
}

fn validate_report(report: &Value, stdout: &str) {
    assert_eq!(report["schema_version"], 1, "report schema_version");
    assert_eq!(report["generator"], "scripts/parity.py");
    let cases = report["cases"]
        .as_array()
        .unwrap_or_else(|| panic!("report has no cases array: {report}"));
    let ids: Vec<&str> = cases
        .iter()
        .map(|case| case["id"].as_str().expect("case id is a string"))
        .collect();
    assert_eq!(ids, EXPECTED_CASES, "case ids and order");

    let mut passed = 0u64;
    let mut failed = 0u64;
    let mut unsupported = 0u64;
    let mut checks_total = 0u64;
    let mut checks_passed = 0u64;
    let mut checks_failed = 0u64;
    let mut checks_unsupported = 0u64;

    for case in cases {
        let id = case["id"].as_str().expect("case id");
        let status = case["status"].as_str().expect("case status");
        assert!(
            matches!(status, "PASS" | "FAIL" | "UNSUPPORTED"),
            "{id}: unknown status {status}"
        );
        let checks = case["checks"]
            .as_array()
            .unwrap_or_else(|| panic!("{id}: checks is not an array"));
        assert!(!checks.is_empty(), "{id}: case has no checks");
        let mut has_pass = false;
        let mut has_fail = false;
        for check in checks {
            let check_status = check["status"].as_str().expect("check status");
            assert!(
                matches!(check_status, "PASS" | "FAIL" | "UNSUPPORTED"),
                "{id}: unknown check status {check_status}"
            );
            checks_total += 1;
            match check_status {
                "PASS" => {
                    has_pass = true;
                    checks_passed += 1;
                }
                "FAIL" => {
                    has_fail = true;
                    checks_failed += 1;
                }
                _ => checks_unsupported += 1,
            }
        }
        let derived = if has_fail {
            "FAIL"
        } else if has_pass {
            "PASS"
        } else {
            "UNSUPPORTED"
        };
        assert_eq!(status, derived, "{id}: status does not follow its checks");
        assert!(case["gaps"].is_array(), "{id}: gaps is not an array");
        assert!(
            case["evidence"].is_object(),
            "{id}: evidence is not an object"
        );
        match status {
            "PASS" => passed += 1,
            "FAIL" => failed += 1,
            _ => unsupported += 1,
        }
    }

    let summary = &report["summary"];
    assert_eq!(summary["total"], cases.len());
    assert_eq!(summary["passed"], passed);
    assert_eq!(summary["failed"], failed);
    assert_eq!(summary["unsupported"], unsupported);
    assert_eq!(summary["checks"]["total"], checks_total);
    assert_eq!(summary["checks"]["passed"], checks_passed);
    assert_eq!(summary["checks"]["failed"], checks_failed);
    assert_eq!(summary["checks"]["unsupported"], checks_unsupported);
    let expected_exit = if failed > 0 { 1 } else { 0 };
    assert_eq!(
        report["exit_code"], expected_exit,
        "exit code must follow real failures: {report}"
    );
    assert_eq!(
        failed > 0,
        checks_failed > 0,
        "a failed case must name at least one failed check: {report}"
    );
    assert!(
        stdout.contains(&format!("summary: {passed} passed, {failed} failed")),
        "console summary should report actual passes/failures: {stdout}"
    );

    let reference_available = report["reference"]["available"] == true;
    if reference_available {
        let server_ready = report["reference"]["server_python_ready"] == true;
        for id in CORE_CASES {
            let case = cases
                .iter()
                .find(|case| case["id"] == *id)
                .unwrap_or_else(|| panic!("missing core case {id}"));
            if !server_ready && SERVER_CASES.contains(id) {
                assert_eq!(
                    case["status"], "UNSUPPORTED",
                    "{id}: without a reference server interpreter the differential server case must be UNSUPPORTED:\n{case}"
                );
                continue;
            }
            assert_eq!(
                case["status"], "PASS",
                "{id}: compared core case should PASS when the reference is available:\n{case}"
            );
        }
        for id in ALWAYS_UNSUPPORTED {
            let case = cases
                .iter()
                .find(|case| case["id"] == *id)
                .unwrap_or_else(|| panic!("missing unsupported case {id}"));
            assert_eq!(
                case["status"], "UNSUPPORTED",
                "{id}: documented unsupported surface changed:\n{case}"
            );
        }
        let serve = cases
            .iter()
            .find(|case| case["id"] == "serve-api")
            .expect("serve-api case");
        assert_ne!(
            serve["status"], "FAIL",
            "serve-api must be PASS or UNSUPPORTED, not FAIL:\n{serve}"
        );
        for id in OTHER_SLICE_CASES {
            let case = cases
                .iter()
                .find(|case| case["id"] == *id)
                .unwrap_or_else(|| panic!("missing other-slice case {id}"));
            assert_ne!(
                case["status"], "UNSUPPORTED",
                "{id}: contract case must actually run when the reference is available:\n{case}"
            );
        }
    } else {
        for case in cases {
            assert_eq!(
                case["status"], "UNSUPPORTED",
                "without a reference every case is UNSUPPORTED: {}",
                case["id"]
            );
        }
    }
}

#[test]
fn parity_report_is_structured_core_cases_pass_and_is_deterministic() {
    let Some(python) = python_interpreter() else {
        eprintln!(
            "SKIP parity_report_is_structured_core_cases_pass_and_is_deterministic: \
             no usable python3"
        );
        return;
    };
    let Some(bitinf) = bitinf_binary() else {
        eprintln!(
            "SKIP parity_report_is_structured_core_cases_pass_and_is_deterministic: \
             bitinf is not built; run `cargo build -p bitinf-cli` and retry"
        );
        return;
    };
    let _serial = PARITY_RUN_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let temp = tempfile::tempdir().expect("create temp dir");
    // Freeze the binary for both runs: a concurrent `cargo build` must not make
    // the determinism check compare two different command surfaces.
    let snapshot = snapshot_bitinf(&bitinf, temp.path());
    let first_report = temp.path().join("first.json");
    let second_report = temp.path().join("second.json");
    let first = run_parity(&python, &snapshot, &bitinf_root(), &first_report);
    let second = run_parity(&python, &snapshot, &bitinf_root(), &second_report);
    assert!(
        matches!(first.status.code(), Some(0) | Some(1)),
        "{}",
        failure_details(&first, &first_report)
    );
    assert!(
        matches!(second.status.code(), Some(0) | Some(1)),
        "{}",
        failure_details(&second, &second_report)
    );
    assert!(
        first.stderr.is_empty(),
        "unexpected stderr: {}",
        String::from_utf8_lossy(&first.stderr)
    );
    let first_stdout = String::from_utf8(first.stdout).expect("parity stdout is UTF-8");
    let second_stdout = String::from_utf8(second.stdout).expect("parity stdout is UTF-8");
    assert_eq!(
        first_stdout, second_stdout,
        "console report changed between runs"
    );
    assert_eq!(
        fs::read(&first_report).expect("read first report"),
        fs::read(&second_report).expect("read second report"),
        "JSON report changed between runs (a non-deterministic field leaked through)"
    );
    let report: Value =
        serde_json::from_slice(&fs::read(&first_report).expect("read parity report"))
            .expect("parity report is valid JSON");
    validate_report(&report, &first_stdout);
}

#[cfg(unix)]
fn write_mismatch_wrapper(path: &Path, real_bitinf: &Path) {
    use std::os::unix::fs::PermissionsExt;

    let quoted = real_bitinf.to_string_lossy().replace('\'', "'\"'\"'");
    let script = format!(
        "#!/bin/sh\n\
         if [ \"$1\" = \"models\" ] && [ \"$2\" = \"list\" ] && [ \"$3\" = \"--install-dir\" ]; then\n\
         \x20 case \" $* \" in\n\
         \x20   *\" --output json \"*)\n\
         \x20     printf '%s\\n' '{{\"schema_version\":1,\"ok\":true}}'\n\
         \x20     exit 0\n\
         \x20     ;;\n\
         \x20 esac\n\
         fi\n\
         exec '{quoted}' \"$@\"\n"
    );
    fs::write(path, script).expect("write wrapper binary");
    let mut permissions = fs::metadata(path).expect("stat wrapper").permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(path, permissions).expect("make wrapper executable");
}

#[cfg(unix)]
#[test]
fn parity_exits_nonzero_and_marks_fail_on_a_real_mismatch() {
    let Some(python) = python_interpreter() else {
        eprintln!("SKIP parity_exits_nonzero_and_marks_fail_on_a_real_mismatch: no usable python3");
        return;
    };
    let Some(bitinf) = bitinf_binary() else {
        eprintln!(
            "SKIP parity_exits_nonzero_and_marks_fail_on_a_real_mismatch: bitinf is not built"
        );
        return;
    };
    let _serial = PARITY_RUN_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let temp = tempfile::tempdir().expect("create temp dir");
    let snapshot = snapshot_bitinf(&bitinf, temp.path());
    let wrapper = temp.path().join("bitinf-mismatch");
    write_mismatch_wrapper(&wrapper, &snapshot);
    let report_path = temp.path().join("mismatch-report.json");
    let output = run_parity(&python, &wrapper, &bitinf_root(), &report_path);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a real mismatch must exit 1\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value =
        serde_json::from_slice(&fs::read(&report_path).expect("read mismatch report"))
            .expect("mismatch report is valid JSON");
    assert_eq!(report["exit_code"], 1);
    assert!(
        report["summary"]["failed"].as_u64().unwrap_or(0) >= 1,
        "report should record at least one failure: {}",
        report["summary"]
    );
    let case = report["cases"]
        .as_array()
        .expect("cases array")
        .iter()
        .find(|case| case["id"] == "models-list-json")
        .expect("models-list-json case");
    assert_eq!(case["status"], "FAIL", "tampered models-list-json output");
    assert!(
        case["checks"]
            .as_array()
            .expect("checks array")
            .iter()
            .any(|check| check["status"] == "FAIL"),
        "the failing comparison should be named in the case checks"
    );
}
