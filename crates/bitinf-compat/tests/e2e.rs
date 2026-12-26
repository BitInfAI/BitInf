//! End-to-end compatibility tests that drive the built `bitinf` and
//! `bitinf-compat` executables through `std::process::Command`.
//!
//! `bitinf` belongs to the `bitinf-cli` package. Cargo builds it for
//! `cargo test -p bitinf-cli`, not for `cargo test -p bitinf-compat`, so these
//! tests locate it in the test executable's ancestor directories
//! (`target/debug/bitinf`, also with a custom `CARGO_TARGET_DIR`) and fall
//! back to `<workspace>/target/debug/bitinf`. When the binary has not been
//! built, the tests print a `SKIP` line and return without failing. Build it
//! first:
//!
//! ```text
//! cargo build -p bitinf-cli && cargo test -p bitinf-compat
//! ```
//!
//! Temp-directory paths appear in some outputs, so path comparisons normalize
//! the platform separator, a Windows verbatim prefix, drive-letter case, and
//! the temp root itself. The fixture engine is made executable on Unix. Test
//! directories are removed automatically by `tempfile::TempDir`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use bitinf_compat::{load_cases, write_cases};
use serde_json::{json, Value};
use tempfile::TempDir;

const COMPAT_BIN: &str = env!("CARGO_BIN_EXE_bitinf-compat");

/// Raw saved doctor report, copied from the fixture used by the CLI's own
/// status tests. The executable must normalize the nested `report` object.
const SAVED_DOCTOR_JSON: &str = r#"{
  "schema_version": 1,
  "ok": true,
  "report": {
    "schema_version": 1,
    "profile": "fixture",
    "backend": "CUDA",
    "ok": true,
    "components": [
      {"name": "engine", "status": "ok", "required": true, "version": "8.0.0"}
    ],
    "issues": [
      {"code": "LOCAL_BUILD", "severity": "info", "message": "fixture engine"}
    ],
    "live_gpu_probe": {
      "status": "ok",
      "selected_indices": [0],
      "cards": [
        {"index": 0, "name": "NVIDIA RTX 6000", "memory_mib": 49140, "uuid": "GPU-0", "driver_version": "580.95"}
      ]
    }
  }
}"#;

const NORMALIZED_STATUS_HUMAN: &str = "\
Backend: cuda
Loaded: unknown
Ready: yes
Engine ready: yes
GPU ready: yes
Vision ready: unknown
GPU 0: NVIDIA RTX 6000 | 49140 MiB | backend cuda | driver 580.95 | uuid GPU-0
";

fn workspace_root() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    manifest.canonicalize().unwrap_or(manifest)
}

/// Test executables normally live in `<target>/<profile>/deps/`, but some
/// runners place them under `target/<profile>/build/<package>/<hash>/out/`.
/// Search every ancestor so both layouts (and a custom `CARGO_TARGET_DIR`)
/// find the profile directory that holds `bitinf`.
fn bitinf_binary() -> Option<PathBuf> {
    let name = format!("bitinf{}", std::env::consts::EXE_SUFFIX);
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().skip(1) {
            let candidate = dir.join(&name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    let fallback = workspace_root().join("target/debug").join(&name);
    fallback.is_file().then_some(fallback)
}

fn bitinf_or_skip(test: &str) -> Option<PathBuf> {
    let binary = bitinf_binary();
    if binary.is_none() {
        eprintln!(
            "SKIP {test}: bitinf{} is not built; run `cargo build -p bitinf-cli` and retry",
            std::env::consts::EXE_SUFFIX
        );
    }
    binary
}

fn run_command(command: &mut Command, label: &str) -> Output {
    command
        .output()
        .unwrap_or_else(|error| panic!("{label}: could not spawn process: {error}"))
}

fn assert_success(output: &Output, label: &str) {
    assert_eq!(
        output.status.code(),
        Some(0),
        "{label}: stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "{label}: unexpected stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// Normalizes path spelling only; everything else stays byte-for-byte.
fn normalize_path_string(text: &str) -> String {
    let mut normalized = text.replace('\\', "/");
    if let Some(rest) = normalized.strip_prefix("//?/") {
        normalized = rest.to_string();
    }
    if normalized.len() >= 2 && normalized.as_bytes()[1] == b':' {
        normalized = format!(
            "{}{}",
            normalized[..1].to_ascii_lowercase(),
            &normalized[1..]
        );
    }
    normalized
}

/// Replaces the temp root (raw and canonical spellings) with a stable marker.
fn normalize_temp_paths(text: &str, roots: &[&Path]) -> String {
    let mut normalized = normalize_path_string(text);
    for root in roots {
        let mut forms = vec![root.to_path_buf()];
        if let Ok(canonical) = fs::canonicalize(root) {
            forms.push(canonical);
        }
        for form in forms {
            let spelled = normalize_path_string(&form.to_string_lossy());
            normalized = normalized.replace(&spelled, "<TEMP>");
        }
    }
    normalized
}

fn same_path(actual: &str, expected: &Path) -> bool {
    let actual = normalize_path_string(actual);
    if actual == normalize_path_string(&expected.to_string_lossy()) {
        return true;
    }
    fs::canonicalize(expected)
        .map(|canonical| actual == normalize_path_string(&canonical.to_string_lossy()))
        .unwrap_or(false)
}

struct ModelFixture {
    _temp: TempDir,
    install: PathBuf,
}

impl ModelFixture {
    /// An isolated explicit install directory with one valid model config and
    /// one unreadable config. Nothing outside the temp directory is consulted.
    fn new() -> Self {
        let temp = tempfile::tempdir().expect("create fixture temp directory");
        let root = temp.path();
        let install = root.join("install");
        let tokenizer = root.join("tokenizer");
        let pack = root.join("pack");
        let engine = root.join("engine.bin");

        fs::create_dir_all(&install).expect("create fixture install directory");
        fs::create_dir_all(&tokenizer).expect("create fixture tokenizer directory");
        fs::create_dir_all(&pack).expect("create fixture pack directory");
        fs::write(&engine, "#!/bin/sh\nexit 0\n").expect("write fixture engine");
        fs::write(tokenizer.join("vocab.json"), "{}").expect("write fixture vocab");
        fs::write(tokenizer.join("merges.txt"), "m").expect("write fixture merges");
        fs::write(tokenizer.join("token_type.json"), "{}").expect("write fixture token types");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&engine, fs::Permissions::from_mode(0o755))
                .expect("make fixture engine executable");
        }

        let config = json!({
            "exe": engine.to_string_lossy(),
            "tokenizer": tokenizer.to_string_lossy(),
            "args": ["--pack", pack.to_string_lossy()],
            "model_name": "Demo Model",
            "backend": "cpu",
        });
        fs::write(
            install.join(bitinf_compat::legacy_token("demo.json")),
            serde_json::to_vec(&config).expect("encode fixture config"),
        )
        .expect("write fixture model config");
        fs::write(
            install.join(bitinf_compat::legacy_token("broken.json")),
            b"{not json",
        )
        .expect("write unreadable fixture config");

        Self {
            _temp: temp,
            install,
        }
    }
}

#[test]
fn help_and_version_come_from_the_executable() {
    let Some(bitinf) = bitinf_or_skip("help_and_version_come_from_the_executable") else {
        return;
    };

    let help = run_command(Command::new(&bitinf).arg("--help"), "bitinf --help");
    assert_success(&help, "bitinf --help");
    let help_text = String::from_utf8(help.stdout).expect("help stdout is UTF-8");
    for expected in [
        "Usage: bitinf [COMMAND]",
        "version",
        "serve",
        "models",
        "status",
        "scan",
        "update",
        "monitor",
        "profile",
        "config",
        "connection",
        "logs",
        "doctor",
        "components",
        "engine",
        "runtime",
        "repair-access",
        "downloads",
        "drafting",
        "split-engine",
        "topo",
        "install",
        "ops",
        "bench",
        "timeskip",
        "tune",
        "presets",
        "launch",
        "code",
        "complete",
    ] {
        assert!(
            help_text.contains(expected),
            "help is missing {expected:?}:\n{help_text}"
        );
    }
    assert!(help_text.contains("--help") && help_text.contains("--version"));

    let expected_version = format!("bitinf {}\n", env!("CARGO_PKG_VERSION"));
    for args in [["--version"], ["-V"], ["version"]] {
        let output = run_command(
            Command::new(&bitinf).args(args),
            &format!("bitinf {}", args[0]),
        );
        assert_success(&output, &format!("bitinf {}", args[0]));
        assert_eq!(
            String::from_utf8(output.stdout).expect("version stdout is UTF-8"),
            expected_version,
            "unexpected version output for args {args:?}"
        );
    }
}

#[test]
fn models_list_uses_the_isolated_fixture_install() {
    let Some(bitinf) = bitinf_or_skip("models_list_uses_the_isolated_fixture_install") else {
        return;
    };
    let fixture = ModelFixture::new();

    let json_output = run_command(
        Command::new(&bitinf)
            .args(["models", "list", "--install-dir"])
            .arg(&fixture.install)
            .args(["--output", "json"]),
        "bitinf models list --output json",
    );
    assert_success(&json_output, "bitinf models list --output json");
    let inventory: Value =
        serde_json::from_slice(&json_output.stdout).expect("models list stdout is valid JSON");

    assert_eq!(inventory["schema_version"], json!(1));
    assert_eq!(inventory["ok"], json!(true));
    assert_eq!(inventory["scope"], "local_run_configs");
    assert_eq!(inventory["install_dir_source"], "explicit");
    let install_dir = inventory["install_dir"]
        .as_str()
        .expect("install_dir is a string");
    assert!(
        same_path(install_dir, &fixture.install),
        "install_dir {install_dir:?} should resolve to {}",
        fixture.install.display()
    );
    let install_dirs = inventory["install_dirs"]
        .as_array()
        .expect("install_dirs is an array");
    assert_eq!(install_dirs.len(), 1);
    assert!(same_path(
        install_dirs[0]
            .as_str()
            .expect("install_dirs entry is a string"),
        &fixture.install
    ));
    assert_eq!(inventory["model_count"], json!(2));
    assert_eq!(inventory["discovery_limit"], json!(128));
    // The exact ID set proves host discovery did not leak into the fixture.
    assert_eq!(
        inventory["models"],
        json!([
            {
                "id": "broken",
                "error": "run config is unreadable or invalid JSON",
                "component_status": "invalid"
            },
            {
                "id": "demo",
                "name": "Demo Model",
                "component_status": "present"
            }
        ])
    );

    let human_output = run_command(
        Command::new(&bitinf)
            .args(["models", "list", "--install-dir"])
            .arg(&fixture.install),
        "bitinf models list",
    );
    assert_success(&human_output, "bitinf models list");
    assert_eq!(
        String::from_utf8(human_output.stdout).expect("models list stdout is UTF-8"),
        concat!(
            "ID  STATUS  MODEL\n",
            "broken  invalid  run config is unreadable or invalid JSON\n",
            "demo  present  Demo Model\n",
            "\n",
            "2 models found.\n",
            "STATUS 'present' means the model's files are on disk; it does not verify that the engine can load them.\n",
        )
    );
}

#[test]
fn status_input_reads_saved_json_and_round_trips_its_own_output() {
    let Some(bitinf) =
        bitinf_or_skip("status_input_reads_saved_json_and_round_trips_its_own_output")
    else {
        return;
    };
    let temp = tempfile::tempdir().expect("create status temp directory");
    let input = temp.path().join("doctor-saved.json");
    fs::write(&input, SAVED_DOCTOR_JSON).expect("write saved doctor JSON");

    let json_output = run_command(
        Command::new(&bitinf)
            .args(["status", "--input"])
            .arg(&input)
            .args(["--output", "json"]),
        "bitinf status --input --output json",
    );
    assert_success(&json_output, "bitinf status --input --output json");
    let status: Value = serde_json::from_slice(&json_output.stdout)
        .expect("status --output json stdout is valid JSON");
    assert_eq!(status["schema_version"], json!(1));
    assert_eq!(status["hardware"]["backend"], "cuda");
    assert_eq!(
        status["hardware"]["gpus"],
        json!([{
            "index": 0,
            "name": "NVIDIA RTX 6000",
            "vram_mib": 49140,
            "backend": "cuda",
            "uuid": "GPU-0",
            "driver_version": "580.95"
        }])
    );
    assert_eq!(
        status["readiness"],
        json!({
            "ok": true,
            "engine_ready": true,
            "gpu_ready": true
        })
    );

    // Persist the executable's normalized JSON and feed it back as saved input.
    let saved = temp.path().join("normalized-status.json");
    fs::write(&saved, &json_output.stdout).expect("write normalized status JSON");
    let human_output = run_command(
        Command::new(&bitinf)
            .args(["status", "--input"])
            .arg(&saved)
            .args(["--output", "human"]),
        "bitinf status --input --output human",
    );
    assert_success(&human_output, "bitinf status --input --output human");
    assert_eq!(
        String::from_utf8(human_output.stdout).expect("status human stdout is UTF-8"),
        NORMALIZED_STATUS_HUMAN
    );
}

#[test]
fn compat_harness_records_real_output_and_flags_a_mismatch() {
    let Some(bitinf) = bitinf_or_skip("compat_harness_records_real_output_and_flags_a_mismatch")
    else {
        return;
    };
    let temp = tempfile::tempdir().expect("create compat temp directory");
    let cases = temp.path().join("cases.jsonl");
    let report = temp.path().join("report.json");
    let expected_version = format!("bitinf {}\n", env!("CARGO_PKG_VERSION"));

    let record = run_command(
        Command::new(COMPAT_BIN)
            .arg("record")
            .arg("--binary")
            .arg(&bitinf)
            .arg("--id")
            .arg("version")
            .arg(&cases)
            .arg("--")
            .arg("version"),
        "bitinf-compat record",
    );
    assert_success(&record, "bitinf-compat record");
    let expected_record_stdout = format!(
        "recorded version (exit 0, {} stdout bytes, 0 stderr bytes) in {}\n",
        expected_version.len(),
        cases.display()
    );
    assert_eq!(
        normalize_temp_paths(
            &String::from_utf8(record.stdout).expect("record stdout is UTF-8"),
            &[temp.path()]
        ),
        normalize_temp_paths(&expected_record_stdout, &[temp.path()])
    );

    let mut recorded = load_cases(&cases).expect("load recorded cases");
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].id, "version");
    assert_eq!(recorded[0].stdout, expected_version.as_bytes());
    assert!(recorded[0].stderr.is_empty());
    assert_eq!(recorded[0].exit_code, 0);

    let passing = run_command(
        Command::new(COMPAT_BIN)
            .arg("replay")
            .arg("--binary")
            .arg(&bitinf)
            .arg("--report")
            .arg(&report)
            .arg(&cases),
        "bitinf-compat replay (passing)",
    );
    assert_eq!(
        passing.status.code(),
        Some(0),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&passing.stdout),
        String::from_utf8_lossy(&passing.stderr)
    );
    assert!(passing.stderr.is_empty());
    assert_eq!(
        String::from_utf8(passing.stdout).expect("replay stdout is UTF-8"),
        "PASS version\n1 passed, 0 failed, 1 total\n"
    );
    let passing_report: Value =
        serde_json::from_slice(&fs::read(&report).expect("read passing replay report"))
            .expect("passing report is valid JSON");
    assert_eq!(passing_report["total"], json!(1));
    assert_eq!(passing_report["passed"], json!(1));
    assert_eq!(passing_report["failed"], json!(0));
    assert_eq!(passing_report["results"][0]["passed"], json!(true));
    assert_eq!(passing_report["results"][0]["mismatches"], json!([]));

    // Keep the recorded command but corrupt only the expectation, so the
    // mismatch comes from comparing against real `bitinf` output.
    let mut failing = recorded.remove(0);
    let wrong_stdout = b"bitinf 9.9.9\n";
    let wrong_stdout_len = wrong_stdout.len();
    let actual_stdout_len = expected_version.len();
    let first_difference = 7; // "bitinf " matches; the version's first digit differs.
    failing.id = "version-mismatch".to_string();
    failing.stdout = wrong_stdout.to_vec();
    let failing_cases = temp.path().join("failing.jsonl");
    let failing_report_path = temp.path().join("failing-report.json");
    write_cases(&failing_cases, std::slice::from_ref(&failing))
        .expect("write intentionally failing case");

    let failed = run_command(
        Command::new(COMPAT_BIN)
            .arg("replay")
            .arg("--binary")
            .arg(&bitinf)
            .arg("--report")
            .arg(&failing_report_path)
            .arg(&failing_cases),
        "bitinf-compat replay (mismatch)",
    );
    assert_eq!(
        failed.status.code(),
        Some(1),
        "stdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&failed.stdout),
        String::from_utf8_lossy(&failed.stderr)
    );
    assert!(failed.stderr.is_empty());
    let failed_stdout = String::from_utf8(failed.stdout).expect("replay stdout is UTF-8");
    assert!(
        failed_stdout.starts_with("FAIL version-mismatch (exit expected 0, actual 0)\n"),
        "{failed_stdout}"
    );
    assert!(
        failed_stdout.contains(&format!(
            "  stdout: differs at byte {first_difference} (expected {wrong_stdout_len} bytes, actual {actual_stdout_len})\n"
        )),
        "{failed_stdout}"
    );
    assert!(
        failed_stdout.ends_with("0 passed, 1 failed, 1 total\n"),
        "{failed_stdout}"
    );

    let failed_report: Value = serde_json::from_slice(
        &fs::read(&failing_report_path).expect("read failing replay report"),
    )
    .expect("failing report is valid JSON");
    assert_eq!(failed_report["total"], json!(1));
    assert_eq!(failed_report["passed"], json!(0));
    assert_eq!(failed_report["failed"], json!(1));
    let result = &failed_report["results"][0];
    assert_eq!(result["id"], "version-mismatch");
    assert_eq!(result["passed"], json!(false));
    let mismatch = &result["mismatches"][0];
    assert_eq!(mismatch["kind"], "output");
    assert_eq!(mismatch["stream"], "stdout");
    assert_eq!(mismatch["first_difference"], json!(first_difference));
    assert_eq!(mismatch["expected_len"], json!(wrong_stdout_len));
    assert_eq!(mismatch["actual_len"], json!(actual_stdout_len));
    assert_eq!(
        mismatch["expected_preview"],
        json!(format!(
            "bytes 0..{wrong_stdout_len}: {:?}",
            String::from_utf8_lossy(wrong_stdout)
        ))
    );
    assert_eq!(
        mismatch["actual_preview"],
        json!(format!(
            "bytes 0..{actual_stdout_len}: {:?}",
            expected_version
        ))
    );
    assert_ne!(mismatch["expected_sha256"], mismatch["actual_sha256"]);
}
