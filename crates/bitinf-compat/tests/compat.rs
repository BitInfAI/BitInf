use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use bitinf_compat::{
    compare_case, load_cases, record_case, replay, run_case, run_command, write_cases, Case,
    CommandLine, CompatError, Mismatch, Stream,
};
use tempfile::tempdir;

const FIXTURE: &str = env!("CARGO_BIN_EXE_compat-fixture");

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn golden(name: &str) -> Vec<u8> {
    if name.starts_with("legacy-") {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/cases")
            .join(name);
        let text = fs::read_to_string(&path).expect("golden template");
        return text
            .replace("@LEGACY@", bitinf_compat::legacy_command_name())
            .replace("@LEGACY_CAP@", bitinf_compat::legacy_display_name())
            .replace(
                "@LEGACY_UPPER@",
                &bitinf_compat::legacy_command_name().to_ascii_uppercase(),
            )
            .into_bytes();
    }
    fs::read(repo_root().join("tests/golden").join(name)).expect("golden file")
}

fn golden_cases_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cases/legacy-golden.jsonl")
}

fn case(id: &str, args: &[&str], stdout: &[u8], stderr: &[u8], exit_code: i32) -> Case {
    Case {
        id: id.to_string(),
        command: CommandLine::Args(args.iter().map(|arg| (*arg).to_string()).collect()),
        stdin: Vec::new(),
        stdout: stdout.to_vec(),
        stderr: stderr.to_vec(),
        exit_code,
    }
}

#[test]
fn run_case_captures_streams_exit_code_and_stdin() {
    let case = case(
        "emit",
        &["emit", "out\n", "err\n", "9"],
        b"out\n",
        b"err\n",
        9,
    );
    let output = run_case(FIXTURE, &case).unwrap();
    assert_eq!(output.stdout, b"out\n");
    assert_eq!(output.stderr, b"err\n");
    assert_eq!(output.exit_code, 9);
    assert_eq!(compare_case(&case, &output), Vec::new());

    let mut piped = case;
    piped.command = CommandLine::Args(vec!["stdin-echo".to_string()]);
    piped.stdin = b"piped input\n".to_vec();
    let output = run_case(FIXTURE, &piped).unwrap();
    assert_eq!(output.stdout, b"piped input\n");
    assert_eq!(output.stderr, b"");
    assert_eq!(output.exit_code, 0);

    let os_args = [OsString::from("raw-bytes")];
    let output = run_command(Path::new(FIXTURE), &os_args, b"").unwrap();
    assert_eq!(output.stdout, [0x00, 0xff, b'\n', b'h', b'i']);
}

#[test]
fn loads_golden_cases_with_file_references() {
    let cases = load_cases(golden_cases_path()).unwrap();
    let ids: Vec<&str> = cases.iter().map(|case| case.id.as_str()).collect();
    assert_eq!(
        ids,
        [
            "legacy-help",
            "legacy-version",
            "models-list-empty-text",
            "models-list-empty-json"
        ]
    );
    assert_eq!(cases[0].stdout, golden("legacy-help.txt"));
    assert_eq!(cases[1].stdout, golden("legacy-version.txt"));
    assert_eq!(cases[2].stdout, golden("models-list-empty.txt"));
    assert_eq!(cases[3].stdout, golden("models-list-empty.json"));
    assert!(cases.iter().all(|case| case.stderr.is_empty()));
    assert!(cases.iter().all(|case| case.exit_code == 0));
    assert_eq!(
        cases[0].command,
        CommandLine::Args(vec!["golden".to_string(), "legacy-help.txt".to_string()])
    );
}

#[test]
fn replays_golden_cases_byte_exact() {
    let cases = load_cases(golden_cases_path()).unwrap();
    let report = replay(FIXTURE, &cases);
    assert_eq!(report.total, 4, "{}", report.to_json_pretty().unwrap());
    assert_eq!(report.passed, 4, "{}", report.to_json_pretty().unwrap());
    assert_eq!(report.failed, 0);
    assert!(report.all_passed());
    assert!(report
        .results
        .iter()
        .all(|result| result.passed && result.mismatches.is_empty()));
    let again = replay(FIXTURE, &cases);
    assert_eq!(report, again);
}

#[test]
fn corrupted_golden_reports_length_and_offset() {
    let cases = load_cases(golden_cases_path()).unwrap();
    let mut help = cases
        .into_iter()
        .find(|case| case.id == "legacy-help")
        .unwrap();
    help.command = CommandLine::Args(vec![
        "golden-corrupt".to_string(),
        "legacy-help.txt".to_string(),
    ]);
    let report = replay(FIXTURE, &[help]);
    assert_eq!(report.passed, 0);
    assert_eq!(report.failed, 1);
    let result = &report.results[0];
    assert_eq!(result.mismatches.len(), 1);
    match &result.mismatches[0] {
        Mismatch::Output {
            stream,
            expected_len,
            actual_len,
            first_difference,
            expected_sha256,
            actual_sha256,
            expected_preview,
            actual_preview,
        } => {
            let expected = golden("legacy-help.txt");
            assert_eq!(*stream, Stream::Stdout);
            assert_eq!(*expected_len, expected.len());
            assert_eq!(*actual_len, expected.len() + 1);
            assert_eq!(*first_difference, expected.len());
            assert_ne!(expected_sha256, actual_sha256);
            assert!(expected_preview.starts_with("bytes "));
            assert!(actual_preview.contains('!'));
        }
        other => panic!("unexpected mismatch: {other:?}"),
    }
}

#[test]
fn byte_mismatches_are_structured() {
    let case = case(
        "mismatch",
        &["emit", "hEllo\n", "boom\n", "7"],
        b"hello\n",
        b"boon\n",
        3,
    );
    let report = replay(FIXTURE, std::slice::from_ref(&case));
    assert_eq!(report.total, 1);
    assert_eq!(report.passed, 0);
    assert_eq!(report.failed, 1);
    let result = &report.results[0];
    assert_eq!(result.id, "mismatch");
    assert!(!result.passed);
    assert_eq!(result.expected_exit_code, 3);
    assert_eq!(result.actual_exit_code, Some(7));
    assert_eq!(result.mismatches.len(), 3);

    match &result.mismatches[0] {
        Mismatch::ExitCode {
            expected: 3,
            actual: 7,
        } => {}
        other => panic!("unexpected mismatch: {other:?}"),
    }
    match &result.mismatches[1] {
        Mismatch::Output {
            stream,
            expected_len,
            actual_len,
            first_difference,
            expected_preview,
            actual_preview,
            expected_sha256,
            actual_sha256,
        } => {
            assert_eq!(*stream, Stream::Stdout);
            assert_eq!(*expected_len, 6);
            assert_eq!(*actual_len, 6);
            assert_eq!(*first_difference, 1);
            assert!(expected_preview.contains("hello"));
            assert!(actual_preview.contains("hEllo"));
            assert_ne!(expected_sha256, actual_sha256);
            assert_eq!(expected_sha256.len(), 64);
            assert_eq!(actual_sha256.len(), 64);
        }
        other => panic!("unexpected mismatch: {other:?}"),
    }
    match &result.mismatches[2] {
        Mismatch::Output {
            stream,
            expected_len,
            actual_len,
            first_difference,
            ..
        } => {
            assert_eq!(*stream, Stream::Stderr);
            assert_eq!(*expected_len, 5);
            assert_eq!(*actual_len, 5);
            assert_eq!(*first_difference, 3);
        }
        other => panic!("unexpected mismatch: {other:?}"),
    }

    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["total"], 1);
    assert_eq!(json["failed"], 1);
    assert_eq!(json["results"][0]["id"], "mismatch");
    assert_eq!(json["results"][0]["mismatches"][0]["kind"], "exit_code");
    assert_eq!(json["results"][0]["mismatches"][1]["kind"], "output");
    assert_eq!(json["results"][0]["mismatches"][1]["stream"], "stdout");
    assert_eq!(
        json["results"][0]["mismatches"][2]["expected_sha256"],
        serde_json::json!(result_excerpt_sha256(b"boon\n"))
    );
}

fn result_excerpt_sha256(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::new();
    for byte in bytes {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

#[test]
fn stdin_text_and_hex_round_trip_through_replay() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("cases.jsonl");
    fs::write(
        &path,
        concat!(
            "{\"id\":\"text\",\"command\":\"stdin-echo\",\"input\":\"hi\\n\",\"stdout\":\"hi\\n\",\"stderr\":\"\",\"exit_code\":0}\n",
            "{\"id\":\"hex\",\"command\":[\"stdin-echo\"],\"stdin\":{\"hex\":\"00ff\"},\"stdout\":{\"hex\":\"00ff\"},\"stderr\":\"\",\"exit_code\":0}\n",
            "\n",
        ),
    )
    .unwrap();
    let cases = load_cases(&path).unwrap();
    assert_eq!(cases.len(), 2);
    assert_eq!(cases[0].stdin, b"hi\n");
    assert_eq!(
        cases[0].command,
        CommandLine::Text("stdin-echo".to_string())
    );
    assert_eq!(cases[1].stdin, vec![0x00, 0xff]);
    assert_eq!(cases[1].stdout, vec![0x00, 0xff]);
    let report = replay(FIXTURE, &cases);
    assert!(report.all_passed(), "{}", report.to_json_pretty().unwrap());
}

#[test]
fn command_text_uses_quoted_argument_splitting() {
    let mut case = case(
        "quoted",
        &["emit", "hello world", "", "0"],
        b"hello world",
        b"",
        0,
    );
    case.command = CommandLine::Text("emit \"hello world\" '' 0".to_string());
    let report = replay(FIXTURE, std::slice::from_ref(&case));
    assert!(report.all_passed(), "{}", report.to_json_pretty().unwrap());

    let parsed = CommandLine::Text("a 'b c' \"d e\"".to_string())
        .args()
        .unwrap();
    assert_eq!(
        parsed,
        vec![
            OsString::from("a"),
            OsString::from("b c"),
            OsString::from("d e")
        ]
    );
    assert!(CommandLine::Text("emit 'unterminated".to_string())
        .args()
        .is_err());
}

#[test]
fn load_cases_resolves_file_references_relative_to_the_jsonl_file() {
    let dir = tempdir().unwrap();
    let nested = dir.path().join("nested");
    fs::create_dir(&nested).unwrap();
    let expected = [0x00, 0xff, b'\n', b'h', b'i'];
    fs::write(nested.join("expected.bin"), expected).unwrap();
    let path = nested.join("cases.jsonl");
    fs::write(
        &path,
        concat!(
            r#"{"id":"file-ref","command":["raw-bytes"],"stdout":{"file":"expected.bin"},"stderr":"","exit_code":0}"#,
            "\n",
        ),
    )
    .unwrap();
    let cases = load_cases(&path).unwrap();
    assert_eq!(cases.len(), 1);
    assert_eq!(cases[0].stdout, expected);
    assert!(replay(FIXTURE, &cases).all_passed());
}

#[test]
fn record_and_reload_keeps_raw_bytes_exact() {
    let dir = tempdir().unwrap();
    let stdin = vec![0x00, 0xff, b'h', b'i', b'\n'];
    let recorded = record_case(
        "stdin-hex",
        FIXTURE,
        CommandLine::Args(vec!["stdin-echo".to_string()]),
        &stdin,
    )
    .unwrap();
    assert_eq!(recorded.stdin, stdin);
    assert_eq!(recorded.stdout, stdin);
    assert!(recorded.stderr.is_empty());
    assert_eq!(recorded.exit_code, 0);

    let path = dir.path().join("recorded.jsonl");
    write_cases(&path, std::slice::from_ref(&recorded)).unwrap();
    let text = fs::read_to_string(&path).unwrap();
    let value: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(value["id"], "stdin-hex");
    assert_eq!(value["stdin"], serde_json::json!({"hex": "00ff68690a"}));
    assert_eq!(value["stdout"], serde_json::json!({"hex": "00ff68690a"}));
    assert_eq!(value["stderr"], "");
    assert_eq!(value["exit_code"], 0);

    let loaded = load_cases(&path).unwrap();
    assert_eq!(loaded, vec![recorded]);
    assert!(replay(FIXTURE, &loaded).all_passed());
}

#[test]
fn write_cases_keeps_text_outputs_as_json_strings() {
    let dir = tempdir().unwrap();
    let recorded = record_case(
        "text",
        FIXTURE,
        CommandLine::Args(vec![
            "emit".to_string(),
            "hello\n".to_string(),
            String::new(),
            "0".to_string(),
        ]),
        b"",
    )
    .unwrap();
    let path = dir.path().join("cases.jsonl");
    write_cases(&path, &[recorded]).unwrap();
    let line = fs::read_to_string(&path).unwrap();
    let value: serde_json::Value = serde_json::from_str(line.trim()).unwrap();
    assert_eq!(value["stdout"], "hello\n");
    assert_eq!(value["stderr"], "");
    assert_eq!(value["exit_code"], 0);
    assert!(value.get("stdin").is_none());

    let loaded = load_cases(&path).unwrap();
    assert_eq!(loaded[0].stdout, b"hello\n");
    assert!(replay(FIXTURE, &loaded).all_passed());
}

#[test]
fn case_serde_round_trips_text_and_binary() {
    let binary = Case {
        id: "bin".to_string(),
        command: CommandLine::Text("emit x y 0".to_string()),
        stdin: vec![0, 255],
        stdout: vec![255, 0],
        stderr: vec![1],
        exit_code: 5,
    };
    let line = serde_json::to_string(&binary).unwrap();
    let loaded: Case = serde_json::from_str(&line).unwrap();
    assert_eq!(loaded, binary);

    let text = Case {
        id: "text".to_string(),
        command: CommandLine::Args(vec!["a b".to_string()]),
        stdin: Vec::new(),
        stdout: b"hi\n".to_vec(),
        stderr: Vec::new(),
        exit_code: 0,
    };
    let line = serde_json::to_string(&text).unwrap();
    let value: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(value["command"], serde_json::json!(["a b"]));
    assert_eq!(value["stdout"], "hi\n");
    assert_eq!(value["stderr"], "");
    assert!(value.get("stdin").is_none());
    let loaded: Case = serde_json::from_str(&line).unwrap();
    assert_eq!(loaded, text);
}

#[test]
fn load_cases_errors_include_file_and_line() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("broken.jsonl");
    fs::write(
        &path,
        "{\"id\":\"ok\",\"command\":[\"stdin-echo\"],\"stdout\":\"\",\"stderr\":\"\",\"exit_code\":0}\n\nnot json\n",
    )
    .unwrap();
    let error = load_cases(&path).unwrap_err();
    match &error {
        CompatError::Parse {
            path: error_path,
            line,
            ..
        } => {
            assert_eq!(error_path, &path);
            assert_eq!(*line, 3);
        }
        other => panic!("unexpected error: {other}"),
    }
    assert!(error.to_string().contains("broken.jsonl:3"));

    fs::write(
        &path,
        concat!(
            "{\"id\":\"dup\",\"command\":[\"stdin-echo\"],\"stdout\":\"\",\"stderr\":\"\",\"exit_code\":0}\n",
            "{\"id\":\"dup\",\"command\":[\"stdin-echo\"],\"stdout\":\"\",\"stderr\":\"\",\"exit_code\":0}\n",
        ),
    )
    .unwrap();
    match load_cases(&path).unwrap_err() {
        CompatError::Parse { line, message, .. } => {
            assert_eq!(line, 2);
            assert!(message.contains("duplicate"), "{message}");
        }
        other => panic!("unexpected error: {other}"),
    }

    fs::write(
        &path,
        r#"{"id":"missing-file","command":["raw-bytes"],"stdout":{"file":"absent.bin"},"stderr":"","exit_code":0}"#,
    )
    .unwrap();
    match load_cases(&path).unwrap_err() {
        CompatError::Parse { line, message, .. } => {
            assert_eq!(line, 1);
            assert!(message.contains("stdout"), "{message}");
            assert!(message.contains("absent.bin"), "{message}");
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn load_cases_rejects_unknown_fields_and_invalid_hex() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("invalid.jsonl");
    fs::write(
        &path,
        r#"{"id":"unknown","command":[],"stdout":"","stderr":"","exit_code":0,"extra":true}"#,
    )
    .unwrap();
    assert!(matches!(
        load_cases(&path).unwrap_err(),
        CompatError::Parse { line: 1, .. }
    ));

    fs::write(
        &path,
        r#"{"id":"hex","command":[],"stdout":{"hex":"0"},"stderr":"","exit_code":0}"#,
    )
    .unwrap();
    match load_cases(&path).unwrap_err() {
        CompatError::Parse { line, message, .. } => {
            assert_eq!(line, 1);
            assert!(message.contains("invalid hex"), "{message}");
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn missing_binary_is_a_spawn_mismatch_not_a_panic() {
    let case = Case {
        id: "missing".to_string(),
        command: CommandLine::Args(Vec::new()),
        stdin: Vec::new(),
        stdout: Vec::new(),
        stderr: Vec::new(),
        exit_code: 0,
    };
    let missing = tempdir().unwrap().path().join("does-not-exist");
    let report = replay(&missing, &[case]);
    assert_eq!(report.total, 1);
    assert_eq!(report.passed, 0);
    assert_eq!(report.failed, 1);
    let result = &report.results[0];
    assert_eq!(result.actual_exit_code, None);
    match &result.mismatches[0] {
        Mismatch::Spawn { message } => assert!(!message.is_empty()),
        other => panic!("unexpected mismatch: {other:?}"),
    }
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["results"][0]["mismatches"][0]["kind"], "spawn");
    assert_eq!(
        json["results"][0]["actual_exit_code"],
        serde_json::Value::Null
    );
}
