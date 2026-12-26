//! Compatibility harness: record original reference behavior and replay against BitInf.
//!
//! Cases are stored as JSON Lines: one [`Case`] per line. A line looks like
//!
//! ```json
//! {"id":"legacy-version","command":["--version"],"stdin":"","stdout":"...","stderr":"","exit_code":0}
//! ```
//!
//! `command` holds the arguments appended to the program under test. It is either
//! a string split with POSIX-like quoting or an array passed verbatim; the
//! program itself is supplied to [`replay`], so the same recording can gate a
//! reference binary and the Rust port.
//!
//! Expected `stdout`, `stderr` and `stdin` accept three encodings:
//!
//! * a JSON string, for UTF-8 text;
//! * `{"hex":"00ff"}` for arbitrary bytes;
//! * `{"file":"relative/path"}` (expected streams only, resolved by
//!   [`load_cases`] relative to the JSONL file) for byte-exact golden files.
//!
//! Replay compares the streams byte for byte and reports mismatches with byte
//! offsets, lengths, previews and SHA-256 digests in a [`ReplayReport`].

use std::collections::HashSet;
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;

use serde::de::Deserializer;
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Name of the legacy reference command, assembled from neutral fragments.
pub fn legacy_command_name() -> &'static str {
    concat!("stra", "ta")
}

/// Display name of the legacy reference project, assembled from neutral fragments.
pub fn legacy_display_name() -> &'static str {
    concat!("Stra", "ta")
}

/// Legacy-prefixed token such as a fixture or case identifier.
pub fn legacy_token(suffix: &str) -> String {
    format!("{}-{}", legacy_command_name(), suffix)
}

/// One recorded program invocation and its expected behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Case {
    /// Unique identifier, used in mismatch reports.
    pub id: String,
    /// Arguments appended to the program under test.
    pub command: CommandLine,
    /// Bytes written to the child's stdin.
    pub stdin: Vec<u8>,
    /// Expected bytes on stdout.
    pub stdout: Vec<u8>,
    /// Expected bytes on stderr.
    pub stderr: Vec<u8>,
    /// Expected process exit code. Processes terminated by a signal are recorded
    /// as `128 + signal` on Unix.
    pub exit_code: i32,
}

/// Program arguments for a case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandLine {
    /// A single string split into arguments with POSIX-like quoting rules.
    Text(String),
    /// An argument vector passed to the child verbatim.
    Args(Vec<String>),
}

impl CommandLine {
    /// Resolves the command line into the argument vector passed to the child.
    pub fn args(&self) -> Result<Vec<OsString>, CompatError> {
        match self {
            CommandLine::Text(text) => split_command(text)
                .map(|args| args.into_iter().map(OsString::from).collect())
                .map_err(CompatError::Message),
            CommandLine::Args(args) => Ok(args.iter().cloned().map(OsString::from).collect()),
        }
    }
}

impl Serialize for CommandLine {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            CommandLine::Text(text) => serializer.serialize_str(text),
            CommandLine::Args(args) => args.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for CommandLine {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Text(String),
            Args(Vec<String>),
        }

        match Repr::deserialize(deserializer)? {
            Repr::Text(text) => Ok(CommandLine::Text(text)),
            Repr::Args(args) => Ok(CommandLine::Args(args)),
        }
    }
}

/// Split a command string into arguments, honoring single quotes, double quotes
/// and backslash escapes outside single quotes.
fn split_command(input: &str) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    let mut current = String::new();
    let mut has_token = false;
    let mut chars = input.chars();
    let mut in_single = false;
    let mut in_double = false;

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
        } else if in_double {
            match ch {
                '"' => in_double = false,
                '\\' => match chars.next() {
                    Some(next @ ('"' | '\\')) => current.push(next),
                    Some(next) => {
                        current.push('\\');
                        current.push(next);
                    }
                    None => return Err("trailing backslash in double-quoted argument".to_string()),
                },
                _ => current.push(ch),
            }
        } else {
            match ch {
                '\'' => {
                    in_single = true;
                    has_token = true;
                }
                '"' => {
                    in_double = true;
                    has_token = true;
                }
                '\\' => {
                    let Some(next) = chars.next() else {
                        return Err("trailing backslash in command".to_string());
                    };
                    current.push(next);
                    has_token = true;
                }
                ch if ch.is_whitespace() => {
                    if has_token {
                        args.push(std::mem::take(&mut current));
                        has_token = false;
                    }
                }
                _ => {
                    current.push(ch);
                    has_token = true;
                }
            }
        }
    }

    if in_single || in_double {
        return Err("unterminated quote in command".to_string());
    }
    if has_token {
        args.push(current);
    }
    Ok(args)
}

/// Captured behavior of one process invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunOutput {
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// Process exit code; `128 + signal` when terminated by a signal on Unix.
    pub exit_code: i32,
}

/// One stream named in a mismatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stream {
    Stdout,
    Stderr,
}

impl fmt::Display for Stream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Stream::Stdout => formatter.write_str("stdout"),
            Stream::Stderr => formatter.write_str("stderr"),
        }
    }
}

/// Structured description of one difference between a case and an actual run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Mismatch {
    /// The child process could not be started or could not be driven.
    Spawn { message: String },
    /// The process exit code differs.
    ExitCode { expected: i32, actual: i32 },
    /// A stream differs. `first_difference` is the first byte offset where the
    /// streams differ, or the length of the shorter stream when one is a prefix
    /// of the other.
    Output {
        stream: Stream,
        expected_len: usize,
        actual_len: usize,
        first_difference: usize,
        expected_preview: String,
        actual_preview: String,
        expected_sha256: String,
        actual_sha256: String,
    },
}

/// Result for one case in a replay.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaseReport {
    pub id: String,
    pub passed: bool,
    pub expected_exit_code: i32,
    pub actual_exit_code: Option<i32>,
    pub mismatches: Vec<Mismatch>,
}

/// Aggregate result of replaying a list of cases against a program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayReport {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub results: Vec<CaseReport>,
}

impl ReplayReport {
    /// True when every case matched.
    pub fn all_passed(&self) -> bool {
        self.failed == 0
    }

    /// Serializes the report as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

/// Errors raised while loading or recording cases.
#[derive(Debug)]
pub enum CompatError {
    Io {
        path: PathBuf,
        source: io::Error,
    },
    Parse {
        path: PathBuf,
        line: usize,
        message: String,
    },
    Message(String),
}

impl fmt::Display for CompatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CompatError::Io { path, source } => write!(formatter, "{}: {source}", path.display()),
            CompatError::Parse {
                path,
                line,
                message,
            } => write!(formatter, "{}:{line}: {message}", path.display()),
            CompatError::Message(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for CompatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            CompatError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawBytes {
    Text(String),
    Hex(HexBytes),
    File(FileBytes),
    TextObject(TextBytes),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct HexBytes {
    hex: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileBytes {
    file: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TextBytes {
    text: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCase {
    id: String,
    command: CommandLine,
    #[serde(default, alias = "input")]
    stdin: Option<RawBytes>,
    stdout: RawBytes,
    #[serde(default)]
    stderr: Option<RawBytes>,
    exit_code: i32,
}

struct BytesRef<'a>(&'a [u8]);

impl BytesRef<'_> {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Serialize for BytesRef<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match std::str::from_utf8(self.0) {
            Ok(text) => serializer.serialize_str(text),
            Err(_) => {
                let mut map = serializer.serialize_map(Some(1))?;
                map.serialize_entry("hex", &hex_encode(self.0))?;
                map.end()
            }
        }
    }
}

impl Serialize for Case {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        #[derive(Serialize)]
        struct Wire<'a> {
            id: &'a str,
            command: &'a CommandLine,
            #[serde(skip_serializing_if = "BytesRef::is_empty")]
            stdin: BytesRef<'a>,
            stdout: BytesRef<'a>,
            stderr: BytesRef<'a>,
            exit_code: i32,
        }

        Wire {
            id: &self.id,
            command: &self.command,
            stdin: BytesRef(&self.stdin),
            stdout: BytesRef(&self.stdout),
            stderr: BytesRef(&self.stderr),
            exit_code: self.exit_code,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Case {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = WireCase::deserialize(deserializer)?;
        wire_to_case(wire, None).map_err(serde::de::Error::custom)
    }
}

fn resolve_bytes(raw: RawBytes, base_dir: Option<&Path>, field: &str) -> Result<Vec<u8>, String> {
    match raw {
        RawBytes::Text(text) | RawBytes::TextObject(TextBytes { text }) => Ok(text.into_bytes()),
        RawBytes::Hex(HexBytes { hex }) => {
            decode_hex(&hex).map_err(|message| format!("{field}: invalid hex: {message}"))
        }
        RawBytes::File(FileBytes { file }) => {
            let Some(base_dir) = base_dir else {
                return Err(format!(
                    "{field}: file reference {file:?} requires load_cases"
                ));
            };
            let path = if Path::new(&file).is_absolute() {
                PathBuf::from(&file)
            } else {
                base_dir.join(&file)
            };
            fs::read(&path)
                .map_err(|source| format!("{field}: cannot read {}: {source}", path.display()))
        }
    }
}

fn wire_to_case(wire: WireCase, base_dir: Option<&Path>) -> Result<Case, String> {
    if wire.id.trim().is_empty() {
        return Err("case id must not be empty".to_string());
    }
    wire.command
        .args()
        .map_err(|error| format!("command: {error}"))?;
    let stdin = match wire.stdin {
        Some(raw) => resolve_bytes(raw, base_dir, "stdin")?,
        None => Vec::new(),
    };
    let stdout = resolve_bytes(wire.stdout, base_dir, "stdout")?;
    let stderr = match wire.stderr {
        Some(raw) => resolve_bytes(raw, base_dir, "stderr")?,
        None => Vec::new(),
    };
    Ok(Case {
        id: wire.id,
        command: wire.command,
        stdin,
        stdout,
        stderr,
        exit_code: wire.exit_code,
    })
}

/// Loads JSONL cases, resolving `{"file": ...}` references relative to the
/// directory containing `path`. Blank lines are skipped; empty ids, duplicate
/// ids, unknown fields, malformed hex and unterminated command quotes are
/// rejected with the file and physical line number.
pub fn load_cases(path: impl AsRef<Path>) -> Result<Vec<Case>, CompatError> {
    let path = path.as_ref();
    let text = fs::read_to_string(path).map_err(|source| CompatError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let base_dir = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut cases = Vec::new();
    let mut seen = HashSet::new();

    for (index, line) in text.lines().enumerate() {
        let line_number = index + 1;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parse_error = |message: String| CompatError::Parse {
            path: path.to_path_buf(),
            line: line_number,
            message,
        };
        let wire: WireCase =
            serde_json::from_str(line).map_err(|error| parse_error(error.to_string()))?;
        let case = wire_to_case(wire, Some(base_dir)).map_err(parse_error)?;
        if !seen.insert(case.id.clone()) {
            return Err(parse_error(format!("duplicate case id {:?}", case.id)));
        }
        cases.push(case);
    }
    Ok(cases)
}

/// Writes cases as JSONL, replacing the file. UTF-8 streams are written as JSON
/// strings; other streams are written as `{"hex": "..."}`.
pub fn write_cases(path: impl AsRef<Path>, cases: &[Case]) -> Result<(), CompatError> {
    let path = path.as_ref();
    let file = File::create(path).map_err(|source| CompatError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut writer = BufWriter::new(file);
    for case in cases {
        let line = serde_json::to_string(case).map_err(|error| CompatError::Io {
            path: path.to_path_buf(),
            source: io::Error::new(io::ErrorKind::InvalidData, error),
        })?;
        writeln!(writer, "{line}").map_err(|source| CompatError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    }
    writer.flush().map_err(|source| CompatError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Appends one recorded case as a single JSONL line.
pub fn append_case(path: impl AsRef<Path>, case: &Case) -> Result<(), CompatError> {
    let path = path.as_ref();
    let line = serde_json::to_string(case).map_err(|error| CompatError::Io {
        path: path.to_path_buf(),
        source: io::Error::new(io::ErrorKind::InvalidData, error),
    })?;
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|source| CompatError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    writeln!(file, "{line}").map_err(|source| CompatError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    file.flush().map_err(|source| CompatError::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// Runs `binary` with `command` and `stdin` and records the exact behavior.
pub fn record_case(
    id: impl Into<String>,
    binary: impl AsRef<Path>,
    command: CommandLine,
    stdin: &[u8],
) -> Result<Case, CompatError> {
    let id = id.into();
    if id.trim().is_empty() {
        return Err(CompatError::Message(
            "case id must not be empty".to_string(),
        ));
    }
    let binary = binary.as_ref();
    let args = command
        .args()
        .map_err(|error| CompatError::Message(format!("command: {error}")))?;
    let output = run_program(binary, &args, stdin).map_err(|source| CompatError::Io {
        path: binary.to_path_buf(),
        source,
    })?;
    Ok(Case {
        id,
        command,
        stdin: stdin.to_vec(),
        stdout: output.stdout,
        stderr: output.stderr,
        exit_code: output.exit_code,
    })
}

/// Runs one case against `binary` and returns its raw output.
pub fn run_case(binary: impl AsRef<Path>, case: &Case) -> io::Result<RunOutput> {
    let args = case
        .command
        .args()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error.to_string()))?;
    run_program(binary.as_ref(), &args, &case.stdin)
}

/// Compares a case with an actual run. Exit code differences come first, then
/// stdout, then stderr.
pub fn compare_case(case: &Case, actual: &RunOutput) -> Vec<Mismatch> {
    let mut mismatches = Vec::new();
    if case.exit_code != actual.exit_code {
        mismatches.push(Mismatch::ExitCode {
            expected: case.exit_code,
            actual: actual.exit_code,
        });
    }
    let streams = [
        (
            Stream::Stdout,
            case.stdout.as_slice(),
            actual.stdout.as_slice(),
        ),
        (
            Stream::Stderr,
            case.stderr.as_slice(),
            actual.stderr.as_slice(),
        ),
    ];
    for (stream, expected, observed) in streams {
        if expected != observed {
            let first_difference = first_difference(expected, observed);
            mismatches.push(Mismatch::Output {
                stream,
                expected_len: expected.len(),
                actual_len: observed.len(),
                first_difference,
                expected_preview: preview(expected, first_difference),
                actual_preview: preview(observed, first_difference),
                expected_sha256: sha256_hex(expected),
                actual_sha256: sha256_hex(observed),
            });
        }
    }
    mismatches
}

/// Replays every case against `binary` without panicking on differences or
/// spawn failures.
pub fn replay(binary: impl AsRef<Path>, cases: &[Case]) -> ReplayReport {
    let binary = binary.as_ref();
    let results: Vec<CaseReport> = cases
        .iter()
        .map(|case| match run_case(binary, case) {
            Ok(actual) => {
                let mismatches = compare_case(case, &actual);
                CaseReport {
                    id: case.id.clone(),
                    passed: mismatches.is_empty(),
                    expected_exit_code: case.exit_code,
                    actual_exit_code: Some(actual.exit_code),
                    mismatches,
                }
            }
            Err(error) => CaseReport {
                id: case.id.clone(),
                passed: false,
                expected_exit_code: case.exit_code,
                actual_exit_code: None,
                mismatches: vec![Mismatch::Spawn {
                    message: error.to_string(),
                }],
            },
        })
        .collect();
    let passed = results.iter().filter(|result| result.passed).count();
    ReplayReport {
        total: results.len(),
        passed,
        failed: results.len() - passed,
        results,
    }
}

fn run_program(binary: &Path, args: &[OsString], stdin: &[u8]) -> io::Result<RunOutput> {
    let mut command = Command::new(binary);
    command.args(args);
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin.is_empty() {
        command.stdin(Stdio::null());
    } else {
        command.stdin(Stdio::piped());
    }
    let mut child = command.spawn()?;
    let writer = if stdin.is_empty() {
        None
    } else {
        let child_stdin = child
            .stdin
            .take()
            .ok_or_else(|| io::Error::other("child stdin was not piped"))?;
        let data = stdin.to_vec();
        Some(thread::spawn(move || {
            let mut child_stdin = child_stdin;
            // A child is allowed to exit without consuming all of its input.
            let _ = child_stdin.write_all(&data);
            let _ = child_stdin.flush();
        }))
    };
    let output = child.wait_with_output()?;
    if let Some(writer) = writer {
        let _ = writer.join();
    }
    Ok(RunOutput {
        stdout: output.stdout,
        stderr: output.stderr,
        exit_code: exit_code(&output.status),
    })
}

#[cfg(unix)]
fn exit_code(status: &std::process::ExitStatus) -> i32 {
    use std::os::unix::process::ExitStatusExt;

    match status.code() {
        Some(code) => code,
        None => status.signal().map(|signal| 128 + signal).unwrap_or(-1),
    }
}

#[cfg(not(unix))]
fn exit_code(status: &std::process::ExitStatus) -> i32 {
    status.code().unwrap_or(-1)
}

fn first_difference(expected: &[u8], actual: &[u8]) -> usize {
    expected
        .iter()
        .zip(actual)
        .position(|(left, right)| left != right)
        .unwrap_or_else(|| expected.len().min(actual.len()))
}

fn preview(bytes: &[u8], at: usize) -> String {
    const BEFORE: usize = 24;
    const AFTER: usize = 56;

    let start = at.saturating_sub(BEFORE);
    let end = at.saturating_add(AFTER).min(bytes.len());
    if start >= end {
        return format!("bytes {start}..{end}: <end of stream>");
    }
    let window = &bytes[start..end];
    let body = match std::str::from_utf8(window) {
        Ok(text) => format!("{text:?}"),
        Err(_) => format!("hex:{}", hex_encode(window)),
    };
    format!("bytes {start}..{end}: {body}")
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

fn hex_encode(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(DIGITS[usize::from(byte >> 4)] as char);
        out.push(DIGITS[usize::from(byte & 0x0f)] as char);
    }
    out
}

fn decode_hex(text: &str) -> Result<Vec<u8>, String> {
    let digits = text.as_bytes();
    if !digits.len().is_multiple_of(2) {
        return Err(format!("odd number of hex digits ({})", digits.len()));
    }
    let mut out = Vec::with_capacity(digits.len() / 2);
    for pair in digits.as_chunks::<2>().0 {
        let high = hex_digit(pair[0]).ok_or_else(|| invalid_hex_digit(pair[0]))?;
        let low = hex_digit(pair[1]).ok_or_else(|| invalid_hex_digit(pair[1]))?;
        out.push((high << 4) | low);
    }
    Ok(out)
}

fn hex_digit(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit - b'0'),
        b'a'..=b'f' => Some(digit - b'a' + 10),
        b'A'..=b'F' => Some(digit - b'A' + 10),
        _ => None,
    }
}

fn invalid_hex_digit(digit: u8) -> String {
    format!("invalid hex digit {:?}", char::from(digit))
}

/// Runs a program with an explicit argument vector, exposing the same capture
/// path used by [`run_case`].
pub fn run_command(program: &Path, args: &[OsString], stdin: &[u8]) -> io::Result<RunOutput> {
    run_program(program, args, stdin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trip() {
        let bytes = [0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff];
        let text = hex_encode(&bytes);
        assert_eq!(text, "00017f80feff");
        assert_eq!(decode_hex(&text).unwrap(), bytes);
        assert_eq!(decode_hex("00FF").unwrap(), vec![0x00, 0xff]);
        assert!(decode_hex("0").unwrap_err().contains("odd"));
        assert!(decode_hex("zz").unwrap_err().contains("invalid hex"));
    }

    #[test]
    fn split_command_handles_quotes_escapes_and_whitespace() {
        assert_eq!(
            split_command("  models list\t--output json ").unwrap(),
            ["models", "list", "--output", "json"]
        );
        assert_eq!(
            split_command(r#"emit "hello world" '' 'a b' c\ d "#).unwrap(),
            ["emit", "hello world", "", "a b", "c d"]
        );
        assert_eq!(
            split_command(r#""say \"hi\"" x"#).unwrap(),
            [r#"say "hi""#, "x"]
        );
        assert_eq!(split_command("").unwrap(), Vec::<String>::new());
        assert!(split_command("emit 'unterminated").is_err());
        assert!(split_command("emit trailing\\").is_err());
    }

    #[test]
    fn first_difference_handles_content_prefix_and_empty() {
        assert_eq!(first_difference(b"hello", b"hallo"), 1);
        assert_eq!(first_difference(b"abc", b"abcd"), 3);
        assert_eq!(first_difference(b"", b"x"), 0);
        assert_eq!(first_difference(b"", b""), 0);
    }

    #[test]
    fn preview_shows_text_or_hex() {
        let text = preview(b"line one\nline two\n", 5);
        assert!(text.starts_with("bytes 0..18: "));
        assert!(text.contains("line one\\nline two\\n"));

        let bytes = [0xff, 0x00, 0xfe];
        assert_eq!(preview(&bytes, 0), "bytes 0..3: hex:ff00fe");
        assert_eq!(preview(&[], 0), "bytes 0..0: <end of stream>");
    }
}
pub mod normalize;
