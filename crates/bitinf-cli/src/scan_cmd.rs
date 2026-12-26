//! `bitinf scan PATH`: read-only inspection of model files in a folder or a
//! single `.gguf` / `.legacy` file.
//!
//! The scan reads bounded headers through `bitinf_control::model_scan`, never
//! writes or repairs files, and reports any missing numbered GGUF shards at
//! `--dest` (or their current folder when `--dest` is absent). Human output is
//! `ScanResult::words()`, matching legacy's scan summary where the typed port
//! has the corresponding data. JSON output is the serialized `ScanResult`.
//!
//! Exit codes match legacy's scan command: 0 for a completed scan (including a
//! partial set with missing shards), 5 when the scan result is not usable
//! (for example an invalid path or a folder with no model files), and 2 for
//! rendering/output failures or clap usage errors.

use std::fmt;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use bitinf_control::model_scan::{scan_with_options, ScanOptions, ScanResult, VerifyMode};
use clap::{Args, ValueEnum};

/// Exit code when the scan result is not usable (legacy returns 5 here).
const EXIT_NOTHING_TO_SCAN: u8 = 5;
/// Exit code for output/encoding failures (clap also uses 2 for usage errors).
const EXIT_OUTPUT_ERROR: u8 = 2;

/// `--verify` choices exposed by the CLI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ScanVerify {
    /// Header-only scan; no published-size table exists in this port yet.
    Size,
    /// Also stream every readable model file through SHA-256.
    Sha,
}

impl From<ScanVerify> for VerifyMode {
    fn from(value: ScanVerify) -> Self {
        match value {
            ScanVerify::Size => Self::Size,
            ScanVerify::Sha => Self::Sha,
        }
    }
}

/// `--output` choices exposed by the CLI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ScanOutput {
    Human,
    Json,
}

/// Arguments for `bitinf scan`.
#[derive(Debug, Clone, PartialEq, Eq, Args)]
pub struct ScanArgs {
    /// A folder with model files, or one .gguf / .legacy file
    #[arg(value_name = "PATH")]
    pub path: PathBuf,
    /// Verification mode: size keeps the header-only scan; sha also streams SHA-256
    #[arg(long, value_enum, default_value_t = ScanVerify::Size)]
    pub verify: ScanVerify,
    /// Where missing shards would be downloaded (default: the model folder)
    #[arg(long, value_name = "DIR")]
    pub dest: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = ScanOutput::Human)]
    pub output: ScanOutput,
}

#[derive(Debug)]
enum ScanCommandError {
    Encode(serde_json::Error),
}

impl fmt::Display for ScanCommandError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Encode(error) => write!(f, "could not encode scan result as JSON: {error}"),
        }
    }
}

impl std::error::Error for ScanCommandError {}

fn render(result: &ScanResult, output: ScanOutput) -> Result<String, ScanCommandError> {
    match output {
        ScanOutput::Human => Ok(result.words()),
        ScanOutput::Json => serde_json::to_string(result).map_err(ScanCommandError::Encode),
    }
}

fn failure_messages(result: &ScanResult) -> String {
    if result.issues.is_empty() {
        "Nothing to scan.".to_string()
    } else {
        result
            .issues
            .iter()
            .map(|issue| issue.message.as_str())
            .collect::<Vec<_>>()
            .join("; ")
    }
}

fn execute<W: Write, E: Write>(args: &ScanArgs, stdout: &mut W, stderr: &mut E) -> u8 {
    let options = ScanOptions {
        verify: args.verify.into(),
        dest: args.dest.clone(),
    };
    let result = scan_with_options(&args.path, &options);
    let text = match render(&result, args.output) {
        Ok(text) => text,
        Err(error) => {
            let _ = writeln!(stderr, "bitinf: {error}");
            return EXIT_OUTPUT_ERROR;
        }
    };
    if let Err(error) = writeln!(stdout, "{text}") {
        let _ = writeln!(stderr, "bitinf: could not write scan output: {error}");
        return EXIT_OUTPUT_ERROR;
    }
    if result.ok {
        0
    } else {
        let _ = writeln!(
            stderr,
            "bitinf: scan failed for {}: {}",
            result.path.display(),
            failure_messages(&result)
        );
        EXIT_NOTHING_TO_SCAN
    }
}

/// Run `bitinf scan` with the process's stdout/stderr streams.
pub fn run(args: ScanArgs) -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute(&args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::fs;
    use std::path::Path;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    use bitinf_control::model_scan::{IssueCode, ScanKind, SetKind, SetState};
    use clap::Parser;

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!("bitinf-scan-cli-test-{}-{id}", process::id()));
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn push_string(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn push_metadata_string(out: &mut Vec<u8>, key: &str, value: &str) {
        push_string(out, key);
        out.extend_from_slice(&8u32.to_le_bytes());
        push_string(out, value);
    }

    fn push_metadata_u16(out: &mut Vec<u8>, key: &str, value: u16) {
        push_string(out, key);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }

    /// Minimal valid GGUF v3 header with one metadata string and one tensor.
    fn gguf_fixture(split: Option<(u16, u16)>) -> Vec<u8> {
        let mut metadata = Vec::new();
        let mut metadata_count = 0u64;
        push_metadata_string(&mut metadata, "general.architecture", "qwen4exp");
        metadata_count += 1;
        if let Some((no, count)) = split {
            push_metadata_u16(&mut metadata, "split.no", no);
            push_metadata_u16(&mut metadata, "split.count", count);
            metadata_count += 2;
        }

        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&metadata_count.to_le_bytes());
        out.extend_from_slice(&metadata);

        push_string(&mut out, "token_embd.weight");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&32u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&[0u8; 64]);
        out
    }

    fn scan_args(
        path: &Path,
        verify: ScanVerify,
        dest: Option<PathBuf>,
        output: ScanOutput,
    ) -> ScanArgs {
        ScanArgs {
            path: path.to_path_buf(),
            verify,
            dest,
            output,
        }
    }

    fn run_capture(args: &ScanArgs) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute(args, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).expect("stdout UTF-8"),
            String::from_utf8(stderr).expect("stderr UTF-8"),
        )
    }

    #[test]
    fn parses_scan_flags_like_root_cli() {
        let cli = crate::Cli::try_parse_from([
            "bitinf",
            "scan",
            "models",
            "--verify",
            "sha",
            "--dest",
            "elsewhere",
            "--output",
            "json",
        ])
        .expect("parse scan args");
        let Some(crate::Command::Scan(args)) = cli.command else {
            panic!("expected scan command");
        };
        assert_eq!(args.path, PathBuf::from("models"));
        assert_eq!(args.verify, ScanVerify::Sha);
        assert_eq!(args.dest.as_deref(), Some(Path::new("elsewhere")));
        assert_eq!(args.output, ScanOutput::Json);

        let cli =
            crate::Cli::try_parse_from(["bitinf", "scan", "model.gguf"]).expect("parse defaults");
        let Some(crate::Command::Scan(args)) = cli.command else {
            panic!("expected scan command");
        };
        assert_eq!(args.path, PathBuf::from("model.gguf"));
        assert_eq!(args.verify, ScanVerify::Size);
        assert_eq!(args.dest, None);
        assert_eq!(args.output, ScanOutput::Human);

        assert!(crate::Cli::try_parse_from(["bitinf", "scan"]).is_err());
        assert!(
            crate::Cli::try_parse_from(["bitinf", "scan", "model.gguf", "--verify", "none"])
                .is_err()
        );
        assert!(
            crate::Cli::try_parse_from(["bitinf", "scan", "model.gguf", "--output", "jsonl"])
                .is_err()
        );
    }

    #[test]
    fn human_output_mirrors_bitinf_summary_and_leaves_file_unchanged() {
        let dir = TempDir::new();
        let path = dir.path().join("model.gguf");
        let bytes = gguf_fixture(None);
        fs::write(&path, &bytes).expect("write fixture");

        let args = scan_args(&path, ScanVerify::Size, None, ScanOutput::Human);
        let (code, stdout, stderr) = run_capture(&args);
        assert_eq!(code, 0);
        assert!(stderr.is_empty());
        assert!(stdout.starts_with("model.gguf\n"), "stdout: {stdout:?}");
        let found_line = stdout.lines().nth(1).expect("found line");
        assert!(found_line.starts_with("  found    model"));
        assert!(
            found_line.ends_with("0 MB  model.gguf  [not checked against a published file]"),
            "line: {found_line:?}"
        );
        assert!(stdout.ends_with("Your files are not changed.\n"));
        assert_eq!(fs::read(&path).expect("read scanned file"), bytes);
    }

    #[test]
    fn json_output_serializes_typed_scan_result_and_sha_mode() {
        let dir = TempDir::new();
        let path = dir.path().join("model.gguf");
        fs::write(&path, gguf_fixture(None)).expect("write fixture");

        let args = scan_args(&path, ScanVerify::Size, None, ScanOutput::Json);
        let (code, stdout, stderr) = run_capture(&args);
        assert_eq!(code, 0);
        assert!(stderr.is_empty());
        let result: ScanResult = serde_json::from_str(stdout.trim_end()).expect("typed JSON");
        assert!(result.ok);
        assert_eq!(result.schema_version, 1);
        assert_eq!(result.kind, ScanKind::File);
        assert_eq!(result.verify, VerifyMode::Size);
        assert!(result.writes_nothing);
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].kind, SetKind::Single);
        assert_eq!(result.files.len(), 1);
        assert_eq!(result.files[0].arch.as_deref(), Some("qwen4exp"));
        assert_eq!(result.files[0].sha256, None);

        let args = scan_args(&path, ScanVerify::Sha, None, ScanOutput::Json);
        let (code, stdout, stderr) = run_capture(&args);
        assert_eq!(code, 0);
        assert!(stderr.is_empty());
        let result: ScanResult = serde_json::from_str(stdout.trim_end()).expect("typed JSON");
        assert_eq!(result.verify, VerifyMode::Sha);
        let sha = result.files[0].sha256.as_deref().expect("sha256 digest");
        assert_eq!(sha.len(), 64);
        assert!(sha.bytes().all(|byte| byte.is_ascii_hexdigit()));
    }

    #[test]
    fn dest_plans_missing_shards_without_creating_or_writing_it() {
        let dir = TempDir::new();
        let path = dir.path().join("custom-00001-of-00003.gguf");
        fs::write(&path, gguf_fixture(Some((0, 3)))).expect("write fixture");
        let dest = dir.path().join("downloads");
        let args = scan_args(
            &path,
            ScanVerify::Size,
            Some(dest.clone()),
            ScanOutput::Json,
        );

        let (code, stdout, stderr) = run_capture(&args);
        assert_eq!(code, 0);
        assert!(stderr.is_empty());
        let result: ScanResult = serde_json::from_str(stdout.trim_end()).expect("typed JSON");
        assert!(result.ok);
        assert_eq!(result.write_to.as_deref(), Some(dest.as_path()));
        assert_eq!(result.sets.len(), 1);
        assert_eq!(result.sets[0].kind, SetKind::Split);
        assert_eq!(result.sets[0].state, SetState::Partial);
        let missing: Vec<&str> = result.missing.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(
            missing,
            vec!["custom-00002-of-00003.gguf", "custom-00003-of-00003.gguf"]
        );
        assert_eq!(
            result.missing[0].to,
            dest.join("custom-00002-of-00003.gguf")
        );
        assert!(!dest.exists(), "scan must not create --dest");
    }

    #[test]
    fn invalid_paths_are_readable_and_exit_5() {
        let dir = TempDir::new();
        for name in ["missing.gguf", "missing-folder"] {
            let path = dir.path().join(name);
            for output in [ScanOutput::Human, ScanOutput::Json] {
                let args = scan_args(&path, ScanVerify::Size, None, output);
                let (code, stdout, stderr) = run_capture(&args);
                assert_eq!(code, EXIT_NOTHING_TO_SCAN, "output: {output:?}");
                assert!(
                    stderr.starts_with("bitinf: scan failed for "),
                    "stderr: {stderr:?}"
                );
                assert!(stderr.contains("does not exist"), "stderr: {stderr:?}");
                match output {
                    ScanOutput::Human => {
                        assert!(stdout.contains("does not exist"), "stdout: {stdout:?}");
                        assert!(!stdout.contains("Your files are not changed."));
                    }
                    ScanOutput::Json => {
                        let result: ScanResult =
                            serde_json::from_str(stdout.trim_end()).expect("typed JSON");
                        assert!(!result.ok);
                        assert_eq!(result.issues[0].code, IssueCode::MissingPath);
                        assert!(result.writes_nothing);
                    }
                }
            }
        }
    }

    #[test]
    fn output_failure_exits_2_with_readable_error() {
        struct BrokenWriter;

        impl Write for BrokenWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "fixture pipe closed",
                ))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let dir = TempDir::new();
        let path = dir.path().join("model.gguf");
        fs::write(&path, gguf_fixture(None)).expect("write fixture");
        let args = scan_args(&path, ScanVerify::Size, None, ScanOutput::Human);
        let mut stdout = BrokenWriter;
        let mut stderr = Vec::new();
        let code = execute(&args, &mut stdout, &mut stderr);
        assert_eq!(code, EXIT_OUTPUT_ERROR);
        let stderr = String::from_utf8(stderr).expect("stderr UTF-8");
        assert!(
            stderr.starts_with("bitinf: could not write scan output:"),
            "stderr: {stderr:?}"
        );
        assert!(stderr.contains("fixture pipe closed"), "stderr: {stderr:?}");
    }
}
