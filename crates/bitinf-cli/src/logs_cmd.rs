//! `bitinf logs`: bounded offline tail of one saved log file.
//!
//! legacy `4f07a6b18` `logs` reads bounded request activity from a live server
//! (`legacy_cli/monitor_commands.py`). This offline port does not contact that
//! server: it reads the last lines of a saved regular log file, with a fixed
//! tail window, and reports truncation instead of inventing transitions. Live
//! `--follow`, `--source runtime|harness`, and server-side redaction are not
//! performed.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use clap::Args;
use serde_json::json;

use crate::a5_common::{
    finish_ok, json_compact, CmdError, CmdResult, OutputFormat, SCHEMA_VERSION,
};

const DEFAULT_LINES: usize = 40;
const MAX_LINES: usize = 10_000;
/// Read at most this much from the end of a saved log.
const MAX_TAIL_BYTES: u64 = 4 * 1024 * 1024;

/// Arguments for `bitinf logs`.
#[derive(Debug, Args)]
#[command(
    after_help = "Offline only: reads a saved regular file with a 4 MiB tail window. Not implemented: --follow, --source runtime|harness, server-side redaction."
)]
pub struct LogsArgs {
    /// Saved log file to read (alternative to legacy_LOG_FILE)
    #[arg(long, value_name = "FILE", conflicts_with = "path")]
    file: Option<PathBuf>,
    /// Saved log file to read, positional form
    #[arg(value_name = "FILE")]
    path: Option<PathBuf>,
    /// Number of trailing lines to show (1..=10000)
    #[arg(long, default_value_t = DEFAULT_LINES)]
    lines: usize,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

struct Tail {
    file: PathBuf,
    lines: Vec<String>,
    window_lines: usize,
    truncated_window: bool,
}

fn resolve_path(platform: &Platform, args: &LogsArgs) -> CmdResult<PathBuf> {
    let raw = args
        .file
        .clone()
        .or_else(|| args.path.clone())
        .or_else(|| {
            platform
                .env_value(&crate::a5_common::legacy_env("LOG_FILE"))
                .map(PathBuf::from)
        })
        .ok_or_else(|| {
            CmdError::input(format!(
                "logs needs --file FILE (positional FILE or {} also work)",
                crate::a5_common::legacy_env("LOG_FILE")
            ))
        })?;
    Ok(discovery::expand_tilde(&raw, platform))
}

fn read_tail(path: &Path, line_count: usize) -> CmdResult<Tail> {
    if line_count == 0 || line_count > MAX_LINES {
        return Err(CmdError::input(format!(
            "--lines must be in 1..={MAX_LINES}"
        )));
    }
    let metadata = std::fs::symlink_metadata(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            CmdError::data(format!("log file {} does not exist", path.display()))
        } else {
            CmdError::data(format!(
                "could not inspect log file {}: {error}",
                path.display()
            ))
        }
    })?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(CmdError::data(format!(
            "log file {} must be a regular file",
            path.display()
        )));
    }
    let length = metadata.len();
    let start = length.saturating_sub(MAX_TAIL_BYTES);
    let truncated_window = start > 0;
    let mut file = File::open(path).map_err(|error| {
        CmdError::data(format!(
            "could not open log file {}: {error}",
            path.display()
        ))
    })?;
    let mut mid_line = false;
    if start > 0 {
        file.seek(SeekFrom::Start(start - 1))
            .map_err(|error| CmdError::data(format!("could not seek log file: {error}")))?;
        let mut previous = [0u8; 1];
        file.read_exact(&mut previous)
            .map_err(|error| CmdError::data(format!("could not read log file: {error}")))?;
        mid_line = previous[0] != b'\n';
    } else {
        file.seek(SeekFrom::Start(0))
            .map_err(|error| CmdError::data(format!("could not seek log file: {error}")))?;
    }
    let mut bytes = Vec::new();
    file.take(MAX_TAIL_BYTES)
        .read_to_end(&mut bytes)
        .map_err(|error| CmdError::data(format!("could not read log file: {error}")))?;
    let text = String::from_utf8_lossy(&bytes);
    let mut all_lines: Vec<&str> = text.lines().collect();
    if mid_line && !all_lines.is_empty() {
        all_lines.remove(0);
    }
    let window_lines = all_lines.len();
    let skip = window_lines.saturating_sub(line_count);
    let lines = all_lines[skip..]
        .iter()
        .map(|line| (*line).to_string())
        .collect();
    Ok(Tail {
        file: path.to_path_buf(),
        lines,
        window_lines,
        truncated_window,
    })
}

fn execute_logs<W: Write, E: Write>(
    platform: &Platform,
    args: LogsArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let output = args.output;
    let result = (|| -> CmdResult<String> {
        let path = resolve_path(platform, &args)?;
        let tail = read_tail(&path, args.lines)?;
        match output {
            OutputFormat::Human => Ok(tail.lines.join("\n")),
            OutputFormat::Json => {
                let returned = tail.lines.len();
                json_compact(&json!({
                    "schema_version": SCHEMA_VERSION,
                    "ok": true,
                    "kind": "log_tail",
                    "file": tail.file.to_string_lossy(),
                    "lines": tail.lines,
                    "returned": returned,
                    "window_lines": tail.window_lines,
                    "max_tail_bytes": MAX_TAIL_BYTES,
                    "truncated_window": tail.truncated_window,
                    "unsupported_live": ["--follow", "--source runtime|harness", "server-side redaction"],
                }))
            }
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

/// Run `bitinf logs`.
pub fn run(args: LogsArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute_logs(&platform, args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use std::env;
    use std::fs;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                env::temp_dir().join(format!("bitinf-a5-logs-{label}-{}-{id}", process::id()));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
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

    fn platform() -> Platform {
        Platform::new(false, "/home/fixture", EnvMap::new())
    }

    fn run_logs(args: LogsArgs) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_logs(&platform(), args, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    #[test]
    fn tail_returns_only_the_requested_saved_lines() {
        let temp = TempDir::new("tail");
        let path = temp.path().join("saved.log");
        fs::write(&path, "one\ntwo\nthree\nfour\n").unwrap();
        let (code, stdout, stderr) = run_logs(LogsArgs {
            file: Some(path.clone()),
            path: None,
            lines: 2,
            output: OutputFormat::Human,
        });
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, "three\nfour\n");

        let (code, stdout, _stderr) = run_logs(LogsArgs {
            file: None,
            path: Some(path),
            lines: 4,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0);
        let value: serde_json::Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["lines"], json!(["one", "two", "three", "four"]));
        assert_eq!(value["returned"], 4);
        assert_eq!(value["truncated_window"], false);
    }

    #[test]
    fn missing_file_and_out_of_range_lines_have_distinct_exit_codes() {
        let temp = TempDir::new("errors");
        let (code, stdout, stderr) = run_logs(LogsArgs {
            file: Some(temp.path().join("missing.log")),
            path: None,
            lines: 5,
            output: OutputFormat::Human,
        });
        assert_eq!(code, 5);
        assert!(stdout.is_empty());
        assert!(stderr.contains("does not exist"));

        let (code, _stdout, stderr) = run_logs(LogsArgs {
            file: Some(temp.path().join("missing.log")),
            path: None,
            lines: 0,
            output: OutputFormat::Human,
        });
        assert_eq!(code, 2);
        assert!(stderr.contains("--lines must be in 1..=10000"));
    }
}
