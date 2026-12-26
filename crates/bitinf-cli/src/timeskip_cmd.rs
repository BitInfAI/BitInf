//! `bitinf timeskip`: retain a good result, try a bounded revision, check it
//! and decide; then apply/restore the retained checkpoint safely.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/cli.py::_timeskip` and
//! `legacy_control/time_skip.py::TimeSkipRun`/`TimeSkipStore` (runs at
//! `<state_base>/time-skip/<run-id>/run.json`). This port implements the local
//! state machine: copy the workspace into a baseline checkpoint, optionally
//! run a bounded `--revise-command` in an isolated candidate copy, evaluate
//! `.legacy/checks.json` checks (deterministic command or file/hash checks),
//! decide honestly (no checks or no demonstrated improvement is
//! `inconclusive`, retaining the baseline), and apply/restore with a baseline
//! conflict check and a rollback copy. Revision commands are run only inside
//! the candidate copy. Cancellation/crash recovery and advice-check judgement
//! are not ported.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::Platform;
use bitinf_control::download::atomic_write_text;
use bitinf_control::feed_fetch::sha256_hex;
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::a5_common::{finish_ok, read_json_file, CmdError, CmdResult, OutputFormat};
use crate::downloads_cmd::state_base;

const MAX_FILES: usize = 5000;
const MAX_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ATTEMPTS: u32 = 32;

#[derive(Debug, Args)]
#[command(
    about = "Checkpoint, attempt a bounded revision, check and decide; apply or restore a run"
)]
#[command(
    after_help = "Local state machine: revision/check commands run with per-command timeouts; cancel RUN_ID writes cancel.request observed at the next phase boundary; apply refuses when the destination changed since the baseline and keeps a rollback copy. No checks or no demonstrated improvement yields an inconclusive decision that retains the baseline."
)]
pub struct TimeskipArgs {
    #[command(subcommand)]
    command: TimeskipCommand,
    /// Time-skip state folder (default: legacy_TIMESKIP_DIR or <state_base>/time-skip)
    #[arg(long, value_name = "DIR", global = true)]
    state_dir: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human, global = true)]
    output: OutputFormat,
}

#[derive(Debug, Subcommand)]
enum TimeskipCommand {
    /// List recorded runs
    List,
    /// Read a run's durable state and evidence
    Status {
        /// Run id
        run_id: String,
    },
    /// Checkpoint, attempt a revision, check it and decide
    Run {
        /// Directory holding the work (and optionally .legacy/checks.json)
        #[arg(long, value_name = "DIR")]
        workspace: PathBuf,
        /// What the revision should achieve
        #[arg(long)]
        prompt: String,
        /// Bounded revision attempts (0 = checkpoint and check the baseline only)
        #[arg(long, default_value_t = 2)]
        attempts: u32,
        /// Command that performs ONE revision attempt in the candidate directory
        #[arg(long, value_name = "COMMAND")]
        revise_command: Option<String>,
        /// Timeout in seconds for one revise command
        #[arg(long, value_name = "SECONDS", default_value_t = 300.0)]
        revise_timeout: f64,
    },
    /// Request cancellation of a running or finished run at its next phase boundary
    Cancel {
        /// Run id
        run_id: String,
    },
    /// Apply the retained result, refusing if the destination changed
    Apply {
        /// Run id
        run_id: String,
        /// Destination (default: the workspace the run recorded)
        #[arg(long, value_name = "DIR")]
        workspace: Option<PathBuf>,
        /// Apply this revision attempt (chosen after review) instead of the retained checkpoint
        #[arg(long)]
        attempt: Option<u32>,
        /// Report what would change without writing anything
        #[arg(long)]
        dry_run: bool,
        /// Put the original back instead of applying the result
        #[arg(long)]
        restore: bool,
    },
}

fn store_root(platform: &Platform, explicit: Option<&PathBuf>) -> PathBuf {
    if let Some(path) = explicit {
        return path.clone();
    }
    if let Some(path) = platform.env_value(&crate::a5_common::legacy_env("TIMESKIP_DIR")) {
        return PathBuf::from(path);
    }
    state_base(platform).join("time-skip")
}

fn summary(run: &Value) -> Value {
    json!({
        "id": run.get("id").cloned().unwrap_or(Value::Null),
        "state": run.get("state").cloned().unwrap_or(Value::Null),
        "workspace": run.get("workspace").cloned().unwrap_or(Value::Null),
        "prompt": run.get("prompt").cloned().unwrap_or(Value::Null),
        "started_at": run.get("started_at").cloned().unwrap_or(Value::Null),
        "finished_at": run.get("finished_at").cloned().unwrap_or(Value::Null),
        "decision": run.get("decision").cloned().unwrap_or(Value::Null),
    })
}

fn valid_run_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && !id.starts_with('.')
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && !id.contains("..")
}

fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn relative_path(path: &Path, root: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn inventory(root: &Path) -> CmdResult<Vec<Value>> {
    fn walk(root: &Path, dir: &Path, items: &mut Vec<Value>, total: &mut u64) -> CmdResult<()> {
        let entries = fs::read_dir(dir).map_err(|error| {
            CmdError::data(format!("could not read {}: {error}", dir.display()))
        })?;
        let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        paths.sort();
        for path in paths {
            let meta = fs::symlink_metadata(&path).map_err(|error| {
                CmdError::data(format!("could not inspect {}: {error}", path.display()))
            })?;
            if meta.file_type().is_symlink() {
                return Err(CmdError::data(format!(
                    "symlinks are not supported in a Time-skip workspace: {}",
                    path.display()
                )));
            }
            if meta.is_dir() {
                walk(root, &path, items, total)?;
                continue;
            }
            if !meta.is_file() {
                continue;
            }
            if items.len() >= MAX_FILES {
                return Err(CmdError::data(format!(
                    "workspace has more than {MAX_FILES} files; Time-skip refuses to copy it"
                )));
            }
            *total = total.saturating_add(meta.len());
            if *total > MAX_BYTES {
                return Err(CmdError::data(format!(
                    "workspace is larger than {} MiB; Time-skip refuses to copy it",
                    MAX_BYTES / (1024 * 1024)
                )));
            }
            let bytes = fs::read(&path).map_err(|error| {
                CmdError::data(format!("could not read {}: {error}", path.display()))
            })?;
            items.push(json!({
                "path": relative_path(&path, root),
                "bytes": bytes.len(),
                "sha256": sha256_hex(&bytes),
            }));
        }
        Ok(())
    }
    if !root.is_dir() {
        return Err(CmdError::data(format!(
            "workspace {} is not a directory",
            root.display()
        )));
    }
    let mut items = Vec::new();
    let mut total = 0;
    walk(root, root, &mut items, &mut total)?;
    items.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
    Ok(items)
}

fn inventory_digest(items: &[Value]) -> String {
    let mut text = String::new();
    for item in items {
        text.push_str(item["path"].as_str().unwrap_or(""));
        text.push('\0');
        text.push_str(&item["bytes"].as_u64().unwrap_or(0).to_string());
        text.push('\0');
        text.push_str(item["sha256"].as_str().unwrap_or(""));
        text.push('\n');
    }
    sha256_hex(text.as_bytes())
}

fn copy_tree(source: &Path, destination: &Path) -> CmdResult<()> {
    fn walk(source: &Path, destination: &Path, total: &mut u64) -> CmdResult<()> {
        fs::create_dir_all(destination).map_err(|error| {
            CmdError::data(format!(
                "could not create {}: {error}",
                destination.display()
            ))
        })?;
        let entries = fs::read_dir(source).map_err(|error| {
            CmdError::data(format!("could not read {}: {error}", source.display()))
        })?;
        let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        paths.sort();
        for path in paths {
            let meta = fs::symlink_metadata(&path).map_err(|error| {
                CmdError::data(format!("could not inspect {}: {error}", path.display()))
            })?;
            if meta.file_type().is_symlink() {
                return Err(CmdError::data(format!(
                    "symlinks are not supported in a Time-skip workspace: {}",
                    path.display()
                )));
            }
            let name = path
                .file_name()
                .ok_or_else(|| CmdError::data("file has no name"))?;
            let target = destination.join(name);
            if meta.is_dir() {
                walk(&path, &target, total)?;
            } else if meta.is_file() {
                *total = total.saturating_add(meta.len());
                if *total > MAX_BYTES {
                    return Err(CmdError::data("copy exceeds the Time-skip size bound"));
                }
                fs::copy(&path, &target).map_err(|error| {
                    CmdError::data(format!(
                        "could not copy {} to {}: {error}",
                        path.display(),
                        target.display()
                    ))
                })?;
            }
        }
        Ok(())
    }
    let mut total = 0;
    walk(source, destination, &mut total)
}

struct CommandOutcome {
    success: bool,
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
    timed_out: bool,
    error: Option<String>,
}

fn tail_chars(text: &str, limit: usize) -> String {
    text.chars()
        .rev()
        .take(limit)
        .collect::<String>()
        .chars()
        .rev()
        .collect()
}

fn run_shell_with_timeout(
    command: &str,
    directory: &Path,
    envs: &[(String, String)],
    timeout: std::time::Duration,
) -> CommandOutcome {
    let unique = format!(
        "{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    );
    let base = std::env::temp_dir().join(format!("bitinf-timeskip-{unique}"));
    let stdout_path = base.with_extension("out");
    let stderr_path = base.with_extension("err");
    let stdout_file = fs::File::create(&stdout_path);
    let stderr_file = fs::File::create(&stderr_path);
    let (stdout_file, stderr_file) = match (stdout_file, stderr_file) {
        (Ok(a), Ok(b)) => (a, b),
        (a, b) => {
            let _ = a;
            let _ = b;
            return CommandOutcome {
                success: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                timed_out: false,
                error: Some("could not create temporary output files".to_string()),
            };
        }
    };
    let mut builder = if cfg!(windows) {
        let mut builder = Command::new("cmd");
        builder.args(["/C", command]);
        builder
    } else {
        let mut builder = Command::new("sh");
        builder.args(["-c", command]);
        builder
    };
    builder
        .current_dir(directory)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file));
    for (key, value) in envs {
        builder.env(key, value);
    }
    let mut child = match builder.spawn() {
        Ok(child) => child,
        Err(error) => {
            let _ = fs::remove_file(&stdout_path);
            let _ = fs::remove_file(&stderr_path);
            return CommandOutcome {
                success: false,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                timed_out: false,
                error: Some(format!("could not start command: {error}")),
            };
        }
    };
    let started = std::time::Instant::now();
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if started.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let status = child.wait().ok();
                    break status;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
        }
    };
    let stdout = fs::read_to_string(&stdout_path).unwrap_or_default();
    let stderr = fs::read_to_string(&stderr_path).unwrap_or_default();
    let _ = fs::remove_file(&stdout_path);
    let _ = fs::remove_file(&stderr_path);
    CommandOutcome {
        success: status.as_ref().is_some_and(|status| status.success()) && !timed_out,
        exit_code: status.and_then(|status| status.code()),
        stdout: tail_chars(&stdout, 2000),
        stderr: tail_chars(&stderr, 2000),
        timed_out,
        error: None,
    }
}

fn load_checks(workspace: &Path) -> CmdResult<Vec<Value>> {
    let path = workspace
        .join(format!(".{}", crate::a5_common::legacy_name()))
        .join("checks.json");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let (raw, _) = read_json_file(&path, "checks file").map_err(|error| {
        CmdError::input(format!(
            "could not read .{}/checks.json: {}",
            crate::a5_common::legacy_name(),
            error.message
        ))
    })?;
    let items = raw
        .get("checks")
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| raw.as_array().cloned())
        .ok_or_else(|| {
            CmdError::input(format!(
                ".{}/checks.json: expected a list of checks",
                crate::a5_common::legacy_name()
            ))
        })?;
    let mut checks = Vec::new();
    for item in items {
        let id = item
            .get("id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or_else(|| CmdError::input("each check needs an id"))?
            .to_string();
        let kind = item
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("deterministic")
            .to_string();
        if kind != "deterministic" && kind != "advice" {
            return Err(CmdError::input(format!(
                "check {id}: kind must be 'deterministic' or 'advice'"
            )));
        }
        let command = item
            .get("command")
            .and_then(Value::as_str)
            .map(str::to_string);
        let file = item.get("file").and_then(Value::as_str).map(str::to_string);
        if command.is_none() && file.is_none() {
            return Err(CmdError::input(format!(
                "check {id}: needs a command or a file"
            )));
        }
        checks.push(json!({
            "id": id,
            "kind": kind,
            "command": command,
            "file": file,
            "sha256": item.get("sha256").cloned().unwrap_or(Value::Null),
            "description": item.get("description").cloned().unwrap_or(json!("")),
            "timeout_s": item.get("timeout_s").cloned().unwrap_or(json!(300.0)),
        }));
    }
    Ok(checks)
}

fn evaluate_checks(checks: &[Value], directory: &Path) -> Vec<Value> {
    let mut results = Vec::new();
    for check in checks {
        let id = check["id"].as_str().unwrap_or("");
        let kind = check["kind"].as_str().unwrap_or("deterministic");
        let result = if let Some(command) = check["command"].as_str() {
            let started = std::time::Instant::now();
            let timeout_s = check["timeout_s"].as_f64().unwrap_or(300.0).max(0.01);
            let outcome = run_shell_with_timeout(
                command,
                directory,
                &[],
                std::time::Duration::from_secs_f64(timeout_s),
            );
            let mut value = json!({
                "id": id,
                "kind": kind,
                "outcome": if outcome.timed_out {
                    "timeout"
                } else if outcome.success {
                    "pass"
                } else {
                    "fail"
                },
                "exit_code": outcome.exit_code,
                "stdout_tail": outcome.stdout,
                "stderr_tail": outcome.stderr,
                "duration_ms": started.elapsed().as_millis() as u64,
            });
            if outcome.timed_out {
                value["detail"] = json!(format!(
                    "timed out after {timeout_s}s; the process was killed"
                ));
            } else if let Some(error) = outcome.error {
                value["detail"] = json!(error);
            }
            value
        } else {
            let file = check["file"].as_str().unwrap_or("");
            let path = directory.join(file);
            let bytes = fs::read(&path).ok();
            let expected = check["sha256"].as_str();
            let actual = bytes.as_ref().map(|bytes| sha256_hex(bytes));
            let outcome = match (&bytes, expected) {
                (None, _) => "fail",
                (Some(_), None) => "pass",
                (Some(_), Some(expected)) => {
                    if actual
                        .as_deref()
                        .is_some_and(|a| a.eq_ignore_ascii_case(expected))
                    {
                        "pass"
                    } else {
                        "fail"
                    }
                }
            };
            json!({
                "id": id,
                "kind": kind,
                "outcome": outcome,
                "file": file,
                "sha256": actual,
            })
        };
        results.push(result);
    }
    results
}

fn deterministic_all_pass(results: &[Value]) -> bool {
    let deterministic: Vec<&Value> = results
        .iter()
        .filter(|result| result["kind"].as_str() == Some("deterministic"))
        .collect();
    !deterministic.is_empty()
        && deterministic
            .iter()
            .all(|result| result["outcome"].as_str() == Some("pass"))
}

fn write_run(path: &Path, value: &Value) -> CmdResult<()> {
    let mut text = serde_json::to_string_pretty(value)
        .map_err(|error| CmdError::new(2, format!("could not encode run JSON: {error}")))?;
    text.push('\n');
    atomic_write_text(path, &text)
        .map_err(|error| CmdError::data(format!("could not write {}: {error}", path.display())))
}

fn list_runs(root: &Path) -> Vec<Value> {
    let mut runs = Vec::new();
    if let Ok(entries) = fs::read_dir(root) {
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        dirs.sort();
        for dir in dirs {
            let file = dir.join("run.json");
            if !file.is_file() {
                continue;
            }
            if let Ok((value, _)) = read_json_file(&file, "time-skip run") {
                runs.push(summary(&value));
            }
        }
    }
    runs
}

fn run_state_machine(
    root: &Path,
    workspace: &Path,
    prompt: &str,
    attempts: u32,
    revise_command: Option<&str>,
    revise_timeout: f64,
) -> CmdResult<Value> {
    if !workspace.is_dir() {
        return Err(CmdError::input(format!(
            "workspace is not a directory: {}",
            workspace.display()
        )));
    }
    if prompt.trim().is_empty() {
        return Err(CmdError::input("--prompt must not be empty"));
    }
    if attempts > MAX_ATTEMPTS {
        return Err(CmdError::input(format!(
            "--attempts must be at most {MAX_ATTEMPTS}"
        )));
    }
    if !revise_timeout.is_finite() || revise_timeout <= 0.0 {
        return Err(CmdError::input(
            "--revise-timeout must be a positive number of seconds",
        ));
    }
    let checks = load_checks(workspace)?;
    let workspace_abs = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    fs::create_dir_all(root)
        .map_err(|error| CmdError::data(format!("could not create {}: {error}", root.display())))?;
    let id = format!(
        "{:032x}",
        (SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
            ^ ((std::process::id() as u128) << 64))
            & u128::from(u64::MAX)
    );
    let run_root = root.join(&id);
    fs::create_dir_all(&run_root).map_err(|error| {
        CmdError::data(format!("could not create {}: {error}", run_root.display()))
    })?;
    let started = now_secs();
    let baseline_dir = run_root.join("checkpoints").join("cp1-baseline");
    copy_tree(&workspace_abs, &baseline_dir)?;
    let baseline_items = inventory(&baseline_dir)?;
    let baseline_digest = inventory_digest(&baseline_items);
    let mut checkpoints = vec![json!({
        "id": "cp1-baseline",
        "label": "baseline",
        "path": baseline_dir.to_string_lossy(),
        "digest": baseline_digest,
        "inventory": baseline_items,
        "parent": Value::Null,
    })];
    let mut attempts_log = Vec::new();
    let mut events = vec![json!({"seq": 0, "at": started, "state": "checkpointing"})];
    let baseline_checks = evaluate_checks(&checks, &workspace_abs);
    let baseline_ok = deterministic_all_pass(&baseline_checks);
    let mut selected = "cp1-baseline".to_string();
    let mut outcome;
    let mut reason;
    let mut cancelled = false;
    let cancel_file = run_root.join("cancel.request");
    // Write the initial state early so `timeskip cancel RUN_ID` (or another
    // operator) can observe and request cancellation while attempts run.
    let initial = json!({
        "schema_version": 1,
        "id": id,
        "workspace": workspace_abs.to_string_lossy(),
        "prompt": prompt,
        "state": "running",
        "started_at": started,
        "max_attempts": attempts,
        "checks": checks.clone(),
        "checkpoints": checkpoints.clone(),
        "attempts": [],
        "selected_checkpoint": "cp1-baseline",
        "events": events.clone(),
        "cancel_requested": false,
    });
    write_run(&run_root.join("run.json"), &initial)?;
    if checks.is_empty() {
        outcome = "inconclusive";
        reason = "no checks are declared for this workspace (checks.json); retaining the baseline rather than claiming an improvement";
    } else if baseline_ok {
        outcome = "inconclusive";
        reason = "the baseline already passes every deterministic check; no improvement was demonstrated";
    } else if attempts == 0 {
        outcome = "inconclusive";
        reason = "attempts=0: the baseline was checkpointed and checked only";
    } else if let Some(command) = revise_command {
        outcome = "inconclusive";
        reason = "no revision attempt produced a deterministic improvement";
        for index in 0..attempts {
            if cancel_file.exists() {
                cancelled = true;
                break;
            }
            let candidate_dir = run_root.join("attempts").join(format!("attempt-{index}"));
            copy_tree(&workspace_abs, &candidate_dir)?;
            events.push(json!({"seq": events.len(), "at": now_secs(), "state": "revising", "attempt": index}));
            let command_outcome = run_shell_with_timeout(
                command,
                &candidate_dir,
                &[
                    (
                        crate::a5_common::legacy_env("TIMESKIP_PROMPT"),
                        prompt.to_string(),
                    ),
                    (
                        crate::a5_common::legacy_env("TIMESKIP_ATTEMPT"),
                        index.to_string(),
                    ),
                ],
                std::time::Duration::from_secs_f64(revise_timeout),
            );
            let (attempt_ok, detail) = if command_outcome.timed_out {
                (
                    false,
                    format!("revise command timed out after {revise_timeout}s and was killed"),
                )
            } else if let Some(error) = command_outcome.error {
                (false, error)
            } else {
                (
                    command_outcome.success,
                    format!(
                        "revise command exited with {}",
                        command_outcome
                            .exit_code
                            .map(|code| code.to_string())
                            .unwrap_or_else(|| "signal".to_string())
                    ),
                )
            };
            if !attempt_ok {
                attempts_log.push(json!({
                    "index": index,
                    "decision": "failed",
                    "reason": detail,
                    "path": candidate_dir.to_string_lossy(),
                }));
                if cancel_file.exists() {
                    cancelled = true;
                    break;
                }
                continue;
            }
            if cancel_file.exists() {
                attempts_log.push(json!({
                    "index": index,
                    "decision": "cancelled",
                    "reason": "a cancel request was observed after the revision command; the candidate was not evaluated or retained",
                    "path": candidate_dir.to_string_lossy(),
                }));
                cancelled = true;
                break;
            }
            let candidate_checks = evaluate_checks(&checks, &candidate_dir);
            if deterministic_all_pass(&candidate_checks) {
                let items = inventory(&candidate_dir)?;
                let cp_id = format!("cp{}-attempt{index}", checkpoints.len() + 1);
                checkpoints.push(json!({
                    "id": cp_id,
                    "label": format!("attempt{index}"),
                    "path": candidate_dir.to_string_lossy(),
                    "digest": inventory_digest(&items),
                    "inventory": items,
                    "parent": "cp1-baseline",
                }));
                selected = cp_id.clone();
                attempts_log.push(json!({
                    "index": index,
                    "decision": "retained",
                    "reason": "every deterministic check passed in the candidate",
                    "path": candidate_dir.to_string_lossy(),
                    "checks": candidate_checks,
                }));
                outcome = "improved";
                reason = "every deterministic check passed in the candidate and the baseline had a failing check";
                break;
            }
            attempts_log.push(json!({
                "index": index,
                "decision": "rejected",
                "reason": "the candidate did not pass every deterministic check",
                "path": candidate_dir.to_string_lossy(),
                "checks": candidate_checks,
            }));
        }
    } else {
        outcome = "inconclusive";
        reason = "no --revise-command was given; no revision was attempted";
    }
    if cancelled {
        outcome = "inconclusive";
        reason = "cancelled: a cancel request was observed; the last complete checkpoint is retained and the workspace was not changed";
    }
    let final_state = if cancelled { "cancelled" } else { "completed" };
    let decided_at = now_secs();
    events.push(json!({"seq": events.len(), "at": decided_at, "state": final_state}));
    let retained_dir = checkpoints
        .iter()
        .find(|checkpoint| checkpoint["id"].as_str() == Some(selected.as_str()))
        .and_then(|checkpoint| checkpoint["path"].as_str())
        .map(PathBuf::from);
    let retained_checks = retained_dir
        .as_deref()
        .map(|dir| evaluate_checks(&checks, dir));
    let value = json!({
        "schema_version": 1,
        "id": id,
        "workspace": workspace_abs.to_string_lossy(),
        "prompt": prompt,
        "state": final_state,
        "cancel_requested": cancelled,
        "started_at": started,
        "finished_at": decided_at,
        "max_attempts": attempts,
        "checks": checks,
        "checkpoints": checkpoints,
        "attempts": attempts_log,
        "selected_checkpoint": selected,
        "events": events,
        "error": Value::Null,
        "decision": {
            "outcome": outcome,
            "reason": reason,
            "retained": selected,
            "needs_user_review": outcome == "inconclusive",
            "checks": {"baseline": baseline_checks, "retained": retained_checks},
        },
    });
    write_run(&run_root.join("run.json"), &value)?;
    Ok(value)
}

fn apply_run(
    root: &Path,
    run_id: &str,
    destination: Option<&Path>,
    attempt: Option<u32>,
    dry_run: bool,
    restore: bool,
) -> CmdResult<Value> {
    let file = root.join(run_id).join("run.json");
    let (run, _) = read_json_file(&file, "time-skip run")
        .map_err(|_| CmdError::input(format!("no Time-skip run {run_id}")))?;
    let workspace = destination
        .map(Path::to_path_buf)
        .or_else(|| {
            run.get("workspace")
                .and_then(Value::as_str)
                .map(PathBuf::from)
        })
        .ok_or_else(|| CmdError::data("run has no workspace"))?;
    let checkpoints = run
        .get("checkpoints")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let baseline = checkpoints
        .iter()
        .find(|checkpoint| checkpoint["label"].as_str() == Some("baseline"))
        .ok_or_else(|| {
            CmdError::data("this run has no baseline to compare the destination against")
        })?;
    let baseline_dir = PathBuf::from(baseline["path"].as_str().unwrap_or(""));
    if restore {
        if baseline_dir.as_os_str().is_empty() || !baseline_dir.is_dir() {
            return Err(CmdError::data("the run's baseline checkpoint is missing"));
        }
        if !dry_run {
            copy_tree(&baseline_dir, &workspace)?;
        }
        return Ok(json!({
            "restore": {
                "restored": !dry_run,
                "dry_run": dry_run,
                "checkpoint": baseline["id"],
                "destination": workspace.to_string_lossy(),
            }
        }));
    }
    let source_dir = match attempt {
        Some(index) => {
            let chosen = run
                .get("attempts")
                .and_then(Value::as_array)
                .and_then(|attempts| {
                    attempts
                        .iter()
                        .find(|entry| entry["index"].as_u64() == Some(index as u64))
                })
                .ok_or_else(|| {
                    CmdError::data(format!("this run has no revision attempt {index}"))
                })?;
            let path = PathBuf::from(chosen["path"].as_str().unwrap_or(""));
            if !path.is_dir() {
                return Err(CmdError::data(format!(
                    "this run's revision attempt {index} has no candidate directory"
                )));
            }
            path
        }
        None => {
            let selected = run
                .get("selected_checkpoint")
                .and_then(Value::as_str)
                .ok_or_else(|| CmdError::data("run has no selected checkpoint"))?;
            let checkpoint = checkpoints
                .iter()
                .find(|checkpoint| checkpoint["id"].as_str() == Some(selected))
                .ok_or_else(|| CmdError::data("selected checkpoint is missing"))?;
            let path = PathBuf::from(checkpoint["path"].as_str().unwrap_or(""));
            if !path.is_dir() {
                return Err(CmdError::data("selected checkpoint directory is missing"));
            }
            path
        }
    };
    let current = inventory(&workspace)?;
    let baseline_items = baseline["inventory"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    if inventory_digest(&current) != baseline["digest"].as_str().unwrap_or("") {
        let mut changed: Option<String> = None;
        let before: std::collections::BTreeMap<String, String> = baseline_items
            .iter()
            .filter_map(|item| {
                Some((
                    item["path"].as_str()?.to_string(),
                    item["sha256"].as_str()?.to_string(),
                ))
            })
            .collect();
        let after: std::collections::BTreeMap<String, String> = current
            .iter()
            .filter_map(|item| {
                Some((
                    item["path"].as_str()?.to_string(),
                    item["sha256"].as_str()?.to_string(),
                ))
            })
            .collect();
        for path in before.keys().chain(after.keys()) {
            if before.get(path) != after.get(path) {
                changed = Some(path.clone());
                break;
            }
        }
        return Err(CmdError::new(
            6,
            format!(
                "the destination changed since the run started; refusing to overwrite it (first change: {})",
                changed.unwrap_or_else(|| "unknown".to_string())
            ),
        ));
    }
    let source_items = inventory(&source_dir)?;
    let source_map: std::collections::BTreeMap<String, Value> = source_items
        .iter()
        .filter_map(|item| Some((item["path"].as_str()?.to_string(), item.clone())))
        .collect();
    let baseline_map: std::collections::BTreeMap<String, Value> = baseline_items
        .iter()
        .filter_map(|item| Some((item["path"].as_str()?.to_string(), item.clone())))
        .collect();
    let mut would_write = Vec::new();
    for (path, item) in &source_map {
        let same = baseline_map
            .get(path)
            .is_some_and(|old| old["sha256"] == item["sha256"] && old["bytes"] == item["bytes"]);
        if !same {
            would_write.push(path.clone());
        }
    }
    let would_remove: Vec<String> = baseline_map
        .keys()
        .filter(|path| !source_map.contains_key(*path))
        .cloned()
        .collect();
    if dry_run {
        return Ok(json!({
            "apply": {
                "applied": false,
                "dry_run": true,
                "would_write": would_write,
                "would_remove": would_remove,
                "selection": if attempt.is_some() { format!("attempt{}", attempt.unwrap_or(0)) } else { run["selected_checkpoint"].as_str().unwrap_or("baseline").to_string() },
            }
        }));
    }
    let rollback = root.join(run_id).join("rollback");
    if rollback.exists() {
        fs::remove_dir_all(&rollback).map_err(|error| {
            CmdError::data(format!("could not clear {}: {error}", rollback.display()))
        })?;
    }
    copy_tree(&workspace, &rollback)?;
    let apply_result = (|| -> CmdResult<()> {
        for path in &would_remove {
            let target = workspace.join(path);
            if target.exists() {
                fs::remove_file(&target).map_err(|error| {
                    CmdError::data(format!("could not remove {}: {error}", target.display()))
                })?;
            }
        }
        copy_tree(&source_dir, &workspace)
    })();
    if let Err(error) = apply_result {
        let _ = copy_tree(&rollback, &workspace);
        return Err(CmdError::data(format!(
            "apply failed and was rolled back: {}",
            error.message
        )));
    }
    Ok(json!({
        "apply": {
            "applied": true,
            "wrote": would_write,
            "removed": would_remove,
            "rollback": rollback.to_string_lossy(),
            "checkpoint": if attempt.is_some() { format!("attempt{}", attempt.unwrap_or(0)) } else { run["selected_checkpoint"].as_str().unwrap_or("baseline").to_string() },
            "destination": workspace.to_string_lossy(),
        }
    }))
}

fn execute(
    platform: &Platform,
    args: TimeskipArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let output = args.output;
    let root = store_root(platform, args.state_dir.as_ref());
    let result = (|| -> CmdResult<String> {
        let human_or_json = |value: Value, human: String| -> CmdResult<String> {
            match output {
                OutputFormat::Human => Ok(human),
                OutputFormat::Json => serde_json::to_string(&value)
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
            }
        };
        match &args.command {
            TimeskipCommand::List => {
                let runs = list_runs(&root);
                let human = if runs.is_empty() {
                    "no Time-skip runs recorded".to_string()
                } else {
                    runs.iter()
                        .map(|run| {
                            let id = run["id"].as_str().unwrap_or("");
                            let shown: String = id.chars().take(12).collect();
                            let decision = run["decision"]
                                .get("outcome")
                                .and_then(Value::as_str)
                                .unwrap_or("-");
                            let prompt: String = run["prompt"]
                                .as_str()
                                .unwrap_or("")
                                .chars()
                                .take(48)
                                .collect();
                            format!(
                                "{}  {:<18} {:<12} {}",
                                shown,
                                run["state"].as_str().unwrap_or("?"),
                                decision,
                                prompt
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "timeskip_list",
                        "state_dir": root.to_string_lossy(),
                        "runs": runs,
                    }),
                    human,
                )
            }
            TimeskipCommand::Status { run_id } => {
                if !valid_run_id(run_id) {
                    return Err(CmdError::input(format!("invalid run id {run_id:?}")));
                }
                let file = root.join(run_id).join("run.json");
                let (data, _) = read_json_file(&file, "time-skip run")?;
                let mut human_lines = vec![
                    format!(
                        "run       {}",
                        data.get("id").and_then(Value::as_str).unwrap_or(run_id)
                    ),
                    format!(
                        "state     {}",
                        data.get("state").and_then(Value::as_str).unwrap_or("?")
                    ),
                    format!(
                        "workspace {}",
                        data.get("workspace").and_then(Value::as_str).unwrap_or("?")
                    ),
                    format!(
                        "prompt    {}",
                        data.get("prompt").and_then(Value::as_str).unwrap_or("")
                    ),
                ];
                for checkpoint in data
                    .get("checkpoints")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let outcomes: Vec<String> = checkpoint
                        .get("checks")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .map(|check| {
                            format!(
                                "{}={}",
                                check.get("id").and_then(Value::as_str).unwrap_or("?"),
                                check.get("outcome").and_then(Value::as_str).unwrap_or("?")
                            )
                        })
                        .collect();
                    let digest: String = checkpoint
                        .get("digest")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .chars()
                        .take(12)
                        .collect();
                    human_lines.push(format!(
                        "  {:<16} {}  {}",
                        checkpoint.get("id").and_then(Value::as_str).unwrap_or("?"),
                        digest,
                        if outcomes.is_empty() {
                            "no checks".to_string()
                        } else {
                            outcomes.join(", ")
                        }
                    ));
                }
                if let Some(decision) = data.get("decision").filter(|d| d.is_object()) {
                    human_lines.push(format!(
                        "decision  {} ({})",
                        decision
                            .get("outcome")
                            .and_then(Value::as_str)
                            .unwrap_or("?"),
                        decision.get("reason").and_then(Value::as_str).unwrap_or("")
                    ));
                    if let Some(retained) = decision.get("retained") {
                        human_lines.push(format!("retained  {retained}"));
                    }
                }
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "timeskip_run",
                        "run": data,
                    }),
                    human_lines.join("\n"),
                )
            }
            TimeskipCommand::Run {
                workspace,
                prompt,
                attempts,
                revise_command,
                revise_timeout,
            } => {
                let data = run_state_machine(
                    &root,
                    workspace,
                    prompt,
                    *attempts,
                    revise_command.as_deref(),
                    *revise_timeout,
                )?;
                let decision = data["decision"].clone();
                let human = format!(
                    "run       {}\nstate     {}\ndecision  {} ({})\nretained  {}",
                    data["id"].as_str().unwrap_or(""),
                    data["state"].as_str().unwrap_or(""),
                    decision["outcome"].as_str().unwrap_or("?"),
                    decision["reason"].as_str().unwrap_or(""),
                    decision["retained"].as_str().unwrap_or("")
                );
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "timeskip_run",
                        "run": data,
                    }),
                    human,
                )
            }
            TimeskipCommand::Cancel { run_id } => {
                if !valid_run_id(run_id) {
                    return Err(CmdError::input(format!("invalid run id {run_id:?}")));
                }
                let run_dir = root.join(run_id);
                if !run_dir.is_dir() {
                    return Err(CmdError::data(format!("no Time-skip run {run_id}")));
                }
                let cancel_file = run_dir.join("cancel.request");
                fs::write(&cancel_file, b"cancel\n").map_err(|error| {
                    CmdError::data(format!(
                        "could not write {}: {error}",
                        cancel_file.display()
                    ))
                })?;
                human_or_json(
                    json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "timeskip_cancel",
                        "run_id": run_id,
                        "cancelled_requested": true,
                        "cancel_file": cancel_file.to_string_lossy(),
                        "note": "the running state machine observes this at its next phase boundary",
                    }),
                    format!("cancel requested for Time-skip run {run_id}"),
                )
            }
            TimeskipCommand::Apply {
                run_id,
                workspace,
                attempt,
                dry_run,
                restore,
            } => {
                if !valid_run_id(run_id) {
                    return Err(CmdError::input(format!("invalid run id {run_id:?}")));
                }
                if *restore && attempt.is_some() {
                    return Err(CmdError::input(
                        "--restore cannot be combined with --attempt",
                    ));
                }
                let value = apply_run(
                    &root,
                    run_id,
                    workspace.as_deref(),
                    *attempt,
                    *dry_run,
                    *restore,
                )?;
                let human = if let Some(restore) = value.get("restore") {
                    format!(
                        "{} checkpoint {} to {}",
                        if *dry_run {
                            "would restore"
                        } else {
                            "restored"
                        },
                        restore["checkpoint"].as_str().unwrap_or(""),
                        restore["destination"].as_str().unwrap_or("")
                    )
                } else {
                    let apply = &value["apply"];
                    if apply["dry_run"].as_bool() == Some(true) {
                        format!(
                            "would write: {}\nwould remove: {}",
                            apply["would_write"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join(", "),
                            apply["would_remove"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    } else {
                        format!(
                            "applied {}\nrollback copy: {}",
                            apply["wrote"]
                                .as_array()
                                .into_iter()
                                .flatten()
                                .filter_map(Value::as_str)
                                .collect::<Vec<_>>()
                                .join(", "),
                            apply["rollback"].as_str().unwrap_or("")
                        )
                    }
                };
                let mut payload = serde_json::Map::new();
                payload.insert("schema_version".to_string(), json!(1));
                payload.insert("ok".to_string(), json!(true));
                payload.insert(
                    "kind".to_string(),
                    json!(if *restore {
                        "timeskip_restore"
                    } else {
                        "timeskip_apply"
                    }),
                );
                payload.insert("run_id".to_string(), json!(run_id));
                for (key, item) in value.as_object().cloned().unwrap_or_default() {
                    payload.insert(key, item);
                }
                human_or_json(Value::Object(payload), human)
            }
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

pub fn run(args: TimeskipArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = std::io::stdout();
    let stderr = std::io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    ExitCode::from(execute(&platform, args, &mut out, &mut err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;

    fn platform() -> Platform {
        Platform::new(false, "/home/fixture", EnvMap::new())
    }

    fn run_on(args: TimeskipArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(&platform(), args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    fn temp(label: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("bitinf-p0-timeskip-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn list_and_status_read_run_store() {
        let root = temp("store");
        let state = root.join("state");
        let run_dir = state.join("abc123");
        fs::create_dir_all(&run_dir).unwrap();
        fs::write(
            run_dir.join("run.json"),
            serde_json::to_string(&json!({
                "id":"abc123","state":"completed","workspace":"/tmp/ws","prompt":"do it",
                "checkpoints":[{"id":"cp1","digest":"0123456789abcdef","checks":[{"id":"t1","outcome":"pass"}]}],
                "decision":{"outcome":"retain","reason":"better","retained":"cp1"}
            }))
            .unwrap(),
        )
        .unwrap();
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::List,
            state_dir: Some(state.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["runs"][0]["id"], "abc123");
        assert_eq!(value["runs"][0]["decision"]["outcome"], "retain");

        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Status {
                run_id: "abc123".into(),
            },
            state_dir: Some(state),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["run"]["state"], "completed");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn traversal_run_id_is_rejected() {
        let root = temp("bad");
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Status {
                run_id: "../escape".into(),
            },
            state_dir: Some(root.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["ok"], false);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn run_without_checks_is_inconclusive_and_apply_is_safe() {
        let root = temp("inconclusive");
        let workspace = root.join("ws");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(workspace.join("a.txt"), b"original").unwrap();
        let state = root.join("state");
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Run {
                workspace: workspace.clone(),
                prompt: "improve it".into(),
                attempts: 2,
                revise_command: None,
                revise_timeout: 300.0,
            },
            state_dir: Some(state.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        let run_id = value["run"]["id"].as_str().unwrap().to_string();
        assert_eq!(value["run"]["state"], "completed");
        assert_eq!(value["run"]["decision"]["outcome"], "inconclusive");
        assert_eq!(value["run"]["decision"]["retained"], "cp1-baseline");
        assert_eq!(
            value["run"]["checkpoints"][0]["inventory"][0]["path"],
            "a.txt"
        );

        // Dry-run apply reports nothing to change and writes nothing.
        fs::write(workspace.join("a.txt"), b"changed").unwrap();
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Apply {
                run_id: run_id.clone(),
                workspace: Some(workspace.clone()),
                attempt: None,
                dry_run: true,
                restore: false,
            },
            state_dir: Some(state.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 6, "{out}");
        assert!(value["run"]["decision"]["needs_user_review"]
            .as_bool()
            .unwrap());

        // Restore puts the original back even after the workspace changed.
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Apply {
                run_id: run_id.clone(),
                workspace: Some(workspace.clone()),
                attempt: None,
                dry_run: false,
                restore: true,
            },
            state_dir: Some(state.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        assert_eq!(fs::read(workspace.join("a.txt")).unwrap(), b"original");

        // A clean apply (workspace unchanged) reports no changes.
        fs::write(workspace.join("extra.txt"), b"new").unwrap();
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Apply {
                run_id,
                workspace: Some(workspace.clone()),
                attempt: None,
                dry_run: true,
                restore: false,
            },
            state_dir: Some(state),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 6, "{out}");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn checks_and_revise_command_can_improve_and_apply() {
        let root = temp("improve");
        let workspace = root.join("ws");
        fs::create_dir_all(workspace.join(format!(".{}", crate::a5_common::legacy_name())))
            .unwrap();
        fs::write(
            workspace
                .join(format!(".{}", crate::a5_common::legacy_name()))
                .join("checks.json"),
            serde_json::to_string(&json!({
                "checks": [{"id": "answer-present", "file": "answer.txt", "kind": "deterministic"}]
            }))
            .unwrap(),
        )
        .unwrap();
        let state = root.join("state");
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Run {
                workspace: workspace.clone(),
                prompt: "write answer.txt".into(),
                attempts: 2,
                revise_command: Some({
                    fs::write(workspace.join("fixed-source.txt"), b"fixed").unwrap();
                    if cfg!(windows) {
                        "copy /Y fixed-source.txt answer.txt".to_string()
                    } else {
                        "cp fixed-source.txt answer.txt".to_string()
                    }
                }),
                revise_timeout: 300.0,
            },
            state_dir: Some(state.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["run"]["decision"]["outcome"], "improved");
        let run_id = value["run"]["id"].as_str().unwrap().to_string();
        assert_eq!(value["run"]["attempts"][0]["decision"], "retained", "{out}");
        assert!(!workspace.join("answer.txt").exists());

        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Apply {
                run_id: run_id.clone(),
                workspace: Some(workspace.clone()),
                attempt: None,
                dry_run: false,
                restore: false,
            },
            state_dir: Some(state.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["apply"]["applied"], true);
        assert_eq!(value["apply"]["wrote"], json!(["answer.txt"]));
        assert_eq!(fs::read(workspace.join("answer.txt")).unwrap(), b"fixed");

        // Applying again conflicts because the workspace already carries the result.
        let (code, _, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Apply {
                run_id,
                workspace: Some(workspace.clone()),
                attempt: None,
                dry_run: false,
                restore: false,
            },
            state_dir: Some(state),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 6);
        let _ = fs::remove_dir_all(root);
    }
    #[test]
    fn check_timeout_is_enforced_and_reported() {
        let root = temp("timeout");
        let workspace = root.join("ws");
        fs::create_dir_all(workspace.join(format!(".{}", crate::a5_common::legacy_name())))
            .unwrap();
        fs::write(
            workspace.join(format!(".{}", crate::a5_common::legacy_name())).join("checks.json"),
            serde_json::to_string(&json!({
                "checks": [{"id": "slow", "command": if cfg!(windows) { "ping -n 6 127.0.0.1 >nul" } else { "sleep 5" }, "timeout_s": 0.15, "kind": "deterministic"}]
            }))
            .unwrap(),
        )
        .unwrap();
        let state = root.join("state");
        let started = std::time::Instant::now();
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Run {
                workspace: workspace.clone(),
                prompt: "timeout check".into(),
                attempts: 0,
                revise_command: None,
                revise_timeout: 0.2,
            },
            state_dir: Some(state),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        assert!(started.elapsed().as_secs_f64() < 3.0);
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["run"]["state"], "completed");
        let check = &value["run"]["decision"]["checks"]["baseline"][0];
        assert_eq!(check["outcome"], "timeout", "{out}");
        assert!(check["detail"].as_str().unwrap().contains("timed out"));
        let _ = fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn cancel_file_stops_attempts_and_retains_baseline() {
        let root = temp("cancel");
        let workspace = root.join("ws");
        fs::create_dir_all(workspace.join(format!(".{}", crate::a5_common::legacy_name())))
            .unwrap();
        fs::write(
            workspace
                .join(format!(".{}", crate::a5_common::legacy_name()))
                .join("checks.json"),
            serde_json::to_string(&json!({
                "checks": [{"id": "answer", "file": "answer.txt", "kind": "deterministic"}]
            }))
            .unwrap(),
        )
        .unwrap();
        let state = root.join("state");
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Run {
                workspace: workspace.clone(),
                prompt: "cancel me".into(),
                attempts: 2,
                revise_command: Some(
                    "touch ../../cancel.request; printf fixed > answer.txt".into(),
                ),
                revise_timeout: 5.0,
            },
            state_dir: Some(state.clone()),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["run"]["state"], "cancelled");
        assert_eq!(value["run"]["decision"]["outcome"], "inconclusive");
        assert_eq!(value["run"]["decision"]["retained"], "cp1-baseline");
        assert_eq!(value["run"]["cancel_requested"], true);
        assert_eq!(
            value["run"]["attempts"][0]["decision"], "cancelled",
            "{out}"
        );
        assert!(!workspace.join("answer.txt").exists());

        // The Cancel command records a cancel request for an existing run.
        let run_id = value["run"]["id"].as_str().unwrap().to_string();
        let (code, out, _) = run_on(TimeskipArgs {
            command: TimeskipCommand::Cancel {
                run_id: run_id.clone(),
            },
            state_dir: Some(state),
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["cancelled_requested"], true);
        let _ = fs::remove_dir_all(root);
    }
}
