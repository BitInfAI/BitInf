//! `bitinf code`: minimal local coding-harness client plus saved sessions.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/cli.py` (`code` parser:
//! `--workspace`, `--resume`, `--quiet`; subcommands `run --prompt-file
//! --policy --output jsonl` and `sessions list`). The shared Desktop harness
//! component is not ported; `run` executes a minimal local scripted turn: it
//! reads the prompt and policy, runs an optional `command` from the policy in
//! the workspace with `legacy_CODE_PROMPT` set, records the output and a
//! session JSON under the sessions folder. This is a local harness, not the
//! Desktop shared-harness protocol.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::discovery::Platform;
use clap::{Args, Subcommand, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{finish_ok, read_json_file, CmdError, CmdResult, OutputFormat};
use crate::downloads_cmd::state_base;

#[derive(Debug, Args)]
#[command(
    about = "Shared Desktop harness client status and saved sessions (offline; no harness run)"
)]
#[command(after_help = "Offline. Not implemented (live harness actions, exit 5): run.")]
pub struct CodeArgs {
    #[command(subcommand)]
    command: Option<CodeCommand>,
    /// Workspace folder for a harness run (recorded, not opened)
    #[arg(long, value_name = "DIR")]
    workspace: Option<PathBuf>,
    /// Resume a harness session id (recorded, not opened)
    #[arg(long, value_name = "ID")]
    resume: Option<String>,
    /// Suppress human informational output
    #[arg(long)]
    quiet: bool,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

#[derive(Debug, Subcommand)]
enum CodeCommand {
    /// Minimal local scripted harness turn (reads prompt + policy, optional policy command)
    Run {
        /// File holding the prompt
        #[arg(long, value_name = "FILE")]
        prompt_file: PathBuf,
        /// Policy file for the harness
        #[arg(long, value_name = "FILE")]
        policy: PathBuf,
        /// Output is JSONL in legacy; kept for flag parity
        #[arg(long, default_value = "jsonl")]
        output: String,
    },
    /// Shared harness sessions (list only)
    Sessions {
        /// Action; only list is defined
        #[arg(value_enum, default_value_t = SessionsAction::List)]
        action: SessionsAction,
        /// Output format for this subcommand
        #[arg(long, value_enum)]
        output: Option<OutputFormat>,
    },
    /// Describe what the offline port supports
    Info,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum SessionsAction {
    List,
}

fn sessions_dir(platform: &Platform) -> PathBuf {
    if let Some(path) = platform.env_value(&crate::a5_common::legacy_env("CODE_SESSIONS_DIR")) {
        return PathBuf::from(path);
    }
    state_base(platform).join("code").join("sessions")
}

fn list_sessions(dir: &Path) -> Vec<Value> {
    let mut sessions = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return sessions;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let Ok((value, _)) = read_json_file(&path, "code session") else {
            continue;
        };
        sessions.push(json!({
            "id": value.get("id").cloned().unwrap_or(Value::Null),
            "title": value.get("title").cloned().unwrap_or(Value::Null),
            "workspace": value.get("workspace").cloned().unwrap_or(Value::Null),
            "updated_at": value.get("updated_at").cloned().unwrap_or(Value::Null),
            "file": path.to_string_lossy(),
        }));
    }
    sessions
}

fn execute(
    platform: &Platform,
    args: CodeArgs,
    stdout: &mut impl std::io::Write,
    stderr: &mut impl std::io::Write,
) -> u8 {
    let command = args.command.unwrap_or(CodeCommand::Info);
    let output = match &command {
        CodeCommand::Sessions { output, .. } => output.unwrap_or(args.output),
        _ => args.output,
    };
    #[allow(clippy::redundant_closure_call)]
    let result = (|| -> CmdResult<String> {
        match command {
            CodeCommand::Run {
                prompt_file,
                policy,
                output: _,
            } => {
                let prompt = fs::read_to_string(&prompt_file).map_err(|error| {
                    CmdError::data(format!(
                        "could not read prompt file {}: {error}",
                        prompt_file.display()
                    ))
                })?;
                if prompt.trim().is_empty() {
                    return Err(CmdError::input("prompt file is empty"));
                }
                let (policy_value, _) = read_json_file(policy.as_path(), "policy file")?;
                let workspace = args.workspace.clone().unwrap_or_else(|| {
                    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
                });
                if !workspace.is_dir() {
                    return Err(CmdError::input(format!(
                        "workspace is not a directory: {}",
                        workspace.display()
                    )));
                }
                let created = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_nanos())
                    .unwrap_or(0);
                let id = format!(
                    "{:032x}",
                    (created ^ ((std::process::id() as u128) << 64)) & u128::from(u64::MAX)
                );
                let command = policy_value.get("command").and_then(Value::as_str);
                let mut stdout_text = String::new();
                let mut stderr_text = String::new();
                let mut exit_code = Some(0);
                let mut state = "completed";
                let mut command_ran = false;
                if let Some(command) = command {
                    command_ran = true;
                    let mut builder = if cfg!(windows) {
                        let mut builder = Command::new("cmd");
                        builder.args(["/C", command]);
                        builder
                    } else {
                        let mut builder = Command::new("sh");
                        builder.args(["-c", command]);
                        builder
                    };
                    let output = builder
                        .current_dir(&workspace)
                        .env(crate::a5_common::legacy_env("CODE_PROMPT"), &prompt)
                        .output()
                        .map_err(|error| {
                            CmdError::data(format!("could not run policy command: {error}"))
                        })?;
                    stdout_text = String::from_utf8_lossy(&output.stdout).into_owned();
                    stderr_text = String::from_utf8_lossy(&output.stderr).into_owned();
                    exit_code = output.status.code();
                    if !output.status.success() {
                        state = "failed";
                    }
                }
                let first_line = prompt.lines().next().unwrap_or("harness session");
                let title: String = first_line.chars().take(60).collect();
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_secs())
                    .unwrap_or(0);
                let session = json!({
                    "id": id,
                    "title": title,
                    "workspace": workspace.to_string_lossy(),
                    "prompt": prompt,
                    "policy": policy_value,
                    "state": state,
                    "command_ran": command_ran,
                    "exit_code": exit_code,
                    "stdout": stdout_text,
                    "stderr": stderr_text,
                    "created_at": now,
                    "updated_at": now,
                });
                let dir = sessions_dir(platform);
                fs::create_dir_all(&dir).map_err(|error| {
                    CmdError::data(format!(
                        "could not create sessions folder {}: {error}",
                        dir.display()
                    ))
                })?;
                let session_path = dir.join(format!("{id}.json"));
                let text = serde_json::to_string_pretty(&session).map_err(|error| {
                    CmdError::new(2, format!("could not encode session: {error}"))
                })?;
                fs::write(&session_path, format!("{text}\n")).map_err(|error| {
                    CmdError::data(format!(
                        "could not write session {}: {error}",
                        session_path.display()
                    ))
                })?;
                match output {
                    OutputFormat::Human => {
                        let mut human = String::new();
                        if !stdout_text.is_empty() {
                            human.push_str(stdout_text.trim_end());
                            human.push('\n');
                        }
                        if !stderr_text.is_empty() {
                            human.push_str(&format!("stderr: {}\n", stderr_text.trim_end()));
                        }
                        human.push_str(&format!(
                            "session {id} {} (local harness{})",
                            state,
                            if command_ran {
                                ""
                            } else {
                                "; no policy command"
                            }
                        ));
                        Ok(human)
                    }
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "code_run",
                        "session": session,
                        "session_path": session_path.to_string_lossy(),
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            CodeCommand::Info => {
                let dir = sessions_dir(platform);
                let value = json!({
                    "schema_version": 1,
                    "ok": true,
                    "kind": "code_info",
                    "harness_available": false,
                    "supported": ["info", "sessions list"],
                    "unsupported_live": ["run"],
                    "sessions_dir": dir.to_string_lossy(),
                    "workspace": args.workspace.as_ref().map(|p| p.to_string_lossy()),
                    "resume": args.resume,
                    "quiet": args.quiet,
                    "note": "the shared harness component and its runtime are not ported",
                });
                match output {
                    OutputFormat::Human => Ok(format!(
                        "shared harness: not available in this offline port\nsessions dir:  {}\nsupported:     info, sessions list",
                        dir.display()
                    )),
                    OutputFormat::Json => serde_json::to_string(&value)
                        .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
            CodeCommand::Sessions { .. } => {
                let dir = sessions_dir(platform);
                let sessions = list_sessions(&dir);
                let human = if sessions.is_empty() {
                    format!("No shared harness sessions in {}.", dir.display())
                } else {
                    sessions
                        .iter()
                        .map(|session| {
                            format!(
                                "{}  {}",
                                session["id"].as_str().unwrap_or(""),
                                session["title"].as_str().unwrap_or("")
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                match output {
                    OutputFormat::Human => Ok(human),
                    OutputFormat::Json => serde_json::to_string(&json!({
                        "schema_version": 1,
                        "ok": true,
                        "kind": "code_sessions",
                        "sessions_dir": dir.to_string_lossy(),
                        "sessions": sessions,
                    }))
                    .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}"))),
                }
            }
        }
    })();
    finish_ok(result, output, stdout, stderr)
}

pub fn run(args: CodeArgs) -> ExitCode {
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

    fn platform(home: &Path) -> Platform {
        Platform::new(false, home, EnvMap::new())
    }

    fn run_on(platform: &Platform, args: CodeArgs) -> (u8, String, String) {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = execute(platform, args, &mut out, &mut err);
        (
            code,
            String::from_utf8(out).unwrap(),
            String::from_utf8(err).unwrap(),
        )
    }

    #[test]
    fn info_reports_harness_unavailable() {
        let (code, out, _) = run_on(
            &platform(Path::new("/home/fixture")),
            CodeArgs {
                command: None,
                workspace: None,
                resume: None,
                quiet: false,
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "code_info");
        assert_eq!(value["harness_available"], false);
    }

    #[test]
    fn sessions_list_reads_saved_records() {
        let root = std::env::temp_dir().join(format!("bitinf-a6-code-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("sessions");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("s1.json"),
            serde_json::to_string(&json!({"id":"s1","title":"Demo session","workspace":"/tmp/ws"}))
                .unwrap(),
        )
        .unwrap();
        let mut platform = platform(&root);
        platform.env.insert(
            crate::a5_common::legacy_env("CODE_SESSIONS_DIR"),
            dir.to_string_lossy().into_owned(),
        );
        let (code, out, _) = run_on(
            &platform,
            CodeArgs {
                command: Some(CodeCommand::Sessions {
                    action: SessionsAction::List,
                    output: Some(OutputFormat::Json),
                }),
                workspace: None,
                resume: None,
                quiet: false,
                output: OutputFormat::Human,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["sessions"][0]["id"], "s1");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn run_executes_local_policy_command_and_records_session() {
        let root = std::env::temp_dir().join(format!("bitinf-p0-code-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let sessions = root.join("sessions");
        let workspace = root.join("ws");
        fs::create_dir_all(&workspace).unwrap();
        fs::write(root.join("prompt.txt"), "do the thing").unwrap();
        fs::write(workspace.join("harness.txt"), b"harness-ok").unwrap();
        let policy_command = if cfg!(windows) {
            "type harness.txt"
        } else {
            "cat harness.txt"
        };
        fs::write(
            root.join("policy.json"),
            serde_json::to_string(&json!({ "command": policy_command })).unwrap(),
        )
        .unwrap();
        let mut platform = platform(&root);
        platform.env.insert(
            crate::a5_common::legacy_env("CODE_SESSIONS_DIR"),
            sessions.to_string_lossy().into_owned(),
        );
        let (code, out, _) = run_on(
            &platform,
            CodeArgs {
                command: Some(CodeCommand::Run {
                    prompt_file: root.join("prompt.txt"),
                    policy: root.join("policy.json"),
                    output: "jsonl".into(),
                }),
                workspace: Some(workspace),
                resume: None,
                quiet: false,
                output: OutputFormat::Json,
            },
        );
        assert_eq!(code, 0, "{out}");
        let value: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(value["kind"], "code_run");
        assert_eq!(value["session"]["state"], "completed");
        assert_eq!(value["session"]["stdout"], "harness-ok");
        assert_eq!(value["session"]["command_ran"], true);
        let session_path = value["session_path"].as_str().unwrap();
        assert!(Path::new(session_path).is_file());
        let _ = fs::remove_dir_all(root);
    }
}
