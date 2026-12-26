//! `bitinf connect`: print or write the setup an app (harness) needs to talk
//! to a running BitInf/legacy server. Mirrors legacy's `launch connect`
//! harness-settings connector using the harness renderers shared with the TUI.
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use bitinf_tui::connect::{
    app_config_preview, connect_app, connect_app_count, expand_home, harness_config,
    harness_target, mask_config_text, run_harness_checks, write_harness_file, ConnectApp,
    ConnectInfo,
};
use clap::{Args, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{CmdError, SCHEMA_VERSION};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ConnectOutput {
    Human,
    Json,
}

#[derive(Debug, Args)]
#[command(
    after_help = "Examples:\n  bitinf connect\n  bitinf connect codex --url http://127.0.0.1:8080 --key sk-...\n  bitinf connect codex --write --yes --if-unchanged\n  bitinf connect claude-code --check --output json"
)]
pub struct ConnectArgs {
    /// opencode, codex, claude-code, cline, omp, pi, hermes, openclaw, deepseek-harness
    pub harness: Option<String>,
    /// Server address (default: running launch, else http://127.0.0.1:8080)
    #[arg(long)]
    pub url: Option<String>,
    /// API key shown in the generated setup
    #[arg(long)]
    pub key: Option<String>,
    /// Read the API key from this environment variable
    #[arg(long)]
    pub key_env: Option<String>,
    /// Model name the server reports
    #[arg(long)]
    pub model: Option<String>,
    /// Context size, e.g. 32768 or 32k
    #[arg(long)]
    pub context: Option<String>,
    /// Saved launch preset name (loads model/context when available)
    #[arg(long)]
    pub preset: Option<String>,
    /// Send one prompt and one tool-call check to the server
    #[arg(long)]
    pub check: bool,
    /// Write the harness file(s)
    #[arg(long)]
    pub write: bool,
    /// Preview what --write would do without changing files
    #[arg(long)]
    pub dry_run: bool,
    /// Leave a file that already matches untouched (no write, no backup)
    #[arg(long)]
    pub if_unchanged: bool,
    /// Do not ask before --write
    #[arg(long)]
    pub yes: bool,
    /// Print the real key instead of a masked one
    #[arg(long)]
    pub show_key: bool,
    #[arg(long, value_enum, default_value_t = ConnectOutput::Human)]
    pub output: ConnectOutput,
}

fn parse_context(text: &str) -> Result<u32, CmdError> {
    let raw = text.trim().to_ascii_lowercase();
    let (number, mult) = if let Some(rest) = raw.strip_suffix('k') {
        (rest, 1024u32)
    } else if let Some(rest) = raw.strip_suffix('m') {
        (rest, 1024u32 * 1024)
    } else {
        (raw.as_str(), 1u32)
    };
    number
        .parse::<u32>()
        .ok()
        .and_then(|n| n.checked_mul(mult))
        .filter(|n| *n > 0)
        .ok_or_else(|| CmdError::input(format!("invalid context size: {text}")))
}

fn find_app(name: &str) -> Result<&'static ConnectApp, CmdError> {
    let needle = name.trim().to_ascii_lowercase();
    for i in 0..connect_app_count() {
        let app = connect_app(i);
        if app.id.eq_ignore_ascii_case(&needle) || app.title.eq_ignore_ascii_case(&needle) {
            return Ok(app);
        }
    }
    Err(CmdError::input(format!(
        "unknown app '{name}' (choose from: {})",
        (0..connect_app_count())
            .map(|i| connect_app(i).id)
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

fn default_info(args: &ConnectArgs) -> Result<ConnectInfo, CmdError> {
    let mut info = ConnectInfo {
        url: args
            .url
            .clone()
            .unwrap_or_else(|| "http://127.0.0.1:8080".to_owned()),
        model: args.model.clone().or_else(|| Some("unknown".to_owned())),
        context: Some(match &args.context {
            Some(text) => parse_context(text)?,
            None => 32768,
        }),
        ..ConnectInfo::default()
    };
    if let Some(preset) = &args.preset {
        let base = std::env::var(crate::a5_common::legacy_env("HOME"))
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("."));
        let candidates = [
            std::env::var(crate::a5_common::legacy_env("PRESET_DIR"))
                .map(|d| PathBuf::from(d).join(format!("{preset}.json")))
                .unwrap_or_else(|_| base.join("presets").join(format!("{preset}.json"))),
            base.join("launch").join(format!("{preset}.json")),
        ];
        if let Some(path) = candidates.iter().find(|p| p.is_file()) {
            if let Ok(text) = fs::read_to_string(path) {
                if let Ok(value) = serde_json::from_str::<Value>(&text) {
                    if let Some(url) = value.get("url").and_then(Value::as_str) {
                        info.url = url.to_owned();
                    }
                    if let Some(model) = value.get("model").and_then(Value::as_str) {
                        info.model = Some(model.to_owned());
                    }
                    if let Some(context) = value.get("context").and_then(Value::as_u64) {
                        info.context = Some(context as u32);
                    }
                }
            }
        }
    }
    if let Some(name) = &args.key_env {
        let value = std::env::var(name)
            .map_err(|_| CmdError::input(format!("environment variable {name} is not set")))?;
        if value.is_empty() {
            return Err(CmdError::input(format!(
                "environment variable {name} is empty"
            )));
        }
        info.key = Some(value);
    } else if let Some(key) = &args.key {
        info.key = Some(key.clone());
    }
    info.urls = vec![info.url.clone()];
    Ok(info)
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

fn app_json(app: &ConnectApp, info: &ConnectInfo, show_key: bool) -> Value {
    let target = harness_target(info);
    let config = harness_config(info, app);
    let key = info.key.clone().unwrap_or_default();
    let files: Vec<Value> = config
        .files
        .iter()
        .map(|file| {
            let text = if show_key {
                file.text.clone()
            } else {
                mask_config_text(&file.text, &key)
            };
            json!({
                "path": file.path,
                "kind": file.kind,
                "merge": file.merge,
                "text": text,
            })
        })
        .collect();
    json!({
        "schema_version": SCHEMA_VERSION,
        "kind": "connect",
        "app": {"id": app.id, "title": app.title, "speaks": app.speaks, "tested": app.tested, "built_in": app.built_in},
        "target": {"url": target.base(), "model": target.model, "context": target.context, "input_limit": target.input_limit(), "output_cap": target.output_cap()},
        "files": files,
        "env": config.env.iter().map(|(k, v)| {
            let value = if show_key { v.clone() } else { mask_config_text(v, &key) };
            json!({"name": k, "value": value})
        }).collect::<Vec<_>>(),
        "limits": config.limits,
        "run": config.run,
        "install": config.install,
    })
}

fn execute(args: &ConnectArgs, stdout: &mut impl Write, stderr: &mut impl Write) -> u8 {
    let json_out = matches!(args.output, ConnectOutput::Json);
    let result: Result<(String, u8), CmdError> = (|| {
        let app = match &args.harness {
            Some(name) => find_app(name)?,
            None => {
                let mut apps = Vec::new();
                for i in 0..connect_app_count() {
                    let app = connect_app(i);
                    apps.push(json!({"id": app.id, "title": app.title, "speaks": app.speaks, "tested": app.tested, "built_in": app.built_in, "config_path": app.config_path}));
                }
                let text = if json_out {
                    serde_json::to_string_pretty(&json!({"schema_version": SCHEMA_VERSION, "kind": "connect_apps", "apps": apps})).unwrap()
                } else {
                    let mut lines = vec!["Connect: choose an app".to_owned()];
                    for i in 0..connect_app_count() {
                        let app = connect_app(i);
                        lines.push(format!("  {:<15} {:<10} {}", app.id, app.speaks, app.title));
                    }
                    lines.join("\n")
                };
                return Ok((text, 0));
            }
        };
        let info = default_info(args)?;
        let mut exit = 0u8;
        if args.check {
            let checks = run_harness_checks(app.id, &info);
            if json_out {
                let rows: Vec<Value> = checks
                    .iter()
                    .map(|c| json!({"name": c.name, "ok": c.ok, "detail": c.detail}))
                    .collect();
                let text = serde_json::to_string_pretty(&json!({"schema_version": SCHEMA_VERSION, "kind": "connect_check", "app": app.id, "checks": rows, "ok": checks.iter().all(|c| c.ok)})).unwrap();
                if !checks.iter().all(|c| c.ok) {
                    exit = 1;
                }
                return Ok((text, exit));
            }
            let mut lines = Vec::new();
            for c in &checks {
                lines.push(format!(
                    "{}  {} — {}",
                    if c.ok { "PASS" } else { "FAIL" },
                    c.name,
                    c.detail
                ));
            }
            if !checks.iter().all(|c| c.ok) {
                exit = 1;
            }
            return Ok((lines.join("\n"), exit));
        }
        if args.write {
            if !args.dry_run && !args.yes {
                return Err(CmdError::input(
                    "connect --write asks before writing; add --yes or use --dry-run",
                ));
            }
            let home = home_dir();
            let config = harness_config(&info, app);
            let mut outcomes = Vec::new();
            for file in &config.files {
                let expanded = expand_home(&file.path, &home);
                if args.dry_run {
                    let existing = fs::read_to_string(&expanded).ok();
                    let normalized = if file.text.ends_with('\n') {
                        file.text.clone()
                    } else {
                        format!("{}\n", file.text)
                    };
                    let action =
                        if args.if_unchanged && existing.as_deref() == Some(normalized.as_str()) {
                            "unchanged"
                        } else if existing.is_some() {
                            "would-backup-and-write"
                        } else {
                            "would-write"
                        };
                    outcomes
                        .push(json!({"path": expanded.display().to_string(), "action": action}));
                } else {
                    let outcome = write_harness_file(file, &home, true, args.if_unchanged)
                        .map_err(|e| CmdError::new(6, e))?;
                    outcomes.push(json!({"path": outcome.path.display().to_string(), "action": outcome.action, "backup": outcome.backup.map(|p| p.display().to_string())}));
                }
            }
            let text = if json_out {
                serde_json::to_string_pretty(&json!({"schema_version": SCHEMA_VERSION, "kind": "connect_write", "app": app.id, "dry_run": args.dry_run, "outcomes": outcomes})).unwrap()
            } else if args.dry_run {
                let mut lines = vec![format!("Dry run: {} — nothing written", app.id)];
                for row in &outcomes {
                    lines.push(format!(
                        "  {}  {}",
                        row["action"].as_str().unwrap_or(""),
                        row["path"].as_str().unwrap_or("")
                    ));
                }
                lines.join("\n")
            } else {
                let mut lines = vec![format!("Wrote setup for {}:", app.id)];
                for row in &outcomes {
                    lines.push(format!(
                        "  {}  {}",
                        row["action"].as_str().unwrap_or(""),
                        row["path"].as_str().unwrap_or("")
                    ));
                }
                lines.join("\n")
            };
            return Ok((text, exit));
        }
        let text = if json_out {
            serde_json::to_string_pretty(&app_json(app, &info, args.show_key)).unwrap()
        } else {
            app_config_preview(&info, app, args.show_key).join("\n")
        };
        Ok((text, exit))
    })();
    match result {
        Ok((text, code)) => {
            let _ = writeln!(stdout, "{text}");
            code
        }
        Err(error) => {
            if json_out {
                let _ = writeln!(
                    stdout,
                    "{}",
                    json!({"schema_version": SCHEMA_VERSION, "ok": false, "error": {"code": error.code, "message": error.message}})
                );
            } else {
                let _ = writeln!(stderr, "bitinf: {}", error.message);
            }
            error.code
        }
    }
}

pub fn run(args: ConnectArgs) -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    ExitCode::from(execute(&args, &mut out, &mut err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        args: ConnectArgs,
    }

    #[test]
    fn parses_connect_flags_and_context_sizes() {
        let cli = Cli::try_parse_from([
            "connect",
            "codex",
            "--url",
            "http://127.0.0.1:9",
            "--context",
            "32k",
            "--output",
            "json",
            "--if-unchanged",
            "--dry-run",
            "--write",
        ])
        .unwrap();
        assert_eq!(cli.args.harness.as_deref(), Some("codex"));
        let info = default_info(&cli.args).unwrap();
        assert_eq!(info.context, Some(32768));
        assert_eq!(info.url, "http://127.0.0.1:9");
        assert_eq!(parse_context("64k").unwrap(), 65536);
        assert!(parse_context("0").is_err());
    }

    #[test]
    fn lists_apps_and_renders_json_without_leaking_key() {
        let mut out = Vec::new();
        let mut err = Vec::new();
        let mut args = Cli::try_parse_from(["connect"]).unwrap().args;
        args.output = ConnectOutput::Json;
        assert_eq!(execute(&args, &mut out, &mut err), 0);
        let value: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(value["kind"], "connect_apps");
        assert!(value["apps"].as_array().unwrap().len() >= 9);
        let mut args = Cli::try_parse_from([
            "connect",
            "codex",
            "--key",
            "sk-secret-value-123456",
            "--output",
            "json",
        ])
        .unwrap()
        .args;
        args.output = ConnectOutput::Json;
        out.clear();
        assert_eq!(execute(&args, &mut out, &mut err), 0);
        let text = String::from_utf8_lossy(&out);
        assert!(text.contains("connect"));
        assert!(!text.contains("sk-secret-value-123456"));
        args.show_key = true;
        out.clear();
        execute(&args, &mut out, &mut err);
        assert!(String::from_utf8_lossy(&out).contains("sk-secret-value-123456"));
    }
    #[test]
    fn dry_run_write_previews_without_changing_files() {
        let mut args = Cli::try_parse_from([
            "connect",
            "codex",
            "--url",
            "http://127.0.0.1:8080",
            "--key",
            "sk-secret-value-123456",
            "--write",
            "--dry-run",
            "--yes",
            "--if-unchanged",
            "--output",
            "json",
        ])
        .unwrap()
        .args;
        args.output = ConnectOutput::Json;
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(execute(&args, &mut out, &mut err), 0);
        let value: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(value["kind"], "connect_write");
        assert_eq!(value["dry_run"], true);
        assert_eq!(value["app"], "codex");
        let outcomes = value["outcomes"].as_array().unwrap();
        assert!(!outcomes.is_empty());
        for row in outcomes {
            let action = row["action"].as_str().unwrap();
            assert!(matches!(
                action,
                "would-write" | "would-backup-and-write" | "unchanged"
            ));
        }
        let text = String::from_utf8_lossy(&out);
        assert!(!text.contains("sk-secret-value-123456"));
    }
}
