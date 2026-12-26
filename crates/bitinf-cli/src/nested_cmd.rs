//! Nested command parity for the commands whose top-level entry is owned by an
//! existing `*_cmd.rs` module.
//!
//! legacy `4f07a6b18` exposes these nested subcommands in `legacy_cli/cli.py`,
//! `legacy_cli/monitor_commands.py`, `legacy_cli/downloads_cmd.py`,
//! `legacy_cli/update_cmd.py`, `legacy_control/profiles.py`,
//! `legacy_control/connections.py`, `legacy_control/components.py`,
//! `legacy_control/calibration.py` and `legacy_control/download_service.py`.
//! BitInf keeps the existing top-level parsers untouched and intercepts the
//! previously missing nested names here (and the `<command> --help` request so
//! the command list is complete). Implemented actions call the ported local
//! control crate; live/engine actions that are not ported return a typed error
//! and change nothing.
//!
//! Reference baseline: legacy `4f07a6b18`.

use std::collections::BTreeSet;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::net::ToSocketAddrs;
use std::path::{Path, PathBuf};
use std::process::{Command as ProcessCommand, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_control::config::RunConfig;
use bitinf_control::discovery::{self, Platform};
use bitinf_control::download::atomic_write_text;
use bitinf_control::download::FileSpec;
use bitinf_control::download_queue::{
    DownloadQueue, DownloadQueueConfig, DownloadSnapshot, QueueStatus,
};
use bitinf_control::downloader::{DownloadConfig, DownloadRequest, Downloader};
use bitinf_control::feed_fetch::{fetch_feed, FetchOptions};
use bitinf_control::feed_verify::Ed25519FeedVerifier;
use bitinf_control::inspect::inspect_path;
use bitinf_control::inspect_extra::{
    resolve_engine_reference, scan_component_packages, verify_component_package,
    EngineResolutionContext, PackageVerifyMode, BITINF_ENGINE_COMPONENT_ID,
};
use bitinf_control::installer::{
    install, HistoryEntry, InstallContext, InstallPlan, InstalledVersion, InstallerState,
};
use bitinf_control::model_scan::{self, ScanOptions, VerifyMode};
use clap::{Args, Parser, ValueEnum};
use serde_json::{json, Map, Value};

use crate::a5_common::{
    connection_dir, finish, finish_ok, format_hardware, inspection_json, json_compact, json_pretty,
    load_saved_profile, platform_key, profile_dir, reconcile_engine_inspection,
    resolve_profile_or_config, validate_name, validate_overrides, validate_profile_value, CmdError,
    CmdResult, OutputFormat, ProfileFields, ProfileRecord, ResolvedConfig, MAX_JSON_BYTES,
    SCHEMA_VERSION,
};
use crate::engine_cmd::resolution_value;

// ---------------------------------------------------------------------------
// Entry interception
// ---------------------------------------------------------------------------

fn print_help(top: &str) {
    let (about, commands): (&str, &[(&str, &str)]) = match top {
        "components" => (
            "read-only installed component inventory and engine packages",
            &[
                ("verify", "check required files for an installed profile"),
                (
                    "plan",
                    "read a component manifest and say whether it may be used here",
                ),
                (
                    "backends",
                    "the OS and backend combinations that are committed to",
                ),
                (
                    "engine",
                    "which engine package in the local component folder this PC would start",
                ),
                (
                    "update",
                    "download and install the engine for this PC from the signed feed",
                ),
                (
                    "rollback",
                    "return to the previous engine version the last update kept",
                ),
                ("engines", "list the engines installed on this computer"),
                (
                    "use",
                    "switch to an installed engine (nothing is downloaded)",
                ),
                (
                    "remove",
                    "delete an installed engine (never the one in use)",
                ),
                (
                    "install-file",
                    "install an engine package you downloaded yourself",
                ),
                ("add-build", "use an engine you built on this computer"),
            ],
        ),
        "models" => (
            "inspect setup-written local model run configs",
            &[
                ("list", "list local installed-model config candidates"),
                (
                    "inspect",
                    "inspect a local model run config and its components",
                ),
                ("explain", "show where launch looks for a model's files"),
                (
                    "import",
                    "preview an existing GGUF file set without adopting it",
                ),
                (
                    "remove",
                    "remove one of your own builds from the local list",
                ),
                ("reset", "put one model back to the current defaults"),
                ("move", "move the model files to another folder"),
                (
                    "update",
                    "update an installed Qwen4-35B-A3B Compact or Balanced",
                ),
                (
                    "move-to-main",
                    "move an installed Qwen4-35B-A3B to the main engine",
                ),
                ("catalog", "list model entries from local feeds/cache"),
                ("pin", "pin a model entry from a local feed"),
                ("unpin", "remove a model pin"),
            ],
        ),
        "profile" => (
            "edit saved serving overrides outside setup's run config",
            &[
                (
                    "create",
                    "save a named profile from an installed run config",
                ),
                ("list", "list saved profiles"),
                ("show", "show a profile and optional effective settings"),
                ("validate", "check the profile and referenced run config"),
                ("set", "set typed serving overrides, e.g. parallel=8"),
                (
                    "use-config",
                    "point a saved profile at another run config file",
                ),
                ("edit", "edit a temporary JSON copy in VISUAL or EDITOR"),
                ("history", "list saved profile revisions"),
                ("rollback", "restore a saved profile revision"),
            ],
        ),
        "runtime" => (
            "manage an owned local server instance",
            &[
                ("start", "start a saved profile as a background service"),
                ("status", "inspect an owned local instance"),
                ("verify", "recheck the owned API and one-token generation"),
                ("stop", "drain and stop an owned local instance"),
                ("cleanup", "end servers and engines whose owner is gone"),
                ("restart", "drain and rerun an owned saved profile"),
            ],
        ),
        "connection" => (
            "save monitor endpoints without storing credential values",
            &[
                ("create", "save a named server endpoint"),
                ("show", "show a saved connection without its credential"),
                ("list", "list saved connections"),
                ("set", "edit one URL, prefix or credential reference"),
            ],
        ),
        "downloads" => (
            "the background downloads: list, add, pause, resume, cancel",
            &[
                ("list", "every download with progress, speed and time left"),
                ("add", "download what a scan says is missing"),
                ("pause", "pause one download"),
                ("resume", "resume one download"),
                ("cancel", "cancel one download"),
                ("clear", "take finished downloads off the list"),
                (
                    "worker",
                    "run queued downloads from the saved queue in this process",
                ),
            ],
        ),
        "engine" => (
            "engine tuning and component actions",
            &[("calibrate", "measure, review and apply engine tuning")],
        ),
        _ => ("", &[]),
    };
    println!("{about}\n");
    println!("Usage: bitinf {top} <COMMAND>\n");
    println!("Commands:");
    let width = commands
        .iter()
        .map(|(name, _)| name.len())
        .max()
        .unwrap_or(0);
    for (name, help) in commands {
        println!("  {name:<width$}  {help}");
    }
    println!("\nOptions:\n  -h, --help  Print help");
}

fn dispatch_new(top: &str, sub: &str, rest: &[String]) -> Option<ExitCode> {
    macro_rules! run {
        ($ty:ty, $name:expr, $func:expr) => {{
            let parsed: $ty = match parse_or_exit::<$ty>($name, rest) {
                Ok(value) => value,
                Err(code) => return Some(code),
            };
            Some(($func as fn($ty) -> ExitCode)(parsed))
        }};
    }
    match (top, sub) {
        ("components", "verify") => run!(
            ComponentsVerifyArgs,
            "bitinf components verify",
            components_verify
        ),
        ("components", "plan") => run!(
            ComponentsPlanArgs,
            "bitinf components plan",
            components_plan
        ),
        ("components", "backends") => {
            run!(
                SimpleArgs,
                "bitinf components backends",
                components_backends
            )
        }
        ("components", "engine") => run!(
            ComponentsEngineArgs,
            "bitinf components engine",
            components_engine
        ),
        ("components", "engines") => run!(
            ComponentsEnginesArgs,
            "bitinf components engines",
            components_engines
        ),
        ("components", "update") => run!(
            ComponentsUpdateArgs,
            "bitinf components update",
            components_update
        ),
        ("components", "rollback") => run!(
            ComponentsUpdateArgs,
            "bitinf components rollback",
            components_rollback
        ),
        ("components", "use") => run!(ComponentsUseArgs, "bitinf components use", components_use),
        ("components", "remove") => run!(
            ComponentsUseArgs,
            "bitinf components remove",
            components_remove
        ),
        ("components", "install-file") => {
            run!(ComponentsFileArgs, "bitinf components install-file", |a| {
                components_install_staged("install-file", a)
            })
        }
        ("components", "add-build") => {
            run!(ComponentsFileArgs, "bitinf components add-build", |a| {
                components_install_staged("add-build", a)
            })
        }
        ("models", "catalog") => run!(ModelsCatalogArgs, "bitinf models catalog", models_catalog),
        ("models", "pin") => run!(ModelsPinArgs, "bitinf models pin", models_pin),
        ("models", "unpin") => run!(ModelsUnpinArgs, "bitinf models unpin", models_unpin),
        ("models", "explain") => run!(ModelsExplainArgs, "bitinf models explain", models_explain),
        ("models", "import") => run!(ModelsImportArgs, "bitinf models import", models_import),
        ("models", "remove") => run!(ModelsRemoveArgs, "bitinf models remove", models_remove),
        ("models", "reset") => run!(ModelsRemoveArgs, "bitinf models reset", models_reset),
        ("models", "move") => run!(ModelsMoveArgs, "bitinf models move", models_move),
        ("models", "update") => run!(ModelsUpdateArgs, "bitinf models update", |a| {
            models_update_or_move(a, false)
        }),
        ("models", "move-to-main") => run!(ModelsUpdateArgs, "bitinf models move-to-main", |a| {
            models_update_or_move(a, true)
        }),
        ("profile", "create") => run!(ProfileCreateArgs, "bitinf profile create", profile_create),
        ("profile", "list") => run!(SimpleArgs, "bitinf profile list", profile_list),
        ("profile", "set") => run!(ProfileSetArgs, "bitinf profile set", profile_set),
        ("profile", "use-config") => run!(
            ProfileUseConfigArgs,
            "bitinf profile use-config",
            profile_use_config
        ),
        ("profile", "edit") => run!(ProfileNameArgs, "bitinf profile edit", profile_edit),
        ("profile", "history") => run!(ProfileNameArgs, "bitinf profile history", profile_history),
        ("profile", "rollback") => run!(
            ProfileRollbackArgs,
            "bitinf profile rollback",
            profile_rollback
        ),
        ("runtime", "start") => run!(RuntimeStartArgs, "bitinf runtime start", runtime_start),
        ("runtime", "monitor") => run!(
            RuntimeMonitorArgs,
            "bitinf runtime monitor",
            runtime_monitor
        ),
        ("runtime", "status") => run!(RuntimeProfileArgs, "bitinf runtime status", runtime_status),
        ("runtime", "verify") => run!(RuntimeVerifyArgs, "bitinf runtime verify", runtime_verify),
        ("runtime", "stop") => run!(RuntimeStopArgs, "bitinf runtime stop", runtime_stop),
        ("runtime", "cleanup") => run!(
            RuntimeCleanupArgs,
            "bitinf runtime cleanup",
            runtime_cleanup
        ),
        ("runtime", "restart") => run!(
            RuntimeRestartArgs,
            "bitinf runtime restart",
            runtime_restart
        ),
        ("connection", "set") => run!(ConnectionSetArgs, "bitinf connection set", connection_set),
        ("downloads", "worker") => run!(
            DownloadsWorkerArgs,
            "bitinf downloads worker",
            downloads_worker
        ),
        ("engine", "calibrate") => run!(
            EngineCalibrateArgs,
            "bitinf engine calibrate",
            engine_calibrate
        ),
        _ => None,
    }
}

fn parse_or_exit<T: Parser>(name: &str, rest: &[String]) -> Result<T, ExitCode> {
    let mut argv = Vec::with_capacity(rest.len() + 1);
    argv.push(name.to_string());
    argv.extend(rest.iter().cloned());
    match T::try_parse_from(argv) {
        Ok(value) => Ok(value),
        Err(error) => {
            let code = error.exit_code();
            let _ = error.print();
            Err(ExitCode::from(u8::try_from(code).unwrap_or(2)))
        }
    }
}

/// Intercept the missing nested commands and nested help. Returns `None` for
/// every invocation the existing top-level parsers already handle.
pub fn intercept(args: &[String]) -> Option<ExitCode> {
    if args.len() < 2 {
        return None;
    }
    let top = args[1].as_str();
    if !matches!(
        top,
        "components" | "models" | "profile" | "runtime" | "connection" | "downloads" | "engine"
    ) {
        return None;
    }
    let second = args.get(2).map(String::as_str)?;
    if second == "--help" || second == "-h" {
        print_help(top);
        return Some(ExitCode::SUCCESS);
    }
    dispatch_new(top, second, &args[3..])
}

// ---------------------------------------------------------------------------
// Output helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Args)]
struct OutArgs {
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
    /// Alias for --output json
    #[arg(long)]
    json: bool,
    /// Suppress human informational output
    #[arg(long)]
    quiet: bool,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf", disable_version_flag = true, about = "Nested command")]
struct SimpleArgs {
    #[command(flatten)]
    output: OutArgs,
}

impl OutArgs {
    fn format(&self) -> OutputFormat {
        if self.json {
            OutputFormat::Json
        } else {
            self.output
        }
    }
}

fn emit(result: CmdResult<(String, u8)>, output: OutputFormat) -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    ExitCode::from(finish(result, output, &mut out, &mut err))
}

fn emit_ok(result: CmdResult<String>, output: OutputFormat) -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    ExitCode::from(finish_ok(result, output, &mut out, &mut err))
}

fn host_platform() -> String {
    platform_key()
        .map(str::to_string)
        .unwrap_or_else(|| format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH))
}

fn parse_output(output: OutputFormat, value: Value, human: String) -> CmdResult<String> {
    match output {
        OutputFormat::Human => Ok(human),
        OutputFormat::Json => json_compact(&value),
    }
}

// ---------------------------------------------------------------------------
// components
// ---------------------------------------------------------------------------

#[derive(Debug, Parser)]
#[command(
    name = "bitinf components verify",
    about = "Check required files for an installed profile",
    disable_version_flag = true
)]
struct ComponentsVerifyArgs {
    /// Saved profile name or explicit run-config JSON path
    #[arg(long, value_name = "REF", required = true)]
    profile: String,
    /// Query host GPUs and compare selected device indices
    #[arg(long)]
    live: bool,
    #[command(flatten)]
    output: OutArgs,
}

fn resolve_engine_for(resolved: &ResolvedConfig, components: &Path) -> CmdResult<(Value, bool)> {
    let value = resolved.run.to_value();
    let Some(cfg) = value.as_object() else {
        return Err(CmdError::data("run config must be a JSON object"));
    };
    let Some(raw) = cfg.get("exe").and_then(Value::as_str) else {
        return Err(CmdError::data("run config has no string exe"));
    };
    let mut context = EngineResolutionContext::new(components);
    context.platform = platform_key().map(str::to_string);
    context.backend = cfg
        .get("backend")
        .and_then(Value::as_str)
        .map(str::to_string);
    context.verification = PackageVerifyMode::Quick;
    let lookup = resolve_engine_reference(raw, cfg, &context);
    Ok(resolution_value(raw, &lookup))
}

fn components_verify(args: ComponentsVerifyArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<(String, u8)> {
        let resolved = resolve_profile_or_config(&platform, &args.profile)?;
        let mut inspection = inspect_path(&resolved.source_config);
        let components = discovery::expand_tilde(&discovery::components_dir(&platform), &platform);
        let (engine, engine_ok) = resolve_engine_for(&resolved, &components)?;
        if let Some(raw) = engine["raw"].as_str() {
            reconcile_engine_inspection(&mut inspection, raw, engine_ok);
        }
        let hardware = if args.live {
            Some(bitinf_control::probe::probe_hardware())
        } else {
            None
        };
        let ok = inspection.ok
            && inspection.component_status != bitinf_control::models::ComponentStatus::Invalid
            && engine_ok;
        let report = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": ok,
            "profile": resolved.profile_id,
            "profile_revision": resolved.profile_revision,
            "source_config": resolved.source_config.to_string_lossy(),
            "model": inspection_json(&inspection),
            "engine": engine,
            "components": inspection.components,
            "issues": inspection.issues,
            "live_gpu_probe": hardware.as_ref().map(|h| serde_json::to_value(h).unwrap_or(Value::Null)),
            "unsupported_live": ["engine execution", "model load", "signature verification"],
        });
        let envelope = json!({"schema_version": SCHEMA_VERSION, "ok": ok, "report": report});
        let mut human = vec![
            format!(
                "Profile: {}",
                resolved
                    .profile_id
                    .clone()
                    .unwrap_or_else(|| "(explicit run config)".to_string())
            ),
            format!("Config: {}", resolved.source_config.display()),
            format!(
                "Status: {}; components: {}, issues: {}",
                inspection.component_status.as_str(),
                inspection.components.len(),
                inspection.issues.len()
            ),
            format!(
                "Engine: {} ({})",
                engine["raw"].as_str().unwrap_or(""),
                engine["status"].as_str().unwrap_or("unknown")
            ),
        ];
        for component in &inspection.components {
            human.push(format!(
                "  {:<16}  {}  {}",
                component.status.as_str(),
                component.name,
                component.kind
            ));
        }
        for issue in &inspection.issues {
            human.push(format!(
                "  {}  {}  {}  {}",
                issue.severity, issue.code, issue.component, issue.message
            ));
        }
        if let Some(hardware) = &hardware {
            human.push("Live hardware:".to_string());
            human.push(format_hardware(hardware));
        }
        let text = parse_output(output, envelope, human.join("\n"))?;
        Ok((text, if ok { 0 } else { 5 }))
    })();
    emit(result, output)
}

#[derive(Debug, Parser)]
#[command(
    name = "bitinf components plan",
    about = "Read a component manifest and say whether it may be used here",
    disable_version_flag = true
)]
struct ComponentsPlanArgs {
    /// Path to the component manifest (JSON)
    manifest: PathBuf,
    /// The backend family to check the component against
    #[arg(long)]
    backend: Option<String>,
    /// Override the platform key (for checking another machine's manifest)
    #[arg(long)]
    target: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

const COMPONENT_KINDS: [&str; 6] = [
    "application",
    "runtime",
    "agent-runtime",
    "tuning",
    "engine",
    "prepared-data",
];

const BACKEND_MATRIX: [(&str, &[&str]); 5] = [
    (
        "cpu",
        &[
            "macos-arm64",
            "macos-x86_64",
            "windows-x86_64",
            "linux-x86_64",
        ],
    ),
    ("cuda", &["windows-x86_64", "linux-x86_64", "linux-aarch64"]),
    ("hip", &["windows-x86_64", "linux-x86_64"]),
    ("metal", &["macos-arm64"]),
    ("sycl", &["linux-x86_64", "windows-x86_64"]),
];

fn backend_supported(backend: &str, target: &str) -> Result<(), String> {
    let Some((_, platforms)) = BACKEND_MATRIX.iter().find(|(name, _)| *name == backend) else {
        return Err(format!("unknown backend family {backend:?}"));
    };
    if platforms.contains(&target) {
        Ok(())
    } else {
        Err(format!(
            "{backend} is not a supported combination on {target}; it is supported on {}. Unsupported combinations are not attempted.",
            platforms.join(", ")
        ))
    }
}

fn manifest_error(message: impl Into<String>) -> CmdError {
    CmdError::new(6, message)
}

fn components_plan(args: ComponentsPlanArgs) -> ExitCode {
    let output = args.output.format();
    let result = (|| -> CmdResult<(String, u8)> {
        if !args.manifest.exists() {
            return Err(CmdError::input(format!(
                "no component manifest at {}",
                args.manifest.display()
            )));
        }
        let text = fs::read_to_string(&args.manifest).map_err(|error| {
            manifest_error(format!(
                "could not read component manifest {}: {error}",
                args.manifest.display()
            ))
        })?;
        let data: Value = serde_json::from_str(&text).map_err(|error| {
            manifest_error(format!("the component manifest is not valid JSON: {error}"))
        })?;
        let Some(object) = data.as_object() else {
            return Err(manifest_error(
                "the component manifest must be a JSON object",
            ));
        };
        if object.get("schema_version").and_then(Value::as_i64) != Some(1)
            || !object.get("schema_version").is_some_and(Value::is_i64)
        {
            return Err(manifest_error(format!(
                "unsupported manifest schema_version {}; expected 1",
                object.get("schema_version").cloned().unwrap_or(Value::Null)
            )));
        }
        let id = object.get("id").and_then(Value::as_str).unwrap_or("");
        let version = object.get("version").and_then(Value::as_str).unwrap_or("");
        let kind = object.get("kind").and_then(Value::as_str).unwrap_or("");
        let artifacts_value = object.get("artifacts");
        for (name, present) in [
            ("id", !id.is_empty()),
            ("version", !version.is_empty()),
            ("kind", !kind.is_empty()),
            (
                "artifacts",
                artifacts_value
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty()),
            ),
        ] {
            if !present {
                return Err(manifest_error(format!(
                    "the component manifest has no {name:?}"
                )));
            }
        }
        if !COMPONENT_KINDS.contains(&kind) {
            return Err(manifest_error(format!(
                "unknown component kind {kind:?}; expected one of {}",
                COMPONENT_KINDS.join(", ")
            )));
        }
        let id_ok = !id.is_empty()
            && id.len() <= 64
            && (id.as_bytes()[0].is_ascii_lowercase() || id.as_bytes()[0].is_ascii_digit())
            && id.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
            });
        if !id_ok {
            return Err(manifest_error(format!(
                "the component id {id:?} is not a plain lowercase name"
            )));
        }
        let platforms: Vec<String> = match object.get("platforms") {
            None => {
                return Err(manifest_error(
                    "the component manifest does not say which platforms it supports",
                ))
            }
            Some(Value::Array(items)) if !items.is_empty() => {
                let mut out = Vec::new();
                for item in items {
                    let Some(text) = item.as_str() else {
                        return Err(manifest_error(
                            "the component's platforms must be a non-empty list",
                        ));
                    };
                    out.push(text.to_string());
                }
                out
            }
            Some(_) => {
                return Err(manifest_error(
                    "the component's platforms must be a non-empty list",
                ))
            }
        };
        let mut artifacts = Vec::new();
        let mut total_bytes: u64 = 0;
        for raw in artifacts_value
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(item) = raw.as_object() else {
                return Err(manifest_error("every artifact must be a JSON object"));
            };
            let name = item.get("name").and_then(Value::as_str).unwrap_or("");
            let sha = item
                .get("sha256")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            let bytes = item.get("bytes").and_then(Value::as_u64);
            if name.is_empty() || sha.is_empty() || bytes.is_none() {
                return Err(manifest_error(format!(
                    "an artifact is missing name, sha256 or bytes: {name:?}"
                )));
            }
            if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(manifest_error(format!(
                    "an artifact's sha256 is not a 64-character hex digest: {:?}",
                    item.get("sha256").cloned().unwrap_or(Value::Null)
                )));
            }
            let size = bytes.unwrap_or(0);
            if size == 0 {
                return Err(manifest_error(
                    "an artifact declares 0 bytes, which cannot be a real file",
                ));
            }
            if name.contains('/') || name.contains('\\') || name == "." || name == ".." {
                return Err(manifest_error(format!(
                    "an artifact name is a path, which is not allowed: {name:?}"
                )));
            }
            total_bytes = total_bytes.saturating_add(size);
            artifacts.push(json!({
                "name": name,
                "bytes": size,
                "sha256": sha,
                "format": item.get("format").and_then(Value::as_str).unwrap_or("tar.gz"),
            }));
        }
        artifacts.sort_by(|a, b| {
            a["name"]
                .as_str()
                .unwrap_or("")
                .cmp(b["name"].as_str().unwrap_or(""))
        });
        let joined = artifacts
            .iter()
            .map(|a| {
                format!(
                    "{}:{}",
                    a["name"].as_str().unwrap_or(""),
                    a["sha256"].as_str().unwrap_or("")
                )
            })
            .collect::<Vec<_>>()
            .join("|");
        let cache_key =
            bitinf_control::feed_fetch::sha256_hex(format!("{id}@{version}|{joined}").as_bytes());
        let backend = object
            .get("backend")
            .and_then(Value::as_str)
            .map(str::to_string);
        let target = args.target.clone().unwrap_or_else(host_platform);
        let mut reasons = Vec::new();
        if !platforms.contains(&target) {
            reasons.push(format!(
                "{id} {version} supports {}, not {target}",
                platforms.join(", ")
            ));
        }
        if let Some(component_backend) = &backend {
            if let Some(wanted) = &args.backend {
                if component_backend != wanted {
                    reasons.push(format!(
                        "{id} is built for the {component_backend} backend, not {wanted}"
                    ));
                }
            }
            if let Err(reason) = backend_supported(component_backend, &target) {
                reasons.push(reason);
            }
        }
        let requires: Vec<String> = object
            .get("requires")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let entrypoint = object.get("entrypoint").cloned().unwrap_or(Value::Null);
        let usable = reasons.is_empty();
        let payload = json!({
            "id": id,
            "version": version,
            "kind": kind,
            "backend": backend,
            "target": target,
            "platforms": platforms,
            "cache_key": cache_key,
            "usable": usable,
            "reasons": reasons,
            "artifacts": artifacts,
            "total_bytes": total_bytes,
            "requires": requires,
            "entrypoint": entrypoint,
        });
        let mut envelope = Map::new();
        envelope.insert("schema_version".into(), json!(SCHEMA_VERSION));
        envelope.insert("ok".into(), json!(true));
        if let Value::Object(payload_map) = payload {
            envelope.extend(payload_map);
        }
        let sorted_artifacts = envelope
            .get("artifacts")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut human = vec![
            format!(
                "{id} {version}  ({kind}{})",
                backend
                    .as_ref()
                    .map(|b| format!(", {b}"))
                    .unwrap_or_default()
            ),
            format!("  platforms  {}", platforms.join(", ")),
            format!("  target     {}", envelope["target"].as_str().unwrap_or("")),
            format!(
                "  payload    {:.1} MiB in {} artifact(s)",
                total_bytes as f64 / (1024.0 * 1024.0),
                sorted_artifacts.len()
            ),
            format!(
                "  cache key  {} (the bytes, not the version label)",
                cache_key.chars().take(16).collect::<String>()
            ),
            format!("  usable     {}", if usable { "yes" } else { "NO" }),
        ];
        for reason in &reasons {
            human.push(format!("    - {reason}"));
        }
        if !requires.is_empty() {
            human.push(format!("  requires   {}", requires.join(", ")));
        }
        human.push("  nothing was downloaded, unpacked or changed".to_string());
        let text = parse_output(output, Value::Object(envelope), human.join("\n"))?;
        Ok((text, 0))
    })();
    emit(result, output)
}

fn components_backends(args: SimpleArgs) -> ExitCode {
    let output = args.output.format();
    let here = host_platform();
    let rows: Vec<Value> = BACKEND_MATRIX
        .iter()
        .map(|(backend, platforms)| {
            json!({
                "backend": backend,
                "platforms": platforms,
                "here": platforms.contains(&here.as_str()),
            })
        })
        .collect();
    let envelope = json!({
        "schema_version": SCHEMA_VERSION,
        "ok": true,
        "host": here,
        "matrix": rows,
    });
    let mut human = vec![format!("this machine is {here}"), String::new()];
    for (backend, platforms) in BACKEND_MATRIX {
        let mark = if platforms.contains(&here.as_str()) {
            "supported here"
        } else {
            "not supported here"
        };
        human.push(format!(
            "  {backend:<6} {:<45} {mark}",
            platforms.join(", ")
        ));
    }
    human.push(String::new());
    human.push(
        "  Unsupported combinations are not attempted. A combination that is listed but has not"
            .to_string(),
    );
    human.push(
        "  been qualified on real hardware is prepared, not claimed: see packaging/README.md."
            .to_string(),
    );
    let result = parse_output(output, envelope, human.join("\n")).map(|text| (text, 0));
    emit(result, output)
}

#[derive(Debug, Parser)]
#[command(
    name = "bitinf components engine",
    about = "Which engine package in the local component folder this PC would start",
    disable_version_flag = true
)]
struct ComponentsEngineArgs {
    /// Ask for one backend family instead of detecting it
    #[arg(long)]
    backend: Option<String>,
    /// The component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    /// Hash every file, not only the entrypoint
    #[arg(long)]
    full: bool,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(
    name = "bitinf components engines",
    about = "List the engine packages installed in the local component folder",
    disable_version_flag = true
)]
struct ComponentsEnginesArgs {
    /// Feed or component folder flags accepted for legacy grammar parity
    #[arg(long)]
    feed: Option<String>,
    /// Remove installed versions other than active/previous/pinned
    #[arg(long)]
    prune: bool,
    /// Component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    #[arg(long)]
    backend: Option<String>,
    #[arg(long)]
    wait: Option<f64>,
    #[arg(long)]
    force: bool,
    #[arg(long)]
    model_config: Option<PathBuf>,
    #[command(flatten)]
    output: OutArgs,
}

fn components_engine(args: ComponentsEngineArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<(String, u8)> {
        let raw_dir = args
            .components_dir
            .clone()
            .unwrap_or_else(|| discovery::components_dir(&platform));
        let root = discovery::expand_tilde(&raw_dir, &platform);
        let hardware = bitinf_control::probe::probe_hardware();
        let detected = args.backend.clone().or_else(|| {
            // legacy's detect_backend always selects Metal on macOS; on
            // Linux/Windows it reports no backend when no GPU probe answers
            // (there is no implicit CPU fallback in the component report).
            if cfg!(target_os = "macos") {
                return Some("metal".to_string());
            }
            hardware
                .backend
                .clone()
                .filter(|b| b != "unknown" && !b.is_empty())
                .or_else(|| {
                    hardware
                        .gpus
                        .iter()
                        .map(|gpu| gpu.backend.clone())
                        .find(|b| b != "unknown" && !b.is_empty())
                })
        });
        let backend_source = if args.backend.is_some() {
            "flag"
        } else {
            "detected"
        };
        let scan = scan_component_packages(&root.join("engine"), BITINF_ENGINE_COMPONENT_ID);
        let mode = if args.full {
            PackageVerifyMode::Full
        } else {
            PackageVerifyMode::Quick
        };
        let mut installed = Vec::new();
        let mut problems = Vec::new();
        let mut usable_engine: Option<Value> = None;
        for package in &scan.packages {
            let verify = verify_component_package(package, mode);
            let row = json!({
                "version": package.version,
                "platform": package.platform,
                "backend": package.backend,
                "root": package.root.to_string_lossy(),
                "id": package.id,
                "verified": if verify.is_ok() { "ok" } else { "failed" },
                "verify_error": verify.as_ref().err().map(|e| e.to_string()),
            });
            if verify.is_ok()
                && package.platform == host_platform()
                && args
                    .backend
                    .as_ref()
                    .is_none_or(|wanted| &package.backend == wanted)
                && usable_engine.is_none()
            {
                usable_engine = Some(json!({
                    "exe": package.root.join(&package.entrypoint).to_string_lossy(),
                    "version": package.version,
                    "platform": package.platform,
                    "backend": package.backend,
                    "folder": package.root.to_string_lossy(),
                }));
            }
            installed.push(row);
        }
        for problem in &scan.problems {
            problems.push(json!({
                "folder": problem.folder.to_string_lossy(),
                "problem": problem.problem.to_string(),
            }));
        }
        installed.sort_by(|a, b| {
            a["version"]
                .as_str()
                .unwrap_or("")
                .cmp(b["version"].as_str().unwrap_or(""))
        });
        let usable = usable_engine.is_some();
        let engine = usable_engine.unwrap_or(Value::Null);
        let notice = if usable {
            Value::Null
        } else {
            json!(format!(
                "No usable engine package for {}-{} in {}; nothing was downloaded.",
                host_platform(),
                args.backend
                    .as_deref()
                    .or(detected.as_deref())
                    .unwrap_or("no GPU found"),
                root.join("engine").display()
            ))
        };
        let report = json!({
            "usable": usable,
            "components_dir": root.to_string_lossy(),
            "platform": host_platform(),
            "backend": args.backend.clone().or(detected),
            "backend_source": backend_source,
            "installed": installed,
            "problems": problems,
            "engine": engine,
            "notice": notice,
            "verify": if args.full { "full" } else { "quick" },
            "unsupported_live": ["engine start", "component download", "engine selection"],
        });
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": usable,
            "usable": report["usable"],
            "components_dir": report["components_dir"],
            "platform": report["platform"],
            "backend": report["backend"],
            "backend_source": report["backend_source"],
            "installed": report["installed"],
            "problems": report["problems"],
            "engine": report["engine"],
            "notice": report["notice"],
            "verify": report["verify"],
            "unsupported_live": report["unsupported_live"],
        });
        let mut human = vec![
            format!("component folder  {}", root.display()),
            format!(
                "this PC           {}, {} ({})",
                report["platform"].as_str().unwrap_or(""),
                report["backend"].as_str().unwrap_or("no GPU found"),
                backend_source
            ),
        ];
        for row in report["installed"].as_array().into_iter().flatten() {
            human.push(format!(
                "  installed       {} {}-{}  {}",
                row["version"].as_str().unwrap_or(""),
                row["platform"].as_str().unwrap_or(""),
                row["backend"].as_str().unwrap_or(""),
                row["root"].as_str().unwrap_or("")
            ));
        }
        for row in report["problems"].as_array().into_iter().flatten() {
            human.push(format!(
                "  unusable        {}: {}",
                row["folder"].as_str().unwrap_or(""),
                row["problem"].as_str().unwrap_or("")
            ));
        }
        if usable {
            human.push(format!(
                "engine            {}  (version {})",
                report["engine"]["exe"].as_str().unwrap_or(""),
                report["engine"]["version"].as_str().unwrap_or("")
            ));
        } else {
            human.push(
                report["notice"]
                    .as_str()
                    .unwrap_or("no usable engine package")
                    .to_string(),
            );
        }
        human.push("nothing was downloaded or changed".to_string());
        let text = parse_output(output, envelope, human.join("\n"))?;
        Ok((text, if usable { 0 } else { 5 }))
    })();
    emit(result, output)
}

#[allow(clippy::redundant_closure_call)]
fn components_engines(args: ComponentsEnginesArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let _ = (
            &args.feed,
            &args.backend,
            args.wait,
            args.force,
            &args.model_config,
        );
        let root = match &args.components_dir {
            Some(dir) => discovery::expand_tilde(dir, &platform),
            None => discovery::expand_tilde(&discovery::components_dir(&platform), &platform),
        };
        let scan = scan_component_packages(&root.join("engine"), BITINF_ENGINE_COMPONENT_ID);
        let engines: Vec<Value> = scan
            .packages
            .iter()
            .map(|package| {
                json!({
                    "id": package.id,
                    "version": package.version,
                    "platform": package.platform,
                    "backend": package.backend,
                    "folder": package.root.to_string_lossy(),
                    "entrypoint": package.entrypoint,
                })
            })
            .collect();
        let problems: Vec<Value> = scan
            .problems
            .iter()
            .map(|problem| {
                json!({
                    "folder": problem.folder.to_string_lossy(),
                    "problem": problem.problem.to_string(),
                })
            })
            .collect();
        let mut state = InstallerState::load(&InstallContext::new(&root)).unwrap_or_default();
        let active = state
            .component("engine")
            .and_then(|record| record.active.clone());
        let mut pruned = Vec::new();
        if args.prune {
            let record = state.components.entry("engine".to_string()).or_default();
            let keep: Vec<String> = [
                record.active.clone(),
                record.previous.clone(),
                record.pinned.clone(),
            ]
            .into_iter()
            .flatten()
            .collect();
            for package in &scan.packages {
                let folder = package
                    .root
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("")
                    .to_string();
                if keep.contains(&folder) {
                    continue;
                }
                if fs::remove_dir_all(&package.root).is_ok() {
                    record.versions.remove(&folder);
                    state.history.push(HistoryEntry {
                        at: SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0)
                            .to_string(),
                        action: "components-prune".to_string(),
                        component: "engine".to_string(),
                        from: Some(folder.clone()),
                        to: None,
                        ok: true,
                        detail: Some(package.version.clone()),
                    });
                    pruned.push(folder);
                }
            }
            if !pruned.is_empty() {
                save_installer_state(&root, &state)?;
            }
        }
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "components_dir": root.to_string_lossy(),
            "engines": engines,
            "problems": problems,
            "active": active,
            "selection_supported": true,
            "pruned": pruned,
            "note": "active engine comes from <components>/.updates/state.json components.engine.active",
        });
        let mut human = vec![format!("component folder  {}", root.display())];
        for row in &engines {
            human.push(format!(
                "  {}  {} {}-{}  {}",
                row["version"].as_str().unwrap_or(""),
                row["id"].as_str().unwrap_or(""),
                row["platform"].as_str().unwrap_or(""),
                row["backend"].as_str().unwrap_or(""),
                row["folder"].as_str().unwrap_or("")
            ));
        }
        if engines.is_empty() {
            human.push("  no installed engine packages".to_string());
        }
        human.push(format!(
            "active engine: {}",
            envelope["active"].as_str().unwrap_or("(none)")
        ));
        parse_output(output, envelope, human.join("\n"))
    })();
    emit_ok(result, output)
}

#[derive(Debug, Parser)]
#[command(name = "bitinf components", disable_version_flag = true)]
struct ComponentsUpdateArgs {
    #[arg(long)]
    feed: Option<String>,
    /// Component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    #[arg(long)]
    backend: Option<String>,
    #[arg(long)]
    wait: Option<f64>,
    #[arg(long)]
    force: bool,
    #[arg(long, value_name = "RUN_CONFIG.json")]
    model_config: Option<PathBuf>,
    #[arg(long)]
    check: bool,
    #[arg(long)]
    app: bool,
    #[arg(long)]
    app_version: Option<String>,
    #[arg(long)]
    no_engine: bool,
    #[arg(long)]
    want_engine: bool,
    #[arg(long)]
    no_control: bool,
    #[arg(long)]
    yes: bool,
    #[arg(long)]
    stop_model: bool,
    #[arg(long)]
    start_again: bool,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf components", disable_version_flag = true)]
struct ComponentsUseArgs {
    engine: String,
    #[arg(long)]
    family: Option<String>,
    #[arg(long)]
    feed: Option<String>,
    /// Component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    #[arg(long)]
    backend: Option<String>,
    #[arg(long)]
    wait: Option<f64>,
    #[arg(long)]
    force: bool,
    #[arg(long, value_name = "RUN_CONFIG.json")]
    model_config: Option<PathBuf>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf components", disable_version_flag = true)]
struct ComponentsFileArgs {
    target: PathBuf,
    #[arg(long)]
    feed: Option<String>,
    /// Component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    #[arg(long)]
    backend: Option<String>,
    #[arg(long)]
    wait: Option<f64>,
    #[arg(long)]
    force: bool,
    #[arg(long, value_name = "RUN_CONFIG.json")]
    model_config: Option<PathBuf>,
    #[command(flatten)]
    output: OutArgs,
}

fn components_root(platform: &Platform, explicit: Option<&PathBuf>) -> PathBuf {
    let raw = explicit
        .cloned()
        .unwrap_or_else(|| discovery::components_dir(platform));
    discovery::expand_tilde(&raw, platform)
}

fn load_installer_state(root: &Path) -> InstallerState {
    InstallerState::load(&InstallContext::new(root)).unwrap_or_default()
}

fn save_installer_state(root: &Path, state: &InstallerState) -> CmdResult<()> {
    let path = root.join(".updates").join("state.json");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            CmdError::data(format!("could not create {}: {error}", parent.display()))
        })?;
    }
    let mut text = serde_json::to_string_pretty(state)
        .map_err(|error| CmdError::new(2, format!("could not encode installer state: {error}")))?;
    text.push('\n');
    atomic_write_text(&path, &text)
        .map_err(|error| CmdError::data(format!("could not write {}: {error}", path.display())))
}

fn select_engine_package(
    root: &Path,
    reference: &str,
) -> CmdResult<bitinf_control::inspect_extra::ComponentPackage> {
    let scan = scan_component_packages(&root.join("engine"), BITINF_ENGINE_COMPONENT_ID);
    let reference = reference.trim();
    let mut exact = Vec::new();
    let mut prefix = Vec::new();
    for package in &scan.packages {
        let folder = package
            .root
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if package.version == reference || folder == reference {
            exact.push(package.clone());
        } else if !reference.is_empty()
            && (package.version.starts_with(reference) || folder.starts_with(reference))
        {
            prefix.push(package.clone());
        }
    }
    let chosen = if exact.len() == 1 {
        exact.remove(0)
    } else if exact.len() > 1 {
        return Err(CmdError::input(format!(
            "engine reference {reference:?} matches {} installed packages; give the full version",
            exact.len()
        )));
    } else if prefix.len() == 1 {
        prefix.remove(0)
    } else if prefix.len() > 1 {
        return Err(CmdError::input(format!(
            "engine reference {reference:?} matches {} installed packages; give the full version",
            prefix.len()
        )));
    } else {
        return Err(CmdError::data(format!(
            "no installed engine matches {reference:?} under {}",
            root.join("engine").display()
        )));
    };
    Ok(chosen)
}

fn components_use(args: ComponentsUseArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let root = components_root(&platform, args.components_dir.as_ref());
        let package =
            select_engine_package(&root, &args.engine).map_err(|e| CmdError::new(2, e.message))?;
        let folder = package
            .root
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("")
            .to_string();
        let mut state = load_installer_state(&root);
        let record = state.components.entry("engine".to_string()).or_default();
        let previous = record.active.clone();
        record.previous = previous.clone();
        record.active = Some(folder.clone());
        record.versions.insert(
            folder.clone(),
            InstalledVersion {
                package_id: package.id.clone(),
                version: package.version.clone(),
                manifest_sha256: String::new(),
                artifact_sha256: String::new(),
                installed_at: String::new(),
                installed_bytes: 0,
                payload_sha256: String::new(),
                entry: package.entrypoint.clone(),
                kind: Default::default(),
            },
        );
        state.history.push(HistoryEntry {
            at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
                .to_string(),
            action: "components-use".to_string(),
            component: "engine".to_string(),
            from: previous.clone(),
            to: Some(folder.clone()),
            ok: true,
            detail: Some(package.version.clone()),
        });
        if state.history.len() > 30 {
            let excess = state.history.len() - 30;
            state.history.drain(0..excess);
        }
        save_installer_state(&root, &state)?;
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "components_use",
            "components_dir": root.to_string_lossy(), "active": folder, "previous": previous,
            "version": package.version, "folder": package.root.to_string_lossy(),
            "note": "active engine updated in installer state; no files were moved",
        });
        parse_output(
            output,
            value,
            format!("active engine set to {} ({folder})", package.version),
        )
    })();
    emit_ok(result, output)
}

fn components_remove(args: ComponentsUseArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let root = components_root(&platform, args.components_dir.as_ref());
        let package =
            select_engine_package(&root, &args.engine).map_err(|e| CmdError::new(2, e.message))?;
        let folder = package
            .root
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("")
            .to_string();
        let mut state = load_installer_state(&root);
        let record = state.components.entry("engine".to_string()).or_default();
        if record.active.as_deref() == Some(folder.as_str()) {
            return Err(CmdError::data(format!(
                "refusing to remove active engine {folder}; switch to another engine first"
            )));
        }
        if record.pinned.as_deref() == Some(folder.as_str()) {
            return Err(CmdError::data(format!(
                "refusing to remove pinned engine {folder}; unpin it first (bitinf components engine/install state)"
            )));
        }
        fs::remove_dir_all(&package.root).map_err(|error| {
            CmdError::data(format!(
                "could not remove {}: {error}",
                package.root.display()
            ))
        })?;
        record.versions.remove(&folder);
        if record.previous.as_deref() == Some(folder.as_str()) {
            record.previous = None;
        }
        state.history.push(HistoryEntry {
            at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
                .to_string(),
            action: "components-remove".to_string(),
            component: "engine".to_string(),
            from: Some(folder.clone()),
            to: None,
            ok: true,
            detail: Some(package.version.clone()),
        });
        save_installer_state(&root, &state)?;
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "components_remove",
            "components_dir": root.to_string_lossy(), "removed": folder,
            "folder": package.root.to_string_lossy(), "version": package.version,
        });
        parse_output(output, value, format!("removed engine {folder}"))
    })();
    emit_ok(result, output)
}

fn components_rollback(args: ComponentsUpdateArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let root = components_root(&platform, args.components_dir.as_ref());
        let mut state = load_installer_state(&root);
        let record = state.components.entry("engine".to_string()).or_default();
        let previous = record.previous.clone().ok_or_else(|| {
            CmdError::new(2, "no previous engine folder is recorded for rollback")
        })?;
        let target = root.join("engine").join(&previous);
        if !target.is_dir() {
            return Err(CmdError::new(
                2,
                format!("previous engine folder {} is missing", target.display()),
            ));
        }
        let current = record.active.clone();
        record.previous = current.clone();
        record.active = Some(previous.clone());
        state.history.push(HistoryEntry {
            at: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
                .to_string(),
            action: "components-rollback".to_string(),
            component: "engine".to_string(),
            from: current.clone(),
            to: Some(previous.clone()),
            ok: true,
            detail: None,
        });
        save_installer_state(&root, &state)?;
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "components_rollback",
            "components_dir": root.to_string_lossy(), "active": previous, "previous": current,
            "folder": target.to_string_lossy(),
        });
        parse_output(
            output,
            value,
            format!("rolled back active engine to {previous}"),
        )
    })();
    emit_ok(result, output)
}

struct StagingCleanup(PathBuf);
impl Drop for StagingCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn find_engine_manifest_dir(dir: &Path, depth: u32) -> Option<PathBuf> {
    if dir.join("engine-component.json").is_file() {
        return Some(dir.to_path_buf());
    }
    if depth == 0 {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() && find_engine_manifest_dir(&path, depth - 1).is_some() {
            return find_engine_manifest_dir(&path, depth - 1);
        }
    }
    None
}

fn extract_component_archive(archive: &Path, staging: &Path) -> CmdResult<()> {
    fs::create_dir_all(staging).map_err(|error| {
        CmdError::data(format!("could not create {}: {error}", staging.display()))
    })?;
    let name = archive
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let status = if name.ends_with(".zip") {
        ProcessCommand::new("unzip")
            .arg("-q")
            .arg("-o")
            .arg(archive)
            .arg("-d")
            .arg(staging)
            .status()
    } else if name.ends_with(".tar.gz")
        || name.ends_with(".tgz")
        || name.ends_with(".tar.xz")
        || name.ends_with(".txz")
        || name.ends_with(".tar")
    {
        ProcessCommand::new("tar")
            .arg("-xf")
            .arg(archive)
            .arg("-C")
            .arg(staging)
            .status()
    } else {
        return Err(CmdError::input(format!(
            "unsupported component archive format for {} (expected .zip, .tar, .tar.gz, .tar.xz)",
            archive.display()
        )));
    }
    .map_err(|error| CmdError::data(format!("could not run archive extractor: {error}")))?;
    if !status.success() {
        return Err(CmdError::data(format!(
            "archive extraction failed for {} with status {status}",
            archive.display()
        )));
    }
    Ok(())
}

fn components_install_staged(action: &str, args: ComponentsFileArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let Some(explicit) = args.components_dir.as_ref() else {
            return Err(CmdError::input(format!(
                "components {action} requires an explicit --components-dir DIR"
            )));
        };
        let root = discovery::expand_tilde(explicit, &platform);
        let mut cleanup: Option<StagingCleanup> = None;
        let package_dir = if args.target.is_dir() {
            args.target.clone()
        } else {
            if !args.target.is_file() {
                return Err(CmdError::data(format!(
                    "components {action}: {} does not exist",
                    args.target.display()
                )));
            }
            let staging = root.join(".updates").join(format!(
                "staged-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_nanos())
                    .unwrap_or(0)
            ));
            extract_component_archive(&args.target, &staging)?;
            cleanup = Some(StagingCleanup(staging.clone()));
            find_engine_manifest_dir(&staging, 3).ok_or_else(|| {
                CmdError::data(format!(
                    "archive {} has no engine-component.json manifest in its top three levels",
                    args.target.display()
                ))
            })?
        };
        let package_id = if package_dir.join("engine-component.json").is_file() {
            BITINF_ENGINE_COMPONENT_ID
        } else {
            return Err(CmdError::input(format!(
                "{} has no engine-component.json manifest",
                package_dir.display()
            )));
        };
        let plan = InstallPlan::from_staged_directory("engine", package_id, &package_dir)
            .map_err(|error| CmdError::data(format!("staged package is invalid: {error}")))?;
        let context = InstallContext::new(&root).with_force(args.force);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| CmdError::new(2, format!("could not start async runtime: {error}")))?;
        let outcome = runtime
            .block_on(install(&context, &plan))
            .map_err(|error| CmdError::data(format!("{action} failed: {error}")))?;
        let _keep = &cleanup;
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true,
            "kind": if action == "add-build" { "components_add_build" } else { "components_install_file" },
            "result": outcome,
            "components_root": root.to_string_lossy(),
            "source": args.target.to_string_lossy(),
        });
        parse_output(
            output,
            value,
            format!(
                "{} {}: {} (changed: {})",
                outcome.component,
                outcome.version,
                outcome.status_as_str(),
                outcome.changed
            ),
        )
    })();
    emit_ok(result, output)
}

trait InstallStatusWords {
    fn status_as_str(&self) -> &'static str;
}
impl InstallStatusWords for bitinf_control::installer::InstallResult {
    fn status_as_str(&self) -> &'static str {
        use bitinf_control::installer::InstallStatus;
        match self.status {
            InstallStatus::Installed => "installed",
            InstallStatus::UpToDate => "already up to date",
            InstallStatus::RolledBack => "rolled back",
            InstallStatus::Pinned => "pinned",
            InstallStatus::Unpinned => "unpinned",
            InstallStatus::DryRun => "dry run",
        }
    }
}

fn components_update(args: ComponentsUpdateArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        if args.no_engine {
            return Err(CmdError::input(
                "--no-engine leaves nothing for this port's engine-only feed update to do",
            ));
        }
        let Some(explicit) = args.components_dir.as_ref() else {
            return Err(CmdError::input(
                "components update requires an explicit --components-dir DIR",
            ));
        };
        let root = discovery::expand_tilde(explicit, &platform);
        let feed_path = args.feed.as_ref().ok_or_else(|| {
            CmdError::input(
                "components update needs --feed local-feed.json (signed network feed fetch is not ported here; a verified feed file can be supplied)",
            )
        })?;
        let (feed, verification) = if feed_path.starts_with("http://")
            || feed_path.starts_with("https://")
        {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| {
                    CmdError::new(2, format!("could not start async runtime: {error}"))
                })?;
            let verifier = Ed25519FeedVerifier::bitinf_shipped();
            let fetched = runtime
                .block_on(fetch_feed(
                    feed_path,
                    platform_key(),
                    Some(&verifier),
                    &FetchOptions::default(),
                ))
                .map_err(|error| {
                    CmdError::data(format!(
                        "could not fetch verified feed {feed_path}: {error}"
                    ))
                })?;
            let verification = if fetched.verification.is_verified() {
                "signed-verified"
            } else {
                "unverified"
            };
            (fetched.feed, verification.to_string())
        } else {
            let bytes = fs::read(feed_path).map_err(|error| {
                CmdError::data(format!("could not read feed {feed_path}: {error}"))
            })?;
            let sig_path = format!("{feed_path}.sig");
            let verification = if let Ok(signature) = fs::read(&sig_path) {
                Ed25519FeedVerifier::bitinf_shipped()
                    .verify_bytes(&bytes, &signature)
                    .map_err(|error| {
                        CmdError::input(format!("feed signature verification failed: {error}"))
                    })?;
                "signed-verified"
            } else {
                "unsigned-local"
            };
            let feed = bitinf_control::feed::Feed::parse(&bytes, feed_path, "")
                .map_err(|error| CmdError::input(format!("feed document is invalid: {error}")))?;
            (feed, verification.to_string())
        };
        let platform_name = platform_key();
        let chosen = feed
            .engine
            .iter()
            .filter(|package| platform_name.is_some_and(|key| package.platform == key))
            .filter(|package| {
                args.backend
                    .as_ref()
                    .is_none_or(|backend| &package.backend == backend)
            })
            .max_by(|a, b| {
                bitinf_control::feed::version_key(&a.version)
                    .unwrap_or([0; 4])
                    .cmp(&bitinf_control::feed::version_key(&b.version).unwrap_or([0; 4]))
            })
            .ok_or_else(|| CmdError::data("feed lists no engine for this platform/backend"))?;
        if args.check {
            let value = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "components_update_check",
                "package": chosen.label(), "feed": feed_path, "verification": verification,
                "would_install": true, "components_root": root.to_string_lossy(),
                "note": "check only: nothing downloaded or installed",
            });
            return parse_output(
                output,
                value,
                format!("components update check: would install {}", chosen.label()),
            );
        }
        let plan = InstallPlan::from_engine_package(chosen)
            .map_err(|error| CmdError::data(format!("feed engine package is invalid: {error}")))?;
        let context = InstallContext::new(&root).with_force(args.force);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| CmdError::new(2, format!("could not start async runtime: {error}")))?;
        let outcome = runtime
            .block_on(install(&context, &plan))
            .map_err(|error| CmdError::data(format!("components update failed: {error}")))?;
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "components_update",
            "package": chosen.label(), "verification": verification, "result": outcome,
            "components_root": root.to_string_lossy(),
        });
        parse_output(
            output,
            value,
            format!(
                "{} {}: {} (changed: {})",
                outcome.component,
                outcome.version,
                outcome.status_as_str(),
                outcome.changed
            ),
        )
    })();
    emit_ok(result, output)
}

// ---------------------------------------------------------------------------
// models (parser + honest local previews / typed errors)
// ---------------------------------------------------------------------------

#[derive(Debug, Parser)]
#[command(
    name = "bitinf models explain",
    about = "Show where launch looks for a model's files (not ported catalog lookup)",
    disable_version_flag = true
)]
struct ModelsExplainArgs {
    name: String,
    #[arg(long)]
    family: Option<String>,
    #[arg(long, value_name = "DIR")]
    data_dir: Option<PathBuf>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(
    name = "bitinf models import",
    about = "Preview an existing GGUF/model file set without adopting it",
    disable_version_flag = true
)]
struct ModelsImportArgs {
    path: PathBuf,
    /// Inspect only (the default when --write is not given)
    #[arg(long)]
    plan: bool,
    /// Adopt the scanned set by writing a run config (requires --install-dir and --template)
    #[arg(long)]
    write: bool,
    /// Absolute installation folder that receives legacy-<model>.json
    #[arg(long, value_name = "DIR")]
    install_dir: Option<PathBuf>,
    /// Existing run config JSON used as the exe/tokenizer/args template
    #[arg(long, value_name = "FILE")]
    template: Option<PathBuf>,
    /// Replace an existing legacy-<model>.json
    #[arg(long)]
    force: bool,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf models remove", disable_version_flag = true)]
struct ModelsRemoveArgs {
    model_id: String,
    /// Absolute path to a legacy installation
    #[arg(long, value_name = "DIR")]
    install_dir: Option<PathBuf>,
    /// Do it; without it nothing is removed
    #[arg(long)]
    yes: bool,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum JsonOrJsonl {
    Human,
    Json,
    Jsonl,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf models move", disable_version_flag = true)]
struct ModelsMoveArgs {
    /// New folder name (not needed with --resume, --leave or --status)
    to: Option<String>,
    #[arg(long)]
    resume: bool,
    #[arg(long)]
    leave: bool,
    #[arg(long)]
    status: bool,
    /// The folder the models are in now
    #[arg(long = "from", value_name = "OLD_FOLDER")]
    source: Option<String>,
    /// Absolute path to a legacy installation
    #[arg(long, value_name = "DIR")]
    install_dir: Option<PathBuf>,
    #[arg(long)]
    plan: bool,
    #[arg(long, value_name = "PATH")]
    cancel_file: Option<PathBuf>,
    #[arg(long, value_enum, default_value_t = JsonOrJsonl::Human)]
    output: JsonOrJsonl,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    quiet: bool,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf models update", disable_version_flag = true)]
struct ModelsUpdateArgs {
    name: Option<String>,
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
    #[arg(long)]
    check: bool,
    #[arg(long, value_enum, default_value_t = JsonOrJsonl::Human)]
    output: JsonOrJsonl,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    quiet: bool,
}

impl ModelsMoveArgs {
    fn format(&self) -> OutputFormat {
        if self.json || self.output == JsonOrJsonl::Json {
            OutputFormat::Json
        } else {
            OutputFormat::Human
        }
    }
}

impl ModelsUpdateArgs {
    fn format(&self) -> OutputFormat {
        if self.json || self.output == JsonOrJsonl::Json {
            OutputFormat::Json
        } else {
            OutputFormat::Human
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "bitinf models list", disable_version_flag = true)]
struct ModelsListArgs {
    /// Folder that holds the legacy-*.json run configs
    #[arg(long, value_name = "DIR")]
    install_dir: Option<PathBuf>,
    /// Only installed/local models
    #[arg(long)]
    installed: bool,
    /// Query a running server's /v1/models
    #[arg(long)]
    served: bool,
    /// Server root URL (http://127.0.0.1:PORT) for --served
    #[arg(long, value_name = "URL")]
    url: Option<String>,
    /// Saved connection name whose URL/credential_env to use
    #[arg(long, value_name = "NAME")]
    connection: Option<String>,
    /// Environment variable holding the bearer token
    #[arg(long, value_name = "NAME")]
    credential_env: Option<String>,
    /// HTTP timeout in seconds
    #[arg(long, default_value_t = 5.0)]
    timeout: f64,
    #[command(flatten)]
    output: OutArgs,
}

fn http_get_json(url: &str, timeout: f64, bearer: Option<&str>) -> Result<(u16, Value), String> {
    let Some(rest) = url.strip_prefix("http://") else {
        return Err("only loopback http:// URLs are supported".to_string());
    };
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, "/v1/models"),
    };
    let address = authority
        .to_socket_addrs()
        .map_err(|error| format!("could not resolve {authority}: {error}"))?
        .next()
        .ok_or_else(|| format!("could not resolve {authority}"))?;
    let duration = std::time::Duration::from_secs_f64(timeout.clamp(0.1, 120.0));
    let mut stream = std::net::TcpStream::connect_timeout(&address, duration)
        .map_err(|error| format!("could not connect to {authority}: {error}"))?;
    let _ = stream.set_read_timeout(Some(duration));
    let mut request = format!("GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n");
    if let Some(token) = bearer {
        if !token.is_empty() {
            request.push_str(&format!("Authorization: Bearer {token}\r\n"));
        }
    }
    request.push_str("\r\n");
    stream
        .write_all(request.as_bytes())
        .map_err(|error| format!("could not send request: {error}"))?;
    let mut response = String::new();
    std::io::Read::read_to_string(&mut stream, &mut response)
        .map_err(|error| format!("could not read response: {error}"))?;
    let (head, body) = response
        .split_once("\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response".to_string())?;
    let status: u16 = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| "HTTP response has no status".to_string())?;
    let value: Value =
        serde_json::from_str(body).map_err(|error| format!("response is not JSON: {error}"))?;
    Ok((status, value))
}

fn models_list_ext(args: ModelsListArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<(String, u8)> {
        let want_local =
            args.installed || (args.url.is_none() && args.connection.is_none() && !args.served);
        let probe = args.served || args.url.is_some() || args.connection.is_some();
        let mut local = Vec::new();
        if want_local {
            let found = discovery::discover(&platform, None, args.install_dir.as_deref());
            for model in &found.models {
                let row = if let Some(config) = &model.config {
                    let inspection = inspect_path(config);
                    json!({
                        "id": model.id, "name": inspection.name,
                        "status": format!("{:?}", inspection.component_status).to_lowercase(),
                        "config": config.to_string_lossy(),
                    })
                } else {
                    json!({
                        "id": model.id, "name": model.name,
                        "status": model.component_status, "config": Value::Null,
                    })
                };
                local.push(row);
            }
        }
        let mut served = Value::Null;
        let mut exit = 0u8;
        if probe {
            let mut server_url = args.url.clone();
            let mut bearer_env = args.credential_env.clone();
            if let Some(name) = &args.connection {
                validate_name("connection", name)?;
                let path = connection_dir(&platform)?.join(format!("{name}.json"));
                let (record, _) = crate::a5_common::read_json_file(&path, "connection file")?;
                if server_url.is_none() {
                    server_url = record
                        .get("url")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                }
                if bearer_env.is_none() {
                    bearer_env = record
                        .get("credential_env")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                }
            }
            let url = server_url.unwrap_or_else(|| "http://127.0.0.1:8080".to_string());
            let token = bearer_env
                .as_deref()
                .and_then(|name| std::env::var(name).ok());
            if !args.timeout.is_finite() || args.timeout <= 0.0 {
                return Err(CmdError::input(
                    "--timeout must be a positive number of seconds",
                ));
            }
            match http_get_json(&url, args.timeout, token.as_deref()) {
                Ok((200, body)) => {
                    let models: Vec<Value> = body
                        .get("data")
                        .and_then(Value::as_array)
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(|item| item.get("id").and_then(Value::as_str))
                                .map(|id| json!({"id": id}))
                                .collect()
                        })
                        .unwrap_or_default();
                    served = json!({"url": url, "ok": true, "models": models});
                }
                Ok((status, _)) => {
                    served = json!({"url": url, "ok": false, "error": format!("HTTP {status}")});
                    exit = 5;
                }
                Err(error) => {
                    served = json!({"url": url, "ok": false, "error": error});
                    exit = 5;
                }
            }
        }
        let value = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": exit == 0,
            "kind": "models_list",
            "installed": local,
            "served": served,
            "credentials": args.credential_env.as_ref().map(|name| json!({"env": name, "value_stored": false})),
        });
        let mut human = Vec::new();
        if want_local {
            if local.is_empty() {
                human.push("No installed models.".to_string());
            }
            for row in &local {
                human.push(format!(
                    "{}  {}  {}",
                    row["id"].as_str().unwrap_or(""),
                    row["status"].as_str().unwrap_or(""),
                    row["name"].as_str().unwrap_or("")
                ));
            }
        }
        if !served.is_null() {
            if served["ok"].as_bool() == Some(true) {
                human.push(format!(
                    "served at {}",
                    served["url"].as_str().unwrap_or("")
                ));
                for model in served["models"].as_array().into_iter().flatten() {
                    human.push(format!("  {}", model["id"].as_str().unwrap_or("")));
                }
            } else {
                human.push(format!(
                    "served probe failed at {}: {}",
                    served["url"].as_str().unwrap_or(""),
                    served["error"].as_str().unwrap_or("")
                ));
            }
        }
        let text = parse_output(output, value, human.join("\n"))?;
        Ok((text, exit))
    })();
    emit(result, output)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn models_list_ext_command(
    install_dir: Option<PathBuf>,
    installed: bool,
    served: bool,
    url: Option<String>,
    connection: Option<String>,
    credential_env: Option<String>,
    timeout: Option<f64>,
    json: bool,
) -> ExitCode {
    models_list_ext(ModelsListArgs {
        install_dir,
        installed,
        served,
        url,
        connection,
        credential_env,
        timeout: timeout.unwrap_or(5.0),
        output: OutArgs {
            output: if json {
                OutputFormat::Json
            } else {
                OutputFormat::Human
            },
            json,
            quiet: false,
        },
    })
}

#[derive(Debug, Parser)]
#[command(name = "bitinf models catalog", disable_version_flag = true)]
struct ModelsCatalogArgs {
    /// Local feed JSON files (may be repeated)
    #[arg(long, value_name = "FILE")]
    feed: Vec<PathBuf>,
    /// Cache folder holding feed JSON files (default <state>/models/feeds)
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf models pin", disable_version_flag = true)]
struct ModelsPinArgs {
    model_id: String,
    #[arg(long, value_name = "FILE")]
    feed: Option<PathBuf>,
    #[arg(long, value_name = "DIR")]
    cache_dir: Option<PathBuf>,
    #[arg(long)]
    quant: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf models unpin", disable_version_flag = true)]
struct ModelsUnpinArgs {
    model_id: String,
    #[command(flatten)]
    output: OutArgs,
}

fn models_state_dir(platform: &Platform) -> PathBuf {
    crate::downloads_cmd::state_base(platform).join("models")
}

fn model_pins_path(platform: &Platform) -> PathBuf {
    models_state_dir(platform).join("pins.json")
}

fn load_model_pins(platform: &Platform) -> CmdResult<Value> {
    let path = model_pins_path(platform);
    if !path.is_file() {
        return Ok(json!({"schema_version": 1, "pins": {}}));
    }
    let (mut value, _) = crate::a5_common::read_json_file(&path, "model pins")?;
    if !value.get("pins").is_some_and(Value::is_object) {
        value["pins"] = json!({});
    }
    if value.get("schema_version").is_none() {
        value["schema_version"] = json!(1);
    }
    Ok(value)
}

fn save_model_pins(platform: &Platform, pins: &Value) -> CmdResult<PathBuf> {
    let path = model_pins_path(platform);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            CmdError::data(format!("could not create {}: {error}", parent.display()))
        })?;
    }
    let mut text = serde_json::to_string_pretty(pins)
        .map_err(|error| CmdError::new(2, format!("could not encode model pins: {error}")))?;
    text.push('\n');
    atomic_write_text(&path, &text)
        .map_err(|error| CmdError::data(format!("could not write {}: {error}", path.display())))?;
    Ok(path)
}

fn catalog_feeds(
    args_feed: &[PathBuf],
    cache_dir: Option<&PathBuf>,
    platform: &Platform,
) -> CmdResult<Vec<(PathBuf, bitinf_control::feed::Feed)>> {
    let mut files: Vec<PathBuf> = args_feed.to_vec();
    if let Some(dir) = cache_dir {
        let dir = discovery::expand_tilde(dir, platform);
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|ext| ext.to_str()) == Some("json") {
                    files.push(path);
                }
            }
        }
    }
    if files.is_empty() {
        let dir = models_state_dir(platform).join("feeds");
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|ext| ext.to_str()) == Some("json") {
                    files.push(path);
                }
            }
        }
    }
    files.sort();
    let mut feeds = Vec::new();
    for path in files {
        let bytes = fs::read(&path).map_err(|error| {
            CmdError::data(format!("could not read feed {}: {error}", path.display()))
        })?;
        let feed = bitinf_control::feed::Feed::parse(&bytes, &path.to_string_lossy(), "").map_err(
            |error| CmdError::input(format!("feed {} is invalid: {error}", path.display())),
        )?;
        feeds.push((path, feed));
    }
    Ok(feeds)
}

fn models_catalog(args: ModelsCatalogArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let feeds = catalog_feeds(&args.feed, args.cache_dir.as_ref(), &platform)?;
        let pins = load_model_pins(&platform)?;
        let pinned = pins
            .get("pins")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let mut entries = Vec::new();
        for (path, feed) in &feeds {
            for model in &feed.models {
                let quants: Vec<Value> = model
                    .quants
                    .iter()
                    .map(|quant| {
                        json!({
                            "name": quant.name, "about": quant.about,
                            "ram_gb": quant.ram_gb, "arena_gb": quant.arena_gb,
                            "bytes": quant.download_bytes(),
                            "files": quant.files.iter().map(|file| json!({"name": file.name, "size": file.size, "sha256": file.sha256})).collect::<Vec<_>>(),
                        })
                    })
                    .collect();
                entries.push(json!({
                    "id": model.id, "title": model.title, "by": model.by,
                    "family": model.family, "repo": model.repo, "revision": model.revision,
                    "context": model.context, "min_engine": model.min_engine,
                    "quants": quants,
                    "pinned": pinned.contains_key(&model.id),
                    "pin": pinned.get(&model.id).cloned().unwrap_or(Value::Null),
                    "feed": path.to_string_lossy(),
                }));
            }
            // Models dropped by the parser are reported rather than silently ignored.
            for dropped in &feed.models_dropped {
                entries.push(json!({"dropped": dropped, "feed": path.to_string_lossy()}));
            }
        }
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_catalog",
            "feeds": feeds.iter().map(|(path, feed)| json!({
                "path": path.to_string_lossy(), "sequence": feed.sequence,
                "channel": feed.channel, "models": feed.models.len(),
                "models_dropped": feed.models_dropped,
            })).collect::<Vec<_>>(),
            "entries": entries,
            "pins": pinned,
        });
        let mut human = Vec::new();
        if feeds.is_empty() {
            human.push(
                "No local model feeds found (use --feed FILE or --cache-dir DIR).".to_string(),
            );
        }
        for entry in value["entries"].as_array().into_iter().flatten() {
            if let Some(dropped) = entry.get("dropped").and_then(Value::as_str) {
                human.push(format!("dropped: {dropped}"));
                continue;
            }
            human.push(format!(
                "{}  {}  {}  {}",
                entry["id"].as_str().unwrap_or(""),
                entry["family"].as_str().unwrap_or(""),
                entry["revision"].as_str().unwrap_or(""),
                if entry["pinned"].as_bool() == Some(true) {
                    "pinned"
                } else {
                    ""
                }
            ));
        }
        parse_output(output, value, human.join("\n"))
    })();
    emit_ok(result, output)
}

fn models_pin(args: ModelsPinArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let feeds = catalog_feeds(
            args.feed.iter().cloned().collect::<Vec<_>>().as_slice(),
            args.cache_dir.as_ref(),
            &platform,
        )?;
        let wanted = args.model_id.trim().to_lowercase();
        let mut found = None;
        for (path, feed) in &feeds {
            if let Some(model) = feed
                .models
                .iter()
                .find(|model| model.id.to_lowercase() == wanted)
            {
                found = Some((path, model));
                break;
            }
        }
        let Some((feed_path, model)) = found else {
            return Err(CmdError::data(format!(
                "model {} is not present in the supplied local feeds/cache",
                args.model_id
            )));
        };
        let quant = if let Some(name) = &args.quant {
            model
                .quants
                .iter()
                .find(|quant| quant.name.eq_ignore_ascii_case(name))
                .ok_or_else(|| CmdError::data(format!("model {} has no quant {name}", model.id)))?
        } else {
            model
                .quants
                .first()
                .filter(|_| !model.quants.is_empty())
                .ok_or_else(|| {
                    CmdError::data(format!("model {} has no quant entries to pin", model.id))
                })?
        };
        let mut pins = load_model_pins(&platform)?;
        let entry = json!({
            "id": model.id, "quant": quant.name,
            "files": quant.files.iter().map(|file| json!({"name": file.name, "size": file.size, "sha256": file.sha256})).collect::<Vec<_>>(),
            "download_bytes": quant.download_bytes(),
            "feed": feed_path.to_string_lossy(),
            "revision": model.revision,
            "pinned_at": SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        });
        if let Some(map) = pins.get_mut("pins").and_then(Value::as_object_mut) {
            map.insert(model.id.clone(), entry.clone());
        }
        let path = save_model_pins(&platform, &pins)?;
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_pin",
            "model_id": model.id, "pin": entry, "pins_file": path.to_string_lossy(),
        });
        parse_output(
            output,
            value,
            format!("pinned {} {} ({})", model.id, quant.name, path.display()),
        )
    })();
    emit_ok(result, output)
}

fn models_unpin(args: ModelsUnpinArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let mut pins = load_model_pins(&platform)?;
        let removed = pins
            .get_mut("pins")
            .and_then(Value::as_object_mut)
            .and_then(|map| map.remove(&args.model_id))
            .is_some();
        if !removed {
            return Err(CmdError::data(format!(
                "model {} is not pinned",
                args.model_id
            )));
        }
        let path = save_model_pins(&platform, &pins)?;
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_unpin",
            "model_id": args.model_id, "unpinned": true, "pins_file": path.to_string_lossy(),
        });
        parse_output(
            output,
            value,
            format!("unpinned {} ({})", args.model_id, path.display()),
        )
    })();
    emit_ok(result, output)
}

fn models_explain(args: ModelsExplainArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let found = discovery::discover(&platform, None, args.data_dir.as_deref());
        let wanted = args.name.trim().to_lowercase();
        let matches: Vec<_> = found
            .models
            .iter()
            .filter(|model| {
                let id = model.id.to_lowercase();
                let name = model.name.as_deref().unwrap_or("").to_lowercase();
                let family_ok = args
                    .family
                    .as_ref()
                    .map(|family| {
                        name.contains(&family.to_lowercase()) || id.contains(&family.to_lowercase())
                    })
                    .unwrap_or(true);
                family_ok
                    && (id == wanted
                        || name == wanted
                        || id.contains(&wanted)
                        || name.contains(&wanted))
            })
            .collect();
        if matches.is_empty() {
            let value = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_explain",
                "name": args.name, "family": args.family,
                "found": null, "data_dir": found.install_dir.to_string_lossy(),
                "tried": [{"path": found.install_dir.to_string_lossy(), "rule": "installed run configs", "exists": found.install_dir.is_dir()}],
                "note": "no installed model matches; check --family/--data-dir or the model location",
            });
            return parse_output(
                output,
                value,
                format!(
                    "no installed model matches {:?} in {}",
                    args.name,
                    found.install_dir.display()
                ),
            );
        }
        if matches.len() > 1 {
            return Err(CmdError::input(format!(
                "{:?} matches {} installed models: {}; give more of the name",
                args.name,
                matches.len(),
                matches
                    .iter()
                    .map(|model| model.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        let model = matches[0];
        let mut row = json!({
            "id": model.id,
            "name": model.name,
            "install_dir": model.install_dir.to_string_lossy(),
            "source": model.source.as_str(),
            "config": model.config.as_ref().map(|path| path.to_string_lossy()),
            "component_status": model.component_status,
        });
        if let Some(config) = &model.config {
            let inspection = inspect_path(config);
            row["components"] = inspection_json(&inspection);
        }
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_explain",
            "found": row, "data_dir": found.install_dir.to_string_lossy(),
        });
        let human = format!(
            "model       {}\nid          {}\nconfig      {}\nsource      {}\nstatus      {}",
            row["name"].as_str().unwrap_or(""),
            row["id"].as_str().unwrap_or(""),
            row["config"].as_str().unwrap_or("(none)"),
            row["source"].as_str().unwrap_or(""),
            row["component_status"].as_str().unwrap_or("")
        );
        parse_output(output, value, human)
    })();
    emit_ok(result, output)
}

/// Find an installed model run config for remove/reset.  Returns the id, path
/// and parsed config; a missing model is the same data error legacy reports.
fn find_model_config(model_id: &str, install_dir: Option<&Path>) -> CmdResult<(String, PathBuf)> {
    let platform = Platform::current();
    let found = discovery::discover(&platform, None, install_dir);
    let wanted = model_id.trim().to_lowercase();
    let model = found
        .models
        .iter()
        .find(|model| {
            let id = model.id.to_lowercase();
            let name = model.name.as_deref().unwrap_or("").to_lowercase();
            id == wanted || name == wanted || id.contains(&wanted) || name.contains(&wanted)
        })
        .ok_or_else(|| CmdError::data(format!("unknown installed model {model_id}")))?;
    let config = model
        .config
        .clone()
        .ok_or_else(|| CmdError::data(format!("model {} has no run config", model.id)))?;
    Ok((model.id.clone(), config))
}

fn models_remove(args: ModelsRemoveArgs) -> ExitCode {
    let output = args.output.format();
    let result = (|| -> CmdResult<String> {
        let (_id, path) = find_model_config(&args.model_id, args.install_dir.as_deref())?;
        let config: Value = fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or(Value::Null);
        if config.get("custom").and_then(Value::as_bool) != Some(true) {
            return Err(CmdError::input(format!(
                "{} is not one of your own builds, so `bitinf models remove` does not remove it.",
                args.model_id
            )));
        }
        let filename = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("")
            .to_string();
        if !args.yes {
            let value = json!({"schema_version": SCHEMA_VERSION, "ok": true,
                "removed": [], "would_remove": [filename], "kept_files": true});
            return parse_output(
                output,
                value,
                format!("would remove {filename}; pass --yes to remove it"),
            );
        }
        fs::remove_file(&path)
            .map_err(|error| CmdError::data(format!("could not remove {filename}: {error}")))?;
        let value = json!({"schema_version": SCHEMA_VERSION, "ok": true,
            "removed": [filename], "kept_files": true});
        parse_output(
            output,
            value,
            format!("removed {filename} from the model list"),
        )
    })();
    emit_ok(result, output)
}

fn models_reset(args: ModelsRemoveArgs) -> ExitCode {
    let output = args.output.format();
    let result = (|| -> CmdResult<String> {
        let (id, path) = find_model_config(&args.model_id, args.install_dir.as_deref())?;
        if !args.yes {
            let value = json!({"schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_reset",
                "applied": false, "plan": {"id": id, "source_config": path.to_string_lossy(),
                "would_remove_overrides": true, "weights_kept": true}});
            return parse_output(
                output,
                value,
                format!("would reset {id} to current defaults; pass --yes to apply"),
            );
        }
        // legacy returns the model to the current defaults by retiring its
        // run-config file to a timestamped .reset-*.bak.  Weights are never
        // moved or deleted.
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let filename = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("model.json")
            .to_owned();
        let backup = path.with_file_name(format!("{filename}.reset-{stamp}.bak"));
        fs::rename(&path, &backup).map_err(|error| {
            CmdError::data(format!(
                "could not move {} to {}: {error}",
                path.display(),
                backup.display()
            ))
        })?;
        let value = json!({"schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_reset",
            "applied": true, "result": {"id": id, "source_config": path.to_string_lossy(),
            "backup": backup.to_string_lossy(), "weights_kept": true}});
        parse_output(
            output,
            value,
            format!(
                "reset model settings for {id}; retired config at {}",
                backup.display()
            ),
        )
    })();
    emit_ok(result, output)
}

fn models_update_or_move(args: ModelsUpdateArgs, to_main: bool) -> ExitCode {
    let output = args.format();
    let action = if to_main {
        "models_move_to_main"
    } else {
        "models_update"
    };
    let result = (|| -> CmdResult<String> {
        let (id, path) = if let Some(config) = &args.config {
            let id = config
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("model")
                .to_string();
            (id, config.clone())
        } else if let Some(name) = &args.name {
            find_model_config(name, None)?
        } else {
            return Err(CmdError::input(if to_main {
                "models move-to-main needs NAME or --config FILE"
            } else {
                "models update needs NAME or --config FILE"
            }));
        };
        let (config, _) = crate::a5_common::read_json_file(&path, "model run config")?;
        let Some(object) = config.as_object() else {
            return Err(CmdError::input(format!(
                "{} is not a JSON object",
                path.display()
            )));
        };
        let mut updated = object.clone();
        let mut changes = Vec::new();
        if to_main {
            if updated.get("engine").and_then(Value::as_str) != Some("main") {
                updated.insert("engine".to_string(), json!("main"));
                changes.push("set engine to main".to_string());
            }
            if updated.get("engine_route").and_then(Value::as_str) != Some("main") {
                updated.insert("engine_route".to_string(), json!("main"));
                changes.push("set engine_route to main".to_string());
            }
        } else {
            // legacy `models update` is the .legacy v3 update of an installed
            // Qwen4-35B-A3B v2 tier.  Other model configs are left untouched.
            // The real tier download/swap is not portable offline; report no
            // offered update instead of rewriting an unrelated config.
            updated = object.clone();
        }
        let mut changed = false;
        if !args.check && !changes.is_empty() {
            let original = fs::read(&path).map_err(|error| {
                CmdError::data(format!("cannot read {}: {error}", path.display()))
            })?;
            let backup = path.with_extension("json.bak");
            fs::write(&backup, &original).map_err(|error| {
                CmdError::data(format!("cannot back up {}: {error}", path.display()))
            })?;
            let mut text = serde_json::to_string_pretty(&Value::Object(updated.clone()))
                .map_err(|error| CmdError::data(error.to_string()))?;
            text.push('\n');
            atomic_write_text(&path, &text).map_err(|error| {
                CmdError::data(format!("cannot write {}: {error}", path.display()))
            })?;
            changed = true;
        }
        let value = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "kind": action,
            "id": id,
            "config_path": path.to_string_lossy(),
            "check": args.check,
            "applied": changed,
            "changes": changes,
            "backup": if changed { Some(path.with_extension("json.bak").to_string_lossy().into_owned()) } else { None },
            "files_moved": false,
            "note": if to_main {
                "switched the run config route to the main engine; model/engine files were not moved by this port"
            } else {
                "no Qwen4 v2 legacy tier update is offered; config unchanged"
            },
        });
        parse_output(
            output,
            value,
            if args.check {
                format!(
                    "would update {id}: {}",
                    if changes.is_empty() {
                        "already current".to_string()
                    } else {
                        changes.join(", ")
                    }
                )
            } else if changed {
                format!("updated {id}: {}", changes.join(", "))
            } else {
                format!("{id} is already current")
            },
        )
    })();
    emit_ok(result, output)
}

fn models_import(args: ModelsImportArgs) -> ExitCode {
    let output = args.output.format();
    let _ = args.plan;
    let result = (|| -> CmdResult<(String, u8)> {
        if !args.path.is_absolute() {
            return Err(CmdError::input("model import path must be absolute"));
        }
        if fs::metadata(&args.path).is_err() {
            return Err(CmdError::data(
                "model import path does not exist (or is a link to something that is gone)",
            ));
        }
        let options = ScanOptions {
            verify: VerifyMode::None,
            dest: None,
        };
        let scan = model_scan::scan_with_options(&args.path, &options);
        let mut plan = serde_json::to_value(&scan)
            .map_err(|error| CmdError::new(2, format!("could not encode plan: {error}")))?;
        let ok = scan.ok && scan.issues.is_empty();
        if let Value::Object(map) = &mut plan {
            map.insert("source".into(), json!(args.path.to_string_lossy()));
            map.insert("scope".into(), json!("local_model_scan_preview"));
            map.insert("would_write".into(), json!(false));
            map.insert("adoption_supported".into(), json!(true));
            map.insert(
                "adoptable_sets".into(),
                json!(scan.sets.iter().filter(|set| !set.files.is_empty()).count()),
            );
            map.insert(
                "adoption_requires".into(),
                json!([
                    "--write",
                    "--install-dir ABS_DIR",
                    "--template RUN_CONFIG.json"
                ]),
            );
            map.insert("execution_compatibility".into(), json!("unverified"));
            let adoptable = scan.sets.iter().filter(|set| !set.files.is_empty()).count();
            let classification = if ok && adoptable > 0 {
                "complete_set"
            } else if scan.sets.is_empty() {
                "unrecognized"
            } else {
                "incomplete_set"
            };
            let first_set = scan.sets.first().filter(|set| !set.files.is_empty());
            let first_native = first_set
                .and_then(|set| set.files.first())
                .map(|file| file.path.to_string_lossy().into_owned());
            let platform = Platform::current();
            let found = discovery::discover(&platform, None, args.install_dir.as_deref());
            let already_set_up = found.models.iter().any(|model| {
                let Some(config) = &model.config else {
                    return false;
                };
                let matches_name =
                    first_set.is_some_and(|set| model.name.as_deref() == Some(set.name.as_str()));
                let matches_path = first_native.as_ref().is_some_and(|native| {
                    fs::read_to_string(config)
                        .ok()
                        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
                        .and_then(|value| value.get("args").and_then(Value::as_array).cloned())
                        .is_some_and(|items| {
                            items
                                .iter()
                                .any(|item| item.as_str() == Some(native.as_str()))
                        })
                });
                matches_name || matches_path
            });
            let mut messages = Vec::new();
            if already_set_up {
                messages
                    .push("this model set is already set up in an existing run config".to_string());
            }
            match classification {
                "complete_set" => messages.push(format!(
                    "found {adoptable} complete model set(s); use --write --install-dir DIR --template RUN_CONFIG.json to adopt"
                )),
                "incomplete_set" => messages.push(
                    "the model set is incomplete (missing shards); complete the files before adopting".to_string(),
                ),
                _ => messages.push(
                    "no recognized model set was found; point the path at a GGUF/legacy model file or folder".to_string(),
                ),
            }
            map.insert("classification".into(), json!(classification));
            map.insert("already_set_up".into(), json!(already_set_up));
            map.insert("messages".into(), json!(messages));
            map.insert(
                "note".into(),
                json!("local model_scan preview/adoption classification; execution compatibility remains unverified"),
            );
        }
        if args.write {
            if args.plan {
                return Err(CmdError::input("--write and --plan are mutually exclusive"));
            }
            if !ok {
                return Err(CmdError::data(
                    "no complete model set was found; the import was not adopted",
                ));
            }
            let install_dir = args
                .install_dir
                .clone()
                .filter(|path| path.is_absolute())
                .ok_or_else(|| CmdError::input("--write requires an absolute --install-dir DIR"))?;
            let template_path = args.template.clone().ok_or_else(|| {
                CmdError::input(
                    "--write requires --template RUN_CONFIG.json (exe/tokenizer/args template)",
                )
            })?;
            let (template, _) =
                crate::a5_common::read_json_file(&template_path, "run config template")?;
            let Some(template_object) = template.as_object() else {
                return Err(CmdError::input("run config template must be a JSON object"));
            };
            let Some(set) = scan.sets.first().filter(|set| !set.files.is_empty()) else {
                return Err(CmdError::data(
                    "scan found no complete model set with files",
                ));
            };
            let native = set.files[0].path.to_string_lossy().into_owned();
            let mut config = template_object.clone();
            let mut args_list: Vec<String> = config
                .get("args")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let mut replaced = false;
            let mut index = 0;
            while index < args_list.len() {
                if args_list[index] == "--native" {
                    if index + 1 < args_list.len() {
                        args_list[index + 1] = native.clone();
                    } else {
                        args_list.push(native.clone());
                    }
                    replaced = true;
                    break;
                }
                index += 1;
            }
            if !replaced {
                args_list.push("--native".to_string());
                args_list.push(native.clone());
            }
            config.insert("args".to_string(), json!(args_list));
            config.insert("model_name".to_string(), json!(set.name));
            let safe_name: String = set
                .name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                        c
                    } else {
                        '-'
                    }
                })
                .collect();
            let config_path = install_dir.join(format!(
                "{}-{safe_name}.json",
                crate::a5_common::legacy_name()
            ));
            if config_path.exists() && !args.force {
                return Err(CmdError::input(format!(
                    "{} already exists; pass --force to replace it",
                    config_path.display()
                )));
            }
            fs::create_dir_all(&install_dir).map_err(|error| {
                CmdError::data(format!(
                    "could not create {}: {error}",
                    install_dir.display()
                ))
            })?;
            let mut text =
                serde_json::to_string_pretty(&Value::Object(config)).map_err(|error| {
                    CmdError::new(2, format!("could not encode adopted config: {error}"))
                })?;
            text.push('\n');
            atomic_write_text(&config_path, &text).map_err(|error| {
                CmdError::data(format!(
                    "could not write {}: {error}",
                    config_path.display()
                ))
            })?;
            let envelope = json!({
                "schema_version": SCHEMA_VERSION,
                "ok": true,
                "kind": "models_import_write",
                "adopted": true,
                "config_path": config_path.to_string_lossy(),
                "install_dir": install_dir.to_string_lossy(),
                "template": template_path.to_string_lossy(),
                "model_path": native,
                "model_name": set.name,
                "files": set.files.iter().map(|file| file.path.to_string_lossy()).collect::<Vec<_>>(),
                "note": "wrote a run config referencing the existing model files; model files were not copied or moved",
            });
            let human = format!(
                "adopted {} -> {} (model files untouched)",
                set.name,
                config_path.display()
            );
            return parse_output(output, envelope, human).map(|text| (text, 0));
        }
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": ok,
            "plan": plan,
        });
        let mut human = vec![format!(
            "{} file(s): {}",
            scan.files.len(),
            if ok {
                "plausible"
            } else {
                "invalid_or_incomplete"
            }
        )];
        for issue in &scan.issues {
            human.push(format!("  issue  {:?}  {}", issue.code, issue.message));
        }
        for missing in &scan.missing {
            human.push(format!("  missing  {}", missing.name));
        }
        for message in plan
            .get("messages")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(text) = message.as_str() {
                human.push(format!("  {text}"));
            }
        }
        human.push("No files changed (scan preview only unless --write is given)".to_string());
        let text = parse_output(output, envelope, human.join("\n"))?;
        Ok((text, if ok { 0 } else { 5 }))
    })();
    emit(result, output)
}

fn models_unported(action: &str, output: OutputFormat, detail: &str) -> ExitCode {
    emit(
        Err(CmdError::new(
            5,
            format!("{action} is not ported: {detail}"),
        )),
        output,
    )
}

#[allow(clippy::redundant_closure_call)]
fn models_move(args: ModelsMoveArgs) -> ExitCode {
    let output = args.format();
    if args.plan {
        let target = args
            .to
            .clone()
            .or_else(|| args.source.clone())
            .unwrap_or_else(|| "(current models folder)".to_owned());
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_move_plan",
            "plan": {
                "from": args.source, "to": target, "install_dir": args.install_dir.as_ref().map(|p| p.to_string_lossy()),
                "would_move": true, "moved": false, "files": [],
                "note": "read-only move plan; copy/verify/move requires the full move command",
            },
        });
        let result = parse_output(
            output,
            value,
            format!("models move plan: {target} (read-only)"),
        );
        return emit_ok(result, output);
    }
    if args.status {
        let result = (|| -> CmdResult<String> {
            let value = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "models_move_status",
                "status": "idle", "moved": false, "interrupted": false,
                "note": "models move copy/verify journal is not in progress",
            });
            parse_output(
                output,
                value,
                "models move: idle (no interrupted move)".to_owned(),
            )
        })();
        return emit_ok(result, output);
    }
    let _ = (
        &args.to,
        args.resume,
        args.leave,
        &args.source,
        &args.install_dir,
        args.plan,
        &args.cancel_file,
    );
    models_unported(
        "models move",
        output,
        "the move journal/copy/verify flow is not ported and no file was moved",
    )
}

// ---------------------------------------------------------------------------
// profile (fully local, mirrors legacy_control/profiles.py)
// ---------------------------------------------------------------------------

#[derive(Debug, Parser)]
#[command(
    name = "bitinf profile create",
    about = "Save a named profile from an installed run config",
    disable_version_flag = true
)]
struct ProfileCreateArgs {
    name: String,
    #[arg(long = "from-config", value_name = "CONFIG.json", required = true)]
    from_config: PathBuf,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(
    name = "bitinf profile set",
    about = "Set typed serving overrides, e.g. parallel=8",
    disable_version_flag = true
)]
struct ProfileSetArgs {
    name: String,
    #[arg(required = true)]
    assignments: Vec<String>,
    /// Show changes without saving
    #[arg(long)]
    plan: bool,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(
    name = "bitinf profile use-config",
    about = "Point a saved profile at another run config file",
    disable_version_flag = true
)]
struct ProfileUseConfigArgs {
    name: String,
    #[arg(long = "from-config", value_name = "CONFIG.json", required = true)]
    from_config: PathBuf,
    #[arg(long)]
    plan: bool,
    #[arg(long, value_name = "REVISION")]
    if_revision: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf profile edit", disable_version_flag = true)]
struct ProfileNameArgs {
    name: String,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf profile rollback", disable_version_flag = true)]
struct ProfileRollbackArgs {
    name: String,
    #[arg(long, value_name = "REVISION", required = true)]
    to: String,
    #[command(flatten)]
    output: OutArgs,
}

fn profile_path(platform: &Platform, name: &str) -> PathBuf {
    profile_dir(platform).join(format!("{name}.json"))
}

fn ensure_private_dir(path: &Path) -> CmdResult<()> {
    fs::create_dir_all(path).map_err(|error| {
        CmdError::data(format!(
            "could not create profile directory {}: {error}",
            path.display()
        ))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700)).map_err(|error| {
            CmdError::data(format!(
                "could not protect profile directory {}: {error}",
                path.display()
            ))
        })?;
    }
    Ok(())
}

fn profile_bytes(value: &Value) -> CmdResult<Vec<u8>> {
    let mut text = json_pretty(value)?;
    text.push('\n');
    if text.len() > MAX_JSON_BYTES as usize {
        return Err(CmdError::data("profile is larger than 1 MiB"));
    }
    Ok(text.into_bytes())
}

fn revision(bytes: &[u8]) -> String {
    bitinf_control::feed_fetch::sha256_hex(bytes)[..16].to_string()
}

fn atomic_write_file(path: &Path, bytes: &[u8]) -> CmdResult<()> {
    let Some(parent) = path.parent() else {
        return Err(CmdError::data("profile path has no parent directory"));
    };
    ensure_private_dir(parent)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("profile");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp = parent.join(format!(".{name}-{}-{nanos}.tmp", std::process::id()));
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&temp)
        .map_err(|error| CmdError::data(format!("could not create profile temp file: {error}")))?;
    if let Err(error) = file.write_all(bytes).and_then(|_| file.sync_all()) {
        let _ = fs::remove_file(&temp);
        return Err(CmdError::data(format!("could not write profile: {error}")));
    }
    drop(file);
    if let Err(error) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(CmdError::data(format!(
            "could not replace profile {}: {error}",
            path.display()
        )));
    }
    Ok(())
}

fn validate_run_config_file(path: &Path, label: &str) -> CmdResult<()> {
    RunConfig::load_model_config(path)
        .map(|_| ())
        .map_err(|error| CmdError::data(format!("cannot read {label} {}: {error}", path.display())))
}

fn canonical_source(path: &Path, label: &str) -> CmdResult<PathBuf> {
    let source =
        fs::canonicalize(path).map_err(|_| CmdError::data(format!("{label} is unavailable")))?;
    validate_run_config_file(&source, label)?;
    Ok(source)
}

fn short_revision(full: &str) -> String {
    full.chars().take(16).collect()
}

fn record_revision(record: &ProfileRecord) -> String {
    short_revision(&record.revision)
}

fn save_profile(
    platform: &Platform,
    name: &str,
    proposed: &Value,
    expected_revision: &str,
) -> CmdResult<ProfileRecord> {
    validate_name("profile", name)?;
    validate_profile_value(proposed, Some(name))?;
    let record = load_saved_profile(platform, name)?;
    if record_revision(&record) != expected_revision {
        return Err(CmdError::new(
            6,
            "profile changed during edit; reload it before saving",
        ));
    }
    let source = proposed["source_config"]
        .as_str()
        .map(PathBuf::from)
        .unwrap_or_default();
    validate_run_config_file(&source, "run config")?;
    if record.value == *proposed {
        let mut unchanged = record;
        unchanged.revision = record_revision(&unchanged);
        return Ok(unchanged);
    }
    let bytes = profile_bytes(proposed)?;
    let old = fs::read(&record.path).map_err(|error| {
        CmdError::data(format!(
            "could not read profile {}: {error}",
            record.path.display()
        ))
    })?;
    if revision(&old) != record_revision(&record) {
        return Err(CmdError::new(
            6,
            "profile changed during edit; reload it before saving",
        ));
    }
    let history = profile_dir(platform).join(".history").join(name);
    ensure_private_dir(&history)?;
    let old_path = history.join(format!("{}.json", record_revision(&record)));
    if !old_path.exists() {
        atomic_write_file(&old_path, &old)?;
    }
    atomic_write_file(&record.path, &bytes)?;
    let mut saved = load_saved_profile(platform, name)?;
    saved.revision = record_revision(&saved);
    Ok(saved)
}

fn parse_assignment(text: &str) -> CmdResult<(String, Value)> {
    let Some((key, raw)) = text.split_once('=') else {
        return Err(CmdError::input(
            "expected one of batch_groups, batch_telemetry, host, max_queue, offline, parallel, port, queue_timeout as KEY=VALUE",
        ));
    };
    let supported = matches!(
        key,
        "host"
            | "port"
            | "parallel"
            | "batch_groups"
            | "max_queue"
            | "queue_timeout"
            | "offline"
            | "batch_telemetry"
    );
    if !supported {
        return Err(CmdError::input(
            "expected one of batch_groups, batch_telemetry, host, max_queue, offline, parallel, port, queue_timeout as KEY=VALUE",
        ));
    }
    let value = match key {
        "port" | "parallel" | "max_queue" => {
            let number: i64 = raw
                .parse()
                .map_err(|_| CmdError::input(format!("{key} must be a whole number")))?;
            json!(number)
        }
        "queue_timeout" => {
            let number: f64 = raw
                .parse()
                .map_err(|_| CmdError::input("queue_timeout must be a number of seconds"))?;
            if !number.is_finite() {
                return Err(CmdError::input(
                    "queue_timeout must be finite seconds in 0.1..600",
                ));
            }
            json!(number)
        }
        "batch_groups" => {
            if raw == "auto" {
                json!("auto")
            } else {
                let number: i64 = raw.parse().map_err(|_| {
                    CmdError::input("batch_groups must be auto or a positive whole number")
                })?;
                json!(number)
            }
        }
        "offline" | "batch_telemetry" => {
            if raw != "true" && raw != "false" {
                return Err(CmdError::input(format!("{key} must be true or false")));
            }
            json!(raw == "true")
        }
        _ => json!(raw),
    };
    let mut map = Map::new();
    map.insert(key.to_string(), value.clone());
    validate_overrides(&Value::Object(map))?;
    Ok((key.to_string(), value))
}

fn hand_set_of(fields: &ProfileFields) -> BTreeSet<String> {
    fields
        .hand_set
        .clone()
        .unwrap_or_default()
        .into_iter()
        .collect()
}

fn with_hand_set(current: &Value, proposed: &Value) -> Value {
    let before = current
        .get("overrides")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let after = proposed
        .get("overrides")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let current_hand: BTreeSet<String> = current
        .get("hand_set")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .filter(|key| after.contains_key(*key))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let mut marked = current_hand;
    for (key, value) in &after {
        if before.get(key) != Some(value) {
            marked.insert(key.clone());
        }
    }
    let mut out = proposed.as_object().cloned().unwrap_or_default();
    out.remove("hand_set");
    if !marked.is_empty() {
        out.insert(
            "hand_set".into(),
            json!(marked.into_iter().collect::<Vec<_>>()),
        );
    }
    Value::Object(out)
}

fn profile_create(args: ProfileCreateArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        validate_name("profile", &args.name)?;
        let source = canonical_source(&args.from_config, "run config")?;
        let profile = json!({
            "schema_version": 1,
            "id": args.name,
            "source_config": source.to_string_lossy(),
            "overrides": {},
        });
        validate_profile_value(&profile, Some(&args.name))?;
        ensure_private_dir(&profile_dir(&platform))?;
        let path = profile_path(&platform, &args.name);
        if fs::symlink_metadata(&path).is_ok() {
            return Err(CmdError::input(format!(
                "profile {:?} already exists",
                args.name
            )));
        }
        let bytes = profile_bytes(&profile)?;
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&path).map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                CmdError::input(format!("profile {:?} already exists", args.name))
            } else {
                CmdError::data(format!("could not save profile: {error}"))
            }
        })?;
        if let Err(error) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
            let _ = fs::remove_file(&path);
            return Err(CmdError::data(format!("could not save profile: {error}")));
        }
        let rev = revision(&bytes);
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "profile": profile,
            "revision": rev,
        });
        parse_output(
            output,
            envelope,
            format!("Saved profile {} at revision {rev}", args.name),
        )
    })();
    emit_ok(result, output)
}

#[allow(clippy::redundant_closure_call)]
fn profile_list(args: SimpleArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let dir = profile_dir(&platform);
        let mut items = Vec::new();
        if let Ok(entries) = fs::read_dir(&dir) {
            let mut names: Vec<String> = entries
                .flatten()
                .filter_map(|entry| {
                    let path = entry.path();
                    if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                        return None;
                    }
                    let stem = path.file_stem()?.to_str()?.to_string();
                    crate::a5_common::valid_name(&stem).then_some(stem)
                })
                .collect();
            names.sort();
            for name in names {
                match load_saved_profile(&platform, &name) {
                    Ok(record) => items.push(json!({
                        "id": name,
                        "revision": record_revision(&record),
                        "source_config": record.fields.source_config.to_string_lossy(),
                    })),
                    Err(error) => items.push(json!({"id": name, "error": error.message})),
                }
            }
        }
        let mut human: Vec<String> = items
            .iter()
            .map(|item| {
                format!(
                    "{}  {}",
                    item["id"].as_str().unwrap_or(""),
                    item.get("revision")
                        .and_then(Value::as_str)
                        .or_else(|| item.get("error").and_then(Value::as_str))
                        .unwrap_or("")
                )
            })
            .collect();
        if human.is_empty() {
            human.push("No saved profiles".to_string());
        }
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "profiles": items,
        });
        parse_output(output, envelope, human.join("\n"))
    })();
    emit_ok(result, output)
}

fn profile_set(args: ProfileSetArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        validate_name("profile", &args.name)?;
        let record = load_saved_profile(&platform, &args.name)?;
        let mut changes = Vec::new();
        for assignment in &args.assignments {
            changes.push(parse_assignment(assignment)?);
        }
        let before_overrides = record.value["overrides"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let mut proposed = record.value.clone();
        let overrides = proposed["overrides"].as_object_mut().expect("validated");
        let mut changed_keys = BTreeSet::new();
        for (key, value) in &changes {
            overrides.insert(key.clone(), value.clone());
            changed_keys.insert(key.clone());
        }
        let mut marked = hand_set_of(&record.fields);
        if let Some(hand) = record.fields.hand_set.as_ref() {
            for key in hand {
                if overrides.contains_key(key) {
                    marked.insert(key.clone());
                }
            }
        } else {
            // legacy's with_hand_set keeps previously marked keys and marks
            // every key this change set or changed.
            let original_overrides = before_overrides;
            for (key, value) in overrides {
                if original_overrides.get(key) != Some(value) {
                    marked.insert(key.clone());
                }
            }
        }
        marked.extend(changed_keys);
        proposed["hand_set"] = json!(marked.into_iter().collect::<Vec<_>>());
        validate_profile_value(&proposed, Some(&args.name))?;
        let before = record.fields.overrides.clone();
        let after = proposed["overrides"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let mut change_map = Map::new();
        for (key, value) in &after {
            if before.get(key) != Some(value) {
                change_map.insert(
                    key.clone(),
                    json!({
                        "before": before.get(key).cloned().unwrap_or(Value::Null),
                        "after": value,
                    }),
                );
            }
        }
        let would_save = !change_map.is_empty();
        if args.plan {
            let envelope = json!({
                "schema_version": SCHEMA_VERSION,
                "ok": true,
                "profile": args.name,
                "revision": record_revision(&record),
                "changes": Value::Object(change_map),
                "would_save": would_save,
            });
            let pretty = json_pretty(&envelope)?;
            return parse_output(output, envelope, pretty);
        }
        let saved = save_profile(&platform, &args.name, &proposed, &record_revision(&record))?;
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "profile": saved.value,
            "previous_revision": record_revision(&record),
            "revision": saved.revision,
            "changes": Value::Object(change_map),
        });
        let mut human = vec![format!(
            "Saved profile {}: {} -> {}",
            args.name,
            record_revision(&record),
            saved.revision
        )];
        for (key, value) in envelope["changes"].as_object().into_iter().flatten() {
            human.push(format!(
                "  {key}: {} -> {}",
                value["before"], value["after"]
            ));
        }
        parse_output(output, envelope, human.join("\n"))
    })();
    emit_ok(result, output)
}

fn profile_use_config(args: ProfileUseConfigArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        validate_name("profile", &args.name)?;
        let record = load_saved_profile(&platform, &args.name)?;
        let source = canonical_source(&args.from_config, "run config")?;
        let mut proposed = record.value.clone();
        proposed["source_config"] = json!(source.to_string_lossy());
        validate_profile_value(&proposed, Some(&args.name))?;
        if let Some(expected) = &args.if_revision {
            if expected != &record_revision(&record) {
                return Err(CmdError::new(
                    6,
                    "profile changed after preview; plan it again before selecting a config",
                ));
            }
        }
        let before = record.value["source_config"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let after = source.to_string_lossy().into_owned();
        let model_name = RunConfig::load_model_config(&source)
            .ok()
            .and_then(|run| run.model_name.clone());
        if args.plan {
            let envelope = json!({
                "schema_version": SCHEMA_VERSION,
                "ok": true,
                "profile": args.name,
                "revision": record_revision(&record),
                "source_config": {"before": before, "after": after},
                "model_name": model_name,
                "would_save": before != after,
            });
            return parse_output(output, envelope, format!("Config: {before} -> {after}"));
        }
        let saved = save_profile(&platform, &args.name, &proposed, &record_revision(&record))?;
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "profile": saved.value,
            "previous_revision": record_revision(&record),
            "revision": saved.revision,
            "source_config": {"before": before, "after": after},
        });
        parse_output(
            output,
            envelope,
            format!(
                "Saved source config for {}: {} -> {}; running instance unchanged",
                args.name, before, after
            ),
        )
    })();
    emit_ok(result, output)
}

fn profile_history(args: ProfileNameArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        validate_name("profile", &args.name)?;
        let record = load_saved_profile(&platform, &args.name)?;
        let dir = profile_dir(&platform).join(".history").join(&args.name);
        let mut entries: Vec<(String, f64)> = Vec::new();
        if let Ok(read) = fs::read_dir(&dir) {
            for entry in read.flatten() {
                let path = entry.path();
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                if stem.len() != 16 || !stem.bytes().all(|b| b.is_ascii_hexdigit()) {
                    continue;
                }
                let Ok(meta) = fs::symlink_metadata(&path) else {
                    continue;
                };
                if meta.file_type().is_symlink() || !meta.is_file() {
                    continue;
                }
                let saved_at = meta
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);
                entries.push((stem.to_string(), saved_at));
            }
        }
        entries.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut rows = vec![json!({"revision": record_revision(&record), "current": true})];
        for (rev, saved_at) in entries {
            if rev != record_revision(&record) {
                rows.push(json!({"revision": rev, "saved_at": saved_at}));
            }
        }
        let human = rows
            .iter()
            .map(|row| {
                format!(
                    "{}  {}",
                    row["revision"].as_str().unwrap_or(""),
                    if row.get("current").and_then(Value::as_bool) == Some(true) {
                        "current"
                    } else {
                        "saved"
                    }
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "profile": args.name,
            "history": rows,
        });
        parse_output(output, envelope, human)
    })();
    emit_ok(result, output)
}

fn profile_rollback(args: ProfileRollbackArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        validate_name("profile", &args.name)?;
        if args.to.len() != 16 || !args.to.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CmdError::input(
                "rollback target must be a full 16-character revision",
            ));
        }
        let record = load_saved_profile(&platform, &args.name)?;
        let path = profile_dir(&platform)
            .join(".history")
            .join(&args.name)
            .join(format!("{}.json", args.to));
        let meta = fs::symlink_metadata(&path).map_err(|error| {
            if error.kind() == io::ErrorKind::NotFound {
                CmdError::data(format!("profile revision {} was not found", args.to))
            } else {
                CmdError::data(format!("cannot read profile history: {error}"))
            }
        })?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(CmdError::data("profile history must be a regular file"));
        }
        if meta.len() > MAX_JSON_BYTES {
            return Err(CmdError::data("profile is larger than 1 MiB"));
        }
        let bytes = fs::read(&path)
            .map_err(|error| CmdError::data(format!("cannot read profile history: {error}")))?;
        if revision(&bytes) != args.to {
            return Err(CmdError::data(
                "profile history content does not match its revision",
            ));
        }
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| CmdError::data("cannot read profile history (UTF-8)"))?;
        let value: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
            .map_err(|_| CmdError::data("cannot read profile history (JSON)"))?;
        validate_profile_value(&value, Some(&args.name))?;
        let saved = save_profile(&platform, &args.name, &value, &record_revision(&record))?;
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "profile": saved.value,
            "previous_revision": record_revision(&record),
            "revision": saved.revision,
        });
        parse_output(
            output,
            envelope,
            format!(
                "Restored profile {}: {} -> {}; running instances are unchanged",
                args.name,
                record_revision(&record),
                saved.revision
            ),
        )
    })();
    emit_ok(result, output)
}

fn split_editor(command: &str) -> Vec<String> {
    command
        .split_whitespace()
        .map(str::to_string)
        .collect::<Vec<_>>()
}

fn profile_edit(args: ProfileNameArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        validate_name("profile", &args.name)?;
        let record = load_saved_profile(&platform, &args.name)?;
        let editor = platform
            .env_value("VISUAL")
            .filter(|value| !value.trim().is_empty())
            .or_else(|| {
                platform
                    .env_value("EDITOR")
                    .filter(|value| !value.trim().is_empty())
            })
            .ok_or_else(|| CmdError::input("set VISUAL or EDITOR, or use profile set"))?;
        let parts = split_editor(editor);
        if parts.is_empty() {
            return Err(CmdError::input("VISUAL or EDITOR is empty"));
        }
        let dir = profile_dir(&platform);
        ensure_private_dir(&dir)?;
        let temp = dir.join(format!(
            ".{}-edit-{}.json",
            args.name,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let current_bytes = profile_bytes(&record.value)?;
        atomic_write_file(&temp, &current_bytes)?;
        let status = ProcessCommand::new(&parts[0])
            .args(&parts[1..])
            .arg(&temp)
            .status()
            .map_err(|error| CmdError::data(format!("could not start editor: {error}")))?;
        if !status.success() {
            let code = status.code().unwrap_or(1);
            return Err(CmdError::new(
                6,
                format!(
                    "editor exited with status {code}; draft kept at {}",
                    temp.display()
                ),
            ));
        }
        let text = fs::read_to_string(&temp).map_err(|error| {
            CmdError::data(format!(
                "edited profile is not readable ({error}); draft kept at {}",
                temp.display()
            ))
        })?;
        let proposed: Value =
            serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|error| {
                CmdError::data(format!(
                    "edited profile is not valid JSON ({error}); draft kept at {}",
                    temp.display()
                ))
            })?;
        let hand_unchanged = proposed.get("hand_set").cloned().unwrap_or(Value::Null)
            == record.value.get("hand_set").cloned().unwrap_or(Value::Null);
        let proposed = if hand_unchanged && proposed.get("overrides").is_some_and(Value::is_object)
        {
            with_hand_set(&record.value, &proposed)
        } else {
            proposed
        };
        let saved = match save_profile(&platform, &args.name, &proposed, &record_revision(&record))
        {
            Ok(saved) => saved,
            Err(error) => {
                return Err(CmdError::new(
                    error.code,
                    format!("{}; draft kept at {}", error.message, temp.display()),
                ))
            }
        };
        let _ = fs::remove_file(&temp);
        let mut changes = Map::new();
        for key in saved
            .value
            .as_object()
            .map(|m| m.keys().cloned().collect::<Vec<_>>())
            .unwrap_or_default()
        {
            let before = record.value.get(&key).cloned().unwrap_or(Value::Null);
            let after = saved.value.get(&key).cloned().unwrap_or(Value::Null);
            if before != after {
                changes.insert(key, json!({"before": before, "after": after}));
            }
        }
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "profile": saved.value,
            "previous_revision": record_revision(&record),
            "revision": saved.revision,
            "changes": Value::Object(changes),
        });
        parse_output(
            output,
            envelope,
            format!(
                "Saved profile {}: {} -> {}",
                args.name,
                record_revision(&record),
                saved.revision
            ),
        )
    })();
    emit_ok(result, output)
}

// ---------------------------------------------------------------------------
// runtime (live daemon actions are not ported: typed honest errors)
// ---------------------------------------------------------------------------

#[derive(Debug, Parser)]
#[command(name = "bitinf runtime start", disable_version_flag = true)]
struct RuntimeStartArgs {
    #[arg(long, required = true)]
    profile: String,
    #[arg(long, value_name = "PID")]
    die_with_pid: Option<i64>,
    #[arg(long)]
    plan: bool,
    #[arg(long, default_value_t = 300.0)]
    wait: f64,
    #[arg(long, default_value_t = 30.0)]
    shutdown_timeout: f64,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf runtime status", disable_version_flag = true)]
struct RuntimeProfileArgs {
    #[arg(long, required = true)]
    profile: String,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf runtime verify", disable_version_flag = true)]
struct RuntimeVerifyArgs {
    #[arg(long, required = true)]
    profile: String,
    #[arg(long, default_value_t = 300.0)]
    wait: f64,
    #[arg(long)]
    load: bool,
    #[arg(long)]
    plan: bool,
    #[arg(long, value_name = "OWNER_ID")]
    if_owner_id: Option<String>,
    #[arg(long, value_name = "INSTANCE_ID")]
    if_instance_id: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf runtime stop", disable_version_flag = true)]
struct RuntimeStopArgs {
    #[arg(long, required = true)]
    profile: String,
    #[arg(long)]
    plan: bool,
    #[arg(long, default_value_t = 330.0)]
    wait: f64,
    #[arg(long, value_name = "OWNER_ID")]
    if_owner_id: Option<String>,
    #[arg(long, value_name = "INSTANCE_ID")]
    if_instance_id: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf runtime cleanup", disable_version_flag = true)]
struct RuntimeCleanupArgs {
    #[arg(long)]
    profile: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(name = "bitinf runtime restart", disable_version_flag = true)]
struct RuntimeRestartArgs {
    #[arg(long, required = true)]
    profile: String,
    #[arg(long)]
    plan: bool,
    #[arg(long)]
    allow_source_switch: bool,
    #[arg(long)]
    allow_source_migration: bool,
    #[arg(long, default_value_t = 1000.0)]
    wait: f64,
    #[arg(long, default_value_t = 300.0)]
    startup_wait: f64,
    #[arg(long, value_name = "REVISION")]
    if_profile_revision: Option<String>,
    #[arg(long, value_name = "OWNER_ID")]
    if_owner_id: Option<String>,
    #[arg(long, value_name = "INSTANCE_ID")]
    if_instance_id: Option<String>,
    #[arg(long, value_name = "SHA256")]
    if_source_sha256: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

#[derive(Debug, Parser)]
#[command(
    name = "bitinf runtime monitor",
    disable_version_flag = true,
    hide = true
)]
struct RuntimeMonitorArgs {
    #[arg(long, required = true)]
    profile: String,
    #[arg(long, required = true)]
    owner_pid: i64,
    #[arg(long, default_value_t = 500)]
    poll_ms: u64,
    #[command(flatten)]
    output: OutArgs,
}

fn runtime_state(platform: &Platform, profile: &str) -> CmdResult<Value> {
    let path = crate::launch_cmd::launch_state_path(platform, profile);
    let (state, _) = crate::a5_common::read_json_file(&path, "launch state").map_err(|error| {
        CmdError::data(format!(
            "no owned instance for profile {profile}: {}",
            error.message
        ))
    })?;
    let pid = state
        .get("pid")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok());
    let running = pid.is_some_and(crate::launch_cmd::pid_alive);
    let source_sha256 = state
        .get("config")
        .and_then(Value::as_str)
        .and_then(|config| fs::read(config).ok())
        .map(|bytes| bitinf_control::feed_fetch::sha256_hex(&bytes));
    Ok(json!({
        "profile": profile,
        "state_file": path.to_string_lossy(),
        "pid": pid,
        "running": running,
        "url": state.get("url").cloned().unwrap_or(Value::Null),
        "program": state.get("program").cloned().unwrap_or(Value::Null),
        "owner_id": state.get("owner_id").cloned().unwrap_or(Value::Null),
        "instance_id": state.get("instance_id").cloned().unwrap_or(Value::Null),
        "source_sha256": source_sha256,
        "state": state,
    }))
}

fn runtime_health(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("http://") else {
        return false;
    };
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, "/v1/models"),
    };
    let Ok(address) = authority
        .to_socket_addrs()
        .ok()
        .and_then(|mut items| items.next())
        .ok_or(())
    else {
        return false;
    };
    let Ok(mut stream) =
        std::net::TcpStream::connect_timeout(&address, std::time::Duration::from_secs(2))
    else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(3)));
    let request = format!("GET {path} HTTP/1.1\r\nHost: {authority}\r\nConnection: close\r\n\r\n");
    if stream.write_all(request.as_bytes()).is_err() {
        return false;
    }
    let mut first = String::new();
    let mut buffer = [0u8; 256];
    if let Ok(count) = std::io::Read::read(&mut stream, &mut buffer) {
        first = String::from_utf8_lossy(&buffer[..count]).into_owned();
    }
    first
        .lines()
        .next()
        .is_some_and(|line| line.contains(" 200 "))
}

fn runtime_watch_owner(
    platform: &Platform,
    profile: &str,
    owner_pid: i64,
    poll_ms: u64,
) -> CmdResult<Value> {
    if owner_pid <= 0 {
        return Err(CmdError::input("--owner-pid must be a positive process id"));
    }
    let poll = std::time::Duration::from_millis(poll_ms.clamp(10, 60_000));
    while u32::try_from(owner_pid).ok().is_some_and(process_alive) {
        std::thread::sleep(poll);
    }
    let stopped = match crate::launch_cmd::stop_recorded_launch(platform, profile) {
        Ok(value) => Some(value),
        Err(error) if error.message.contains("no recorded launch") => None,
        Err(error) if error.code == 5 && error.message.contains("no owned instance") => None,
        Err(error) => return Err(error),
    };
    Ok(json!({
        "owner_pid": owner_pid,
        "owner_exited": true,
        "profile": profile,
        "stopped": stopped,
    }))
}

fn runtime_monitor(args: RuntimeMonitorArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let value = runtime_watch_owner(&platform, &args.profile, args.owner_pid, args.poll_ms)?;
        parse_output(
            output,
            value,
            format!(
                "runtime monitor for {}: owner pid {} exited; detached serve stopped",
                args.profile, args.owner_pid
            ),
        )
    })();
    emit_ok(result, output)
}

fn runtime_precondition(
    state: &Value,
    owner_id: Option<&String>,
    instance_id: Option<&String>,
) -> CmdResult<()> {
    if let Some(expected) = owner_id {
        if state.get("owner_id").and_then(Value::as_str) != Some(expected.as_str()) {
            return Err(CmdError::new(
                6,
                format!(
                    "owner_changed: expected owner {expected}, current owner {}",
                    state
                        .get("owner_id")
                        .and_then(Value::as_str)
                        .unwrap_or("(none)")
                ),
            ));
        }
    }
    if let Some(expected) = instance_id {
        if state.get("instance_id").and_then(Value::as_str) != Some(expected.as_str()) {
            return Err(CmdError::new(
                6,
                format!(
                    "instance_changed: expected instance {expected}, current instance {}",
                    state
                        .get("instance_id")
                        .and_then(Value::as_str)
                        .unwrap_or("(none)")
                ),
            ));
        }
    }
    Ok(())
}

fn runtime_start(args: RuntimeStartArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        if !args.wait.is_finite() || args.wait <= 0.0 || args.wait > 3600.0 {
            return Err(CmdError::input(
                "--wait must be a finite number of seconds in (0, 3600]",
            ));
        }
        if !args.shutdown_timeout.is_finite()
            || args.shutdown_timeout <= 0.0
            || args.shutdown_timeout > 300.0
        {
            return Err(CmdError::input(
                "--shutdown-timeout must be in (0, 300] seconds",
            ));
        }
        if args.plan {
            let value = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "runtime_start_plan",
                "profile": args.profile, "plan": true, "would_start": true,
                "wait": args.wait, "shutdown_timeout": args.shutdown_timeout,
                "note": "starts a detached `bitinf serve` HTTP server; no engine is started by the plan",
            });
            return parse_output(
                output,
                value,
                format!(
                    "runtime start plan for {}: would start a detached HTTP server",
                    args.profile
                ),
            );
        }
        let started = crate::launch_cmd::start_detached_engine(
            &platform,
            &args.profile,
            args.wait.max(1.0),
            "127.0.0.1",
            None,
        )?;
        // Record the operator's shutdown timeout in the launch state so a later
        // runtime stop/restart enforces the same wait budget.
        let state_path = crate::launch_cmd::launch_state_path(&platform, &args.profile);
        if let Ok((mut state, _)) = crate::a5_common::read_json_file(&state_path, "launch state") {
            state["shutdown_timeout"] = json!(args.shutdown_timeout);
            if let Ok(mut text) = serde_json::to_string_pretty(&state) {
                text.push('\n');
                let _ = atomic_write_text(&state_path, &text);
            }
        }
        let mut monitor_pid: Option<u32> = None;
        if let Some(owner_pid) = args.die_with_pid {
            if let Ok(exe) = std::env::current_exe() {
                let mut command = ProcessCommand::new(exe);
                command
                    .arg("runtime")
                    .arg("monitor")
                    .arg("--profile")
                    .arg(&args.profile)
                    .arg("--owner-pid")
                    .arg(owner_pid.to_string())
                    .stdin(std::process::Stdio::null())
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null());
                if let Ok(child) = command.spawn() {
                    monitor_pid = Some(child.id());
                }
            }
            if let Ok((mut state, _)) =
                crate::a5_common::read_json_file(&state_path, "launch state")
            {
                state["die_with_pid"] = json!(owner_pid);
                state["monitor_pid"] = json!(monitor_pid);
                if let Ok(mut text) = serde_json::to_string_pretty(&state) {
                    text.push('\n');
                    let _ = atomic_write_text(&state_path, &text);
                }
            }
        }
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "runtime_start",
            "profile": args.profile, "started": started,
            "wait": args.wait, "shutdown_timeout": args.shutdown_timeout,
            "die_with_pid": args.die_with_pid, "monitor_pid": monitor_pid,
        });
        parse_output(
            output,
            value,
            format!(
                "runtime started for {}: {}",
                args.profile,
                started["url"].as_str().unwrap_or("")
            ),
        )
    })();
    emit_ok(result, output)
}

fn runtime_status(args: RuntimeProfileArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let mut state = match runtime_state(&platform, &args.profile) {
            Ok(state) => state,
            Err(error) if error.code == 5 => json!({
                "profile": args.profile,
                "state_file": crate::launch_cmd::launch_state_path(&platform, &args.profile).to_string_lossy(),
                "pid": Value::Null, "running": false, "url": Value::Null,
                "program": Value::Null, "state": "stopped",
            }),
            Err(error) => return Err(error),
        };
        let healthy = state["url"].as_str().is_some_and(runtime_health);
        state["healthy"] = json!(healthy);
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true,
            "kind": "runtime_status", "profile": args.profile, "state": if state["running"].as_bool() == Some(true) { "running" } else { "stopped" }, "status": state,
        });
        parse_output(
            output,
            value,
            format!(
                "runtime {}: running={} pid={} url={} healthy={}",
                args.profile, state["running"], state["pid"], state["url"], healthy
            ),
        )
    })();
    emit_ok(result, output)
}

fn runtime_verify(args: RuntimeVerifyArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<(String, u8)> {
        let state = match runtime_state(&platform, &args.profile) {
            Ok(state) => state,
            Err(error) if error.code == 5 => {
                return Err(CmdError::new(
                    6,
                    format!(
                        "no running instance for profile {}: {}",
                        args.profile, error.message
                    ),
                ));
            }
            Err(error) => return Err(error),
        };
        runtime_precondition(
            &state,
            args.if_owner_id.as_ref(),
            args.if_instance_id.as_ref(),
        )?;
        let url = state["url"].as_str().unwrap_or("");
        let healthy = state["running"].as_bool() == Some(true) && runtime_health(url);
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": healthy, "kind": "runtime_verify",
            "profile": args.profile, "verified": healthy, "plan": args.plan,
            "pid": state["pid"], "url": url, "load": args.load,
            "checks": [{"name": "owned process", "ok": state["running"].as_bool() == Some(true)},
                       {"name": "GET /v1/models 200", "ok": runtime_health(url)}],
        });
        let text = parse_output(
            output,
            value,
            format!(
                "runtime verify {}: {} (pid {}, url {})",
                args.profile,
                if healthy { "ok" } else { "failed" },
                state["pid"],
                url
            ),
        )?;
        Ok((text, if healthy { 0 } else { 1 }))
    })();
    emit(result, output)
}

fn runtime_stop(args: RuntimeStopArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        if !args.wait.is_finite() || args.wait <= 0.0 {
            return Err(CmdError::input(
                "--wait must be a positive number of seconds",
            ));
        }
        let state = match runtime_state(&platform, &args.profile) {
            Ok(state) => state,
            Err(error) if error.code == 5 => {
                return Err(CmdError::new(
                    6,
                    format!(
                        "no running instance for profile {}: {}",
                        args.profile, error.message
                    ),
                ));
            }
            Err(error) => return Err(error),
        };
        if args.plan {
            let value = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "runtime_stop_plan",
                "profile": args.profile, "plan": true, "status": state,
                "would_stop": state["running"],
            });
            return parse_output(
                output,
                value,
                format!(
                    "runtime stop plan for {}: pid {} running={}",
                    args.profile, state["pid"], state["running"]
                ),
            );
        }
        let stopped = crate::launch_cmd::stop_recorded_launch_with_wait(
            &platform,
            &args.profile,
            Some(args.wait),
        )?;
        let value = json!({"schema_version": SCHEMA_VERSION, "ok": true, "kind": "runtime_stop", "profile": args.profile, "stopped": stopped, "wait": args.wait});
        parse_output(
            output,
            value,
            format!(
                "runtime stopped for {}: pid {}",
                args.profile, stopped["pid"]
            ),
        )
    })();
    emit_ok(result, output)
}

fn runtime_restart(args: RuntimeRestartArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        if !args.wait.is_finite()
            || args.wait <= 0.0
            || !args.startup_wait.is_finite()
            || args.startup_wait <= 0.0
        {
            return Err(CmdError::input(
                "--wait and --startup-wait must be positive numbers of seconds",
            ));
        }
        let existing = runtime_state(&platform, &args.profile).unwrap_or(Value::Null);
        if let Some(expected) = &args.if_source_sha256 {
            let current = existing
                .get("source_sha256")
                .and_then(Value::as_str)
                .unwrap_or("");
            if !current.eq_ignore_ascii_case(expected) {
                return Err(CmdError::new(
                    6,
                    format!("source_changed_after_preview: expected {expected}, current {current}"),
                ));
            }
        }
        if args.plan {
            if existing["running"].as_bool() != Some(true) {
                return Err(CmdError::new(
                    3,
                    format!(
                        "no running instance for profile {} to restart",
                        args.profile
                    ),
                ));
            }
            let value = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "runtime_restart_plan",
                "profile": args.profile, "plan": true, "current": existing,
                "would_stop": existing["running"], "would_start": true,
            });
            return parse_output(
                output,
                value,
                format!(
                    "runtime restart plan for {}: stop={} start=true",
                    args.profile, existing["running"]
                ),
            );
        }
        let stopped = match crate::launch_cmd::stop_recorded_launch(&platform, &args.profile) {
            Ok(value) => Some(value),
            Err(error) if error.message.contains("no recorded launch") => None,
            Err(error) => return Err(error),
        };
        let started = crate::launch_cmd::start_detached_engine(
            &platform,
            &args.profile,
            args.startup_wait.max(1.0),
            "127.0.0.1",
            None,
        )?;
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "runtime_restart",
            "profile": args.profile, "restarted": true, "stopped": stopped, "started": started,
        });
        parse_output(
            output,
            value,
            format!(
                "runtime restarted for {}: {}",
                args.profile,
                started["url"].as_str().unwrap_or("")
            ),
        )
    })();
    emit_ok(result, output)
}

fn runtime_cleanup(args: RuntimeCleanupArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    #[allow(clippy::redundant_closure_call)]
    let result = (|| -> CmdResult<String> {
        let dir = crate::launch_cmd::launch_state_dir(&platform);
        let mut cleaned = Vec::new();
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                    continue;
                }
                let Ok((state, _)) = crate::a5_common::read_json_file(&path, "launch state") else {
                    continue;
                };
                let target = state
                    .get("target")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if let Some(profile) = &args.profile {
                    if &target != profile
                        && Path::new(&target).file_stem().and_then(|s| s.to_str())
                            != Some(profile.as_str())
                    {
                        continue;
                    }
                }
                let pid = state
                    .get("pid")
                    .and_then(Value::as_u64)
                    .and_then(|v| u32::try_from(v).ok());
                if !pid.is_some_and(crate::launch_cmd::pid_alive) {
                    let _ = fs::remove_file(&path);
                    cleaned.push(
                        json!({"target": target, "state_file": path.to_string_lossy(), "pid": pid}),
                    );
                }
            }
        }
        let value = json!({
            "schema_version": SCHEMA_VERSION, "ok": true, "kind": "runtime_cleanup",
            "profile": args.profile, "removed_stale": cleaned.len(), "cleaned": cleaned,
        });
        parse_output(
            output,
            value,
            format!(
                "runtime cleanup: removed {} stale launch state record(s)",
                cleaned.len()
            ),
        )
    })();
    emit_ok(result, output)
}

// ---------------------------------------------------------------------------
// connection set (mirrors legacy_control/connections.py propose/save)
// ---------------------------------------------------------------------------

#[derive(Debug, Parser)]
#[command(
    name = "bitinf connection set",
    about = "Edit one URL, prefix or credential reference of a saved connection",
    disable_version_flag = true
)]
struct ConnectionSetArgs {
    name: String,
    /// KEY=VALUE: url=ROOT, prefix=/PATH or credential_env=ENV_NAME
    assignment: String,
    /// Show the change without saving
    #[arg(long)]
    plan: bool,
    #[arg(long, value_name = "REVISION")]
    if_revision: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

fn connection_local_host(host: &str) -> bool {
    host == "localhost"
        || host == "::1"
        || host.ends_with(".localhost")
        || host
            .strip_prefix("127.")
            .is_some_and(|rest| !rest.is_empty() && rest.split('.').all(|part| !part.is_empty()))
}

fn connection_parse_port(raw: &str) -> CmdResult<u16> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CmdError::input("invalid server port"));
    }
    raw.parse::<u16>()
        .map_err(|_| CmdError::input("invalid server port"))
}

fn connection_server_url(raw: &str) -> CmdResult<String> {
    if raw.is_empty()
        || raw.chars().any(|c| c.is_whitespace() || c.is_control())
        || raw.contains('?')
        || raw.contains('#')
        || raw.contains('\\')
    {
        return Err(CmdError::input(
            "URL must be an http(s) server root without query or fragment",
        ));
    }
    let Some((scheme_raw, rest)) = raw.split_once("://") else {
        return Err(CmdError::input(
            "URL must be an http(s) server root without embedded credentials",
        ));
    };
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(CmdError::input(
            "URL must be an http(s) server root without embedded credentials",
        ));
    }
    if rest.is_empty() || rest.contains('@') {
        return Err(CmdError::input(
            "URL must be an http(s) server root without embedded credentials",
        ));
    }
    let authority = match rest.split_once('/') {
        Some((authority, "")) => authority,
        Some(_) => {
            return Err(CmdError::input(
                "URL must be the server root, without a path, query or fragment",
            ))
        }
        None => rest,
    };
    let (host, port) = if let Some(tail) = authority.strip_prefix('[') {
        let Some((host, after)) = tail.split_once(']') else {
            return Err(CmdError::input("invalid server host"));
        };
        let port = if after.is_empty() {
            None
        } else if let Some(raw_port) = after.strip_prefix(':') {
            Some(connection_parse_port(raw_port)?)
        } else {
            return Err(CmdError::input("invalid server port"));
        };
        (host.to_string(), port)
    } else {
        if authority.contains('[') || authority.contains(']') {
            return Err(CmdError::input("invalid server host"));
        }
        match authority.rsplit_once(':') {
            Some((host, raw_port)) if !host.contains(':') => {
                (host.to_string(), Some(connection_parse_port(raw_port)?))
            }
            Some(_) => return Err(CmdError::input("invalid server host")),
            None => (authority.to_string(), None),
        }
    };
    if host.is_empty() || host.chars().any(char::is_whitespace) {
        return Err(CmdError::input("invalid server host"));
    }
    let host = host.to_ascii_lowercase();
    if scheme != "https" && !connection_local_host(&host) {
        return Err(CmdError::input(
            "remote monitoring requires HTTPS or a local SSH tunnel",
        ));
    }
    let authority = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };
    let port = port.map(|port| format!(":{port}")).unwrap_or_default();
    Ok(format!("{scheme}://{authority}{port}"))
}

fn connection_prefix(value: &str) -> CmdResult<String> {
    if value.len() > 256 {
        return Err(CmdError::input(
            "connection prefix must be a short URL path",
        ));
    }
    if value.is_empty() || value == "/" {
        return Ok(String::new());
    }
    let mut parts = value.split('/');
    if parts.next() != Some("") {
        return Err(CmdError::input(
            "connection prefix must use simple /path segments without traversal",
        ));
    }
    let mut count = 0;
    for part in parts {
        count += 1;
        if part.is_empty()
            || matches!(part, "." | "..")
            || !part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'~' | b'-'))
        {
            return Err(CmdError::input(
                "connection prefix must use simple /path segments without traversal",
            ));
        }
    }
    if count == 0 {
        return Err(CmdError::input(
            "connection prefix must use simple /path segments without traversal",
        ));
    }
    Ok(value.to_string())
}

fn connection_credential(value: &str) -> CmdResult<String> {
    let mut bytes = value.bytes();
    let Some(first) = bytes.next() else {
        return Err(CmdError::input(
            "credential reference must be an ASCII environment variable name",
        ));
    };
    if !(first.is_ascii_alphabetic() || first == b'_')
        || value.len() > 128
        || bytes.any(|b| !(b.is_ascii_alphanumeric() || b == b'_'))
    {
        return Err(CmdError::input(
            "credential reference must be an ASCII environment variable name",
        ));
    }
    Ok(value.to_string())
}

fn validate_connection_local(value: &Value, expected: &str) -> CmdResult<Value> {
    let Some(object) = value.as_object() else {
        return Err(CmdError::data("connection has an unsupported schema"));
    };
    let keys: Vec<&str> = object.keys().map(String::as_str).collect();
    if keys != ["credential_env", "id", "prefix", "schema_version", "url"] {
        return Err(CmdError::data("connection has an unsupported schema"));
    }
    if !object["schema_version"].is_i64() || object["schema_version"].as_i64() != Some(1) {
        return Err(CmdError::data(
            "connection has an unsupported schema version",
        ));
    }
    let Some(id) = object["id"].as_str() else {
        return Err(CmdError::data("connection ID must be a name"));
    };
    validate_name("connection", id).map_err(|e| CmdError::data(e.message))?;
    if id != expected {
        return Err(CmdError::data("connection ID does not match its filename"));
    }
    let raw_url = object["url"]
        .as_str()
        .ok_or_else(|| CmdError::data("connection URL must be a safe server root"))?;
    let url = connection_server_url(raw_url)
        .map_err(|_| CmdError::data("connection URL must be a safe server root"))?;
    let raw_prefix = object["prefix"].as_str().ok_or_else(|| {
        CmdError::data("connection prefix must use simple /path segments without traversal")
    })?;
    let prefix = connection_prefix(raw_prefix)?;
    let raw_credential = object["credential_env"].as_str().ok_or_else(|| {
        CmdError::data("credential reference must be an ASCII environment variable name")
    })?;
    let credential =
        connection_credential(raw_credential).map_err(|e| CmdError::data(e.message))?;
    if url != raw_url || prefix != raw_prefix {
        return Err(CmdError::data("connection URL or prefix is not canonical"));
    }
    Ok(json!({
        "schema_version": 1,
        "id": id,
        "url": url,
        "prefix": prefix,
        "credential_env": credential,
    }))
}

fn load_connection_local(platform: &Platform, name: &str) -> CmdResult<(PathBuf, Value, String)> {
    validate_name("connection", name)?;
    let dir = connection_dir(platform)?;
    let path = dir.join(format!("{name}.json"));
    let meta = fs::symlink_metadata(&path).map_err(|_| {
        CmdError::data(format!(
            "connection {name:?} is not saved; use connection create"
        ))
    })?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() as usize > 4096 {
        return Err(CmdError::data(
            "connection file must be a private regular file under 4 KiB",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err(CmdError::data(
                "connection file must be a private regular file under 4 KiB",
            ));
        }
    }
    let bytes = fs::read(&path).map_err(|_| CmdError::data("connection file is unreadable"))?;
    let text =
        std::str::from_utf8(&bytes).map_err(|_| CmdError::data("connection file is unreadable"))?;
    let value: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .map_err(|_| CmdError::data("connection file has invalid values"))?;
    let validated = validate_connection_local(&value, name)
        .map_err(|_| CmdError::data("connection file has invalid values"))?;
    Ok((path, validated, revision(&bytes)))
}

fn connection_set(args: ConnectionSetArgs) -> ExitCode {
    let output = args.output.format();
    let platform = Platform::current();
    let result = (|| -> CmdResult<String> {
        let (path, current, old_revision) = load_connection_local(&platform, &args.name)?;
        let Some((key, raw)) = args.assignment.split_once('=') else {
            return Err(CmdError::input(
                "expected url=ROOT, prefix=/PATH or credential_env=ENV_NAME",
            ));
        };
        if !matches!(key, "url" | "prefix" | "credential_env") {
            return Err(CmdError::input(
                "expected url=ROOT, prefix=/PATH or credential_env=ENV_NAME",
            ));
        }
        let mut candidate = current.clone();
        candidate[key] = match key {
            "url" => json!(connection_server_url(raw)?),
            "prefix" => json!(connection_prefix(raw)?),
            _ => json!(connection_credential(raw)?),
        };
        let candidate = validate_connection_local(&candidate, &args.name)?;
        if let Some(expected) = &args.if_revision {
            if expected != &old_revision {
                return Err(CmdError::new(
                    6,
                    "connection changed since preview; inspect it again",
                ));
            }
        }
        if args.plan {
            let payload = json!({
                "connection": candidate,
                "revision": old_revision,
                "would_save": candidate != current,
            });
            let envelope = json!({
                "schema_version": SCHEMA_VERSION,
                "ok": true,
                "connection": payload["connection"],
                "revision": payload["revision"],
                "would_save": payload["would_save"],
            });
            return parse_output(output, envelope, json_pretty(&payload)?);
        }
        let new_revision = if candidate == current {
            old_revision.clone()
        } else {
            let mut text = json_pretty(&candidate)?;
            text.push('\n');
            let bytes = text.into_bytes();
            if bytes.len() > 4096 {
                return Err(CmdError::data("connection record exceeds 4 KiB"));
            }
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let temp = parent.join(format!(
                ".{}-{}-{}.tmp",
                args.name,
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file = options
                .open(&temp)
                .map_err(|error| CmdError::data(format!("could not save connection: {error}")))?;
            if let Err(error) = file.write_all(&bytes).and_then(|_| file.sync_all()) {
                let _ = fs::remove_file(&temp);
                return Err(CmdError::data(format!(
                    "could not save connection: {error}"
                )));
            }
            drop(file);
            fs::rename(&temp, &path).map_err(|error| {
                let _ = fs::remove_file(&temp);
                CmdError::data(format!("could not save connection: {error}"))
            })?;
            revision(&bytes)
        };
        let payload = json!({
            "connection": candidate,
            "previous_revision": old_revision,
            "revision": new_revision,
        });
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "connection": payload["connection"],
            "previous_revision": payload["previous_revision"],
            "revision": payload["revision"],
        });
        parse_output(output, envelope, json_pretty(&payload)?)
    })();
    emit_ok(result, output)
}

// ---------------------------------------------------------------------------
// downloads worker (foreground queue worker over the ported queue JSON)
// ---------------------------------------------------------------------------

#[derive(Debug, Parser)]
#[command(
    name = "bitinf downloads worker",
    about = "Run queued downloads from the saved queue JSON in this process",
    disable_version_flag = true
)]
struct DownloadsWorkerArgs {
    /// Stop when this owner process ends
    #[arg(long)]
    owner_pid: Option<i64>,
    /// Saved queue JSON (default: legacy_DOWNLOADS_STATE or <state_base>/downloads/queue.json)
    #[arg(long, value_name = "FILE")]
    state: Option<PathBuf>,
    /// Spawn a detached worker process and return immediately
    #[arg(long)]
    detach: bool,
}

fn process_alive(pid: u32) -> bool {
    #[cfg(unix)]
    {
        ProcessCommand::new("kill")
            .arg("-0")
            .arg(pid.to_string())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(false)
    }
    #[cfg(windows)]
    {
        ProcessCommand::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH"])
            .output()
            .map(|output| String::from_utf8_lossy(&output.stdout).contains(&pid.to_string()))
            .unwrap_or(false)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

fn download_queue_path(platform: &Platform, explicit: Option<&Path>) -> PathBuf {
    if let Some(path) = explicit {
        return path.to_path_buf();
    }
    if let Some(path) = platform.env_value(&crate::a5_common::legacy_env("DOWNLOADS_STATE")) {
        return discovery::expand_tilde(Path::new(&path), platform);
    }
    crate::downloads_cmd::state_base(platform)
        .join("downloads")
        .join("queue.json")
}

fn read_queue_json(path: &Path) -> CmdResult<Value> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(json!({"schema_version": 1, "next_id": 1, "items": []}));
        }
        Err(error) => {
            return Err(CmdError::data(format!(
                "could not read download state {}: {error}",
                path.display()
            )))
        }
    };
    let mut value: Value =
        serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|error| {
            CmdError::data(format!(
                "download state {} is not valid JSON: {error}",
                path.display()
            ))
        })?;
    if !value.is_object() {
        return Err(CmdError::data(format!(
            "download state {} must contain a JSON object",
            path.display()
        )));
    }
    if !value.get("items").is_some_and(Value::is_array) {
        value["items"] = json!([]);
    }
    Ok(value)
}

fn save_queue_json(path: &Path, queue: &Value) -> CmdResult<()> {
    let mut text = serde_json::to_string_pretty(queue)
        .map_err(|error| CmdError::new(2, format!("could not encode queue JSON: {error}")))?;
    text.push('\n');
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| {
                CmdError::data(format!(
                    "could not create download state folder {}: {error}",
                    parent.display()
                ))
            })?;
        }
    }
    bitinf_control::download::atomic_write_text(path, &text).map_err(|error| {
        CmdError::data(format!(
            "could not write download state {}: {error}",
            path.display()
        ))
    })
}

fn queue_item_id(item: &Value) -> String {
    match item.get("id") {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        _ => String::new(),
    }
}

fn queue_item_mut<'a>(queue: &'a mut Value, id: &str) -> Option<&'a mut Value> {
    queue
        .get_mut("items")
        .and_then(Value::as_array_mut)
        .and_then(|rows| rows.iter_mut().find(|item| queue_item_id(item) == id))
}

fn queue_parse_request(request: &Value) -> CmdResult<DownloadRequest> {
    let url = request
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| CmdError::data("stored download request has no url"))?
        .to_string();
    let root = request
        .get("root")
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .ok_or_else(|| CmdError::data("stored download request has no root"))?;
    let file_value = request
        .get("file")
        .cloned()
        .ok_or_else(|| CmdError::data("stored download request has no file"))?;
    let file: FileSpec = serde_json::from_value(file_value)
        .map_err(|error| CmdError::data(format!("stored download file is invalid: {error}")))?;
    Ok(DownloadRequest { url, root, file })
}

fn queue_requests(item: &Value) -> CmdResult<Vec<DownloadRequest>> {
    if let Some(rows) = item.get("requests").and_then(Value::as_array) {
        if rows.is_empty() {
            return Err(CmdError::data(format!(
                "download {} has no stored requests; it cannot be resumed",
                queue_item_id(item)
            )));
        }
        return rows.iter().map(queue_parse_request).collect();
    }
    if let Some(request) = item.get("request") {
        return Ok(vec![queue_parse_request(request)?]);
    }
    Err(CmdError::data(format!(
        "download {} has no stored request; it cannot be resumed",
        queue_item_id(item)
    )))
}

fn queue_ensure_dirs(request: &DownloadRequest) -> CmdResult<()> {
    let target = request
        .file
        .to
        .clone()
        .unwrap_or_else(|| PathBuf::from(&request.file.name));
    let destination =
        bitinf_control::download::safe_destination(&request.root, &target).map_err(|error| {
            CmdError::data(format!(
                "unsafe destination for {}: {error}",
                request.file.name
            ))
        })?;
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|error| {
                CmdError::data(format!(
                    "could not create download folder {}: {error}",
                    parent.display()
                ))
            })?;
        }
    }
    Ok(())
}

fn queue_apply_rows(item: &mut Value, rows: &[&DownloadSnapshot]) {
    if rows.is_empty() {
        return;
    }
    let done: u64 = rows.iter().map(|row| row.downloaded_bytes).sum();
    let total: u64 = rows.iter().map(|row| row.total_bytes.unwrap_or(0)).sum();
    let all_done = rows.iter().all(|row| row.status == QueueStatus::Done);
    let state = if rows.iter().any(|row| row.status == QueueStatus::Failed) {
        "failed"
    } else if rows.iter().any(|row| row.status == QueueStatus::Cancelled) {
        "cancelled"
    } else if rows.iter().any(|row| row.status == QueueStatus::Running) {
        "running"
    } else if rows.iter().any(|row| row.status == QueueStatus::Queued) {
        "queued"
    } else if rows.iter().any(|row| row.status == QueueStatus::Paused) {
        "paused"
    } else if all_done {
        "done"
    } else {
        "queued"
    };
    item["state"] = json!(state);
    item["done_bytes"] = json!(done);
    if total > 0 {
        item["total_bytes"] = json!(total);
    }
    let item_total = item
        .get("total_bytes")
        .and_then(Value::as_u64)
        .unwrap_or(total);
    let percent = if all_done {
        100
    } else if item_total > 0 {
        done.min(item_total)
            .saturating_mul(100)
            .checked_div(item_total)
            .unwrap_or(0)
            .min(99)
    } else {
        0
    };
    item["percent"] = json!(percent);
    item["attempts"] = json!(rows.iter().map(|row| row.attempts).sum::<usize>());
    item["error"] = rows
        .iter()
        .find_map(|row| row.error.clone())
        .map(|error| json!(error))
        .unwrap_or(Value::Null);
    if state != "running" {
        item["speed_bps"] = json!(0);
        item["eta_s"] = Value::Null;
    }
}

fn run_worker_requests(
    path: &Path,
    queue: std::sync::Arc<std::sync::Mutex<Value>>,
    id: &str,
    requests: Vec<DownloadRequest>,
    cancel_path: Option<&Path>,
) -> CmdResult<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| CmdError::new(2, format!("could not start async runtime: {error}")))?;
    let mapping: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u64, String>>> =
        std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new()));
    let callback_queue = queue.clone();
    let callback_mapping = mapping.clone();
    let callback_path = path.to_path_buf();
    let cancel_path = cancel_path.map(Path::to_path_buf);
    let outcome: CmdResult<()> = runtime.block_on(async {
        let downloader = Downloader::new(DownloadConfig::default())
            .map_err(|error| CmdError::data(format!("could not build the downloader: {error}")))?;
        let worker_queue = DownloadQueue::new(
            DownloadQueueConfig::default(),
            downloader,
            move |snapshot| {
                let Ok(mut values) = callback_queue.lock() else {
                    return;
                };
                let Ok(map) = callback_mapping.lock() else {
                    return;
                };
                let mut grouped: std::collections::BTreeMap<String, Vec<&DownloadSnapshot>> =
                    std::collections::BTreeMap::new();
                for row in &snapshot.items {
                    if let Some(mapped_id) = map.get(&row.id) {
                        grouped.entry(mapped_id.clone()).or_default().push(row);
                    }
                }
                for (mapped_id, rows) in grouped {
                    if let Some(item) = queue_item_mut(&mut values, &mapped_id) {
                        queue_apply_rows(item, &rows);
                    }
                }
                let _ = save_queue_json(&callback_path, &values);
            },
        );
        let mut queue_ids = Vec::new();
        for request in requests {
            let queue_id = worker_queue
                .add(request)
                .map_err(|error| CmdError::data(format!("could not queue download: {error}")))?;
            if let Ok(mut map) = mapping.lock() {
                map.insert(queue_id, id.to_string());
            }
            queue_ids.push(queue_id);
        }
        for queue_id in queue_ids.iter().copied() {
            {
                let wait = worker_queue.wait_for_status(
                    queue_id,
                    &[
                        QueueStatus::Done,
                        QueueStatus::Failed,
                        QueueStatus::Cancelled,
                        QueueStatus::Paused,
                    ],
                );
                tokio::pin!(wait);
                let cancel_seen = async {
                    if let Some(cancel) = &cancel_path {
                        loop {
                            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                            if cancel.exists() {
                                break true;
                            }
                        }
                    } else {
                        std::future::pending::<bool>().await
                    }
                };
                tokio::select! {
                    outcome = &mut wait => {
                        outcome.map_err(|error| CmdError::data(format!("download queue failed: {error}")))?;
                    }
                    _ = cancel_seen => {
                        // Graceful operator cancel: pause every queued/running
                        // item (keeps .part files), then shut the queue down.
                        for active_id in queue_ids.iter().copied() {
                            let _ = worker_queue.pause(active_id).await;
                        }
                        let _ = worker_queue.shutdown().await;
                        return Ok(());
                    }
                }
            }
        }
        let _ = worker_queue.shutdown().await;
        Ok(())
    });
    outcome?;
    let values = queue
        .lock()
        .map_err(|_| CmdError::data("download state lock was poisoned"))?;
    save_queue_json(path, &values)
}

fn downloads_worker(args: DownloadsWorkerArgs) -> ExitCode {
    let platform = Platform::current();
    let path = download_queue_path(&platform, args.state.as_deref());
    if args.detach {
        let Ok(exe) = std::env::current_exe() else {
            eprintln!("bitinf: could not locate the bitinf executable for --detach");
            return ExitCode::from(5);
        };
        let log_path = path.with_extension("worker.log");
        if let Some(parent) = log_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let log = OpenOptions::new().create(true).append(true).open(&log_path);
        let (stdout, stderr) = match log {
            Ok(file) => match file.try_clone() {
                Ok(clone) => (
                    std::process::Stdio::from(file),
                    std::process::Stdio::from(clone),
                ),
                Err(_) => (std::process::Stdio::null(), std::process::Stdio::null()),
            },
            Err(_) => (std::process::Stdio::null(), std::process::Stdio::null()),
        };
        let mut command = ProcessCommand::new(exe);
        command
            .arg("downloads")
            .arg("worker")
            .arg("--state")
            .arg(&path)
            .stdin(std::process::Stdio::null())
            .stdout(stdout)
            .stderr(stderr);
        if let Some(owner) = args.owner_pid {
            command.arg("--owner-pid").arg(owner.to_string());
        }
        match command.spawn() {
            Ok(child) => {
                println!(
                    "{}",
                    json!({
                        "schema_version": SCHEMA_VERSION, "ok": true, "kind": "downloads_worker_detached",
                        "pid": child.id(), "state": path.to_string_lossy(),
                        "log": log_path.to_string_lossy(),
                    })
                );
                return ExitCode::SUCCESS;
            }
            Err(error) => {
                eprintln!("bitinf: could not start detached worker: {error}");
                return ExitCode::from(5);
            }
        }
    }
    if let Some(owner) = args.owner_pid {
        if owner > 0 {
            let monitor_path = path.clone();
            std::thread::spawn(move || loop {
                std::thread::sleep(std::time::Duration::from_millis(100));
                if u32::try_from(owner).ok().is_some_and(process_alive) {
                    continue;
                }
                if let Ok(mut queue) = read_queue_json(&monitor_path) {
                    if let Some(rows) = queue.get_mut("items").and_then(Value::as_array_mut) {
                        for item in rows {
                            let state_name =
                                item.get("state").and_then(Value::as_str).unwrap_or("");
                            if state_name == "running" || state_name == "queued" {
                                item["state"] = json!("paused");
                                item["speed_bps"] = json!(0);
                                item["eta_s"] = Value::Null;
                            }
                        }
                    }
                    let _ = save_queue_json(&monitor_path, &queue);
                }
                std::process::exit(0);
            });
        }
    }
    loop {
        if let Some(owner) = args.owner_pid {
            if owner <= 0 || !u32::try_from(owner).ok().is_some_and(process_alive) {
                return ExitCode::SUCCESS;
            }
        }
        let mut queue = match read_queue_json(&path) {
            Ok(queue) => queue,
            Err(error) => {
                eprintln!("bitinf: {}", error.message);
                return ExitCode::from(error.code);
            }
        };
        let next = queue
            .get("items")
            .and_then(Value::as_array)
            .and_then(|rows| {
                rows.iter()
                    .find(|item| item.get("state").and_then(Value::as_str) == Some("queued"))
                    .map(|item| (queue_item_id(item), item.clone()))
            });
        let Some((id, item)) = next else {
            return ExitCode::SUCCESS;
        };
        let requests = match queue_requests(&item) {
            Ok(requests) => requests,
            Err(error) => {
                if let Some(target) = queue_item_mut(&mut queue, &id) {
                    target["state"] = json!("failed");
                    target["error"] = json!(error.message);
                    target["speed_bps"] = json!(0);
                    target["eta_s"] = Value::Null;
                }
                if let Err(save_error) = save_queue_json(&path, &queue) {
                    eprintln!("bitinf: {}", save_error.message);
                    return ExitCode::from(save_error.code);
                }
                continue;
            }
        };
        let mut dir_error = None;
        for request in &requests {
            if let Err(error) = queue_ensure_dirs(request) {
                dir_error = Some(error);
                break;
            }
        }
        if let Some(error) = dir_error {
            if let Some(target) = queue_item_mut(&mut queue, &id) {
                target["state"] = json!("failed");
                target["error"] = json!(error.message);
                target["speed_bps"] = json!(0);
                target["eta_s"] = Value::Null;
            }
            let _ = save_queue_json(&path, &queue);
            continue;
        }
        if let Some(target) = queue_item_mut(&mut queue, &id) {
            target["state"] = json!("running");
            target["error"] = Value::Null;
        }
        if let Err(error) = save_queue_json(&path, &queue) {
            eprintln!("bitinf: {}", error.message);
            return ExitCode::from(error.code);
        }
        let shared = std::sync::Arc::new(std::sync::Mutex::new(queue));
        let cancel_path = path.with_extension("cancel");
        if cancel_path.exists() {
            let _ = fs::remove_file(&cancel_path);
            return ExitCode::SUCCESS;
        }
        if let Err(error) = run_worker_requests(&path, shared, &id, requests, Some(&cancel_path)) {
            let mut queue = match read_queue_json(&path) {
                Ok(queue) => queue,
                Err(read_error) => {
                    eprintln!("bitinf: {}", read_error.message);
                    return ExitCode::from(read_error.code);
                }
            };
            if let Some(target) = queue_item_mut(&mut queue, &id) {
                target["state"] = json!("failed");
                target["error"] = json!(error.message);
                target["speed_bps"] = json!(0);
                target["eta_s"] = Value::Null;
            }
            if let Err(save_error) = save_queue_json(&path, &queue) {
                eprintln!("bitinf: {}", save_error.message);
                return ExitCode::from(save_error.code);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// engine calibrate
// ---------------------------------------------------------------------------

#[derive(Debug, Parser)]
#[command(
    name = "bitinf engine calibrate",
    about = "Measure, review and apply engine tuning",
    disable_version_flag = true
)]
struct EngineCalibrateArgs {
    #[arg(long, required = true)]
    profile: String,
    /// Read-only calibration preflight
    #[arg(long)]
    plan: bool,
    /// Run decode sweep and save a report
    #[arg(long)]
    measure: bool,
    /// Show a candidate and its freshness
    #[arg(long, value_name = "REPORT.json")]
    review_result: Option<PathBuf>,
    /// Smoke-test and apply a fresh report
    #[arg(long, value_name = "REPORT.json")]
    apply_result: Option<PathBuf>,
    /// Check whether an applied result can be restored
    #[arg(long, value_name = "REPORT.json")]
    review_rollback: Option<PathBuf>,
    /// Smoke-test and restore the configuration before an application
    #[arg(long, value_name = "REPORT.json")]
    rollback_result: Option<PathBuf>,
    /// New report path for --measure
    #[arg(long, value_name = "REPORT.json")]
    out: Option<PathBuf>,
    /// Assert all model instances using these devices are stopped
    #[arg(long)]
    exclusive: bool,
    /// Local calibration measurement hook command (prints tokens_per_s or JSON {"tokens_per_s": N})
    #[arg(long, value_name = "COMMAND")]
    measure_command: Option<String>,
    /// Loopback serving endpoint for an HTTP measurement probe instead of a command hook
    #[arg(long, value_name = "URL")]
    measure_endpoint: Option<String>,
    #[command(flatten)]
    output: OutArgs,
}

fn engine_calibrate(args: EngineCalibrateArgs) -> ExitCode {
    let output = args.output.format();
    let actions = [
        args.plan,
        args.measure,
        args.review_result.is_some(),
        args.apply_result.is_some(),
        args.review_rollback.is_some(),
        args.rollback_result.is_some(),
    ];
    let count = actions.iter().filter(|flag| **flag).count();
    if count != 1 {
        return emit(
            Err(CmdError::input(
                "engine calibrate needs exactly one of --plan, --measure, --review-result, --apply-result, --review-rollback or --rollback-result",
            )),
            output,
        );
    }
    if args.out.is_some() && !args.measure {
        return emit(
            Err(CmdError::input(
                "--out is only for --measure; --exclusive is only for --measure, --apply-result or --rollback-result",
            )),
            output,
        );
    }
    if args.exclusive
        && !(args.measure || args.apply_result.is_some() || args.rollback_result.is_some())
    {
        return emit(
            Err(CmdError::input(
                "--out is only for --measure; --exclusive is only for --measure, --apply-result or --rollback-result",
            )),
            output,
        );
    }
    if args.measure && (!args.exclusive || args.out.is_none()) {
        return emit(
            Err(CmdError::input(
                "--measure requires --exclusive and --out REPORT.json",
            )),
            output,
        );
    }
    if args.apply_result.is_some() && !args.exclusive {
        return emit(
            Err(CmdError::input("--apply-result requires --exclusive")),
            output,
        );
    }
    if args.rollback_result.is_some() && !args.exclusive {
        return emit(
            Err(CmdError::input("--rollback-result requires --exclusive")),
            output,
        );
    }
    if args.measure && args.measure_command.is_none() && args.measure_endpoint.is_none() {
        return emit(
            Err(CmdError::input(
                "--measure needs --measure-command COMMAND or --measure-endpoint URL (local calibration hook; the decode sweep harness is not ported)",
            )),
            output,
        );
    }
    if let Some(report_path) = &args.review_result {
        let result = (|| -> CmdResult<String> {
            let (report, _) = crate::a5_common::read_json_file(report_path, "calibration report")?;
            let value = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "engine_calibration_review",
                "profile": args.profile, "report_path": report_path.to_string_lossy(), "report": report,
            });
            parse_output(
                output,
                value,
                serde_json::to_string_pretty(&report).unwrap_or_default(),
            )
        })();
        return emit_ok(result, output);
    }
    if args.measure {
        let platform = Platform::current();
        let result = (|| -> CmdResult<String> {
            let resolved = resolve_profile_or_config(&platform, &args.profile)?;
            let value = if let Some(command) = args.measure_command.as_deref() {
                let mut builder = if cfg!(windows) {
                    let mut builder = ProcessCommand::new("cmd");
                    builder.args(["/C", command]);
                    builder
                } else {
                    let mut builder = ProcessCommand::new("sh");
                    builder.args(["-c", command]);
                    builder
                };
                builder.env(
                    crate::a5_common::legacy_env("CALIBRATE_PROFILE"),
                    &args.profile,
                );
                let output_proc = builder.output().map_err(|error| {
                    CmdError::data(format!(
                        "could not run calibration measurement hook: {error}"
                    ))
                })?;
                if !output_proc.status.success() {
                    return Err(CmdError::data(format!(
                        "calibration measurement hook exited with {}: {}",
                        output_proc.status,
                        String::from_utf8_lossy(&output_proc.stderr).trim()
                    )));
                }
                let stdout = String::from_utf8_lossy(&output_proc.stdout);
                let trimmed = stdout.trim();
                if let Ok(number) = trimmed.parse::<f64>() {
                    if number.is_finite() && number > 0.0 {
                        Some(number)
                    } else {
                        None
                    }
                } else {
                    serde_json::from_str::<Value>(trimmed)
                        .ok()
                        .and_then(|value| {
                            value
                                .get("tokens_per_s")
                                .or_else(|| value.get("value"))
                                .and_then(Value::as_f64)
                        })
                }
                .ok_or_else(|| {
                    CmdError::data(format!(
                        "calibration measurement hook output is not tokens_per_s: {}",
                        trimmed.chars().take(120).collect::<String>()
                    ))
                })?
            } else {
                let endpoint = args.measure_endpoint.as_deref().unwrap_or("");
                let model = resolved
                    .run
                    .to_value()
                    .get("model_name")
                    .and_then(Value::as_str)
                    .unwrap_or(crate::a5_common::legacy_name())
                    .to_string();
                let (probe, _) = crate::bench_cmd::local_benchmark(
                    endpoint,
                    &model,
                    "calibration probe",
                    8,
                    "",
                    false,
                )?;
                probe
                    .get("output_tok_s")
                    .and_then(Value::as_f64)
                    .filter(|value| value.is_finite() && *value > 0.0)
                    .ok_or_else(|| {
                        CmdError::data(
                            "calibration endpoint probe returned no positive output_tok_s",
                        )
                    })?
            };
            let hook_label = if args.measure_command.is_some() {
                "local measure-command"
            } else {
                "local measure-endpoint"
            };
            let out_path = args
                .out
                .as_ref()
                .ok_or_else(|| CmdError::input("--measure requires --out REPORT.json"))?;
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|error| {
                        CmdError::data(format!("could not create {}: {error}", parent.display()))
                    })?;
                }
            }
            let now_secs = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0);
            let source_bytes = fs::read(&resolved.source_config).unwrap_or_default();
            let source_sha = bitinf_control::feed_fetch::sha256_hex(&source_bytes);
            let report_id = bitinf_control::feed_fetch::sha256_hex(
                format!("{}-{}-{}", now_secs, std::process::id(), value).as_bytes(),
            )[..32]
                .to_owned();
            let cfg_value = resolved.run.to_value();
            let mut report = json!({
                "schema_version": 1,
                "kind": crate::a5_common::legacy_dot("engine.calibration"),
                "suite": "legacy-decode-v1",
                "report_id": report_id,
                "created_at": now_secs,
                "source_config": resolved.source_config.to_string_lossy(),
                "identity": {
                    "source_sha256": source_sha,
                    "engine_sha256": "",
                    "suite_sha256": "",
                    "hardware_key": "local-measure-hook",
                    "model_name": cfg_value.get("model_name").cloned().unwrap_or(Value::Null),
                    "backend": cfg_value.get("backend").cloned().unwrap_or(Value::Null),
                    "gpu": cfg_value.get("gpu").cloned().unwrap_or(Value::Null),
                    "profile_id": resolved.profile_id,
                    "profile_revision": resolved.profile_revision,
                    "required_file_metadata": [],
                    "model_integrity": "metadata_only_unverified",
                },
                "applicable": true,
                "settings": {},
                "measurements": {"tokens_per_s": value, "metric": "tokens_per_s", "measured": true},
                "profile": args.profile,
                "profile_revision": resolved.profile_revision,
                "measured": true,
                "exclusive_ack": true,
                "metric": "tokens_per_s",
                "value": value,
                "hook": hook_label,
                "note": "measured through the local calibration hook; the full decode sweep/report freshness harness is not ported",
            });
            let body_text = serde_json::to_string(&report).map_err(|error| {
                CmdError::new(2, format!("could not encode calibration report: {error}"))
            })?;
            let body_sha = bitinf_control::feed_fetch::sha256_hex(body_text.as_bytes());
            if let Some(object) = report.as_object_mut() {
                object.insert("body_sha256".to_owned(), json!(body_sha));
            }
            let mut text = serde_json::to_string_pretty(&report).map_err(|error| {
                CmdError::new(2, format!("could not encode calibration report: {error}"))
            })?;
            text.push('\n');
            atomic_write_text(out_path, &text).map_err(|error| {
                CmdError::data(format!("could not write {}: {error}", out_path.display()))
            })?;
            let envelope = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "engine_calibration",
                "profile": args.profile, "report_path": out_path.to_string_lossy(),
                "report": report,
            });
            parse_output(
                output,
                envelope,
                format!(
                    "calibration measured {value:.4} tok/s -> {}",
                    out_path.display()
                ),
            )
        })();
        return emit_ok(result, output);
    }
    if args.review_rollback.is_some()
        || args.apply_result.is_some()
        || args.rollback_result.is_some()
    {
        let platform = Platform::current();
        let result = (|| -> CmdResult<String> {
            if let Some(report_path) = &args.review_rollback {
                let (report, _) =
                    crate::a5_common::read_json_file(report_path, "calibration report")?;
                let backup_path = report_path.with_extension("rollback.json");
                let available = backup_path.is_file();
                let value = json!({
                    "schema_version": SCHEMA_VERSION, "ok": true, "kind": "engine_calibration_review_rollback",
                    "profile": args.profile, "report_path": report_path.to_string_lossy(),
                    "rollback_available": available, "backup_path": backup_path.to_string_lossy(),
                    "report_kind": report.get("kind").cloned().unwrap_or(Value::Null),
                });
                return parse_output(
                    output,
                    value,
                    format!(
                        "rollback available: {available} ({})",
                        backup_path.display()
                    ),
                );
            }
            if let Some(report_path) = &args.apply_result {
                let (report, _) =
                    crate::a5_common::read_json_file(report_path, "calibration report")?;
                if report.get("measured").and_then(Value::as_bool) != Some(true) {
                    return Err(CmdError::data(
                        "calibration report is not a measured report",
                    ));
                }
                let settings_value = if let Some(settings) =
                    report.get("settings").filter(|value| value.is_object())
                {
                    settings.clone()
                } else if let Some(args) = report
                    .get("recommended_args")
                    .filter(|value| value.is_object())
                {
                    json!({"args": args})
                } else if let Some(text) = report.get("recommended_args").and_then(Value::as_str) {
                    let mut map = serde_json::Map::new();
                    let tokens: Vec<&str> = text.split_whitespace().collect();
                    let mut index = 0;
                    while index < tokens.len() {
                        let flag = tokens[index].trim_start_matches('-');
                        if !flag.is_empty()
                            && index + 1 < tokens.len()
                            && !tokens[index + 1].starts_with("--")
                        {
                            map.insert(flag.to_string(), json!(tokens[index + 1]));
                            index += 2;
                        } else {
                            if !flag.is_empty() {
                                map.insert(flag.to_string(), json!(true));
                            }
                            index += 1;
                        }
                    }
                    json!({"args": Value::Object(map)})
                } else {
                    return Err(CmdError::data(
                        "calibration report has no settings/recommended_args to apply (the local measure hook records only a measurement)",
                    ));
                };
                let settings = &settings_value;
                let resolved = resolve_profile_or_config(&platform, &args.profile)?;
                let (mut config, raw) =
                    crate::a5_common::read_json_file(&resolved.source_config, "run config")?;
                let backup_path = report_path.with_extension("rollback.json");
                let backup = json!({
                    "schema_version": 1, "kind": "engine_calibration_rollback",
                    "profile": args.profile, "config_path": resolved.source_config.to_string_lossy(),
                    "config": serde_json::from_slice::<Value>(&raw).unwrap_or(Value::Null),
                    "report_path": report_path.to_string_lossy(),
                });
                let mut backup_text = serde_json::to_string_pretty(&backup).map_err(|error| {
                    CmdError::new(2, format!("could not encode backup: {error}"))
                })?;
                backup_text.push('\n');
                atomic_write_text(&backup_path, &backup_text).map_err(|error| {
                    CmdError::data(format!(
                        "could not write {}: {error}",
                        backup_path.display()
                    ))
                })?;
                if let Some(settings_args) = settings.get("args").and_then(Value::as_object) {
                    let mut existing: Vec<String> = config
                        .get("args")
                        .and_then(Value::as_array)
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(Value::as_str)
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default();
                    for (key, value) in settings_args {
                        let flag = if key.starts_with('-') {
                            key.clone()
                        } else {
                            format!("--{}", key.replace('_', "-"))
                        };
                        let mut filtered = Vec::new();
                        let mut index = 0;
                        while index < existing.len() {
                            if existing[index] == flag {
                                index += 1;
                                if index < existing.len() && !existing[index].starts_with("--") {
                                    index += 1;
                                }
                                continue;
                            }
                            filtered.push(existing[index].clone());
                            index += 1;
                        }
                        existing = filtered;
                        match value {
                            Value::Bool(true) => existing.push(flag),
                            Value::Bool(false) | Value::Null => {}
                            other => {
                                existing.push(flag);
                                existing.push(match other {
                                    Value::String(text) => text.clone(),
                                    other => other.to_string(),
                                });
                            }
                        }
                    }
                    config["args"] = json!(existing);
                }
                if let Some(env_settings) = settings.get("env").and_then(Value::as_object) {
                    let env = config
                        .as_object_mut()
                        .map(|object| object.entry("env".to_string()).or_insert_with(|| json!({})))
                        .and_then(Value::as_object_mut);
                    if let Some(env) = env {
                        for (key, value) in env_settings {
                            match value {
                                Value::String(text) => {
                                    env.insert(key.clone(), Value::String(text.clone()));
                                }
                                Value::Null => {
                                    env.remove(key);
                                }
                                other => {
                                    env.insert(key.clone(), Value::String(other.to_string()));
                                }
                            }
                        }
                    }
                }
                let mut text = serde_json::to_string_pretty(&config).map_err(|error| {
                    CmdError::new(2, format!("could not encode config: {error}"))
                })?;
                text.push('\n');
                atomic_write_text(&resolved.source_config, &text).map_err(|error| {
                    CmdError::data(format!(
                        "could not write {}: {error}",
                        resolved.source_config.display()
                    ))
                })?;
                let value = json!({
                    "schema_version": SCHEMA_VERSION, "ok": true, "kind": "engine_calibration_apply",
                    "profile": args.profile, "applied": true, "config_path": resolved.source_config.to_string_lossy(),
                    "backup_path": backup_path.to_string_lossy(), "settings": settings,
                });
                return parse_output(
                    output,
                    value,
                    format!(
                        "applied calibration settings to {} (backup {})",
                        resolved.source_config.display(),
                        backup_path.display()
                    ),
                );
            }
            let report_path = args.rollback_result.as_ref().expect("checked");
            let backup_path = report_path.with_extension("rollback.json");
            let (backup, _) =
                crate::a5_common::read_json_file(&backup_path, "calibration rollback backup")
                    .map_err(|error| {
                        CmdError::data(format!(
                            "no rollback backup for {}: {}",
                            report_path.display(),
                            error.message
                        ))
                    })?;
            let config_path = backup
                .get("config_path")
                .and_then(Value::as_str)
                .ok_or_else(|| CmdError::data("rollback backup has no config_path"))?;
            let config = backup
                .get("config")
                .cloned()
                .ok_or_else(|| CmdError::data("rollback backup has no config"))?;
            let mut text = serde_json::to_string_pretty(&config)
                .map_err(|error| CmdError::new(2, format!("could not encode config: {error}")))?;
            text.push('\n');
            atomic_write_text(Path::new(config_path), &text).map_err(|error| {
                CmdError::data(format!("could not write {config_path}: {error}"))
            })?;
            let value = json!({
                "schema_version": SCHEMA_VERSION, "ok": true, "kind": "engine_calibration_rollback",
                "profile": args.profile, "rolled_back": true, "config_path": config_path,
                "backup_path": backup_path.to_string_lossy(),
            });
            parse_output(
                output,
                value,
                format!("restored configuration from {}", backup_path.display()),
            )
        })();
        return emit_ok(result, output);
    }
    if args.measure
        || args.review_result.is_some()
        || args.apply_result.is_some()
        || args.review_rollback.is_some()
        || args.rollback_result.is_some()
    {
        let action = if args.measure {
            "--measure"
        } else if args.review_result.is_some() {
            "--review-result"
        } else if args.apply_result.is_some() {
            "--apply-result"
        } else if args.review_rollback.is_some() {
            "--review-rollback"
        } else {
            "--rollback-result"
        };
        return emit(
            Err(CmdError::new(
                5,
                format!(
                    "engine calibrate {action} is not ported: the decode sweep/report freshness/smoke-test/apply/rollback implementation is unavailable and nothing was started or written"
                ),
            )),
            output,
        );
    }
    let platform = Platform::current();
    let result = (|| -> CmdResult<(String, u8)> {
        let resolved = resolve_profile_or_config(&platform, &args.profile)?;
        let source_bytes = fs::read(&resolved.source_config).map_err(|error| {
            CmdError::data(format!(
                "cannot read run config {}: {error}",
                resolved.source_config.display()
            ))
        })?;
        let inspection = inspect_path(&resolved.source_config);
        let ok = inspection.ok
            && inspection.component_status != bitinf_control::models::ComponentStatus::Invalid;
        let value = resolved.run.to_value();
        let plan = json!({
            "profile": resolved.profile_id,
            "profile_revision": resolved.profile_revision,
            "source_config": resolved.source_config.to_string_lossy(),
            "source_sha256": bitinf_control::feed_fetch::sha256_hex(&source_bytes),
            "model_name": value.get("model_name").cloned().unwrap_or(Value::Null),
            "backend": value.get("backend").and_then(Value::as_str).unwrap_or("unverified"),
            "devices_selected": value.get("gpu").cloned().unwrap_or(Value::Null),
            "tool": "tools/calibrate.py",
            "tool_available": true,
            "estimated_minutes": [15, 30],
            "requires_exclusive_engine": true,
            "settings_measured": ["--pcie-frac", "--spec-min-p", "--pool-workers", "--adapt-every", "--adapt-swaps", "--adapt-decay", "--prefill-pipe"],
            "component_preflight": {
                "ok": ok,
                "components": inspection.components,
                "issues": inspection.issues,
            },
            "hardware_identity": "unverified_until_measurement",
            "would_start_engine": false,
            "would_write_config": false,
            "unsupported_live": ["calibration measurement", "report freshness check", "smoke-test apply", "rollback"],
        });
        let envelope = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": ok,
            "plan": plan,
        });
        let human = format!(
            "Calibration plan for {}\nRun config: {}\nMeasure engine settings for roughly 15–30 minutes with exclusive GPU access.\nThis preview did not start the engine or change configuration.{}",
            value
                .get("model_name")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| resolved
                    .source_config
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string()),
            resolved.source_config.display(),
            if ok {
                ""
            } else {
                "\nRequired components are missing; run doctor --profile first."
            }
        );
        Ok((
            parse_output(output, envelope, human)?,
            if ok { 0 } else { 5 },
        ))
    })();
    emit(result, output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use std::io::Read;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("bitinf-nested-{label}-{}-{id}", std::process::id()));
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

    fn platform_with(key: &str, value: &Path) -> Platform {
        let mut env = EnvMap::new();
        env.insert(key.to_string(), value.to_string_lossy().into_owned());
        Platform::new(false, "/home/fixture", env)
    }

    #[test]
    fn profile_assignments_are_typed_and_reject_bad_values() {
        assert_eq!(
            parse_assignment("parallel=8").unwrap(),
            ("parallel".to_string(), json!(8))
        );
        assert_eq!(
            parse_assignment("batch_groups=auto").unwrap(),
            ("batch_groups".to_string(), json!("auto"))
        );
        assert_eq!(
            parse_assignment("offline=true").unwrap(),
            ("offline".to_string(), json!(true))
        );
        assert_eq!(
            parse_assignment("queue_timeout=30.5").unwrap(),
            ("queue_timeout".to_string(), json!(30.5))
        );
        let error = parse_assignment("offline=maybe").unwrap_err();
        assert_eq!(error.code, 2);
        assert!(parse_assignment("unknown=1").is_err());
        assert!(parse_assignment("parallel").is_err());
        assert!(parse_assignment("port=70000").is_err());
        assert!(parse_assignment("parallel=0").is_err());
        assert!(parse_assignment("queue_timeout=nan").is_err());
    }

    #[test]
    fn with_hand_set_marks_changed_keys_and_preserves_marks() {
        let current = json!({"schema_version": 1, "id": "demo", "source_config": "/abs/run.json", "overrides": {"parallel": 4}});
        let proposed = json!({"schema_version": 1, "id": "demo", "source_config": "/abs/run.json", "overrides": {"parallel": 8, "offline": true}});
        let out = with_hand_set(&current, &proposed);
        assert_eq!(out["hand_set"], json!(["offline", "parallel"]));

        let marked = json!({"schema_version": 1, "id": "demo", "source_config": "/abs/run.json", "overrides": {"parallel": 4}, "hand_set": ["parallel"]});
        let changed = json!({"schema_version": 1, "id": "demo", "source_config": "/abs/run.json", "overrides": {"parallel": 4}});
        let out = with_hand_set(&marked, &changed);
        assert_eq!(out["hand_set"], json!(["parallel"]));

        let removed = json!({"schema_version": 1, "id": "demo", "source_config": "/abs/run.json", "overrides": {}});
        let out = with_hand_set(&marked, &removed);
        assert!(out.get("hand_set").is_none());
    }

    #[test]
    fn profile_create_save_history_and_revision_checks() {
        let temp = TempDir::new("profile-save");
        let profiles = temp.path().join("profiles");
        let platform = platform_with(&crate::a5_common::legacy_env("PROFILE_DIR"), &profiles);
        let run_config = temp.path().join("run.json");
        fs::write(
            &run_config,
            r#"{"exe":"/bin/true","tokenizer":"/tmp/tok","args":[]}"#,
        )
        .unwrap();
        let initial = json!({
            "schema_version": 1,
            "id": "demo",
            "source_config": run_config.to_string_lossy(),
            "overrides": {},
        });
        validate_profile_value(&initial, Some("demo")).unwrap();
        ensure_private_dir(&profiles).unwrap();
        let path = profile_path(&platform, "demo");
        let bytes = profile_bytes(&initial).unwrap();
        atomic_write_file(&path, &bytes).unwrap();
        let record = load_saved_profile(&platform, "demo").unwrap();
        let old_rev = record_revision(&record);
        assert_eq!(old_rev.len(), 16);

        let proposed = json!({
            "schema_version": 1,
            "id": "demo",
            "source_config": run_config.to_string_lossy(),
            "overrides": {"parallel": 8},
            "hand_set": ["parallel"],
        });
        let saved = save_profile(&platform, "demo", &proposed, &old_rev).unwrap();
        assert_eq!(saved.revision.len(), 16);
        assert_ne!(saved.revision, old_rev);
        assert_eq!(saved.value["overrides"]["parallel"], 8);
        assert_eq!(saved.value["hand_set"], json!(["parallel"]));
        let history = profiles.join(".history").join("demo");
        let old_path = history.join(format!("{old_rev}.json"));
        assert!(old_path.is_file());
        let old_value: Value = serde_json::from_slice(&fs::read(&old_path).unwrap()).unwrap();
        assert_eq!(old_value, initial);

        let save = save_profile(&platform, "demo", &proposed, &old_rev).unwrap_err();
        assert_eq!(save.code, 6);
        let unchanged = save_profile(&platform, "demo", &proposed, &saved.revision).unwrap();
        assert_eq!(unchanged.revision, saved.revision);
        // revision is the first 16 hex characters of SHA-256 over the exact saved bytes
        let raw = fs::read(&path).unwrap();
        assert_eq!(revision(&raw), saved.revision);
        assert!(raw.ends_with(b"\n"));
    }

    #[test]
    fn connection_set_assignment_normalizes_and_rejects_unsafe_urls() {
        assert_eq!(
            connection_server_url("http://LOCALHOST:8095").unwrap(),
            "http://localhost:8095"
        );
        assert!(connection_server_url("http://example.com:8095").is_err());
        assert!(connection_server_url("https://example.com/path").is_err());
        assert_eq!(
            connection_prefix(&format!("/{}/v2", crate::a5_common::legacy_name())).unwrap(),
            format!("/{}/v2", crate::a5_common::legacy_name())
        );
        assert_eq!(connection_prefix("/").unwrap(), "");
        assert!(connection_prefix("/../escape").is_err());
        let record = json!({
            "schema_version": 1,
            "id": "lab",
            "url": "https://example.com",
            "prefix": format!("/{}", crate::a5_common::legacy_name()),
            "credential_env": crate::a5_common::legacy_env("TELEMETRY_KEY"),
        });
        let valid = validate_connection_local(&record, "lab").unwrap();
        assert_eq!(valid["url"], "https://example.com");
        let mut not_canonical = record.clone();
        not_canonical["url"] = json!("https://example.com/");
        assert!(validate_connection_local(&not_canonical, "lab").is_err());
        let mut wrong_name = record.clone();
        wrong_name["id"] = json!("other");
        assert!(validate_connection_local(&wrong_name, "lab").is_err());
        let mut extra = record;
        extra["secret"] = json!("x");
        assert!(validate_connection_local(&extra, "lab").is_err());
    }

    #[test]
    fn worker_runs_a_queued_item_from_the_saved_queue() {
        let temp = TempDir::new("worker");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0u8; 2048];
            let _ = stream.read(&mut request);
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello",
                )
                .unwrap();
        });
        let queue_path = temp.path().join("queue.json");
        let queue = json!({
            "schema_version": 1,
            "next_id": 2,
            "items": [{
                "id": "d1",
                "title": "fixture",
                "state": "queued",
                "files": [{
                    "name": "a.bin",
                    "to": temp.path().join("a.bin").to_string_lossy(),
                    "bytes": 5,
                    "sha256": null,
                    "state": "queued",
                    "done_bytes": 0,
                    "total_bytes": 5,
                    "phase": null,
                    "verify_done": 0
                }],
                "requests": [{
                    "url": format!("http://{address}/a.bin"),
                    "root": temp.path().to_string_lossy(),
                    "file": {
                        "name": "a.bin",
                        "to": "a.bin",
                        "bytes": 5,
                        "sha256": null
                    }
                }],
                "done_bytes": 0,
                "total_bytes": 5,
                "speed_bps": 0,
                "eta_s": null,
                "percent": 0,
                "attempts": 0
            }]
        });
        save_queue_json(&queue_path, &queue).unwrap();
        let queue = read_queue_json(&queue_path).unwrap();
        let item = queue["items"][0].clone();
        let requests = queue_requests(&item).unwrap();
        {
            let mut owned = queue.clone();
            if let Some(target) = queue_item_mut(&mut owned, "d1") {
                target["state"] = json!("running");
            }
            save_queue_json(&queue_path, &owned).unwrap();
        }
        let shared = std::sync::Arc::new(std::sync::Mutex::new(queue));
        run_worker_requests(&queue_path, shared, "d1", requests, None).unwrap();
        server.join().unwrap();
        let saved = read_queue_json(&queue_path).unwrap();
        assert_eq!(saved["items"][0]["state"], "done");
        assert_eq!(saved["items"][0]["done_bytes"], 5);
        assert_eq!(saved["items"][0]["percent"], 100);
        assert_eq!(fs::read(temp.path().join("a.bin")).unwrap(), b"hello");

        // A queued item with no stored request becomes failed, never a silent loop.
        let bad = json!({
            "schema_version": 1,
            "next_id": 1,
            "items": [{"id": "d2", "state": "queued", "title": "bad"}]
        });
        assert!(queue_requests(&bad["items"][0]).is_err());
    }
    #[test]
    fn runtime_state_reads_launch_record_with_live_pid() {
        let temp = TempDir::new("runtime-state");
        let mut env = EnvMap::new();
        env.insert(
            "XDG_STATE_HOME".to_string(),
            temp.path().to_string_lossy().into_owned(),
        );
        let platform = Platform::new(false, "/home/fixture", env);
        let target = "/tmp/demo-run.json";
        let path = crate::launch_cmd::launch_state_path(&platform, target);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            serde_json::to_string(&json!({
                "schema_version": 1, "kind": "launch_state", "target": target,
                "pid": std::process::id(), "program": "bitinf serve",
                "url": "http://127.0.0.1:1", "state_file": path.to_string_lossy(),
            }))
            .unwrap(),
        )
        .unwrap();
        let state = runtime_state(&platform, target).unwrap();
        assert_eq!(state["running"], true);
        assert_eq!(state["pid"], std::process::id());
        assert_eq!(state["url"], "http://127.0.0.1:1");
    }

    #[test]
    fn calibrate_measure_hook_writes_report_file() {
        let temp = TempDir::new("calibrate-hook");
        let config = temp.path().join("run.json");
        fs::write(
            &config,
            r#"{"exe":"/bin/true","tokenizer":"/tmp/tok","args":[],"model_name":"demo","backend":"cpu"}"#,
        )
        .unwrap();
        let out_path = temp.path().join("report.json");
        let args = EngineCalibrateArgs {
            profile: config.to_string_lossy().into_owned(),
            plan: false,
            measure: true,
            review_result: None,
            apply_result: None,
            review_rollback: None,
            rollback_result: None,
            out: Some(out_path.clone()),
            exclusive: true,
            measure_command: Some("echo 7".to_string()),
            measure_endpoint: None,
            output: OutArgs {
                output: OutputFormat::Json,
                json: false,
                quiet: true,
            },
        };
        let code = engine_calibrate(args);
        assert_eq!(code, ExitCode::SUCCESS);
        let report: Value = serde_json::from_slice(&fs::read(&out_path).unwrap()).unwrap();
        assert_eq!(
            report["kind"],
            crate::a5_common::legacy_dot("engine.calibration")
        );
        assert_eq!(report["measured"], true);
        assert_eq!(report["value"], 7.0);
        assert_eq!(report["metric"], "tokens_per_s");
    }
    #[test]
    fn http_get_json_probe_reads_models_response() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buffer = [0u8; 4096];
            let _ = stream.read(&mut buffer);
            let body = r#"{"data":[{"id":"m1"}]}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(), body
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
        let (status, value) =
            http_get_json(&format!("http://{addr}/v1/models"), 2.0, None).unwrap();
        assert_eq!(status, 200);
        assert_eq!(value["data"][0]["id"], "m1");
        server.join().unwrap();
    }
    #[test]
    fn runtime_preconditions_detect_owner_instance_changes() {
        let state = json!({"owner_id": "owner-a", "instance_id": "inst-1"});
        assert!(runtime_precondition(
            &state,
            Some(&"owner-a".to_string()),
            Some(&"inst-1".to_string())
        )
        .is_ok());
        let owner = runtime_precondition(&state, Some(&"owner-b".to_string()), None).unwrap_err();
        assert_eq!(owner.code, 6);
        assert!(owner.message.contains("owner_changed"));
        let instance = runtime_precondition(&state, None, Some(&"inst-2".to_string())).unwrap_err();
        assert_eq!(instance.code, 6);
        assert!(instance.message.contains("instance_changed"));
    }

    #[test]
    fn calibration_apply_and_rollback_restore_config() {
        let temp = TempDir::new("calibrate-apply");
        let config = temp.path().join("run.json");
        fs::write(
            &config,
            r#"{"exe":"/bin/true","tokenizer":"/tmp/tok","args":["--native","/old"],"model_name":"demo","backend":"cpu"}"#,
        )
        .unwrap();
        let report = temp.path().join("report.json");
        fs::write(
            &report,
            serde_json::to_string(&json!({
                "schema_version": 1, "kind": "engine_calibration", "measured": true,
                "settings": {"args": {"ple_io": "2"}, "env": {"FOO": "bar"}}
            }))
            .unwrap(),
        )
        .unwrap();
        let make_args = |apply: bool| EngineCalibrateArgs {
            profile: config.to_string_lossy().into_owned(),
            plan: false,
            measure: false,
            review_result: None,
            apply_result: if apply { Some(report.clone()) } else { None },
            review_rollback: None,
            rollback_result: if apply { None } else { Some(report.clone()) },
            out: None,
            exclusive: true,
            measure_command: None,
            measure_endpoint: None,
            output: OutArgs {
                output: OutputFormat::Json,
                json: false,
                quiet: true,
            },
        };
        assert_eq!(engine_calibrate(make_args(true)), ExitCode::SUCCESS);
        let applied: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
        assert!(applied["args"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "--ple-io"));
        assert_eq!(applied["env"]["FOO"], "bar");
        assert!(report.with_extension("rollback.json").is_file());
        assert_eq!(engine_calibrate(make_args(false)), ExitCode::SUCCESS);
        let restored: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
        assert_eq!(restored["args"], json!(["--native", "/old"]));
        assert!(restored.get("env").is_none() || restored["env"].as_object().unwrap().is_empty());
    }
    #[test]
    fn runtime_watch_owner_stops_when_owner_is_gone() {
        let temp = TempDir::new("runtime-watch");
        let mut env = EnvMap::new();
        env.insert(
            "XDG_STATE_HOME".to_string(),
            temp.path().to_string_lossy().into_owned(),
        );
        let platform = Platform::new(false, "/home/fixture", env);
        let value =
            runtime_watch_owner(&platform, "/tmp/no-such-run.json", 999_999_999, 10).unwrap();
        assert_eq!(value["owner_exited"], true);
        assert_eq!(value["owner_pid"], 999_999_999i64);
    }

    #[test]
    fn archive_manifest_lookup_finds_nested_engine_component() {
        let temp = TempDir::new("manifest-dir");
        let nested = temp.path().join("engine-v1").join("bin");
        fs::create_dir_all(&nested).unwrap();
        fs::write(nested.join("engine-component.json"), "{}").unwrap();
        let found = find_engine_manifest_dir(temp.path(), 3).unwrap();
        assert_eq!(found, nested);
        assert!(find_engine_manifest_dir(&temp.path().join("missing"), 3).is_none());
    }
    fn write_engine_package(dir: &Path, version: &str) {
        fs::create_dir_all(dir).unwrap();
        let engine = b"#!/bin/sh\necho ok\n";
        let lib = b"staged data";
        fs::write(dir.join("engine"), engine).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dir.join("engine"), fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::write(dir.join("lib.txt"), lib).unwrap();
        let manifest = json!({
            "schema_version": 1, "id": crate::a5_common::legacy_dash("engine"), "version": version,
            "platform": platform_key().unwrap_or("macos-arm64"), "backend": "cpu",
            "entrypoint": "engine",
            "files": [
                {"path": "engine", "bytes": engine.len(), "sha256": bitinf_control::feed_fetch::sha256_hex(engine)},
                {"path": "lib.txt", "bytes": lib.len(), "sha256": bitinf_control::feed_fetch::sha256_hex(lib)}
            ]
        });
        fs::write(
            dir.join("engine-component.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn components_install_file_extracts_tar_archive_and_records_active_state() {
        let temp = TempDir::new("archive-install");
        let components = temp.path().join("components");
        fs::create_dir_all(&components).unwrap();
        let pkg = temp.path().join("pkg");
        write_engine_package(&pkg, "1.2.3");
        let archive = temp
            .path()
            .join(format!("{}-engine.tar", crate::a5_common::legacy_name()));
        let status = ProcessCommand::new("tar")
            .arg("-cf")
            .arg(&archive)
            .arg("-C")
            .arg(&pkg)
            .arg(".")
            .status()
            .unwrap();
        assert!(status.success());
        let code = components_install_staged(
            "install-file",
            ComponentsFileArgs {
                target: archive.clone(),
                feed: None,
                components_dir: Some(components.clone()),
                backend: None,
                wait: None,
                force: true,
                model_config: None,
                output: OutArgs {
                    output: OutputFormat::Json,
                    json: false,
                    quiet: true,
                },
            },
        );
        assert_eq!(code, ExitCode::SUCCESS);
        let state: Value =
            serde_json::from_slice(&fs::read(components.join(".updates/state.json")).unwrap())
                .unwrap();
        let active = state["components"]["engine"]["active"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(active.contains("1.2.3"));
        let installed = components.join("engine").join(&active);
        assert!(installed.join("engine").is_file());
        // staging directory is removed after install
        let updates = fs::read_dir(components.join(".updates"))
            .unwrap()
            .flatten()
            .count();
        assert!(updates >= 1);
    }

    #[test]
    fn calibrate_review_result_reads_bitinf_schema_report() {
        let temp = TempDir::new("calibrate-review");
        let report = temp.path().join("report.json");
        fs::write(
            &report,
            serde_json::to_string(&json!({
                "schema_version": 1, "kind": "engine_calibration", "measured": true,
                "settings": {"args": {"ple_io": "2"}}
            }))
            .unwrap(),
        )
        .unwrap();
        let code = engine_calibrate(EngineCalibrateArgs {
            profile: "/tmp/no-profile.json".to_string(),
            plan: false,
            measure: false,
            review_result: Some(report.clone()),
            apply_result: None,
            review_rollback: None,
            rollback_result: None,
            out: None,
            exclusive: false,
            measure_command: None,
            measure_endpoint: None,
            output: OutArgs {
                output: OutputFormat::Json,
                json: false,
                quiet: true,
            },
        });
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(report.is_file());
    }
    #[test]
    fn models_update_and_move_to_main_use_config_file_and_backup() {
        let temp = TempDir::new("models-update");
        let config = temp
            .path()
            .join(format!("{}-demo.json", crate::a5_common::legacy_name()));
        fs::write(
            &config,
            serde_json::to_string(&json!({"schema_version": 1, "args": ["--native", "/m.gguf"]}))
                .unwrap(),
        )
        .unwrap();
        let make = |_to_main: bool, check: bool| ModelsUpdateArgs {
            name: None,
            config: Some(config.clone()),
            check,
            output: JsonOrJsonl::Json,
            json: false,
            quiet: true,
        };
        assert_eq!(
            models_update_or_move(make(false, true), false),
            ExitCode::SUCCESS
        );
        let before: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
        assert_eq!(before["schema_version"], 1);
        assert_eq!(
            models_update_or_move(make(false, false), false),
            ExitCode::SUCCESS
        );
        let after: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
        assert_eq!(after["schema_version"], 1);
        assert!(after.get("model_name").is_none());
        assert!(!config.with_extension("json.bak").is_file());
        assert_eq!(
            models_update_or_move(make(true, false), true),
            ExitCode::SUCCESS
        );
        let moved: Value = serde_json::from_slice(&fs::read(&config).unwrap()).unwrap();
        assert_eq!(moved["engine"], "main");
        assert_eq!(moved["engine_route"], "main");
    }

    #[test]
    fn components_use_then_rollback_switches_active_engine() {
        let temp = TempDir::new("components-flow");
        let components = temp.path().join("components");
        write_engine_package(&components.join("engine/v1-linux-cpu"), "1.0.0");
        write_engine_package(&components.join("engine/v2-linux-cpu"), "2.0.0");
        let make_use = |version: &str| ComponentsUseArgs {
            engine: version.to_string(),
            family: None,
            feed: None,
            components_dir: Some(components.clone()),
            backend: None,
            wait: None,
            force: false,
            model_config: None,
            output: OutArgs {
                output: OutputFormat::Json,
                json: false,
                quiet: true,
            },
        };
        assert_eq!(components_use(make_use("1.0.0")), ExitCode::SUCCESS);
        assert_eq!(components_use(make_use("2.0.0")), ExitCode::SUCCESS);
        let rollback = ComponentsUpdateArgs {
            feed: None,
            components_dir: Some(components.clone()),
            backend: None,
            wait: None,
            force: false,
            model_config: None,
            check: false,
            app: false,
            app_version: None,
            no_engine: false,
            want_engine: false,
            no_control: false,
            yes: false,
            stop_model: false,
            start_again: false,
            output: OutArgs {
                output: OutputFormat::Json,
                json: false,
                quiet: true,
            },
        };
        assert_eq!(components_rollback(rollback), ExitCode::SUCCESS);
        let state: Value =
            serde_json::from_slice(&fs::read(components.join(".updates/state.json")).unwrap())
                .unwrap();
        assert_eq!(state["components"]["engine"]["active"], "v1-linux-cpu");
        assert_eq!(state["components"]["engine"]["previous"], "v2-linux-cpu");
    }

    #[test]
    fn runtime_watch_owner_kills_live_state_process_and_removes_state() {
        if cfg!(windows) {
            return;
        }
        let temp = TempDir::new("runtime-live-monitor");
        let mut env = EnvMap::new();
        env.insert(
            "XDG_STATE_HOME".to_string(),
            temp.path().to_string_lossy().into_owned(),
        );
        let platform = Platform::new(false, "/home/fixture", env);
        let target = "/tmp/demo-run.json";
        let mut owner = ProcessCommand::new("sh")
            .args(["-c", "sleep 0.3"])
            .spawn()
            .unwrap();
        let owner_pid = owner.id() as i64;
        let mut server = ProcessCommand::new("sh")
            .args(["-c", "sleep 30"])
            .spawn()
            .unwrap();
        let server_pid = server.id();
        let owner_wait = std::thread::spawn(move || owner.wait().map(|_| ()));
        let server_wait = std::thread::spawn(move || server.wait().map(|_| ()));
        let path = crate::launch_cmd::launch_state_path(&platform, target);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            serde_json::to_string(&json!({
                "schema_version": 1, "kind": "launch_state", "target": target,
                "pid": server_pid, "program": "bitinf serve",
                "url": "http://127.0.0.1:1", "shutdown_timeout": 2.0,
            }))
            .unwrap(),
        )
        .unwrap();
        let value = runtime_watch_owner(&platform, target, owner_pid, 20).unwrap();
        assert_eq!(value["owner_exited"], true);
        assert!(value["stopped"].is_object());
        owner_wait.join().unwrap().unwrap();
        server_wait.join().unwrap().unwrap();
        assert!(!path.exists());
        assert!(!process_alive(server_pid));
    }
    #[test]
    fn calibrate_measure_endpoint_probe_writes_report() {
        let temp = TempDir::new("calibrate-endpoint");
        let config = temp.path().join("run.json");
        fs::write(
            &config,
            r#"{"exe":"/bin/true","tokenizer":"/tmp/tok","args":[],"model_name":"demo","backend":"cpu"}"#,
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0u8; 4096];
            let _ = stream.read(&mut request);
            let body = r#"{"model":"demo","choices":[{"message":{"content":"ok"}}],"usage":{"completion_tokens":4}}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(), body
            );
            stream.write_all(response.as_bytes()).unwrap();
        });
        let out_path = temp.path().join("report.json");
        let code = engine_calibrate(EngineCalibrateArgs {
            profile: config.to_string_lossy().into_owned(),
            plan: false,
            measure: true,
            review_result: None,
            apply_result: None,
            review_rollback: None,
            rollback_result: None,
            out: Some(out_path.clone()),
            exclusive: true,
            measure_command: None,
            measure_endpoint: Some(format!("http://{addr}/v1/chat/completions")),
            output: OutArgs {
                output: OutputFormat::Json,
                json: false,
                quiet: true,
            },
        });
        assert_eq!(code, ExitCode::SUCCESS);
        let report: Value = serde_json::from_slice(&fs::read(&out_path).unwrap()).unwrap();
        assert_eq!(
            report["kind"],
            crate::a5_common::legacy_dot("engine.calibration")
        );
        assert_eq!(report["hook"], "local measure-endpoint");
        assert!(report["value"].as_f64().unwrap() > 0.0);
        server.join().unwrap();
    }
    #[test]
    fn models_catalog_reads_local_feed_and_pins_roundtrip() {
        let temp = TempDir::new("catalog-pin");
        let mut env = EnvMap::new();
        env.insert(
            "XDG_STATE_HOME".to_string(),
            temp.path().to_string_lossy().into_owned(),
        );
        let platform = Platform::new(false, "/home/fixture", env);
        let feed_path = temp.path().join("feed.json");
        let sha = "a".repeat(64);
        fs::write(
            &feed_path,
            serde_json::to_string(&json!({
                "schema_version": 1, "sequence": 1, "channel": "stable",
                "generated_at": "2026-12-21T00:00:00Z",
                "models": {"packages": [{
                    "id": "demo-model", "title": "Demo", "by": "test",
                    "family": "qwen4", "repo": "org/repo", "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "licence": "Apache-2.0", "licence_url": "https://example.com/licence",
                    "quants": [{"name": "Q4_K_M", "about": "q", "ram_gb": 1.0, "arena_gb": 0.5, "files": [{"name": "demo.gguf", "size": 10, "sha256": sha}]}]
                }]}
            }))
            .unwrap(),
        )
        .unwrap();
        let feeds = catalog_feeds(std::slice::from_ref(&feed_path), None, &platform).unwrap();
        assert_eq!(feeds.len(), 1);
        assert_eq!(
            feeds[0].1.models.len(),
            1,
            "dropped: {:?}",
            feeds[0].1.models_dropped
        );
        assert_eq!(feeds[0].1.models[0].id, "demo-model");
        assert_eq!(feeds[0].1.models[0].quants[0].download_bytes(), 10);
        let pins = json!({"schema_version": 1, "pins": {"demo-model": {"quant": "Q4_K_M"}}});
        let pins_path = save_model_pins(&platform, &pins).unwrap();
        let loaded = load_model_pins(&platform).unwrap();
        assert_eq!(loaded["pins"]["demo-model"]["quant"], "Q4_K_M");
        assert!(pins_path.starts_with(temp.path()));
    }
}
