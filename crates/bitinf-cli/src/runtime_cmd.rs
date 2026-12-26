//! `bitinf runtime info`: offline runtime information assembled from one
//! profile/run config, its component inspection, the selected engine, and
//! optional saved or live hardware.
//!
//! Reference: legacy `4f07a6b18` `runtime` command in `legacy_cli/cli.py`
//! (`start`, `status`, `verify`, `stop`, `cleanup`, `restart`) and
//! `legacy_control/runtime.py`. This slice is read-only and offline: it never
//! starts/stops an owned server, never queries a loopback API, and never
//! claims a live instance or readiness value. Those actions are listed as
//! unsupported live actions in the report.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use bitinf_control::inspect::inspect_path;
use bitinf_control::inspect_extra::{
    resolve_engine_reference, EngineResolutionContext, PackageVerifyMode,
};
use bitinf_control::status::Hardware;
use clap::{Args, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{
    finish, format_hardware, inspection_json, json_compact, load_saved_hardware, platform_key,
    reconcile_engine_inspection, resolve_profile_or_config, CmdError, CmdResult, OutputFormat,
    ResolvedConfig, SCHEMA_VERSION,
};
use crate::engine_cmd::resolution_value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum RuntimeAction {
    /// Show offline runtime information (default)
    Info,
}

/// Arguments for `bitinf runtime`.
#[derive(Debug, Args)]
#[command(
    after_help = "Offline read-only info. Not implemented: runtime start/stop/restart/verify, status against a live instance, cleanup, and network calls."
)]
pub struct RuntimeArgs {
    /// Optional action: info (default)
    #[arg(value_enum)]
    action: Option<RuntimeAction>,
    /// Saved profile name or explicit run-config JSON path
    #[arg(long, value_name = "REF")]
    profile: Option<String>,
    /// Saved hardware/status JSON to use instead of probing
    #[arg(long, value_name = "FILE", conflicts_with = "live")]
    hardware: Option<PathBuf>,
    /// Probe this host's CPU, RAM, and GPU inventory
    #[arg(long)]
    live: bool,
    /// Component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

fn resolve_engine(resolved: &ResolvedConfig, components: &Path) -> CmdResult<(Value, bool)> {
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

fn execute_runtime_with<W: Write, E: Write>(
    platform: &Platform,
    args: RuntimeArgs,
    hardware: Option<Hardware>,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let output = args.output;
    let result: CmdResult<(String, u8)> = (|| {
        let Some(reference) = args.profile.as_deref() else {
            return Err(CmdError::input(
                "runtime info needs --profile REF (a saved profile name or run-config JSON path)",
            ));
        };
        let resolved = resolve_profile_or_config(platform, reference)?;
        let mut inspection = inspect_path(&resolved.source_config);
        let raw_components = args
            .components_dir
            .clone()
            .unwrap_or_else(|| discovery::components_dir(platform));
        let components = discovery::expand_tilde(&raw_components, platform);
        let (engine, engine_ok) = resolve_engine(&resolved, &components)?;
        if let Some(raw) = engine["raw"].as_str() {
            reconcile_engine_inspection(&mut inspection, raw, engine_ok);
        }
        let ok = inspection.ok
            && inspection.component_status != bitinf_control::models::ComponentStatus::Invalid
            && engine_ok;
        let hardware_value = hardware
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(|error| CmdError::new(2, format!("could not encode hardware: {error}")))?;
        let report = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": ok,
            "kind": "runtime_info",
            "profile": resolved.profile_id,
            "profile_path": resolved.profile_path.as_ref().map(|path| path.to_string_lossy().into_owned()),
            "profile_revision": resolved.profile_revision,
            "source_config": resolved.source_config.to_string_lossy(),
            "model_name": resolved.run.model_name,
            "backend": inspection.backend,
            "engine": engine,
            "config_status": inspection.component_status.as_str(),
            "inspection": inspection_json(&inspection),
            "hardware": hardware_value,
            "runtime": {
                "mode": "offline_info",
                "live_instance": Value::Null,
                "owned_process": false,
                "readiness": Value::Null,
            },
            "unsupported_live": [
                "runtime start/restart",
                "runtime status against an owned instance",
                "runtime verify generation",
                "runtime stop",
                "runtime cleanup",
                "network calls"
            ],
        });
        let text = match output {
            OutputFormat::Json => json_compact(&report)?,
            OutputFormat::Human => {
                let mut lines = Vec::new();
                match &resolved.profile_id {
                    Some(profile) => lines.push(format!(
                        "Profile: {}{}",
                        profile,
                        resolved
                            .profile_revision
                            .as_ref()
                            .map(|revision| format!(" (revision {revision})"))
                            .unwrap_or_default()
                    )),
                    None => lines.push("Profile: (explicit run config)".to_string()),
                }
                lines.push(format!("Config: {}", resolved.source_config.display()));
                lines.push(format!(
                    "Model: {}",
                    resolved.run.model_name.as_deref().unwrap_or("unknown")
                ));
                lines.push(format!(
                    "Backend: {}",
                    inspection.backend.as_deref().unwrap_or("unknown")
                ));
                lines.push(format!(
                    "Config status: {}; components: {}; issues: {}",
                    inspection.component_status.as_str(),
                    inspection.components.len(),
                    inspection.issues.len()
                ));
                lines.push(format!(
                    "Engine: {} ({})",
                    report["engine"]["raw"].as_str().unwrap_or(""),
                    report["engine"]["status"].as_str().unwrap_or("unknown")
                ));
                if let Some(reason) = report["engine"]["reason"].as_str() {
                    lines.push(format!("Engine reason: {reason}"));
                }
                match &hardware {
                    Some(hardware) => {
                        lines.push("Hardware:".to_string());
                        lines.push(format_hardware(hardware));
                    }
                    None => lines.push(
                        "Hardware: not requested (use --live or --hardware FILE)".to_string(),
                    ),
                }
                lines.push("Runtime instance: not queried (read-only offline info)".to_string());
                lines.join("\n")
            }
        };
        Ok((text, if ok { 0 } else { 5 }))
    })();
    finish(result, output, stdout, stderr)
}

fn execute_runtime<W: Write, E: Write>(
    platform: &Platform,
    args: RuntimeArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    if args.live && args.hardware.is_some() {
        return finish(
            Err(CmdError::input(
                "use either --live or --hardware FILE, not both",
            )),
            args.output,
            stdout,
            stderr,
        );
    }
    let hardware = if let Some(path) = &args.hardware {
        let expanded = discovery::expand_tilde(path, platform);
        match load_saved_hardware(&expanded) {
            Ok(hardware) => Some(hardware),
            Err(error) => return finish(Err(error), args.output, stdout, stderr),
        }
    } else if args.live {
        Some(bitinf_control::probe::probe_hardware())
    } else {
        None
    };
    execute_runtime_with(platform, args, hardware, stdout, stderr)
}

/// Run `bitinf runtime`.
pub fn run(args: RuntimeArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute_runtime(&platform, args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use bitinf_control::status::{CpuInfo, MemoryInfo};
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
                env::temp_dir().join(format!("bitinf-a5-runtime-{label}-{}-{id}", process::id()));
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

    fn fixture(temp: &TempDir) -> PathBuf {
        let engine = temp.path().join("engine.bin");
        let tokenizer = temp.path().join("tokenizer");
        let pack = temp.path().join("pack");
        fs::create_dir_all(&tokenizer).unwrap();
        fs::create_dir_all(&pack).unwrap();
        fs::write(&engine, b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&engine, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::write(tokenizer.join("vocab.json"), "{}").unwrap();
        fs::write(tokenizer.join("token_type.json"), "{}").unwrap();
        fs::write(tokenizer.join("merges.txt"), "m").unwrap();
        let config = temp.path().join("config.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": engine.to_string_lossy(),
                "tokenizer": tokenizer.to_string_lossy(),
                "args": ["--pack", pack.to_string_lossy()],
                "model_name": "Demo",
                "backend": "cpu",
            }))
            .unwrap(),
        )
        .unwrap();
        config
    }

    fn run_runtime(args: RuntimeArgs, hardware: Option<Hardware>) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_runtime_with(&platform(), args, hardware, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    #[test]
    fn info_combines_config_engine_and_saved_hardware_without_live_claim() {
        let temp = TempDir::new("info");
        let config = fixture(&temp);
        let (code, stdout, stderr) = run_runtime(
            RuntimeArgs {
                action: Some(RuntimeAction::Info),
                profile: Some(config.to_string_lossy().into_owned()),
                hardware: None,
                live: false,
                components_dir: Some(temp.path().join("components")),
                output: OutputFormat::Json,
            },
            Some(Hardware {
                backend: Some("cpu".into()),
                gpus: Vec::new(),
                cpu: CpuInfo {
                    name: Some("Fixture CPU".into()),
                    cores: Some(4),
                    threads: Some(8),
                    sockets: None,
                    numa_nodes: None,
                },
                ram: MemoryInfo {
                    used_bytes: None,
                    total_bytes: Some(8 * (1u64 << 30)),
                },
                gpu_note: None,
            }),
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["kind"], "runtime_info");
        assert_eq!(value["ok"], true);
        assert_eq!(value["model_name"], "Demo");
        assert_eq!(value["engine"]["status"], "direct_path");
        assert_eq!(value["hardware"]["cpu"]["name"], "Fixture CPU");
        assert_eq!(value["runtime"]["mode"], "offline_info");
        assert_eq!(value["runtime"]["live_instance"], Value::Null);
        assert_eq!(value["runtime"]["owned_process"], false);
    }

    #[test]
    fn hardware_file_is_loaded_by_the_command_entrypoint() {
        let temp = TempDir::new("hardware-file");
        let config = fixture(&temp);
        let hardware = temp.path().join("hardware.json");
        fs::write(
            &hardware,
            serde_json::to_string(&json!({
                "hardware": {
                    "backend": "cpu",
                    "gpus": [],
                    "cpu": {"name": "Saved CPU", "cores": 2, "threads": 4},
                    "ram": {"total_bytes": 4294967296u64},
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let args = RuntimeArgs {
            action: None,
            profile: Some(config.to_string_lossy().into_owned()),
            hardware: Some(hardware),
            live: false,
            components_dir: Some(temp.path().join("components")),
            output: OutputFormat::Json,
        };
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_runtime(&platform(), args, &mut stdout, &mut stderr);
        assert_eq!(code, 0, "stderr: {}", String::from_utf8_lossy(&stderr));
        let value: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(value["hardware"]["cpu"]["name"], "Saved CPU");
    }

    #[test]
    fn missing_profile_is_a_usage_error() {
        let (code, stdout, stderr) = run_runtime(
            RuntimeArgs {
                action: None,
                profile: None,
                hardware: None,
                live: false,
                components_dir: None,
                output: OutputFormat::Human,
            },
            None,
        );
        assert_eq!(code, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains("runtime info needs --profile"));
    }
}
