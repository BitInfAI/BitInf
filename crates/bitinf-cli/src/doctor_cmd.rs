//! `bitinf doctor`: offline component inspection of one profile/run config (or
//! the discovered installation), optionally followed by the real host hardware
//! probe.
//!
//! Reference: legacy `4f07a6b18` `doctor` in `legacy_cli/cli.py`
//! (`--profile`, `--components`, `--live`, `--output`) and
//! `legacy_control/doctor.py` / `models.py::_summary`. Component inspection is
//! the Rust control crate's `inspect_path` / `list_installed`; live values come
//! only from `probe::probe_hardware()` and absent readings stay absent.
//! Signature verification, engine execution, and model loading are not
//! performed.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use bitinf_control::inspect::{inspect_path, list_installed, ModelInspection};
use bitinf_control::models::ComponentStatus;
use bitinf_control::status::Hardware;
use clap::Args;
use serde_json::{json, Value};

use crate::a5_common::{
    finish, format_hardware, inspection_json, json_compact, reconcile_engine_inspection,
    resolve_profile_or_config, CmdResult, OutputFormat, ResolvedConfig, SCHEMA_VERSION,
};
use crate::engine_cmd::{resolve_for_config, EngineVerifyArg};

/// Arguments for `bitinf doctor`.
#[derive(Debug, Args)]
#[command(
    after_help = "Offline unless --live. Not implemented: engine execution, model load, signature verification."
)]
pub struct DoctorArgs {
    /// Saved profile name or explicit run-config JSON path (default: discover the local install)
    #[arg(long, value_name = "REF")]
    profile: Option<String>,
    /// Include component inventory (the default; accepted for legacy CLI parity)
    #[arg(long)]
    components: bool,
    /// Query this host's CPU, RAM, and GPU inventory and include it in the report
    #[arg(long)]
    live: bool,
    /// Component folder used to resolve `component:` engine references
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

struct DoctorRun {
    json: Value,
    human: String,
    ok: bool,
}

fn inspection_ok(inspection: &ModelInspection) -> bool {
    inspection.ok && inspection.component_status != ComponentStatus::Invalid
}

fn inspection_lines(inspection: &ModelInspection) -> Vec<String> {
    let mut lines = vec![format!(
        "  {}  {}  {}",
        inspection.component_status.as_str(),
        inspection.id.as_deref().unwrap_or("(unknown)"),
        inspection
            .source_config
            .as_deref()
            .unwrap_or("(no source config)")
    )];
    for component in &inspection.components {
        let mut detail = format!(
            "    {}  {}  {}  {}",
            component.status.as_str(),
            component.name,
            component.kind,
            if component.required {
                "required"
            } else {
                "optional"
            }
        );
        if let Some(path) = &component.path {
            detail.push_str("  ");
            detail.push_str(path);
        }
        if let Some(reason) = &component.reason {
            detail.push_str("  reason: ");
            detail.push_str(reason);
        }
        lines.push(detail);
    }
    for issue in &inspection.issues {
        lines.push(format!(
            "    {}  {}  {}  {}",
            issue.severity, issue.code, issue.component, issue.message
        ));
    }
    lines
}

fn profile_report(
    resolved: &ResolvedConfig,
    inspection: &ModelInspection,
    engine: &serde_json::Value,
    engine_ok: bool,
    hardware: Option<Hardware>,
) -> CmdResult<DoctorRun> {
    let ok = inspection_ok(inspection) && engine_ok;
    let hardware_value = hardware
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|error| {
            crate::a5_common::CmdError::new(2, format!("could not encode hardware: {error}"))
        })?;
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "profile": resolved.profile_id,
        "profile_path": resolved.profile_path.as_ref().map(|path| path.to_string_lossy().into_owned()),
        "profile_revision": resolved.profile_revision,
        "source_config": resolved.source_config.to_string_lossy(),
        "backend": inspection.backend,
        "ok": ok,
        "model": inspection_json(inspection),
        "engine": engine,
        "components": inspection.components,
        "issues": inspection.issues,
        "live_gpu_probe": hardware_value,
        "unsupported_live": ["engine execution", "model load", "signature verification"],
    });
    let envelope = json!({
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "report": report,
    });
    let mut human = Vec::new();
    if let Some(profile) = &resolved.profile_id {
        human.push(format!(
            "Profile: {}{}",
            profile,
            resolved
                .profile_revision
                .as_ref()
                .map(|revision| format!(" (revision {revision})"))
                .unwrap_or_default()
        ));
    } else {
        human.push("Profile: (explicit run config)".to_string());
    }
    human.push(format!("Config: {}", resolved.source_config.display()));
    human.push(format!(
        "Status: {}; components: {}, issues: {}",
        inspection.component_status.as_str(),
        inspection.components.len(),
        inspection.issues.len()
    ));
    human.push(format!(
        "Engine: {} ({})",
        engine["raw"].as_str().unwrap_or(""),
        engine["status"].as_str().unwrap_or("unknown")
    ));
    human.extend(inspection_lines(inspection));
    if let Some(hardware) = &hardware {
        human.push("Live hardware:".to_string());
        human.push(format_hardware(hardware));
    }
    Ok(DoctorRun {
        json: envelope,
        human: human.join("\n"),
        ok,
    })
}

fn discovered_report(platform: &Platform, hardware: Option<Hardware>) -> CmdResult<DoctorRun> {
    let found = discovery::discover(platform, None, None);
    let mut installed = list_installed(&found.install_dir);
    let components = discovery::components_dir(platform);
    for inspection in &mut installed.models {
        let Some(source_config) = inspection.source_config.clone() else {
            continue;
        };
        let Ok(run) = bitinf_control::config::RunConfig::load_model_config(&source_config) else {
            continue;
        };
        let resolved = ResolvedConfig {
            profile_id: None,
            profile_revision: None,
            profile_path: None,
            source_config: PathBuf::from(source_config),
            run,
        };
        let Ok((engine, engine_ok)) =
            resolve_for_config(&resolved, &components, EngineVerifyArg::Quick)
        else {
            continue;
        };
        if let Some(raw) = engine["raw"].as_str() {
            reconcile_engine_inspection(inspection, raw, engine_ok);
        }
    }
    let ok = installed.models.iter().all(inspection_ok);
    let hardware_value = hardware
        .as_ref()
        .map(serde_json::to_value)
        .transpose()
        .map_err(|error| {
            crate::a5_common::CmdError::new(2, format!("could not encode hardware: {error}"))
        })?;
    let models: Vec<Value> = installed.models.iter().map(inspection_json).collect();
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "profile": Value::Null,
        "source_config": Value::Null,
        "backend": Value::Null,
        "ok": ok,
        "install_dir": found.install_dir.to_string_lossy(),
        "install_dir_source": found.install_dir_source.as_str(),
        "model_count": installed.models.len(),
        "models": models,
        "live_gpu_probe": hardware_value,
        "unsupported_live": ["engine execution", "model load", "signature verification"],
    });
    let envelope = json!({
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "report": report,
    });
    let mut human = vec![
        "Profile: (none; discovered installation)".to_string(),
        format!(
            "Install: {} ({})",
            found.install_dir.display(),
            found.install_dir_source.as_str()
        ),
        format!("Models: {}", installed.models.len()),
    ];
    if installed.models.is_empty() {
        human.push("  no installed model run configs".to_string());
    } else {
        for inspection in &installed.models {
            human.extend(inspection_lines(inspection));
        }
    }
    if let Some(hardware) = &hardware {
        human.push("Live hardware:".to_string());
        human.push(format_hardware(hardware));
    }
    Ok(DoctorRun {
        json: envelope,
        human: human.join("\n"),
        ok,
    })
}

fn execute_doctor_with<W: Write, E: Write>(
    platform: &Platform,
    args: DoctorArgs,
    hardware: Option<Hardware>,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let output = args.output;
    let _ = args.components;
    let result: CmdResult<(String, u8)> = (|| {
        let run = match &args.profile {
            Some(reference) => {
                let resolved = resolve_profile_or_config(platform, reference)?;
                let mut inspection = inspect_path(&resolved.source_config);
                let raw_components = args
                    .components_dir
                    .clone()
                    .unwrap_or_else(|| discovery::components_dir(platform));
                let components = discovery::expand_tilde(&raw_components, platform);
                let (engine, engine_ok) =
                    resolve_for_config(&resolved, &components, EngineVerifyArg::Quick)?;
                if let Some(raw) = engine["raw"].as_str() {
                    reconcile_engine_inspection(&mut inspection, raw, engine_ok);
                }
                profile_report(&resolved, &inspection, &engine, engine_ok, hardware)?
            }
            None => discovered_report(platform, hardware)?,
        };
        let text = match output {
            OutputFormat::Human => run.human,
            OutputFormat::Json => json_compact(&run.json)?,
        };
        Ok((text, if run.ok { 0 } else { 5 }))
    })();
    finish(result, output, stdout, stderr)
}

fn execute_doctor<W: Write, E: Write>(
    platform: &Platform,
    args: DoctorArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let hardware = if args.live {
        Some(bitinf_control::probe::probe_hardware())
    } else {
        None
    };
    execute_doctor_with(platform, args, hardware, stdout, stderr)
}

/// Run `bitinf doctor`.
pub fn run(args: DoctorArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute_doctor(&platform, args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use bitinf_control::status::{CpuInfo, GpuEntry, MemoryInfo};
    use std::env;
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                env::temp_dir().join(format!("bitinf-a5-doctor-{label}-{}-{id}", process::id()));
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

    fn write_fixture(root: &Path) -> (PathBuf, PathBuf) {
        let install = root.join("install");
        let engine = root.join("engine.bin");
        let tokenizer = root.join("tokenizer");
        let pack = root.join("pack");
        fs::create_dir_all(&install).unwrap();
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
        let config = install.join(format!("{}-demo.json", crate::a5_common::legacy_name()));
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
        (install, config)
    }

    fn platform(home: &Path) -> Platform {
        Platform::new(false, home, EnvMap::new())
    }

    fn fixture_hardware() -> Hardware {
        Hardware {
            backend: Some("cpu".into()),
            gpus: vec![GpuEntry {
                index: 0,
                name: "Fixture GPU".into(),
                vram_mib: Some(8192),
                backend: "cpu".into(),
                ..GpuEntry::default()
            }],
            cpu: CpuInfo {
                name: Some("Fixture CPU".into()),
                cores: Some(8),
                threads: Some(16),
                sockets: Some(1),
                numa_nodes: Some(1),
            },
            ram: MemoryInfo {
                used_bytes: None,
                total_bytes: Some(16 * (1u64 << 30)),
            },
            gpu_note: None,
        }
    }

    fn run_doctor(
        platform: &Platform,
        args: DoctorArgs,
        hardware: Option<Hardware>,
    ) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_doctor_with(platform, args, hardware, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    #[test]
    fn explicit_run_config_reports_components_and_injected_live_hardware() {
        let temp = TempDir::new("config");
        let (_install, config) = write_fixture(temp.path());
        let (code, stdout, stderr) = run_doctor(
            &platform(temp.path()),
            DoctorArgs {
                profile: Some(config.to_string_lossy().into_owned()),
                components: true,
                live: true,
                components_dir: None,
                output: OutputFormat::Json,
            },
            Some(fixture_hardware()),
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stderr.is_empty());
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(
            value["report"]["source_config"],
            config.to_string_lossy().as_ref()
        );
        assert_eq!(value["report"]["model"]["component_status"], "present");
        assert_eq!(
            value["report"]["live_gpu_probe"]["cpu"]["name"],
            "Fixture CPU"
        );
        assert_eq!(
            value["report"]["live_gpu_probe"]["gpus"][0]["name"],
            "Fixture GPU"
        );
    }

    #[test]
    fn component_engine_reference_is_reconciled_with_the_file_inspection() {
        let Some(platform_key) = crate::a5_common::platform_key() else {
            return;
        };
        let temp = TempDir::new("component-ref");
        let (_install, config) = write_fixture(temp.path());
        let components = temp.path().join("components");
        let package = components.join("engine").join("0.1.45-fixture-cpu");
        fs::create_dir_all(&package).unwrap();
        let program = package.join("engine-bin");
        fs::write(&program, b"engine-bin").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&program, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let digest = bitinf_control::feed_fetch::sha256_hex(b"engine-bin");
        fs::write(
            package.join("engine-component.json"),
            serde_json::to_string(&json!({
                "schema_version": 2,
                "id": crate::a5_common::legacy_dash("engine"),
                "version": "0.1.45",
                "platform": platform_key,
                "backend": "cpu",
                "entrypoint": "engine-bin",
                "build_id": "fixture",
                "archs": [],
                "files": [{"path": "engine-bin", "sha256": digest, "bytes": 10}],
            }))
            .unwrap(),
        )
        .unwrap();
        let mut value: Value = serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
        value["exe"] = json!(format!(
            "component:{}",
            crate::a5_common::legacy_dash("engine")
        ));
        fs::write(&config, serde_json::to_string(&value).unwrap()).unwrap();

        let (code, stdout, stderr) = run_doctor(
            &platform(temp.path()),
            DoctorArgs {
                profile: Some(config.to_string_lossy().into_owned()),
                components: true,
                live: false,
                components_dir: Some(components),
                output: OutputFormat::Json,
            },
            None,
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["report"]["engine"]["status"], "resolved");
        assert_eq!(value["report"]["model"]["component_status"], "present");
        assert_eq!(value["report"]["model"]["issue_codes"], json!([]));
    }

    #[test]
    fn saved_profile_name_resolves_and_missing_components_return_exit_five() {
        let temp = TempDir::new("profile");
        let (_install, config) = write_fixture(temp.path());
        let profiles = temp.path().join("profiles");
        fs::create_dir_all(&profiles).unwrap();
        fs::write(
            profiles.join("demo.json"),
            serde_json::to_string(&json!({
                "schema_version": 1,
                "id": "demo",
                "source_config": config.to_string_lossy(),
                "overrides": {},
            }))
            .unwrap(),
        )
        .unwrap();
        let mut env = EnvMap::new();
        env.insert(
            crate::a5_common::legacy_env("PROFILE_DIR"),
            profiles.to_string_lossy().into_owned(),
        );
        let platform = Platform::new(false, temp.path(), env);

        let (code, stdout, stderr) = run_doctor(
            &platform,
            DoctorArgs {
                profile: Some("demo".into()),
                components: false,
                live: false,
                components_dir: None,
                output: OutputFormat::Human,
            },
            None,
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        assert!(stdout.contains("Profile: demo"));
        assert!(stdout.contains("Config:"));
        assert!(!stdout.contains("Live hardware:"));

        // Remove a required tokenizer file to force a failed inspection.
        fs::remove_file(temp.path().join("tokenizer").join("vocab.json")).unwrap();
        let (code, stdout, stderr) = run_doctor(
            &platform,
            DoctorArgs {
                profile: Some("demo".into()),
                components: true,
                live: false,
                components_dir: None,
                output: OutputFormat::Json,
            },
            None,
        );
        assert_eq!(code, 5, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], false);
        assert!(value["report"]["model"]["issue_codes"]
            .as_array()
            .is_some_and(|items| !items.is_empty()));
    }
}
