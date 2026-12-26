//! `bitinf engine show|validate`: offline engine information and run-config
//! validation.
//!
//! Reference: legacy `4f07a6b18` `engine` command in `legacy_cli/cli.py`,
//! `legacy_control/engine_component.py` (manifest packages and `resolve`), and
//! `legacy_control/doctor.py::inspect` (run-config component validation). The
//! port uses `inspect_extra::scan_component_packages`,
//! `inspect_extra::resolve_engine_reference`, and `inspect::inspect_path`.
//! No engine is started, no calibration measurement runs, and no component is
//! downloaded. `engine calibrate|install` remain unsupported live actions.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use bitinf_control::inspect::{inspect_path, ModelInspection};
use bitinf_control::inspect_extra::{
    resolve_engine_reference, scan_component_packages, verify_component_package, ComponentPackage,
    EngineLookup, EngineResolutionContext, PackageVerifyMode, BITINF_ENGINE_COMPONENT_ID,
};
use clap::{Args, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{
    finish, inspection_json, json_compact, platform_key, reconcile_engine_inspection,
    resolve_profile_or_config, CmdError, CmdResult, OutputFormat, ResolvedConfig, SCHEMA_VERSION,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum EngineAction {
    /// Show installed engine packages, or the engine selected by one run config
    Show,
    /// Validate a run config and resolve its engine offline
    Validate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum EngineVerifyArg {
    /// Hash the entrypoint and check every listed file size
    Quick,
    /// Hash every listed file
    Full,
}

/// Arguments for `bitinf engine`.
#[derive(Debug, Args)]
#[command(
    after_help = "Offline. Not implemented: engine start, calibration measurement, component download, model load, signature verification."
)]
pub struct EngineArgs {
    /// Optional action: show (default) or validate
    #[arg(value_enum)]
    action: Option<EngineAction>,
    /// Saved profile name or explicit run-config JSON path
    #[arg(long, value_name = "REF")]
    profile: Option<String>,
    /// Component folder (default: legacy_COMPONENTS_DIR or the per-user folder)
    #[arg(long, value_name = "DIR")]
    components_dir: Option<PathBuf>,
    /// Package integrity depth used while resolving
    #[arg(long, value_enum, default_value_t = EngineVerifyArg::Quick)]
    verify: EngineVerifyArg,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

pub(crate) fn mode_of(value: EngineVerifyArg) -> PackageVerifyMode {
    match value {
        EngineVerifyArg::Quick => PackageVerifyMode::Quick,
        EngineVerifyArg::Full => PackageVerifyMode::Full,
    }
}

fn components_root(platform: &Platform, args: &EngineArgs) -> PathBuf {
    let raw = args
        .components_dir
        .clone()
        .unwrap_or_else(|| discovery::components_dir(platform));
    discovery::expand_tilde(&raw, platform)
}

pub(crate) fn executable(path: &Path) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn path_status(path: &Path) -> Value {
    json!({
        "exists": fs::metadata(path).map(|meta| meta.is_file()).unwrap_or(false),
        "executable": executable(path),
    })
}

pub(crate) fn resolution_value(raw: &str, lookup: &EngineLookup) -> (Value, bool) {
    match lookup {
        EngineLookup::DirectPath(path) => {
            let status = path_status(path);
            let ok = status["executable"].as_bool().unwrap_or(false);
            (
                json!({
                    "raw": raw,
                    "status": "direct_path",
                    "exe": path.to_string_lossy(),
                    "exists": status["exists"],
                    "executable": status["executable"],
                }),
                ok,
            )
        }
        EngineLookup::Resolved(resolved) => (
            json!({
                "raw": raw,
                "status": "resolved",
                "exe": resolved.exe.to_string_lossy(),
                "package": resolved.package.to_string_lossy(),
                "version": resolved.version,
                "pinned": resolved.pinned,
            }),
            true,
        ),
        EngineLookup::Missing { marker, reason } => (
            json!({
                "raw": raw,
                "status": "missing",
                "marker": marker.to_string_lossy(),
                "reason": reason.to_string(),
            }),
            false,
        ),
        EngineLookup::IntegrityFailure {
            path,
            folder,
            message,
        } => (
            json!({
                "raw": raw,
                "status": "integrity_failure",
                "path": path.to_string_lossy(),
                "folder": folder.as_ref().map(|folder| folder.to_string_lossy().into_owned()),
                "reason": message,
            }),
            false,
        ),
        EngineLookup::Undecidable { marker, reason } => (
            json!({
                "raw": raw,
                "status": "undecidable_offline",
                "marker": marker.to_string_lossy(),
                "reason": reason.to_string(),
            }),
            false,
        ),
    }
}

pub(crate) fn resolve_for_config(
    resolved: &ResolvedConfig,
    components: &Path,
    verify: EngineVerifyArg,
) -> CmdResult<(Value, bool)> {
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
    context.verification = mode_of(verify);
    let lookup = resolve_engine_reference(raw, cfg, &context);
    Ok(resolution_value(raw, &lookup))
}

fn engine_report(
    resolved: &ResolvedConfig,
    inspection: &ModelInspection,
    engine: Value,
    engine_ok: bool,
    validate: bool,
) -> (Value, String, bool) {
    let ok = engine_ok && inspection.ok;
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "kind": if validate { "engine_validation" } else { "engine_info" },
        "profile": resolved.profile_id,
        "profile_path": resolved.profile_path.as_ref().map(|path| path.to_string_lossy().into_owned()),
        "profile_revision": resolved.profile_revision,
        "source_config": resolved.source_config.to_string_lossy(),
        "backend": inspection.backend,
        "engine": engine,
        "inspection": inspection_json(inspection),
        "execution_compatibility": inspection.execution_compatibility,
        "unsupported_live": ["engine start", "calibration measurement", "model load", "signature verification"],
    });
    let engine = &report["engine"];
    let mut human = Vec::new();
    match &resolved.profile_id {
        Some(profile) => human.push(format!(
            "Profile: {}{}",
            profile,
            resolved
                .profile_revision
                .as_ref()
                .map(|revision| format!(" (revision {revision})"))
                .unwrap_or_default()
        )),
        None => human.push("Profile: (explicit run config)".to_string()),
    }
    human.push(format!("Config: {}", resolved.source_config.display()));
    human.push(format!(
        "Components: {}; status: {}; issues: {}",
        inspection.components.len(),
        inspection.component_status.as_str(),
        inspection.issues.len()
    ));
    human.push(format!(
        "Engine: {} ({})",
        engine["raw"].as_str().unwrap_or(""),
        engine["status"].as_str().unwrap_or("unknown")
    ));
    if let Some(exe) = engine.get("exe").and_then(Value::as_str) {
        human.push(format!("Executable: {exe}"));
    }
    if let Some(version) = engine.get("version").and_then(Value::as_str) {
        human.push(format!("Engine version: {version}"));
    }
    if let Some(reason) = engine.get("reason").and_then(Value::as_str) {
        human.push(format!("Reason: {reason}"));
    }
    for issue in &inspection.issues {
        human.push(format!(
            "  {}  {}  {}  {}",
            issue.severity, issue.code, issue.component, issue.message
        ));
    }
    human.push(format!(
        "Verdict: {}",
        if ok {
            "valid"
        } else {
            "invalid or not verified offline"
        }
    ));
    (report, human.join("\n"), ok)
}

fn inventory_report(platform: &Platform, args: &EngineArgs) -> CmdResult<(Value, String, u8)> {
    let root = components_root(platform, args);
    let mode = mode_of(args.verify);
    let scan = scan_component_packages(&root.join("engine"), BITINF_ENGINE_COMPONENT_ID);
    let mut rows = Vec::new();
    let mut ok = true;
    for package in &scan.packages {
        let verified = verify_component_package(package, mode);
        let (status, error) = match &verified {
            Ok(()) => ("ok", None),
            Err(problem) => ("failed", Some(problem.to_string())),
        };
        ok &= verified.is_ok();
        rows.push(package_row(package, status, error));
    }
    let mut problems = Vec::new();
    for problem in &scan.problems {
        ok = false;
        problems.push(json!({
            "folder": problem.folder.to_string_lossy(),
            "message": problem.problem.to_string(),
        }));
    }
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "kind": "engine_inventory",
        "components_dir": discovery::expand_tilde(&root, platform).to_string_lossy(),
        "packages": rows,
        "problems": problems,
        "verify": match args.verify {
            EngineVerifyArg::Quick => "quick",
            EngineVerifyArg::Full => "full",
        },
        "unsupported_live": ["engine start", "calibration measurement", "component download"],
    });
    let mut human = vec![format!(
        "Engine packages under {}",
        root.join("engine").display()
    )];
    if rows.is_empty() {
        human.push("  none".to_string());
    }
    for row in &rows {
        let mut line = format!(
            "  {}  {}  {}  {}  {}  verified={}",
            row["id"].as_str().unwrap_or(""),
            row["version"].as_str().unwrap_or(""),
            row["platform"].as_str().unwrap_or(""),
            row["backend"].as_str().unwrap_or(""),
            row["folder"].as_str().unwrap_or(""),
            row["verified"].as_str().unwrap_or(""),
        );
        if let Some(error) = row["verify_error"].as_str() {
            line.push_str(&format!("  error: {error}"));
        }
        human.push(line);
    }
    for problem in &problems {
        human.push(format!(
            "  problem  {}  {}",
            problem["folder"].as_str().unwrap_or(""),
            problem["message"].as_str().unwrap_or("")
        ));
    }
    Ok((report, human.join("\n"), if ok { 0 } else { 5 }))
}

fn package_row(package: &ComponentPackage, status: &str, error: Option<String>) -> Value {
    json!({
        "id": package.id,
        "version": package.version,
        "platform": package.platform,
        "backend": package.backend,
        "folder": package.root.to_string_lossy(),
        "entrypoint": package.entrypoint,
        "files": package.files.len(),
        "archs": package.archs,
        "local": package.local,
        "has_signature": package.has_signature,
        "verified": status,
        "verify_error": error,
    })
}

fn build_report(platform: &Platform, args: &EngineArgs) -> CmdResult<(Value, String, u8)> {
    let action = args.action.unwrap_or(EngineAction::Show);
    let root = components_root(platform, args);
    match (&args.profile, action) {
        (Some(reference), action) => {
            let resolved = resolve_profile_or_config(platform, reference)?;
            let mut inspection = inspect_path(&resolved.source_config);
            let (engine, engine_ok) = resolve_for_config(&resolved, &root, args.verify)?;
            if let Some(raw) = engine["raw"].as_str() {
                reconcile_engine_inspection(&mut inspection, raw, engine_ok);
            }
            let (report, human, ok) = engine_report(
                &resolved,
                &inspection,
                engine,
                engine_ok,
                action == EngineAction::Validate,
            );
            Ok((report, human, if ok { 0 } else { 5 }))
        }
        (None, EngineAction::Validate) => Err(CmdError::input(
            "engine validate needs --profile REF (a saved profile name or run-config JSON path)",
        )),
        (None, EngineAction::Show) => inventory_report(platform, args),
    }
}

fn execute_engine<W: Write, E: Write>(
    platform: &Platform,
    args: EngineArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let output = args.output;
    let result = build_report(platform, &args).and_then(|(report, human, code)| {
        let text = match output {
            OutputFormat::Human => human,
            OutputFormat::Json => json_compact(&report)?,
        };
        Ok((text, code))
    });
    finish(result, output, stdout, stderr)
}

/// Run `bitinf engine`.
pub fn run(args: EngineArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute_engine(&platform, args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use std::env;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                env::temp_dir().join(format!("bitinf-a5-engine-{label}-{}-{id}", process::id()));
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

    fn run_engine(args: EngineArgs) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_engine(&platform(), args, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    fn write_model(root: &Path, exe: &str) -> PathBuf {
        let tokenizer = root.join("tokenizer");
        let pack = root.join("pack");
        fs::create_dir_all(&tokenizer).unwrap();
        fs::create_dir_all(&pack).unwrap();
        fs::write(tokenizer.join("vocab.json"), "{}").unwrap();
        fs::write(tokenizer.join("token_type.json"), "{}").unwrap();
        fs::write(tokenizer.join("merges.txt"), "m").unwrap();
        let config = root.join("config.json");
        fs::write(
            &config,
            serde_json::to_string(&json!({
                "exe": exe,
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

    #[test]
    fn validate_direct_engine_path_and_report_component_validation() {
        let temp = TempDir::new("validate");
        let engine = temp.path().join("engine.bin");
        fs::write(&engine, b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&engine, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let config = write_model(temp.path(), &engine.to_string_lossy());
        let (code, stdout, stderr) = run_engine(EngineArgs {
            action: Some(EngineAction::Validate),
            profile: Some(config.to_string_lossy().into_owned()),
            components_dir: Some(temp.path().join("components")),
            verify: EngineVerifyArg::Quick,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["kind"], "engine_validation");
        assert_eq!(value["engine"]["status"], "direct_path");

        fs::remove_file(&engine).unwrap();
        let (code, stdout, _stderr) = run_engine(EngineArgs {
            action: Some(EngineAction::Validate),
            profile: Some(config.to_string_lossy().into_owned()),
            components_dir: Some(temp.path().join("components")),
            verify: EngineVerifyArg::Quick,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], false);
        assert_eq!(value["engine"]["executable"], false);
    }

    #[test]
    fn component_reference_resolves_against_local_manifest_inventory() {
        let Some(platform_key) = platform_key() else {
            return;
        };
        let temp = TempDir::new("component");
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
        let config = write_model(
            temp.path(),
            &format!("component:{}", crate::a5_common::legacy_dash("engine")),
        );
        let (code, stdout, stderr) = run_engine(EngineArgs {
            action: Some(EngineAction::Validate),
            profile: Some(config.to_string_lossy().into_owned()),
            components_dir: Some(components.clone()),
            verify: EngineVerifyArg::Quick,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["engine"]["status"], "resolved");
        assert_eq!(value["engine"]["version"], "0.1.45");

        let (code, stdout, _stderr) = run_engine(EngineArgs {
            action: Some(EngineAction::Show),
            profile: None,
            components_dir: Some(components),
            verify: EngineVerifyArg::Quick,
            output: OutputFormat::Json,
        });
        assert_eq!(code, 0);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["kind"], "engine_inventory");
        assert_eq!(value["packages"][0]["verified"], "ok");
    }

    #[test]
    fn validate_without_profile_is_a_usage_error() {
        let (code, stdout, stderr) = run_engine(EngineArgs {
            action: Some(EngineAction::Validate),
            profile: None,
            components_dir: None,
            verify: EngineVerifyArg::Quick,
            output: OutputFormat::Human,
        });
        assert_eq!(code, 2);
        assert!(stdout.is_empty());
        assert!(stderr.contains("engine validate needs --profile"));
    }
}
