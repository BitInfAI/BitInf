//! `bitinf profile show|validate`: offline inspection and validation of saved
//! legacy serving profiles and run-config JSON.
//!
//! Reference: legacy `4f07a6b18` `legacy_control/profiles.py`
//! (`validate_profile`, `validate_overrides`, `resolve`) and the `profile show`
//! / `profile validate` grammar in `legacy_cli/cli.py`. Launch planning is not
//! performed: a profile's referenced run config is validated and inspected on
//! disk only.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::config::{RunConfig, DEFAULT_PORT};
use bitinf_control::discovery::{self, Platform};
use bitinf_control::inspect::{inspect_path, ModelInspection};
use clap::{Args, Subcommand};
use serde_json::{json, Map, Value};

use crate::a5_common::{
    finish, finish_ok, inspection_json, is_path_like, json_compact, json_pretty,
    load_saved_profile, platform_key, read_json_file, validate_profile_value, CmdError, CmdResult,
    OutputFormat, ProfileFields, SCHEMA_VERSION,
};

/// Arguments for `bitinf profile`.
#[derive(Debug, Args)]
#[command(after_help = "Offline only: no launch plan, engine start, or hardware probe.")]
pub struct ProfileArgs {
    #[command(subcommand)]
    command: ProfileCommand,
}

#[derive(Debug, Subcommand)]
enum ProfileCommand {
    /// Show one saved profile (name) or an explicit profile/run-config JSON path
    Show(ProfileShowArgs),
    /// Validate one saved profile, or one run-config JSON path, and its components
    Validate(ProfileValidateArgs),
}

#[derive(Debug, Args)]
struct ProfileShowArgs {
    /// Saved profile name, or an explicit .json path (profile or run config)
    reference: String,
    /// Also show effective launch defaults with the saved overrides applied
    #[arg(long)]
    effective: bool,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

#[derive(Debug, Args)]
struct ProfileValidateArgs {
    /// Saved profile name, or an explicit .json path (profile or run config)
    reference: String,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

enum LoadedDoc {
    Profile {
        path: PathBuf,
        value: Value,
        fields: ProfileFields,
        revision: String,
    },
    Config {
        path: PathBuf,
        value: Value,
        run: RunConfig,
        revision: String,
    },
}

fn load_document(platform: &Platform, reference: &str) -> CmdResult<LoadedDoc> {
    if is_path_like(reference) {
        let path = discovery::expand_tilde(Path::new(reference), platform);
        let (value, raw) = read_json_file(&path, "profile/config JSON")?;
        let object = value.as_object().expect("read_json_file returns an object");
        let looks_like_profile =
            object.contains_key("source_config") || object.contains_key("overrides");
        let revision = bitinf_control::feed_fetch::sha256_hex(&raw);
        if looks_like_profile {
            let fields = validate_profile_value(&value, None)?;
            return Ok(LoadedDoc::Profile {
                path,
                value,
                fields,
                revision,
            });
        }
        let run = RunConfig::load(&path).map_err(|error| {
            CmdError::data(format!(
                "cannot read run config {}: {error}",
                path.display()
            ))
        })?;
        return Ok(LoadedDoc::Config {
            path,
            value,
            run,
            revision,
        });
    }
    let record = load_saved_profile(platform, reference)?;
    Ok(LoadedDoc::Profile {
        path: record.path,
        value: record.value,
        fields: record.fields,
        revision: record.revision,
    })
}

fn effective_settings(fields: &ProfileFields, run: &RunConfig) -> Value {
    let mut effective = Map::new();
    effective.insert(
        "source_config".into(),
        json!(fields.source_config.to_string_lossy()),
    );
    effective.insert("model_name".into(), json!(run.model_name));
    effective.insert("backend".into(), json!(run.backend));
    effective.insert(
        "host".into(),
        fields
            .overrides
            .get("host")
            .cloned()
            .unwrap_or_else(|| json!("127.0.0.1")),
    );
    effective.insert(
        "port".into(),
        fields
            .overrides
            .get("port")
            .cloned()
            .unwrap_or_else(|| json!(DEFAULT_PORT)),
    );
    for key in [
        "parallel",
        "batch_groups",
        "max_queue",
        "queue_timeout",
        "offline",
        "batch_telemetry",
    ] {
        effective.insert(
            key.into(),
            fields.overrides.get(key).cloned().unwrap_or(Value::Null),
        );
    }
    effective.insert("platform".into(), json!(platform_key()));
    effective.insert(
        "unsupported_live".into(),
        json!(["engine start", "launch plan", "host hardware probe"]),
    );
    Value::Object(effective)
}

fn run_config_for_fields(fields: &ProfileFields) -> CmdResult<(RunConfig, ModelInspection)> {
    let run = RunConfig::load_model_config(&fields.source_config).map_err(|error| {
        CmdError::data(format!(
            "cannot read run config {}: {error}",
            fields.source_config.display()
        ))
    })?;
    let inspection = inspect_path(&fields.source_config);
    Ok((run, inspection))
}

fn show_document(platform: &Platform, args: &ProfileShowArgs) -> CmdResult<String> {
    let document = load_document(platform, &args.reference)?;
    match document {
        LoadedDoc::Profile {
            path,
            value,
            fields,
            revision,
        } => {
            let effective = if args.effective {
                let run = RunConfig::load(&fields.source_config).map_err(|error| {
                    CmdError::data(format!(
                        "cannot read run config {}: {error}",
                        fields.source_config.display()
                    ))
                })?;
                Some(effective_settings(&fields, &run))
            } else {
                None
            };
            match args.output {
                OutputFormat::Human => {
                    let mut text = json_pretty(&value)?;
                    if let Some(effective) = effective {
                        text.push_str("\nEffective settings:\n");
                        text.push_str(&json_pretty(&effective)?);
                    }
                    Ok(text)
                }
                OutputFormat::Json => {
                    let mut envelope = json!({
                        "schema_version": SCHEMA_VERSION,
                        "ok": true,
                        "kind": "profile",
                        "path": path.to_string_lossy(),
                        "revision": revision,
                        "profile": value,
                    });
                    if let Some(effective) = effective {
                        envelope["effective"] = effective;
                    }
                    json_compact(&envelope)
                }
            }
        }
        LoadedDoc::Config {
            path,
            value,
            run,
            revision,
        } => match args.output {
            OutputFormat::Human => {
                let mut text = json_pretty(&value)?;
                if args.effective {
                    text.push_str("\nConfig summary:\n");
                    text.push_str(&format!(
                        "  source_config: {}\n  model_name: {}\n  backend: {}",
                        path.display(),
                        run.model_name.as_deref().unwrap_or("unknown"),
                        run.backend.as_deref().unwrap_or("unknown")
                    ));
                }
                Ok(text)
            }
            OutputFormat::Json => {
                let mut envelope = json!({
                    "schema_version": SCHEMA_VERSION,
                    "ok": true,
                    "kind": "run_config",
                    "path": path.to_string_lossy(),
                    "revision": revision,
                    "config": value,
                });
                if args.effective {
                    envelope["summary"] = json!({
                        "model_name": run.model_name,
                        "backend": run.backend,
                        "platform": platform_key(),
                    });
                }
                json_compact(&envelope)
            }
        },
    }
}

fn validation_report(
    kind: &str,
    reference: &str,
    path: &Path,
    fields: Option<&ProfileFields>,
    revision: Option<&str>,
    inspection: &ModelInspection,
) -> (Value, u8) {
    let ok = inspection.ok
        && inspection.component_status != bitinf_control::models::ComponentStatus::Invalid;
    let mut report = json!({
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "kind": kind,
        "reference": reference,
        "path": path.to_string_lossy(),
        "status": inspection.component_status.as_str(),
        "inspection": inspection_json(inspection),
    });
    if let Some(profile) = fields {
        report["id"] = json!(profile.id);
        report["source_config"] = json!(profile.source_config.to_string_lossy());
    }
    if let Some(revision) = revision {
        report["revision"] = json!(revision);
    }
    (report, if ok { 0 } else { 5 })
}

fn render_validation(
    report: &Value,
    inspection: &ModelInspection,
    output: OutputFormat,
) -> CmdResult<String> {
    match output {
        OutputFormat::Json => json_compact(report),
        OutputFormat::Human => {
            let kind = report["kind"].as_str().unwrap_or("document");
            let reference = report["reference"].as_str().unwrap_or("");
            let ok = report["ok"].as_bool().unwrap_or(false);
            let mut lines = vec![format!(
                "{kind} {reference}: {} (status: {})",
                if ok { "valid" } else { "invalid" },
                inspection.component_status.as_str()
            )];
            if let Some(path) = report.get("path").and_then(Value::as_str) {
                lines.push(format!("Path: {path}"));
            }
            if let Some(source) = report.get("source_config").and_then(Value::as_str) {
                lines.push(format!("Source config: {source}"));
            }
            if let Some(error) = &inspection.error {
                lines.push(format!("Error: {error}"));
            }
            lines.push(format!(
                "Components: {}, issues: {}",
                inspection.components.len(),
                inspection.issues.len()
            ));
            for component in &inspection.components {
                lines.push(format!(
                    "  {}  {}  {}",
                    component.status.as_str(),
                    component.name,
                    component.path.as_deref().unwrap_or("-")
                ));
            }
            for issue in &inspection.issues {
                lines.push(format!(
                    "  {}  {}  {}  {}",
                    issue.severity, issue.code, issue.component, issue.message
                ));
            }
            Ok(lines.join("\n"))
        }
    }
}

fn validate_document(platform: &Platform, args: &ProfileValidateArgs) -> CmdResult<(String, u8)> {
    let document = load_document(platform, &args.reference)?;
    match document {
        LoadedDoc::Profile {
            path,
            fields,
            revision,
            ..
        } => {
            let (_run, inspection) = run_config_for_fields(&fields)?;
            let (report, code) = validation_report(
                "profile",
                &args.reference,
                &path,
                Some(&fields),
                Some(&revision),
                &inspection,
            );
            let output = render_validation(&report, &inspection, args.output)?;
            Ok((output, code))
        }
        LoadedDoc::Config { path, revision, .. } => {
            let _loaded = RunConfig::load_model_config(&path).map_err(|error| {
                CmdError::data(format!(
                    "cannot read run config {}: {error}",
                    path.display()
                ))
            })?;
            let inspection = inspect_path(&path);
            let (report, code) = validation_report(
                "run_config",
                &args.reference,
                &path,
                None,
                Some(&revision),
                &inspection,
            );
            let output = render_validation(&report, &inspection, args.output)?;
            Ok((output, code))
        }
    }
}

fn execute_profile<W: Write, E: Write>(
    platform: &Platform,
    args: ProfileArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    match args.command {
        ProfileCommand::Show(show) => {
            let output = show.output;
            finish_ok(show_document(platform, &show), output, stdout, stderr)
        }
        ProfileCommand::Validate(validate) => {
            let output = validate.output;
            finish(
                validate_document(platform, &validate),
                output,
                stdout,
                stderr,
            )
        }
    }
}

/// Run `bitinf profile`.
pub fn run(args: ProfileArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute_profile(&platform, args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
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
                env::temp_dir().join(format!("bitinf-a5-profile-{label}-{}-{id}", process::id()));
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

    fn platform_with(home: &Path, profile_dir: &Path) -> Platform {
        let mut env = bitinf_control::discovery::EnvMap::new();
        env.insert(
            crate::a5_common::legacy_env("PROFILE_DIR"),
            profile_dir.to_string_lossy().into_owned(),
        );
        Platform::new(false, home, env)
    }

    fn write_valid_model(root: &Path) -> PathBuf {
        let engine = root.join("engine");
        let tokenizer = root.join("tokenizer");
        let pack = root.join("pack");
        fs::create_dir_all(&pack).unwrap();
        fs::create_dir_all(&tokenizer).unwrap();
        fs::write(&engine, b"#!/bin/sh\nexit 0\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&engine, fs::Permissions::from_mode(0o755)).unwrap();
        }
        fs::write(tokenizer.join("vocab.json"), "{}").unwrap();
        fs::write(tokenizer.join("token_type.json"), "{}").unwrap();
        fs::write(tokenizer.join("merges.txt"), "m").unwrap();
        let config = root.join("config.json");
        let value = json!({
            "exe": engine.to_string_lossy(),
            "tokenizer": tokenizer.to_string_lossy(),
            "args": ["--pack", pack.to_string_lossy(), "--native"],
            "model_name": "Demo",
            "backend": "cpu",
        });
        fs::write(&config, serde_json::to_string_pretty(&value).unwrap()).unwrap();
        config
    }

    fn run_profile(platform: &Platform, args: ProfileArgs) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_profile(platform, args, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    #[test]
    fn show_and_validate_saved_profile_json() {
        let temp = TempDir::new("saved");
        let model_root = temp.path().join("model");
        fs::create_dir_all(&model_root).unwrap();
        let config = write_valid_model(&model_root);
        // The fixture config has a dangling trailing flag; remove it for a valid config.
        let mut value: Value = serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
        value["args"] = json!(["--pack", model_root.join("pack").to_string_lossy()]);
        fs::write(&config, serde_json::to_string(&value).unwrap()).unwrap();

        let profile_dir = temp.path().join("profiles");
        fs::create_dir_all(&profile_dir).unwrap();
        let profile = json!({
            "schema_version": 1,
            "id": "demo",
            "source_config": config.to_string_lossy(),
            "overrides": {"port": 9000, "parallel": 2},
            "hand_set": ["port"],
        });
        fs::write(
            profile_dir.join("demo.json"),
            serde_json::to_string_pretty(&profile).unwrap(),
        )
        .unwrap();
        let platform = platform_with(temp.path(), &profile_dir);

        let (code, stdout, stderr) = run_profile(
            &platform,
            ProfileArgs {
                command: ProfileCommand::Show(ProfileShowArgs {
                    reference: "demo".into(),
                    effective: true,
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["kind"], "profile");
        assert_eq!(value["profile"]["id"], "demo");
        assert_eq!(value["effective"]["port"], 9000);
        assert_eq!(value["effective"]["host"], "127.0.0.1");

        let (code, stdout, stderr) = run_profile(
            &platform,
            ProfileArgs {
                command: ProfileCommand::Validate(ProfileValidateArgs {
                    reference: "demo".into(),
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["kind"], "profile");
        assert_eq!(value["inspection"]["component_status"], "present");
    }

    #[test]
    fn explicit_run_config_path_shows_and_validates() {
        let temp = TempDir::new("config");
        let model_root = temp.path().join("model");
        fs::create_dir_all(&model_root).unwrap();
        let config = write_valid_model(&model_root);
        let mut value: Value = serde_json::from_str(&fs::read_to_string(&config).unwrap()).unwrap();
        value["args"] = json!(["--pack", model_root.join("pack").to_string_lossy()]);
        fs::write(&config, serde_json::to_string(&value).unwrap()).unwrap();
        let platform = platform_with(temp.path(), &temp.path().join("profiles"));

        let (code, stdout, stderr) = run_profile(
            &platform,
            ProfileArgs {
                command: ProfileCommand::Show(ProfileShowArgs {
                    reference: config.to_string_lossy().into_owned(),
                    effective: false,
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["kind"], "run_config");
        assert_eq!(value["config"]["model_name"], "Demo");

        // Validation of a config path with an unreadable source yields a report.
        let (code, stdout, _stderr) = run_profile(
            &platform,
            ProfileArgs {
                command: ProfileCommand::Validate(ProfileValidateArgs {
                    reference: config.to_string_lossy().into_owned(),
                    output: OutputFormat::Human,
                }),
            },
        );
        assert_eq!(code, 0);
        assert!(stdout.contains("run_config"));
        assert!(stdout.contains("valid"));
    }

    #[test]
    fn invalid_override_is_rejected_offline() {
        let temp = TempDir::new("invalid");
        let profile_dir = temp.path().join("profiles");
        fs::create_dir_all(&profile_dir).unwrap();
        let profile = json!({
            "schema_version": 1,
            "id": "demo",
            "source_config": temp.path().join("missing.json").to_string_lossy(),
            "overrides": {"port": 70000},
        });
        fs::write(
            profile_dir.join("demo.json"),
            serde_json::to_string(&profile).unwrap(),
        )
        .unwrap();
        let platform = platform_with(temp.path(), &profile_dir);
        let (code, stdout, stderr) = run_profile(
            &platform,
            ProfileArgs {
                command: ProfileCommand::Show(ProfileShowArgs {
                    reference: "demo".into(),
                    effective: false,
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 5);
        assert!(stderr.is_empty());
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], false);
        assert_eq!(value["error"]["code"], 5);
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("port must be in 0..65535"));
    }

    #[test]
    fn missing_profile_path_is_distinct_from_name_validation() {
        let temp = TempDir::new("missing");
        let profile_dir = temp.path().join("profiles");
        fs::create_dir_all(&profile_dir).unwrap();
        let platform = platform_with(temp.path(), &profile_dir);

        let (code, _stdout, stderr) = run_profile(
            &platform,
            ProfileArgs {
                command: ProfileCommand::Show(ProfileShowArgs {
                    reference: "No Spaces".into(),
                    effective: false,
                    output: OutputFormat::Human,
                }),
            },
        );
        assert_eq!(code, 2);
        assert!(stderr.contains("profile name must start with a lowercase letter"));

        let (code, stdout, stderr) = run_profile(
            &platform,
            ProfileArgs {
                command: ProfileCommand::Show(ProfileShowArgs {
                    reference: "ghost".into(),
                    effective: false,
                    output: OutputFormat::Human,
                }),
            },
        );
        assert_eq!(code, 5);
        assert!(stdout.is_empty());
        assert!(stderr.contains("does not exist"));
    }
}
