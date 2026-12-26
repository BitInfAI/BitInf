//! `bitinf config [show|paths]`: show the effective offline paths and launch
//! defaults derived from the current environment.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/connections.py` (client defaults),
//! `legacy_control/profiles.py` (profile folder and override keys),
//! `legacy_control/discovery.py` (component/install/settings paths), and
//! `config show` in `legacy_cli/monitor_commands.py`. No environment variable
//! value is treated as a credential; only origins and names are printed.

use std::io::{self, Write};
use std::process::ExitCode;

use bitinf_control::config::{DEFAULT_ACCESS, DEFAULT_PORT, DEFAULT_TUNE};
use bitinf_control::discovery::{self, Platform};
use clap::{Args, ValueEnum};
use serde_json::{json, Value};

use crate::a5_common::{
    connection_dir, finish_ok, json_compact, profile_dir, CmdResult, OutputFormat, SCHEMA_VERSION,
};

const DEFAULT_CONNECTION_URL: &str = "http://127.0.0.1:8095";
const PROFILE_OVERRIDE_KEYS: &[&str] = &[
    "host",
    "port",
    "parallel",
    "batch_groups",
    "max_queue",
    "queue_timeout",
    "offline",
    "batch_telemetry",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ConfigAction {
    /// Show paths and defaults (default)
    Show,
    /// Show only the resolved paths
    Paths,
}

/// Arguments for `bitinf config`.
#[derive(Debug, Args)]
#[command(after_help = "Offline only: prints paths/defaults; no secret values or network access.")]
pub struct ConfigArgs {
    /// Optional action: show (default) or paths
    #[arg(value_enum)]
    action: Option<ConfigAction>,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

fn origin(platform: &Platform, keys: &[&str]) -> String {
    for key in keys {
        if platform.env_value(key).is_some() {
            return (*key).to_string();
        }
    }
    "default".to_string()
}

fn build_report(platform: &Platform) -> CmdResult<Value> {
    let profiles = profile_dir(platform);
    let connections = connection_dir(platform)?;
    let components = discovery::components_dir(platform);
    let app_install = discovery::app_install_dir(platform);
    let app_settings = discovery::app_settings_file(platform);
    let own_settings = discovery::own_settings_file(platform);
    let documents = discovery::documents_dirs(platform);
    let paths = json!({
        "profile_dir": profiles.to_string_lossy(),
        "connection_dir": connections.to_string_lossy(),
        "components_dir": components.to_string_lossy(),
        "app_install_dir": app_install.to_string_lossy(),
        "app_settings_file": app_settings.to_string_lossy(),
        "own_settings_file": own_settings.to_string_lossy(),
        "documents_dirs": documents.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>(),
    });
    let origins = json!({
        "profile_dir": origin(platform, &[&crate::a5_common::legacy_env("PROFILE_DIR")]),
        "connection_dir": origin(platform, &[&crate::a5_common::legacy_env("CONNECTION_DIR")]),
        "components_dir": origin(platform, &[&crate::a5_common::legacy_env("COMPONENTS_DIR")]),
        "app_install_dir": origin(platform, &[&crate::a5_common::legacy_env("COMPONENTS_DIR")]),
        "settings_file": origin(platform, &[&crate::a5_common::legacy_env("SETTINGS_FILE")]),
    });
    let defaults = json!({
        "listen_host": "127.0.0.1",
        "port": DEFAULT_PORT,
        "tune": DEFAULT_TUNE,
        "access": DEFAULT_ACCESS,
        "connection_url": DEFAULT_CONNECTION_URL,
        "telemetry_credential_env": crate::a5_common::legacy_env("TELEMETRY_KEY"),
        "api_credential_env": crate::a5_common::legacy_env("API_KEY"),
        "profile_overrides": PROFILE_OVERRIDE_KEYS,
    });
    Ok(json!({
        "schema_version": SCHEMA_VERSION,
        "ok": true,
        "platform": {
            "os": std::env::consts::OS,
            "arch": std::env::consts::ARCH,
            "windows_paths": platform.windows,
        },
        "paths": paths,
        "origins": origins,
        "defaults": defaults,
    }))
}

fn render_human(report: &Value, action: ConfigAction) -> String {
    let paths = &report["paths"];
    let mut lines = vec!["Paths:".to_string()];
    let mut add_path = |label: &str, key: &str| {
        if let Some(value) = paths.get(key).and_then(Value::as_str) {
            lines.push(format!("  {label}: {value}"));
        }
    };
    add_path("profiles", "profile_dir");
    add_path("connections", "connection_dir");
    add_path("components", "components_dir");
    add_path("install", "app_install_dir");
    add_path("app settings", "app_settings_file");
    add_path("client settings", "own_settings_file");
    if let Some(documents) = paths["documents_dirs"].as_array() {
        for document in documents {
            if let Some(value) = document.as_str() {
                lines.push(format!("  documents: {value}"));
            }
        }
    }
    if action == ConfigAction::Paths {
        return lines.join("\n");
    }
    let defaults = &report["defaults"];
    lines.push("Defaults:".to_string());
    lines.push(format!(
        "  listen host: {}",
        defaults["listen_host"].as_str().unwrap_or("unknown")
    ));
    lines.push(format!(
        "  port: {}",
        defaults["port"].as_i64().unwrap_or_default()
    ));
    lines.push(format!(
        "  tune: {}",
        defaults["tune"].as_str().unwrap_or("unknown")
    ));
    lines.push(format!(
        "  access: {}",
        defaults["access"].as_str().unwrap_or("unknown")
    ));
    lines.push(format!(
        "  connection URL: {}",
        defaults["connection_url"].as_str().unwrap_or("unknown")
    ));
    lines.push(format!(
        "  telemetry credential env: {}",
        defaults["telemetry_credential_env"]
            .as_str()
            .unwrap_or("unknown")
    ));
    lines.push(format!(
        "  API credential env: {}",
        defaults["api_credential_env"].as_str().unwrap_or("unknown")
    ));
    if let Some(keys) = defaults["profile_overrides"].as_array() {
        let keys: Vec<&str> = keys.iter().filter_map(Value::as_str).collect();
        lines.push(format!("  profile override keys: {}", keys.join(", ")));
    }
    lines.join("\n")
}

fn execute<W: Write, E: Write>(
    platform: &Platform,
    args: ConfigArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    let action = args.action.unwrap_or(ConfigAction::Show);
    let result: CmdResult<String> = build_report(platform).and_then(|report| match args.output {
        OutputFormat::Json => json_compact(&report),
        OutputFormat::Human => Ok(render_human(&report, action)),
    });
    finish_ok(result, args.output, stdout, stderr)
}

/// Run `bitinf config`.
pub fn run(args: ConfigArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute(&platform, args, &mut stdout, &mut stderr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use std::path::Path;

    fn mock_platform() -> Platform {
        let mut env = EnvMap::new();
        env.insert(
            crate::a5_common::legacy_env("PROFILE_DIR"),
            "/tmp/a5/profiles".into(),
        );
        env.insert(
            crate::a5_common::legacy_env("CONNECTION_DIR"),
            "/tmp/a5/connections".into(),
        );
        env.insert(
            crate::a5_common::legacy_env("COMPONENTS_DIR"),
            "/tmp/a5/components".into(),
        );
        env.insert(
            crate::a5_common::legacy_env("SETTINGS_FILE"),
            "/tmp/a5/settings.json".into(),
        );
        Platform::new(false, "/home/fixture", env)
    }

    #[cfg(unix)]
    #[test]
    fn config_json_reports_paths_origins_and_defaults_without_secret_values() {
        let platform = mock_platform();
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute(
            &platform,
            ConfigArgs {
                action: None,
                output: OutputFormat::Json,
            },
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 0);
        assert!(stderr.is_empty());
        let value: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(value["paths"]["profile_dir"], "/tmp/a5/profiles");
        assert_eq!(value["paths"]["connection_dir"], "/tmp/a5/connections");
        assert_eq!(value["paths"]["components_dir"], "/tmp/a5/components");
        assert_eq!(value["paths"]["own_settings_file"], "/tmp/a5/settings.json");
        assert_eq!(
            value["origins"]["connection_dir"],
            crate::a5_common::legacy_env("CONNECTION_DIR")
        );
        assert_eq!(value["defaults"]["port"], DEFAULT_PORT);
        assert_eq!(value["defaults"]["connection_url"], DEFAULT_CONNECTION_URL);
        let text = String::from_utf8(stdout).unwrap();
        assert!(!text.contains("api_key"));
    }

    #[test]
    fn relative_connection_dir_is_a_clear_usage_error() {
        let mut env = EnvMap::new();
        env.insert(
            crate::a5_common::legacy_env("CONNECTION_DIR"),
            "relative".into(),
        );
        let platform = Platform::new(false, Path::new("/home/fixture"), env);
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute(
            &platform,
            ConfigArgs {
                action: Some(ConfigAction::Paths),
                output: OutputFormat::Human,
            },
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 2);
        assert!(String::from_utf8(stderr).unwrap().contains(&format!(
            "{} must be absolute",
            crate::a5_common::legacy_env("CONNECTION_DIR")
        )));
    }
}
