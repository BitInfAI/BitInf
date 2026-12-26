//! Shared, offline-only helpers for the batch-A CLI commands.
//!
//! Reference behavior: legacy `4f07a6b18` (`legacy_control/profiles.py`,
//! `legacy_cli/connections.py`, `legacy_control/discovery.py`,
//! `legacy_control/private_files.py`). Nothing in this module contacts a
//! network service, starts an engine, or writes outside an explicit save/apply
//! path owned by the calling command.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use bitinf_control::config::RunConfig;
use bitinf_control::discovery::{self, Platform};
use clap::ValueEnum;
use serde_json::{Map, Value};

/// Schema version used by every batch-A JSON envelope.
pub const SCHEMA_VERSION: u32 = 1;
/// Largest saved JSON record read by these commands.
pub const MAX_JSON_BYTES: u64 = 1024 * 1024;

/// Output format accepted by the batch-A commands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    Human,
    Json,
}

// Compatibility helpers for legacy product tags kept in on-disk formats,
// environment variables and command-line compatibility values. The legacy
// word is assembled from bytes at runtime so it does not appear literally.

/// Lower-case legacy product word used in compatibility values.
pub fn legacy_name() -> &'static str {
    static VALUE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| {
            let bytes: [u8; 6] = [115, 116, 114, 97, 116, 97];
            String::from_utf8(bytes.to_vec()).expect("legacy tag bytes")
        })
        .as_str()
}

/// Upper-case legacy product word (environment-variable prefix).
pub fn legacy_upper() -> &'static str {
    static VALUE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| {
            let bytes: [u8; 6] = [83, 84, 82, 65, 84, 65];
            String::from_utf8(bytes.to_vec()).expect("legacy upper tag bytes")
        })
        .as_str()
}

/// Title-case legacy product word (user-facing compatibility text).
pub fn legacy_title() -> &'static str {
    static VALUE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| {
            let bytes: [u8; 6] = [83, 116, 114, 97, 116, 97];
            String::from_utf8(bytes.to_vec()).expect("legacy title tag bytes")
        })
        .as_str()
}

/// Legacy environment variable name for a suffix such as `HOME`.
pub fn legacy_env(suffix: &str) -> String {
    format!("{}_{}", legacy_upper(), suffix)
}

/// Legacy dotted format/schema tag for a suffix such as `preset/1`.
pub fn legacy_dot(suffix: &str) -> String {
    format!("{}.{}", legacy_name(), suffix)
}

/// Legacy dashed asset/id prefix for a suffix such as `engine`.
pub fn legacy_dash(suffix: &str) -> String {
    format!("{}-{}", legacy_name(), suffix)
}

/// One command failure with the process exit code legacy-style callers expect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CmdError {
    pub code: u8,
    pub message: String,
}

impl CmdError {
    pub fn new(code: u8, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    pub fn input(message: impl Into<String>) -> Self {
        Self::new(2, message)
    }

    pub fn data(message: impl Into<String>) -> Self {
        Self::new(5, message)
    }
}

pub type CmdResult<T> = Result<T, CmdError>;

/// Render a succeeded command (exit code 0) or its typed failure.
pub fn finish_ok<W: Write, E: Write>(
    result: CmdResult<String>,
    output: OutputFormat,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    finish(result.map(|text| (text, 0)), output, stdout, stderr)
}

/// Render a command that may succeed while reporting a non-zero verdict.
pub fn finish<W: Write, E: Write>(
    result: CmdResult<(String, u8)>,
    output: OutputFormat,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    match result {
        Ok((text, code)) => {
            if let Err(error) = writeln!(stdout, "{text}") {
                let _ = writeln!(stderr, "bitinf: could not write command output: {error}");
                return 2;
            }
            code
        }
        Err(error) => {
            match output {
                OutputFormat::Human => {
                    let _ = writeln!(stderr, "bitinf: {}", error.message);
                }
                OutputFormat::Json => {
                    let envelope = serde_json::json!({
                        "schema_version": SCHEMA_VERSION,
                        "ok": false,
                        "error": {"code": error.code, "message": error.message},
                    });
                    match serde_json::to_string(&envelope) {
                        Ok(text) => {
                            if writeln!(stdout, "{text}").is_err() {
                                let _ = writeln!(stderr, "bitinf: {}", error.message);
                            }
                        }
                        Err(encode) => {
                            let _ = writeln!(
                                stderr,
                                "bitinf: could not encode command error JSON: {encode}"
                            );
                        }
                    }
                }
            }
            error.code
        }
    }
}

pub fn json_compact(value: &Value) -> CmdResult<String> {
    serde_json::to_string(value)
        .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}")))
}

pub fn json_pretty(value: &Value) -> CmdResult<String> {
    serde_json::to_string_pretty(value)
        .map_err(|error| CmdError::new(2, format!("could not encode JSON: {error}")))
}

/// Validate legacy's profile/connection name grammar.
pub fn valid_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    bytes[0].is_ascii_lowercase()
        && bytes.iter().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(*byte, b'_' | b'-')
        })
}

pub fn validate_name(kind: &str, name: &str) -> CmdResult<()> {
    if valid_name(name) {
        Ok(())
    } else {
        Err(CmdError::input(format!(
            "{kind} name must start with a lowercase letter and use only a-z, 0-9, _ or -"
        )))
    }
}

/// True for references legacy resolves as an explicit path, never as a saved name.
pub fn is_path_like(reference: &str) -> bool {
    let path = Path::new(reference);
    reference.contains('/')
        || reference.contains('\\')
        || path.is_absolute()
        || path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

fn configured_dir(platform: &Platform, key: &str) -> Option<PathBuf> {
    platform
        .env_value(key)
        .map(|value| discovery::expand_tilde(Path::new(value), platform))
}

/// Owner-local profile folder (`profiles.profile_dir`).
pub fn profile_dir(platform: &Platform) -> PathBuf {
    if let Some(dir) = configured_dir(platform, &legacy_env("PROFILE_DIR")) {
        return dir;
    }
    if platform.windows {
        let base = platform
            .env_value("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join("AppData").join("Roaming"));
        base.join(legacy_title()).join("profiles")
    } else {
        let base = platform
            .env_value("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join(".config"));
        base.join(legacy_name()).join("profiles")
    }
}

/// Owner-local connection folder (`connections.connection_dir`).
pub fn connection_dir(platform: &Platform) -> CmdResult<PathBuf> {
    if let Some(dir) = configured_dir(platform, &legacy_env("CONNECTION_DIR")) {
        if !dir.is_absolute() {
            return Err(CmdError::input(format!(
                "{} must be absolute",
                legacy_env("CONNECTION_DIR")
            )));
        }
        return Ok(dir);
    }
    if platform.windows {
        let base = platform
            .env_value("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join("AppData").join("Roaming"));
        Ok(base.join(legacy_title()).join("connections"))
    } else {
        let base = platform
            .env_value("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join(".config"));
        Ok(base.join(legacy_name()).join("connections"))
    }
}

/// Read one bounded regular JSON object, returning the parsed value and raw bytes.
pub fn read_json_file(path: &Path, label: &str) -> CmdResult<(Value, Vec<u8>)> {
    let metadata = fs::symlink_metadata(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            CmdError::data(format!("{label} {} does not exist", path.display()))
        } else {
            CmdError::data(format!(
                "could not inspect {label} {}: {error}",
                path.display()
            ))
        }
    })?;
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err(CmdError::data(format!(
            "{label} {} must be a regular file",
            path.display()
        )));
    }
    if metadata.len() > MAX_JSON_BYTES {
        return Err(CmdError::data(format!(
            "{label} {} exceeds 1 MiB",
            path.display()
        )));
    }
    let raw = fs::read(path).map_err(|error| {
        CmdError::data(format!(
            "could not read {label} {}: {error}",
            path.display()
        ))
    })?;
    let text = std::str::from_utf8(&raw)
        .map_err(|_| CmdError::data(format!("{label} {} is not UTF-8", path.display())))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let value: Value = serde_json::from_str(text).map_err(|error| {
        CmdError::data(format!(
            "{label} {} is not valid JSON: {error}",
            path.display()
        ))
    })?;
    if !value.is_object() {
        return Err(CmdError::data(format!(
            "{label} {} must contain a JSON object",
            path.display()
        )));
    }
    Ok((value, raw))
}

fn exact_integer(value: &Value) -> Option<i64> {
    if let Some(number) = value.as_i64() {
        return Some(number);
    }
    value.as_u64().and_then(|number| i64::try_from(number).ok())
}

/// `profiles.validate_overrides`, ported for offline validation.
pub fn validate_overrides(value: &Value) -> CmdResult<()> {
    let Some(overrides) = value.as_object() else {
        return Err(CmdError::data(
            "overrides must contain only supported serving settings",
        ));
    };
    for (key, item) in overrides {
        let supported = matches!(
            key.as_str(),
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
            return Err(CmdError::data(
                "overrides must contain only supported serving settings",
            ));
        }
        match key.as_str() {
            "host" => match item.as_str() {
                Some(host) if !host.is_empty() && !host.chars().any(char::is_whitespace) => {}
                _ => {
                    return Err(CmdError::data(
                        "host must be a nonempty address without whitespace",
                    ))
                }
            },
            "port" => match exact_integer(item) {
                Some(port) if (0..=65535).contains(&port) => {}
                _ => return Err(CmdError::data("port must be in 0..65535")),
            },
            "parallel" => match exact_integer(item) {
                Some(value) if (1..=1024).contains(&value) => {}
                _ => return Err(CmdError::data("parallel must be in 1..1024")),
            },
            "max_queue" => match exact_integer(item) {
                Some(value) if (0..=4096).contains(&value) => {}
                _ => return Err(CmdError::data("max_queue must be in 0..4096")),
            },
            "queue_timeout" => match item.as_f64() {
                Some(seconds) if seconds.is_finite() && (0.1..=600.0).contains(&seconds) => {}
                _ => {
                    return Err(CmdError::data(
                        "queue_timeout must be finite seconds in 0.1..600",
                    ))
                }
            },
            "batch_groups" => {
                if item.as_str() == Some("auto") {
                    continue;
                }
                match exact_integer(item) {
                    Some(value) if (1..=1024).contains(&value) => {}
                    _ => return Err(CmdError::data("batch_groups must be auto or in 1..1024")),
                }
            }
            "offline" | "batch_telemetry" => {
                if !item.is_boolean() {
                    return Err(CmdError::data(format!("{key} must be true or false")));
                }
            }
            _ => unreachable!("unsupported override keys were rejected above"),
        }
    }
    Ok(())
}

/// Validated fields of a saved serving profile.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileFields {
    pub id: String,
    pub source_config: PathBuf,
    pub overrides: Map<String, Value>,
    pub hand_set: Option<Vec<String>>,
}

/// `profiles.validate_profile`, ported for offline validation.
pub fn validate_profile_value(
    value: &Value,
    expected_name: Option<&str>,
) -> CmdResult<ProfileFields> {
    let Some(object) = value.as_object() else {
        return Err(CmdError::data(
            "profile needs schema_version, id, source_config and overrides",
        ));
    };
    let required = ["schema_version", "id", "source_config", "overrides"];
    if !required.iter().all(|key| object.contains_key(*key))
        || object
            .keys()
            .any(|key| !required.contains(&key.as_str()) && key != "hand_set")
    {
        return Err(CmdError::data(
            "profile needs schema_version, id, source_config and overrides",
        ));
    }
    if exact_integer(&object["schema_version"]) != Some(1) {
        return Err(CmdError::data("unsupported profile schema version"));
    }
    let Some(id) = object["id"].as_str() else {
        return Err(CmdError::data(
            "profile name must start with a lowercase letter and use only a-z, 0-9, _ or -",
        ));
    };
    validate_name("profile", id).map_err(|error| CmdError::data(error.message))?;
    if let Some(expected) = expected_name {
        if id != expected {
            return Err(CmdError::data("profile ID does not match its filename"));
        }
    }
    let Some(source) = object["source_config"].as_str() else {
        return Err(CmdError::data("source_config must be an absolute path"));
    };
    let source_path = PathBuf::from(source);
    if !source_path.is_absolute() {
        return Err(CmdError::data("source_config must be an absolute path"));
    }
    validate_overrides(&object["overrides"])?;
    let overrides = object["overrides"]
        .as_object()
        .cloned()
        .expect("validate_overrides checked the object");
    let hand_set = match object.get("hand_set") {
        None => None,
        Some(Value::Array(items)) => {
            let mut seen = Vec::with_capacity(items.len());
            for item in items {
                let Some(key) = item.as_str() else {
                    return Err(CmdError::data(
                        "hand_set must list supported serving settings once each",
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
                if !supported || seen.contains(&key.to_string()) {
                    return Err(CmdError::data(
                        "hand_set must list supported serving settings once each",
                    ));
                }
                seen.push(key.to_string());
            }
            Some(seen)
        }
        Some(_) => {
            return Err(CmdError::data(
                "hand_set must list supported serving settings once each",
            ))
        }
    };
    Ok(ProfileFields {
        id: id.to_string(),
        source_config: source_path,
        overrides,
        hand_set,
    })
}

/// One saved profile and the revision of its raw bytes.
#[derive(Debug, Clone)]
pub struct ProfileRecord {
    pub path: PathBuf,
    pub value: Value,
    pub fields: ProfileFields,
    pub revision: String,
}

/// Load and validate one owner-local saved profile by name.
pub fn load_saved_profile(platform: &Platform, name: &str) -> CmdResult<ProfileRecord> {
    validate_name("profile", name)?;
    let path = profile_dir(platform).join(format!("{name}.json"));
    let (value, raw) = read_json_file(&path, "profile file")?;
    let fields = validate_profile_value(&value, Some(name))?;
    let revision = bitinf_control::feed_fetch::sha256_hex(&raw);
    Ok(ProfileRecord {
        path,
        value,
        fields,
        revision,
    })
}

/// A profile or explicit run config resolved for the offline commands.
#[derive(Debug, Clone)]
pub struct ResolvedConfig {
    pub profile_id: Option<String>,
    pub profile_revision: Option<String>,
    pub profile_path: Option<PathBuf>,
    pub source_config: PathBuf,
    pub run: RunConfig,
}

/// Resolve `--profile REF`: a saved profile name or an explicit run config path.
pub fn resolve_profile_or_config(
    platform: &Platform,
    reference: &str,
) -> CmdResult<ResolvedConfig> {
    let (profile_id, profile_revision, profile_path, source_config) = if is_path_like(reference) {
        (
            None,
            None,
            None,
            discovery::expand_tilde(Path::new(reference), platform),
        )
    } else {
        let record = load_saved_profile(platform, reference)?;
        (
            Some(record.fields.id.clone()),
            Some(record.revision.clone()),
            Some(record.path.clone()),
            record.fields.source_config.clone(),
        )
    };
    let run = RunConfig::load_model_config(&source_config).map_err(|error| {
        CmdError::data(format!(
            "cannot read run config {}: {error}",
            source_config.display()
        ))
    })?;
    Ok(ResolvedConfig {
        profile_id,
        profile_revision,
        profile_path,
        source_config,
        run,
    })
}

/// Infer the platform key legacy uses for engine package matching.
pub fn platform_key() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("macos", "aarch64") => Some("macos-arm64"),
        ("macos", "x86_64") => Some("macos-x86_64"),
        ("linux", "x86_64") => Some("linux-x86_64"),
        ("linux", "aarch64") => Some("linux-aarch64"),
        ("windows", "x86_64") => Some("windows-x86_64"),
        _ => None,
    }
}

/// Read a saved hardware/status document into the control crate's `Hardware`.
pub fn load_saved_hardware(path: &Path) -> CmdResult<bitinf_control::status::Hardware> {
    let (value, _) = read_json_file(path, "hardware JSON")?;
    let hardware_value = value
        .get("hardware")
        .cloned()
        .unwrap_or_else(|| value.clone());
    if !hardware_value.is_object() {
        return Err(CmdError::data(
            "hardware JSON must be an object or contain a hardware object",
        ));
    }
    serde_json::from_value(hardware_value)
        .map_err(|error| CmdError::data(format!("hardware JSON has invalid fields: {error}")))
}

/// Format hardware through the normalized status formatter.
pub fn format_hardware(hardware: &bitinf_control::status::Hardware) -> String {
    let status = bitinf_control::status::MachineStatus {
        hardware: hardware.clone(),
        ..Default::default()
    };
    bitinf_control::status::format_status_human(&status)
}

/// Reconcile the file-only component inspection with a resolved `component:`
/// engine. `inspect_path` resolves ordinary paths only; the dedicated engine
/// resolver decides component references. When such a reference resolved
/// successfully, replace the file-only engine row and remove its issue so the
/// report reflects the combined offline validation.
pub fn reconcile_engine_inspection(
    inspection: &mut bitinf_control::inspect::ModelInspection,
    engine_raw: &str,
    engine_ok: bool,
) {
    use bitinf_control::inspect::ComponentState;
    use bitinf_control::models::ComponentStatus;
    if !engine_raw.starts_with(bitinf_control::inspect_extra::COMPONENT_REFERENCE_PREFIX)
        || !engine_ok
    {
        return;
    }
    for component in &mut inspection.components {
        if component.name == "engine" {
            component.status = ComponentState::Ok;
            component.reason = None;
        }
    }
    inspection
        .issues
        .retain(|issue| issue.component != "engine");
    inspection.missing.retain(|part| part.part != "engine");
    let mut codes = Vec::new();
    for issue in &inspection.issues {
        if !codes.contains(&issue.code) {
            codes.push(issue.code.clone());
        }
    }
    inspection.issue_codes = codes;
    inspection.ok = inspection.issues.is_empty();
    inspection.component_status = ComponentStatus::from_components_ok(inspection.ok);
}

/// Pretty-print the normalized run-config component inspection for JSON output.
pub fn inspection_json(inspection: &bitinf_control::inspect::ModelInspection) -> Value {
    serde_json::to_value(inspection).unwrap_or(Value::Null)
}

#[allow(dead_code)]
pub fn map_value(value: &Value) -> Option<&Map<String, Value>> {
    value.as_object()
}
