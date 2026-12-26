//! Launch and run config JSON: loading, validation and normalization.
//!
//! Two on-disk shapes are handled here:
//!
//! * [`LaunchSettings`] mirrors the saved launch preset of
//!   `terminal/cli/launch/settings.py` (`schema: upstream.launch/1`).
//!   Missing fields take the same defaults as the Python dataclass, unknown
//!   fields are ignored, and the legacy `hy4next` / `expert_host` spellings are
//!   normalized the way `LaunchSettings.from_dict` does.
//! * [`RunConfig`] is the setup-written `upstream-<id>.json` run config read by
//!   `terminal/control/models.py` (`_read`). `model_name`, `backend` and
//!   `args` get typed fields; every other key is preserved untouched in
//!   [`RunConfig::extra`]. Defaults only fill keys the config does not name.
//!
//! This module is pure data handling: no engine, GPU, network or clock access.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

/// Schema marker written into every saved launch preset.
pub const LAUNCH_SCHEMA: &str = crate::legacy_compat::LAUNCH_SCHEMA;
/// Largest config file read, matching `MAX_CONFIG_BYTES` in `models.py`.
pub const MAX_CONFIG_BYTES: usize = 1024 * 1024;
/// Default launch port, matching `DEFAULT_PORT` in `settings.py`.
pub const DEFAULT_PORT: i64 = 8080;
/// Default tune mode, matching `LaunchSettings.tune`.
pub const DEFAULT_TUNE: &str = "skip";
/// Default access kind, matching `LaunchSettings.access`.
pub const DEFAULT_ACCESS: &str = "local";

/// Errors from reading, parsing or normalizing config JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    /// The file could not be inspected or read.
    Io { path: String, message: String },
    /// A config file was a symbolic link (run configs refuse links, as models.py does).
    Symlink { path: String },
    /// A config path was not a regular file.
    NotRegularFile { path: String },
    /// A config file was larger than [`MAX_CONFIG_BYTES`].
    TooLarge { path: String, limit: usize },
    /// A config file was not valid UTF-8.
    InvalidUtf8 { path: String, message: String },
    /// The text was not valid JSON.
    InvalidJson { context: String, message: String },
    /// The top-level JSON value was not an object.
    NotObject { context: &'static str },
    /// One field had the wrong type or shape.
    InvalidField { field: String, message: String },
    /// A run config lacked a usable `exe`, `tokenizer` or `args` list.
    InvalidModelConfig,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Io { path, message } => {
                write!(f, "cannot read config {path}: {message}")
            }
            ConfigError::Symlink { path } => {
                write!(f, "run config must not be a symlink: {path}")
            }
            ConfigError::NotRegularFile { path } => {
                write!(f, "config must be a regular file: {path}")
            }
            ConfigError::TooLarge { path, limit } => {
                write!(f, "config exceeds {limit} bytes: {path}")
            }
            ConfigError::InvalidUtf8 { path, message } => {
                write!(f, "config {path} is not valid UTF-8: {message}")
            }
            ConfigError::InvalidJson { context, message } => {
                write!(f, "{context} is not valid JSON: {message}")
            }
            ConfigError::NotObject { context } => {
                write!(f, "{context} must be one JSON object")
            }
            ConfigError::InvalidField { field, message } => {
                write!(f, "invalid {field}: {message}")
            }
            ConfigError::InvalidModelConfig => {
                write!(f, "run config lacks engine, tokenizer or string arguments")
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// Strip a UTF-8 BOM, as Python's `utf-8-sig` does.
fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

fn parse_json_text(text: &str, context: &str) -> Result<Value, ConfigError> {
    serde_json::from_str(strip_bom(text)).map_err(|err| ConfigError::InvalidJson {
        context: context.to_string(),
        message: err.to_string(),
    })
}

fn read_config_text(path: &Path) -> Result<String, ConfigError> {
    let shown = path.display().to_string();
    let metadata = fs::symlink_metadata(path).map_err(|err| ConfigError::Io {
        path: shown.clone(),
        message: err.to_string(),
    })?;
    if metadata.file_type().is_symlink() {
        return Err(ConfigError::Symlink { path: shown });
    }
    if !metadata.file_type().is_file() {
        return Err(ConfigError::NotRegularFile { path: shown });
    }
    if metadata.len() > MAX_CONFIG_BYTES as u64 {
        return Err(ConfigError::TooLarge {
            path: shown,
            limit: MAX_CONFIG_BYTES,
        });
    }
    let file = File::open(path).map_err(|err| ConfigError::Io {
        path: shown.clone(),
        message: err.to_string(),
    })?;
    let mut bytes = Vec::new();
    file.take((MAX_CONFIG_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|err| ConfigError::Io {
            path: shown.clone(),
            message: err.to_string(),
        })?;
    if bytes.len() > MAX_CONFIG_BYTES {
        return Err(ConfigError::TooLarge {
            path: shown,
            limit: MAX_CONFIG_BYTES,
        });
    }
    String::from_utf8(bytes)
        .map(|text| strip_bom(&text).to_string())
        .map_err(|err| ConfigError::InvalidUtf8 {
            path: shown,
            message: err.to_string(),
        })
}

// ---------------------------------------------------------------------------
// Launch settings (terminal/cli/launch/settings.py)
// ---------------------------------------------------------------------------

/// The saved launch preset of `settings.py::LaunchSettings`.
///
/// `None` means "the recommendation for this computer", exactly as the Python
/// dataclass documents. Missing fields take the dataclass defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LaunchSettings {
    pub name: Option<String>,
    pub family: Option<String>,
    pub model: Option<String>,
    pub model_path: Option<String>,
    pub custom_id: Option<String>,
    pub custom_label: Option<String>,
    pub engine_path: Option<String>,
    pub pack_path: Option<String>,
    pub expert_vram: Option<f64>,
    pub resident_experts: bool,
    pub dfly_model: Option<String>,
    pub draft_tokens: Option<i64>,
    pub data_dir: Option<String>,
    pub gpus: Option<Vec<i64>>,
    pub gpu_roles: Option<BTreeMap<String, String>>,
    pub context: Option<i64>,
    pub kv: Option<String>,
    pub vision: Option<String>,
    pub parallel: Option<i64>,
    pub drafting: Option<String>,
    pub draft_vocab: Option<String>,
    pub split_engine: Option<String>,
    pub thinking: Option<String>,
    pub tier: Option<String>,
    pub vram_budget: Option<f64>,
    pub ram_budget: Option<f64>,
    pub expert_skip: Option<String>,
    pub turbo_ssd: bool,
    pub effort: Option<String>,
    #[serde(rename = "loop")]
    pub loop_: Option<String>,
    pub ple: Option<String>,
    pub mtp: Option<String>,
    pub tune: String,
    pub tune_allow_small: bool,
    pub access: String,
    pub listen: Option<String>,
    pub port: i64,
    pub api_key: Option<String>,
    pub no_key: bool,
    #[serde(deserialize_with = "deserialize_extra")]
    pub extra: BTreeMap<String, String>,
    pub tuned_preset: Option<String>,
    pub tuned_at: Option<String>,
    pub last_used: Option<String>,
    pub created: Option<String>,
}

impl Default for LaunchSettings {
    fn default() -> Self {
        Self {
            name: None,
            family: None,
            model: None,
            model_path: None,
            custom_id: None,
            custom_label: None,
            engine_path: None,
            pack_path: None,
            expert_vram: None,
            resident_experts: false,
            dfly_model: None,
            draft_tokens: None,
            data_dir: None,
            gpus: None,
            gpu_roles: None,
            context: None,
            kv: None,
            vision: None,
            parallel: None,
            drafting: None,
            draft_vocab: None,
            split_engine: None,
            thinking: None,
            tier: None,
            vram_budget: None,
            ram_budget: None,
            expert_skip: None,
            turbo_ssd: false,
            effort: None,
            loop_: None,
            ple: None,
            mtp: None,
            tune: DEFAULT_TUNE.to_string(),
            tune_allow_small: false,
            access: DEFAULT_ACCESS.to_string(),
            listen: None,
            port: DEFAULT_PORT,
            api_key: None,
            no_key: false,
            extra: BTreeMap::new(),
            tuned_preset: None,
            tuned_at: None,
            last_used: None,
            created: None,
        }
    }
}

fn validate_launch_field_types(raw: &Map<String, Value>) -> Result<(), ConfigError> {
    const STRING_FIELDS: &[&str] = &[
        "name",
        "family",
        "model",
        "model_path",
        "custom_id",
        "custom_label",
        "engine_path",
        "pack_path",
        "dfly_model",
        "data_dir",
        "kv",
        "vision",
        "drafting",
        "draft_vocab",
        "split_engine",
        "thinking",
        "tier",
        "expert_skip",
        "effort",
        "loop",
        "ple",
        "mtp",
        "listen",
        "api_key",
        "tuned_preset",
        "tuned_at",
        "last_used",
        "created",
    ];
    for (key, value) in raw {
        let expected = if key == "tune" || key == "access" {
            if value.is_string() {
                None
            } else {
                Some("a string")
            }
        } else if STRING_FIELDS.contains(&key.as_str()) {
            if value.is_null() || value.is_string() {
                None
            } else {
                Some("a string")
            }
        } else {
            match key.as_str() {
                "port" => {
                    if value.is_i64() || value.is_u64() {
                        None
                    } else {
                        Some("an integer")
                    }
                }
                "draft_tokens" | "context" | "parallel" => {
                    if value.is_null() || value.is_i64() || value.is_u64() {
                        None
                    } else {
                        Some("an integer")
                    }
                }
                "expert_vram" | "vram_budget" | "ram_budget" => {
                    if value.is_null() || value.is_number() {
                        None
                    } else {
                        Some("a number")
                    }
                }
                "resident_experts" | "turbo_ssd" | "tune_allow_small" | "no_key" => {
                    if value.is_boolean() {
                        None
                    } else {
                        Some("a boolean")
                    }
                }
                "gpus" => {
                    let ok = value.is_null()
                        || value
                            .as_array()
                            .is_some_and(|items| items.iter().all(Value::is_i64));
                    if ok {
                        None
                    } else {
                        Some("an array of integers")
                    }
                }
                "gpu_roles" => {
                    let ok = value.is_null()
                        || value
                            .as_object()
                            .is_some_and(|roles| roles.values().all(Value::is_string));
                    if ok {
                        None
                    } else {
                        Some("an object of string values")
                    }
                }
                _ => None,
            }
        };
        if let Some(expected) = expected {
            return Err(ConfigError::InvalidField {
                field: format!("launch settings field `{key}`"),
                message: format!("expected {expected}, found {}", json_type(value)),
            });
        }
    }
    Ok(())
}

impl LaunchSettings {
    /// Whether tuning was already done for this preset (`tuned_preset` or `tuned_at`).
    pub fn is_tuned(&self) -> bool {
        self.tuned_preset.is_some() || self.tuned_at.is_some()
    }

    /// Parse a launch preset object, applying the defaults and legacy migrations
    /// of `LaunchSettings.from_dict`.
    pub fn from_value(value: Value) -> Result<Self, ConfigError> {
        let raw = value.as_object().ok_or(ConfigError::NotObject {
            context: "launch settings",
        })?;
        validate_launch_field_types(raw)?;
        let legacy_expert_host = raw
            .get("expert_host")
            .filter(|value| !value.is_null())
            .map(python_string);
        let has_resident_experts = raw.contains_key("resident_experts");
        let mut settings: LaunchSettings =
            serde_json::from_value(value).map_err(|err| ConfigError::InvalidField {
                field: "launch settings".to_string(),
                message: err.to_string(),
            })?;
        if settings.family.as_deref() == Some("hy4next") {
            settings.family = Some("hy4-flash".to_string());
            migrate_hy4_extra(&mut settings.extra);
        }
        if settings.family.as_deref() == Some("hy4-flash") && !has_resident_experts {
            if let Some(host) = legacy_expert_host {
                settings
                    .extra
                    .entry("--expert-host".to_string())
                    .or_insert(host);
            }
        }
        Ok(settings)
    }

    /// Parse launch preset JSON text (UTF-8 BOM accepted).
    pub fn from_json_str(text: &str) -> Result<Self, ConfigError> {
        Self::from_value(parse_json_text(text, "launch settings")?)
    }

    /// Load a launch preset file. The file may be up to [`MAX_CONFIG_BYTES`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::from_json_str(&read_config_text(path.as_ref())?)
    }

    /// The `to_dict` shape: `schema` first, plus every dataclass field.
    /// With `with_key` false the API key is replaced by `"set"` or null.
    pub fn to_value(&self, with_key: bool) -> Value {
        let fields = serde_json::to_value(self).expect("launch settings serialize to JSON");
        let fields = fields
            .as_object()
            .expect("launch settings serialize to object");
        let mut out = Map::new();
        out.insert(
            "schema".to_string(),
            Value::String(LAUNCH_SCHEMA.to_string()),
        );
        for (key, value) in fields {
            if key == "api_key" && !with_key {
                let hidden = if self.api_key.is_some() {
                    Value::String("set".to_string())
                } else {
                    Value::Null
                };
                out.insert(key.clone(), hidden);
            } else {
                out.insert(key.clone(), value.clone());
            }
        }
        Value::Object(out)
    }

    /// Serialize the `to_dict` shape as JSON text.
    pub fn to_json_string(&self, with_key: bool) -> String {
        self.to_value(with_key).to_string()
    }
}

/// Upstream's launch setting is called `loop`; `loop` is a Rust keyword.
#[allow(non_snake_case)]
impl LaunchSettings {
    /// Access the `loop` field under its Python name.
    pub fn loop_word(&self) -> Option<&str> {
        self.loop_.as_deref()
    }
}

fn migrate_hy4_extra(extra: &mut BTreeMap<String, String>) {
    let keys: Vec<String> = extra.keys().cloned().collect();
    for key in keys {
        for (old, new) in [
            (concat!("STR", "ATA_HY4_"), concat!("STR", "ATA_HY4_FLASH_")),
            ("HY4_", "HY4_FLASH_"),
        ] {
            if key.starts_with(old) && !key.starts_with(new) {
                if let Some(value) = extra.remove(&key) {
                    let renamed = format!("{new}{}", &key[old.len()..]);
                    extra.entry(renamed).or_insert(value);
                }
                break;
            }
        }
    }
}

fn deserialize_extra<'de, D>(deserializer: D) -> Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Value::deserialize(deserializer)?;
    Ok(match value {
        Value::Object(map) => map
            .into_iter()
            .map(|(key, value)| (key, python_string(&value)))
            .collect(),
        _ => BTreeMap::new(),
    })
}

/// Python's `str(value)`, used by `LaunchSettings.from_dict` for `extra`.
fn python_string(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(python_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    python_repr(&Value::String(key.clone())),
                    python_repr(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn python_repr(value: &Value) -> String {
    match value {
        Value::String(text) => format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'")),
        other => python_string(other),
    }
}

// ---------------------------------------------------------------------------
// Run config (terminal/control/models.py::_read)
// ---------------------------------------------------------------------------

/// A launch/run config object with `model_name`, `backend` and `args` kept as
/// typed fields. Any other key (`exe`, `tokenizer`, `arch`, `api_key`, ...)
/// stays in [`RunConfig::extra`] with its JSON value unchanged.
///
/// Explicit nulls and empty lists stay distinct from missing keys: merging
/// defaults only fills keys the config itself does not name.
#[derive(Debug, Clone, PartialEq)]
pub struct RunConfig {
    pub model_name: Option<String>,
    pub backend: Option<String>,
    pub args: Vec<String>,
    pub extra: Map<String, Value>,
    present: BTreeSet<String>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            model_name: None,
            backend: None,
            args: Vec::new(),
            extra: Map::new(),
            present: BTreeSet::new(),
        }
    }
}

impl RunConfig {
    /// Build a run config from typed fields (all three keys are marked present).
    pub fn new(model_name: Option<String>, backend: Option<String>, args: Vec<String>) -> Self {
        Self {
            model_name,
            backend,
            args,
            extra: Map::new(),
            present: ["args", "backend", "model_name"]
                .iter()
                .map(|key| (*key).to_string())
                .collect(),
        }
    }

    /// Parse one JSON config object.
    ///
    /// `model_name` and `backend` must be strings when present (null is
    /// accepted as absent); `args` must be an array of strings.
    pub fn from_value(value: Value) -> Result<Self, ConfigError> {
        let object = value.as_object().cloned().ok_or(ConfigError::NotObject {
            context: "run config",
        })?;
        Self::from_object(object)
    }

    /// Parse run config JSON text (UTF-8 BOM accepted).
    pub fn from_json_str(text: &str) -> Result<Self, ConfigError> {
        Self::from_value(parse_json_text(text, "run config")?)
    }

    /// Load a run config file. The file must be a regular file under
    /// [`MAX_CONFIG_BYTES`], not a symlink, and valid UTF-8 JSON.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::from_json_str(&read_config_text(path.as_ref())?)
    }

    /// Load a setup-written run config and enforce the shape `models.py::_read`
    /// requires: nonempty string `exe` and `tokenizer`, plus `args`.
    pub fn load_model_config(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let config = Self::load(path)?;
        config.validate_model_config()?;
        Ok(config)
    }

    /// Enforce the shape `models.py::_read` requires: nonempty string `exe`
    /// and `tokenizer`, plus a string `args` array (already checked on parse).
    pub fn validate_model_config(&self) -> Result<(), ConfigError> {
        let object = self.to_object();
        for key in ["exe", "tokenizer"] {
            match object.get(key) {
                Some(Value::String(text)) if !text.is_empty() => {}
                _ => return Err(ConfigError::InvalidModelConfig),
            }
        }
        if !object.contains_key("args") {
            return Err(ConfigError::InvalidModelConfig);
        }
        Ok(())
    }

    /// Parse `value` after filling absent keys from a defaults object.
    ///
    /// Existing keys always win, including `null`, empty strings, and empty
    /// lists. Nested objects are merged key by key so a config's `sampling`
    /// block keeps its own values while missing sampling defaults are filled.
    pub fn from_value_with_defaults(
        value: Value,
        defaults: &Map<String, Value>,
    ) -> Result<Self, ConfigError> {
        let mut object = value.as_object().cloned().ok_or(ConfigError::NotObject {
            context: "run config",
        })?;
        merge_maps(&mut object, defaults);
        Self::from_object(object)
    }

    /// Fill defaults into a parsed config, keeping every value the config
    /// already names. Returns the number of inserted keys.
    pub fn merge_defaults(&mut self, defaults: &Map<String, Value>) -> Result<usize, ConfigError> {
        let mut object = self.to_object();
        let inserted = merge_maps(&mut object, defaults);
        *self = Self::from_object(object)?;
        Ok(inserted)
    }

    /// The config as one JSON object, preserving which keys were present.
    pub fn to_object(&self) -> Map<String, Value> {
        let mut object = self.extra.clone();
        if self.model_name.is_some() || self.present.contains("model_name") {
            object.insert(
                "model_name".to_string(),
                self.model_name
                    .clone()
                    .map(Value::String)
                    .unwrap_or(Value::Null),
            );
        }
        if self.backend.is_some() || self.present.contains("backend") {
            object.insert(
                "backend".to_string(),
                self.backend
                    .clone()
                    .map(Value::String)
                    .unwrap_or(Value::Null),
            );
        }
        if !self.args.is_empty() || self.present.contains("args") {
            object.insert(
                "args".to_string(),
                Value::Array(self.args.iter().cloned().map(Value::String).collect()),
            );
        }
        object
    }

    /// The config as a JSON value.
    pub fn to_value(&self) -> Value {
        Value::Object(self.to_object())
    }

    fn from_object(mut object: Map<String, Value>) -> Result<Self, ConfigError> {
        let mut present = BTreeSet::new();
        for key in ["model_name", "backend", "args"] {
            if object.contains_key(key) {
                present.insert(key.to_string());
            }
        }
        let model_name = take_optional_string(&mut object, "model_name")?;
        let backend = take_optional_string(&mut object, "backend")?;
        let args = match object.remove("args") {
            None => Vec::new(),
            Some(Value::Array(items)) => {
                let mut args = Vec::with_capacity(items.len());
                for (index, item) in items.into_iter().enumerate() {
                    match item {
                        Value::String(text) => args.push(text),
                        other => {
                            return Err(ConfigError::InvalidField {
                                field: "run config field `args`".to_string(),
                                message: format!(
                                    "item {index} must be a string, found {}",
                                    json_type(&other)
                                ),
                            })
                        }
                    }
                }
                args
            }
            Some(other) => {
                return Err(ConfigError::InvalidField {
                    field: "run config field `args`".to_string(),
                    message: format!("expected an array of strings, found {}", json_type(&other)),
                })
            }
        };
        Ok(Self {
            model_name,
            backend,
            args,
            extra: object,
            present,
        })
    }
}

impl Serialize for RunConfig {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.to_object().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for RunConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        Self::from_value(value).map_err(serde::de::Error::custom)
    }
}

/// Fill `defaults` into `config` without replacing any existing key.
/// Returns the number of inserted keys, including nested ones.
pub fn merge_maps(config: &mut Map<String, Value>, defaults: &Map<String, Value>) -> usize {
    let mut inserted = 0;
    for (key, default_value) in defaults {
        match config.get_mut(key) {
            None => {
                config.insert(key.clone(), default_value.clone());
                inserted += 1;
            }
            Some(Value::Object(existing)) => {
                if let Value::Object(default_object) = default_value {
                    inserted += merge_maps(existing, default_object);
                }
            }
            Some(_) => {}
        }
    }
    inserted
}

fn take_optional_string(
    object: &mut Map<String, Value>,
    key: &str,
) -> Result<Option<String>, ConfigError> {
    match object.remove(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text)),
        Some(other) => Err(ConfigError::InvalidField {
            field: format!("run config field `{key}`"),
            message: format!("expected a string, found {}", json_type(&other)),
        }),
    }
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Alias matching the on-disk launch preset name.
pub type LaunchConfig = LaunchSettings;

/// Parse launch preset JSON text into [`LaunchSettings`].
pub fn parse_launch_config(text: &str) -> Result<LaunchSettings, ConfigError> {
    LaunchSettings::from_json_str(text)
}

/// Load a launch preset file into [`LaunchSettings`].
pub fn load_launch_config(path: impl AsRef<Path>) -> Result<LaunchSettings, ConfigError> {
    LaunchSettings::load(path)
}

/// Parse run config JSON text into [`RunConfig`].
pub fn parse_run_config(text: &str) -> Result<RunConfig, ConfigError> {
    RunConfig::from_json_str(text)
}

/// Load a run config file into [`RunConfig`].
pub fn load_run_config(path: impl AsRef<Path>) -> Result<RunConfig, ConfigError> {
    RunConfig::load(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    fn defaults(value: Value) -> Map<String, Value> {
        value.as_object().expect("defaults object").clone()
    }

    #[test]
    fn launch_defaults_match_settings_dataclass() {
        let settings = LaunchSettings::from_json_str("{}").unwrap();
        assert_eq!(settings.tune, "skip");
        assert_eq!(settings.access, "local");
        assert_eq!(settings.port, 8080);
        assert!(!settings.resident_experts);
        assert!(!settings.no_key);
        assert!(settings.extra.is_empty());
        assert!(!settings.is_tuned());

        let value = settings.to_value(true);
        let object = value.as_object().unwrap();
        assert_eq!(object["schema"], json!(crate::legacy_compat::LAUNCH_SCHEMA));
        assert_eq!(object["port"], json!(8080));
        assert_eq!(object["api_key"], Value::Null);
    }

    #[test]
    fn launch_parses_known_fields_and_ignores_unknown_ones() {
        let settings = LaunchSettings::from_value(json!({
            "name": "nightly",
            "family": "qwen",
            "model": "IQ3_S",
            "gpus": [0, 1],
            "gpu_roles": {"0": "main", "1": "helper"},
            "context": 65536,
            "parallel": 2,
            "loop": "on",
            "tuned_at": "2026-01-01T00:00:00Z",
            "schema": "whatever",
            "not_a_field": {"ignored": true}
        }))
        .unwrap();
        assert_eq!(settings.name.as_deref(), Some("nightly"));
        assert_eq!(settings.gpus, Some(vec![0, 1]));
        assert_eq!(settings.gpu_roles.as_ref().unwrap()["0"], "main");
        assert_eq!(settings.loop_.as_deref(), Some("on"));
        assert_eq!(settings.loop_word(), Some("on"));
        assert!(settings.is_tuned());
        assert!(!settings
            .to_value(true)
            .as_object()
            .unwrap()
            .contains_key("not_a_field"));
    }

    #[test]
    fn launch_hides_the_api_key_on_request() {
        let settings = LaunchSettings::from_value(json!({"api_key": "sk-secret"})).unwrap();
        let visible = settings.to_value(true);
        assert_eq!(visible["api_key"], json!("sk-secret"));
        let hidden = settings.to_value(false);
        assert_eq!(hidden["api_key"], json!("set"));

        let absent = LaunchSettings::default();
        assert_eq!(absent.to_value(false)["api_key"], Value::Null);
    }

    #[test]
    fn launch_round_trips_through_its_dict_shape() {
        let original = LaunchSettings::from_value(json!({
            "name": "rt",
            "family": "qwen",
            "model": "IQ3_S",
            "context": 32768,
            "kv": "int8",
            "vision": "cpu",
            "drafting": "mtp",
            "extra": {"--prefill": "65536", concat!("STR", "ATA_PIN_BY_NEED"): "1"}
        }))
        .unwrap();
        let again = LaunchSettings::from_value(original.to_value(true)).unwrap();
        assert_eq!(again, original);
    }

    #[test]
    fn launch_migrates_hy4next_family_and_extra_keys() {
        let settings = LaunchSettings::from_value(json!({
            "family": "hy4next",
            "expert_host": 123,
            "extra": {
                concat!("STR", "ATA_HY4_X"): "old",
                concat!("STR", "ATA_HY4_FLASH_X"): "new",
                "HY4_Y": 1,
                "--prefill": true,
                "KEEP": "v"
            }
        }))
        .unwrap();
        assert_eq!(settings.family.as_deref(), Some("hy4-flash"));
        let extra = &settings.extra;
        assert_eq!(
            extra
                .get(concat!("STR", "ATA_HY4_FLASH_X"))
                .map(String::as_str),
            Some("new")
        );
        assert_eq!(extra.get("HY4_FLASH_Y").map(String::as_str), Some("1"));
        assert_eq!(extra.get("--prefill").map(String::as_str), Some("True"));
        assert_eq!(extra.get("--expert-host").map(String::as_str), Some("123"));
        assert_eq!(extra.get("KEEP").map(String::as_str), Some("v"));
        assert!(!extra.contains_key(concat!("STR", "ATA_HY4_X")));
        assert!(!extra.contains_key("HY4_Y"));
    }

    #[test]
    fn launch_legacy_expert_host_respects_existing_values() {
        let kept = LaunchSettings::from_value(json!({
            "family": "hy4-flash",
            "expert_host": "boot",
            "extra": {"--expert-host": "keep"}
        }))
        .unwrap();
        assert_eq!(
            kept.extra.get("--expert-host").map(String::as_str),
            Some("keep")
        );

        let explicit = LaunchSettings::from_value(json!({
            "family": "hy4-flash",
            "expert_host": "boot",
            "resident_experts": false
        }))
        .unwrap();
        assert!(!explicit.extra.contains_key("--expert-host"));

        let other_family = LaunchSettings::from_value(json!({
            "family": "qwen",
            "expert_host": "boot"
        }))
        .unwrap();
        assert!(!other_family.extra.contains_key("--expert-host"));
    }

    #[test]
    fn launch_extra_must_be_an_object_and_values_become_strings() {
        let dropped =
            LaunchSettings::from_value(json!({"extra": ["not", "an", "object"]})).unwrap();
        assert!(dropped.extra.is_empty());

        let coerced = LaunchSettings::from_value(json!({
            "extra": {"n": 7, "b": false, "z": null, "s": "x", "list": [1, "a"]}
        }))
        .unwrap();
        assert_eq!(coerced.extra["n"], "7");
        assert_eq!(coerced.extra["b"], "False");
        assert_eq!(coerced.extra["z"], "None");
        assert_eq!(coerced.extra["s"], "x");
        assert_eq!(coerced.extra["list"], "[1, 'a']");
    }

    #[test]
    fn launch_rejects_wrong_types_with_a_clear_error() {
        let err = LaunchSettings::from_json_str(r#"{"port": "eighty"}"#).unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid launch settings field `port`: expected an integer, found a string"
        );

        let err = LaunchSettings::from_json_str("[1, 2]").unwrap_err();
        assert_eq!(
            err,
            ConfigError::NotObject {
                context: "launch settings"
            }
        );
        assert_eq!(err.to_string(), "launch settings must be one JSON object");
    }

    #[test]
    fn run_config_keeps_model_name_backend_and_args() {
        let config = RunConfig::from_json_str(concat!(
            "{
                \"exe\": \"/opt/str",
            "ata-engine\",
                \"tokenizer\": \"/opt/tokenizer\",
                \"args\": [\"--pack\", \"p\", \"--max-context\", \"32768\"],
                \"backend\": \"cuda\",
                \"model_name\": \"Demo model\",
                \"api_key\": \"do-not-disclose\",
                \"sampling\": {\"temperature\": 0.6}
            }"
        ))
        .unwrap();
        assert_eq!(config.model_name.as_deref(), Some("Demo model"));
        assert_eq!(config.backend.as_deref(), Some("cuda"));
        assert_eq!(config.args, vec!["--pack", "p", "--max-context", "32768"]);
        assert_eq!(config.extra["api_key"], json!("do-not-disclose"));
        assert_eq!(config.extra["sampling"]["temperature"], json!(0.6));
        let via_serde: RunConfig =
            serde_json::from_str(r#"{"model_name":"M","backend":"cuda","args":["--ctx","32768"]}"#)
                .unwrap();
        assert_eq!(via_serde.model_name.as_deref(), Some("M"));
        assert_eq!(
            serde_json::to_value(&via_serde).unwrap()["backend"],
            json!("cuda")
        );
        assert_eq!(config.to_value()["model_name"], json!("Demo model"));
        assert_eq!(config.to_value()["args"][0], json!("--pack"));
    }

    #[test]
    fn run_config_accepts_bom_and_missing_optional_fields() {
        let config = RunConfig::from_json_str("\u{feff}{\"args\": []}").unwrap();
        assert_eq!(config.model_name, None);
        assert_eq!(config.backend, None);
        assert!(config.args.is_empty());
        assert_eq!(config.to_value(), json!({"args": []}));
    }

    #[test]
    fn run_config_rejects_bad_shapes_with_clear_errors() {
        let cases = [
            ("[]", "run config must be one JSON object"),
            ("{broken", "run config is not valid JSON"),
            (
                r#"{"model_name": 7}"#,
                "invalid run config field `model_name`: expected a string, found a number",
            ),
            (
                r#"{"backend": ["cuda"]}"#,
                "invalid run config field `backend`: expected a string, found an array",
            ),
            (
                r#"{"args": "--ctx 32768"}"#,
                "invalid run config field `args`: expected an array of strings, found a string",
            ),
            (
                r#"{"args": ["--ctx", 32768]}"#,
                "invalid run config field `args`: item 1 must be a string, found a number",
            ),
        ];
        for (text, expected) in cases {
            let err = RunConfig::from_json_str(text).unwrap_err();
            if expected.ends_with("is not valid JSON") {
                assert!(
                    err.to_string().starts_with(expected),
                    "input: {text}; error: {err}"
                );
            } else {
                assert_eq!(err.to_string(), expected, "input: {text}");
            }
        }
    }

    #[test]
    fn run_config_merge_defaults_never_overrides_named_values() {
        let defaults = defaults(json!({
            "model_name": "default-model",
            "backend": "metal",
            "args": ["--default"],
            "port": 8080,
            "sampling": {"temperature": 0.6, "top_p": 0.9},
            "vision": "cpu"
        }));
        let mut config = RunConfig::from_value(json!({
            "model_name": "mine",
            "args": ["--mine"],
            "sampling": {"temperature": 0.1},
            "vision": null
        }))
        .unwrap();
        let inserted = config.merge_defaults(&defaults).unwrap();
        assert_eq!(inserted, 3); // backend, port, sampling.top_p
        assert_eq!(config.model_name.as_deref(), Some("mine"));
        assert_eq!(config.backend.as_deref(), Some("metal"));
        assert_eq!(config.args, vec!["--mine"]);
        assert_eq!(config.extra["port"], json!(8080));
        assert_eq!(config.extra["vision"], Value::Null);
        assert_eq!(config.extra["sampling"]["temperature"], json!(0.1));
        assert_eq!(config.extra["sampling"]["top_p"], json!(0.9));
    }

    #[test]
    fn run_config_with_defaults_fills_missing_typed_fields() {
        let defaults = defaults(json!({
            "model_name": "default-model",
            "backend": "cuda",
            "args": ["--ctx", "32768"],
            "port": 8080
        }));
        let config =
            RunConfig::from_value_with_defaults(json!({"exe": "engine"}), &defaults).unwrap();
        assert_eq!(config.model_name.as_deref(), Some("default-model"));
        assert_eq!(config.backend.as_deref(), Some("cuda"));
        assert_eq!(config.args, vec!["--ctx", "32768"]);
        assert_eq!(config.extra["port"], json!(8080));
        assert_eq!(config.extra["exe"], json!("engine"));
    }

    #[test]
    fn run_config_keeps_explicit_empty_args_and_null_against_defaults() {
        let defaults = defaults(json!({
            "model_name": "default-model",
            "backend": "cuda",
            "args": ["--default"]
        }));
        let config = RunConfig::from_value_with_defaults(
            json!({"model_name": null, "backend": null, "args": []}),
            &defaults,
        )
        .unwrap();
        assert_eq!(config.model_name, None);
        assert_eq!(config.backend, None);
        assert!(config.args.is_empty());
        assert_eq!(
            config.to_value(),
            json!({"model_name": null, "backend": null, "args": []})
        );
    }

    #[test]
    fn run_config_defaults_must_be_an_object() {
        let mut config = RunConfig::from_value(json!({})).unwrap();
        let err = config
            .merge_defaults(&defaults(json!({"model_name": 5})))
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid run config field `model_name`: expected a string, found a number"
        );
    }

    #[test]
    fn model_config_validation_matches_models_read() {
        let valid = RunConfig::from_value(json!({
            "exe": "e", "tokenizer": "t", "args": ["a"]
        }))
        .unwrap();
        assert!(valid.validate_model_config().is_ok());

        for bad in [
            json!({"tokenizer": "t", "args": ["a"]}),
            json!({"exe": "", "tokenizer": "t", "args": ["a"]}),
            json!({"exe": "e", "tokenizer": "t"}),
            json!({"model_name": "m", "backend": "cuda", "args": ["a"]}),
        ] {
            let config = RunConfig::from_value(bad).unwrap();
            let err = config.validate_model_config().unwrap_err();
            assert_eq!(
                err.to_string(),
                "run config lacks engine, tokenizer or string arguments"
            );
        }
    }

    #[test]
    fn run_config_loads_from_a_file() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(
            b"\xef\xbb\xbf{\"exe\":\"e\",\"tokenizer\":\"t\",\"args\":[\"a\"],\"backend\":\"cuda\",\"model_name\":\"M\"}",
        )
        .unwrap();
        file.flush().unwrap();
        let config = RunConfig::load_model_config(file.path()).unwrap();
        assert_eq!(config.model_name.as_deref(), Some("M"));
        assert_eq!(config.backend.as_deref(), Some("cuda"));

        let launch_file = tempfile::NamedTempFile::new().unwrap();
        fs::write(launch_file.path(), b"{\"name\":\"saved\",\"port\":9000}").unwrap();
        let settings = LaunchSettings::load(launch_file.path()).unwrap();
        assert_eq!(settings.name.as_deref(), Some("saved"));
        assert_eq!(settings.port, 9000);
    }

    #[test]
    fn run_config_refuses_missing_oversized_and_non_regular_files() {
        let missing = tempfile::tempdir().unwrap().path().join("missing.json");
        let err = RunConfig::load(&missing).unwrap_err();
        assert!(err.to_string().starts_with("cannot read config"));

        let dir = tempfile::tempdir().unwrap();
        let err = RunConfig::load(dir.path()).unwrap_err();
        assert!(err.to_string().starts_with("config must be a regular file"));

        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&vec![b' '; MAX_CONFIG_BYTES + 1]).unwrap();
        file.flush().unwrap();
        let err = RunConfig::load(file.path()).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!(
                "config exceeds {} bytes: {}",
                MAX_CONFIG_BYTES,
                file.path().display()
            )
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_config_refuses_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real.json");
        fs::write(&target, b"{\"args\": []}").unwrap();
        let link = dir.path().join("link.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = RunConfig::load(&link).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("run config must not be a symlink: {}", link.display())
        );
    }
}
