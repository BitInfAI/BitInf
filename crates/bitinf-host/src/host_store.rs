//! Deterministic JSON file persistence for the desktop host.
//!
//! Offline port of the persistence and validation helpers at the baseline
//! `4f07a6b18`:
//!
//! * `app/host/server/store.mjs`: `state.json` defaults, shallow `update`,
//!   atomic `save`, and `migrateSetup` v1 -> v2.
//! * `app/host/server/model-providers.mjs`: `model-providers.json` connections,
//!   provider catalog, public redaction (`apiKeySet`), draft validation,
//!   destination-preserving key retention, `resolve`, atomic `persist`.
//! * `app/host/server/local-models.mjs`: `local-models.json` reference records
//!   (schema 1), load filter, add/remove with `importedAt`.
//! * `app/host/server/agent/context-optimizer.mjs` and the chat-settings
//!   routes in `app/host/server/index.mjs`: Context Optimizer settings,
//!   `helperLimitMin` and compaction fraction validation.
//! * `app/host/server/native-settings.mjs`: the legacy secret masking
//!   convention used by [`redact_secrets`].
//!
//! All writes go through [`atomic_write_json`]: a private temporary file next
//! to the target is written, flushed with `sync_all`, and renamed over the
//! target. On Unix the temporary file is created with mode `0600`, matching
//! the baseline's private profile files. State and settings are only replaced
//! in memory after the rename succeeds.
//!
//! Network, process supervision, hardware probing and the GUI stay outside
//! this module.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use thiserror::Error;

use crate::host_api::ModelCatalog;

/// Schema written by `state.json`.
pub const STATE_SCHEMA_VERSION: u32 = 1;
/// File name of the host state under the profile data folder.
pub const STATE_FILE: &str = "state.json";
/// File name of the saved model connections.
pub const MODEL_CONNECTIONS_FILE: &str = "model-providers.json";
/// File name of the imported local model references.
pub const LOCAL_MODELS_FILE: &str = "local-models.json";
/// Mask used wherever a secret is shown back to a caller.
pub const SECRET_MASK: &str = "••••••••";
/// `helperLimitMin` accepts 30, 60 or 120 minutes; `null` means Off.
pub const HELPER_LIMITS: [u32; 3] = [30, 60, 120];
/// Default compaction threshold used by `agent/profile.mjs`.
pub const DEFAULT_THRESHOLD_RATIO: f64 = 0.8;
/// Default compaction headroom used by `agent/profile.mjs`.
pub const DEFAULT_HEADROOM_FRACTION: f64 = 0.125;
/// Context Optimizer default timeout.
pub const DEFAULT_OPTIMIZER_TIMEOUT_MS: u64 = 15_000;
/// Supported model API protocols.
pub const MODEL_PROTOCOLS: [&str; 3] = ["openai-chat", "openai-responses", "anthropic"];
/// Supported reasoning formats.
pub const REASONING_FORMATS: [&str; 5] = [
    "auto",
    "default",
    crate::compat::REASONING_FORMAT_LEGACY,
    "deepseek",
    "effort",
];

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static ID_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Typed failures from the persistence helpers. Validation messages keep the
/// exact wording the baseline shows to the desktop user.
#[derive(Debug, Error)]
pub enum StoreError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("{path} was not found")]
    NotFound { path: PathBuf },
    #[error("invalid JSON in {path}: {source}")]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("{0}")]
    InvalidFile(String),
    #[error("{0}")]
    Validation(String),
    #[error("{0}")]
    InvalidPatch(String),
    #[error("serializing host state failed: {0}")]
    Serialize(#[from] serde_json::Error),
}

fn io_error(path: &Path, source: std::io::Error) -> StoreError {
    StoreError::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn validation(message: impl Into<String>) -> StoreError {
    StoreError::Validation(message.into())
}

// ---------------------------------------------------------------------------
// Atomic writes
// ---------------------------------------------------------------------------

/// Write `value` as pretty JSON to `path` through a same-directory temporary
/// file and rename. Returns the path that was written.
pub fn atomic_write_json(path: &Path, value: &Value) -> Result<(), StoreError> {
    let text = serde_json::to_string_pretty(value)?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent).map_err(|error| io_error(parent, error))?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("host-store");
    let temp = parent.join(format!(
        ".{file_name}.{}.{}.tmp",
        std::process::id(),
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> Result<(), StoreError> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options
            .open(&temp)
            .map_err(|error| io_error(&temp, error))?;
        file.write_all(text.as_bytes())
            .map_err(|error| io_error(&temp, error))?;
        file.sync_all().map_err(|error| io_error(&temp, error))?;
        drop(file);
        fs::rename(&temp, path).map_err(|error| io_error(path, error))?;
        #[cfg(unix)]
        {
            // Make the rename durable where the platform supports directory
            // fsync. Failure here leaves the new file in place and is safe.
            if let Ok(directory) = fs::File::open(parent) {
                let _ = directory.sync_all();
            }
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

// ---------------------------------------------------------------------------
// state.json
// ---------------------------------------------------------------------------

/// Persisted host state (`state.json`). Unknown top-level keys are kept in
/// `extra` so a round trip does not drop settings owned by other slices.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct HostState {
    pub version: u32,
    pub setup: SetupState,
    pub installed: BTreeMap<String, InstalledModel>,
    pub current: Option<String>,
    pub loaded: Option<String>,
    pub beginner: BeginnerConfig,
    pub expert: BTreeMap<String, Value>,
    pub serving: ServingSettings,
    pub agent_chat: AgentChatSettings,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models_dir: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub installed_by_directory: BTreeMap<String, BTreeMap<String, InstalledModel>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config_extra: Option<Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for HostState {
    fn default() -> Self {
        Self {
            version: STATE_SCHEMA_VERSION,
            setup: SetupState::default(),
            installed: BTreeMap::new(),
            current: None,
            loaded: None,
            beginner: BeginnerConfig::default(),
            expert: BTreeMap::new(),
            serving: ServingSettings::default(),
            agent_chat: AgentChatSettings::default(),
            models_dir: None,
            installed_by_directory: BTreeMap::new(),
            config_extra: None,
            extra: BTreeMap::new(),
        }
    }
}

impl HostState {
    /// Apply `migrateSetup`: v1 step numbers fold Tune into Model, flow 2.
    pub fn migrate(&mut self) {
        self.setup.migrate();
    }
}

/// Setup flow state (`setup.flowVersion` is always normalised to 2 on read).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct SetupState {
    pub complete: bool,
    pub flow_version: u32,
    pub step: u32,
    pub history: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dismissed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub choices: Option<BTreeMap<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
}

impl Default for SetupState {
    fn default() -> Self {
        Self {
            complete: false,
            flow_version: 2,
            step: 1,
            history: Vec::new(),
            dismissed: None,
            choices: None,
            completed_at: None,
        }
    }
}

impl SetupState {
    fn migrate(&mut self) {
        if self.flow_version == 2 {
            return;
        }
        let old_step = self.step.clamp(1, 5) as usize;
        self.flow_version = 2;
        self.step = [0, 1, 2, 2, 3, 4][old_step];
    }
}

/// One installed catalog model entry.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct InstalledModel {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub installed_at: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub simulated: Option<bool>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// Beginner settings, also used by the engine config import document.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct BeginnerConfig {
    pub priority: String,
    pub context_length: String,
    pub read_images: bool,
    pub gpu_idle: String,
}

impl Default for BeginnerConfig {
    fn default() -> Self {
        Self {
            priority: "balanced".into(),
            context_length: "recommended".into(),
            read_images: false,
            gpu_idle: "never".into(),
        }
    }
}

/// Serving settings. `api_key` is never serialized to a client; use
/// [`redact_secrets`] before returning state outside the host.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct ServingSettings {
    pub other_devices: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    pub pause_serving: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub trusted_origins: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub mcp_tools: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub share_on_start: Option<bool>,
}

/// Settings the assistant applies to an old chat (Settings -> Chat).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct AgentChatSettings {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub threshold_ratio: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub headroom_fraction: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub helper_limit_min: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_optimizer: Option<ContextOptimizerSettings>,
}

/// Context Optimizer settings (`/api/agent/context-optimizer`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct ContextOptimizerSettings {
    pub enabled: bool,
    pub base_url: String,
    pub model: String,
    pub timeout_ms: u64,
}

impl Default for ContextOptimizerSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            base_url: String::new(),
            model: String::new(),
            timeout_ms: DEFAULT_OPTIMIZER_TIMEOUT_MS,
        }
    }
}

/// In-memory handle for `state.json`.
#[derive(Debug, Clone)]
pub struct HostStateStore {
    path: PathBuf,
    state: HostState,
}

impl HostStateStore {
    /// Open `path`. A missing or unreadable/invalid state file yields the
    /// defaults, matching `store.mjs`'s `read()` fallback; use
    /// [`HostStateStore::read_strict`] when corruption must be surfaced.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, StoreError> {
        let path = path.into();
        let state = match Self::read_strict(&path) {
            Ok(state) => state,
            Err(StoreError::NotFound { .. }) | Err(StoreError::Json { .. }) => HostState::default(),
            Err(error) => return Err(error),
        };
        Ok(Self { path, state })
    }

    /// Read and parse without the defaults fallback. Missing files and invalid
    /// JSON are reported as typed errors.
    pub fn read_strict(path: &Path) -> Result<HostState, StoreError> {
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(StoreError::NotFound {
                    path: path.to_path_buf(),
                })
            }
            Err(error) => return Err(io_error(path, error)),
        };
        let mut state: HostState =
            serde_json::from_str(&text).map_err(|source| StoreError::Json {
                path: path.to_path_buf(),
                source,
            })?;
        state.migrate();
        Ok(state)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn state(&self) -> &HostState {
        &self.state
    }

    /// Atomically write the current state as pretty JSON.
    pub fn save(&self) -> Result<(), StoreError> {
        let value = serde_json::to_value(&self.state)?;
        atomic_write_json(&self.path, &value)
    }

    /// Shallow top-level merge, like `store.update(patch)`: nested objects
    /// supplied in `patch` replace the saved value. The patch is validated by
    /// deserializing the merged result before anything is written; a failed
    /// write leaves the in-memory state unchanged.
    pub fn update(&mut self, patch: &Value) -> Result<(), StoreError> {
        let patch = patch.as_object().ok_or_else(|| {
            StoreError::InvalidPatch("settings patch must be a JSON object.".into())
        })?;
        let mut merged = serde_json::to_value(&self.state)?;
        let object = merged
            .as_object_mut()
            .ok_or_else(|| StoreError::InvalidPatch("host state must be a JSON object.".into()))?;
        for (key, value) in patch {
            object.insert(key.clone(), value.clone());
        }
        let next: HostState = serde_json::from_value(merged).map_err(|error| {
            StoreError::InvalidPatch(format!("settings patch is invalid: {error}"))
        })?;
        let next_value = serde_json::to_value(&next)?;
        atomic_write_json(&self.path, &next_value)?;
        self.state = next;
        Ok(())
    }

    /// State with secret-looking fields masked; safe to hand to a client.
    pub fn redacted(&self) -> Value {
        let value = serde_json::to_value(&self.state).unwrap_or(Value::Null);
        redact_secrets(&value)
    }

    /// Save Context Optimizer settings after validation/normalisation.
    pub fn set_context_optimizer(
        &mut self,
        value: &Value,
    ) -> Result<ContextOptimizerSettings, StoreError> {
        let config = context_optimizer_from_json(value)?;
        let mut chat = self.state.agent_chat.clone();
        chat.context_optimizer = Some(config.clone());
        self.update(&json!({ "agentChat": chat }))?;
        Ok(config)
    }

    /// Validate and save `helperLimitMin` from a JSON value (`null`, 30, 60,
    /// 120 or their decimal string forms).
    pub fn set_helper_limit(&mut self, value: &Value) -> Result<Option<u32>, StoreError> {
        let normalized = parse_helper_limit_value(value)?;
        let mut chat = self.state.agent_chat.clone();
        chat.helper_limit_min = normalized;
        self.update(&json!({ "agentChat": chat }))?;
        Ok(normalized)
    }

    /// Validate and save a compaction settings patch. Only the fields present
    /// in `patch` change; `null` restores automatic for that field.
    pub fn set_compaction(&mut self, patch: &Value) -> Result<(), StoreError> {
        let patch = parse_compaction_patch(patch)?;
        let mut chat = self.state.agent_chat.clone();
        if let Some(threshold_ratio) = patch.threshold_ratio {
            chat.threshold_ratio = threshold_ratio;
        }
        if let Some(headroom_fraction) = patch.headroom_fraction {
            chat.headroom_fraction = headroom_fraction;
        }
        self.update(&json!({ "agentChat": chat }))
    }

    /// Port of `POST /api/setup/step`: fold the requested step through
    /// `migrateSetup`, clamp it to 1..4, merge `choices`, append a history row
    /// and save setup as incomplete flow version 2.
    pub fn apply_setup_step(&mut self, body: &Value) -> Result<SetupState, StoreError> {
        let object = body
            .as_object()
            .ok_or_else(|| validation("Setup request must be a JSON object."))?;
        let mut setup = self.state.setup.clone();
        // The baseline always runs `migrateSetup({step: body.step,
        // flowVersion: body.flowVersion})`: a request without
        // `flowVersion: 2` is treated as an old-flow step and remapped.
        let mut draft = SetupState {
            flow_version: object
                .get("flowVersion")
                .and_then(Value::as_u64)
                .map(|value| value as u32)
                .unwrap_or(0),
            step: object.get("step").and_then(json_to_u32).unwrap_or(1),
            ..SetupState::default()
        };
        draft.migrate();
        let step = draft.step.clamp(1, 4);
        let mut choices = setup.choices.clone().unwrap_or_default();
        if let Some(provided) = object.get("choices").and_then(Value::as_object) {
            for (key, value) in provided {
                choices.insert(key.clone(), value.clone());
            }
        }
        let dismissed = object.get("dismissed").map(json_truthy).unwrap_or(false);
        setup.flow_version = 2;
        setup.complete = false;
        setup.step = step;
        setup.dismissed = Some(dismissed);
        setup.choices = Some(choices);
        setup
            .history
            .push(json!({ "step": step, "at": now_iso8601() }));
        self.update(&json!({ "setup": setup }))?;
        Ok(self.state.setup.clone())
    }

    /// Port of `POST /api/setup/complete`. The caller passes whether a model
    /// is loaded (the baseline host checks its model library/native state).
    pub fn complete_setup(&mut self, model_loaded: bool) -> Result<SetupState, StoreError> {
        if !model_loaded {
            return Err(validation("Load a model before completing setup."));
        }
        let mut setup = self.state.setup.clone();
        setup.dismissed = Some(false);
        setup.complete = true;
        setup.flow_version = 2;
        setup.step = 4;
        setup.completed_at = Some(now_iso8601());
        self.update(&json!({ "setup": setup }))?;
        Ok(self.state.setup.clone())
    }
}

fn json_to_u32(value: &Value) -> Option<u32> {
    match value {
        Value::Number(number) => number.as_f64().filter(|n| n.is_finite()).map(|n| n as u32),
        Value::String(text) => {
            let trimmed = text.trim();
            let digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse::<u32>().ok()
        }
        _ => None,
    }
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().map(|n| n != 0.0).unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(_) | Value::Object(_) => true,
    }
}

// ---------------------------------------------------------------------------
// Secret redaction / restore
// ---------------------------------------------------------------------------

fn secret_field(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    if upper.ends_with("SET") {
        return false;
    }
    ["KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"]
        .iter()
        .any(|needle| upper.contains(needle))
}

/// Recursively replace values of secret-looking fields with [`SECRET_MASK`].
/// Booleans and `null` are left alone, and empty strings stay empty; fields
/// carrying the `*Set` flag suffix (for example `apiKeySet`) are not secrets.
pub fn redact_secrets(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, item) in map {
                let redacted = if secret_field(key) {
                    match item {
                        Value::Null => Value::Null,
                        Value::Bool(_) => item.clone(),
                        Value::String(text) if text.is_empty() => Value::String(String::new()),
                        _ => Value::String(SECRET_MASK.to_owned()),
                    }
                } else {
                    redact_secrets(item)
                };
                out.insert(key.clone(), redacted);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(redact_secrets).collect()),
        other => other.clone(),
    }
}

/// Put previous secret values back into a redacted payload. A masked value
/// takes the value at the same path in `previous`; if there is none the
/// payload is rejected instead of saving the mask as a secret. Arrays are
/// matched by position.
pub fn restore_redacted_secrets(incoming: &Value, previous: &Value) -> Result<Value, StoreError> {
    match (incoming, previous) {
        (Value::Object(map), Value::Object(old)) => {
            let mut out = Map::new();
            for (key, item) in map {
                let restored = if secret_field(key) && item.as_str() == Some(SECRET_MASK) {
                    match old.get(key) {
                        Some(Value::Null) | None => {
                            return Err(validation(format!("Enter a new value for {key}.")))
                        }
                        Some(previous_value) => previous_value.clone(),
                    }
                } else if let Some(previous_value) = old.get(key) {
                    restore_redacted_secrets(item, previous_value)?
                } else {
                    restore_redacted_secrets(item, &Value::Null)?
                };
                out.insert(key.clone(), restored);
            }
            Ok(Value::Object(out))
        }
        (Value::Array(items), Value::Array(old)) => {
            let mut out = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                let previous_item = old.get(index).unwrap_or(&Value::Null);
                out.push(restore_redacted_secrets(item, previous_item)?);
            }
            Ok(Value::Array(out))
        }
        (Value::String(text), _) if text == SECRET_MASK => {
            Err(validation("Enter a new value for the masked field."))
        }
        (other, _) => Ok(other.clone()),
    }
}

// ---------------------------------------------------------------------------
// Chat settings validation
// ---------------------------------------------------------------------------

fn valid_optimizer_model_id(model: &str) -> bool {
    !model.is_empty()
        && model.len() <= 200
        && model.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b':' | b'/' | b'-')
        })
}

fn normalize_loopback_v1(base_url: &str) -> Option<String> {
    let rest = base_url.strip_prefix("http://")?;
    if rest.is_empty() || rest.contains('?') || rest.contains('#') || rest.contains('@') {
        return None;
    }
    if rest
        .bytes()
        .any(|byte| byte.is_ascii_control() || byte == b' ')
    {
        return None;
    }
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], &rest[index..]),
        None => (rest, "/"),
    };
    if path != "/v1" && path != "/v1/" {
        return None;
    }
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let end = stripped.find(']')?;
        let host = &stripped[..end];
        let remainder = &stripped[end + 1..];
        let port = if remainder.is_empty() {
            None
        } else {
            Some(remainder.strip_prefix(':')?)
        };
        (format!("[{host}]"), port)
    } else {
        match authority.split_once(':') {
            Some((host, port)) => (host.to_owned(), Some(port)),
            None => (authority.to_owned(), None),
        }
    };
    if !["127.0.0.1", "[::1]", "localhost"].contains(&host.as_str()) {
        return None;
    }
    if let Some(port) = port {
        if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        port.parse::<u16>().ok()?;
    }
    let host = if host == "localhost" {
        "127.0.0.1".to_owned()
    } else {
        host
    };
    let origin = match port {
        Some(port) => format!("http://{host}:{port}"),
        None => format!("http://{host}"),
    };
    Some(format!("{origin}/v1"))
}

/// Port of `contextOptimizerSettings(value)` + `savedContextOptimizer`'s
/// validation rules. Unknown keys are rejected; an empty `baseUrl` stays
/// empty, `localhost` becomes `127.0.0.1`, and the path must be `/v1`.
pub fn context_optimizer_from_json(value: &Value) -> Result<ContextOptimizerSettings, StoreError> {
    let object = value
        .as_object()
        .ok_or_else(|| validation("Invalid Context Optimizer settings."))?;
    for key in object.keys() {
        if !["enabled", "baseUrl", "model", "timeoutMs"].contains(&key.as_str()) {
            return Err(validation("Invalid Context Optimizer settings."));
        }
    }
    let mut config: ContextOptimizerSettings = serde_json::from_value(value.clone())
        .map_err(|_| validation("Invalid Context Optimizer settings."))?;
    if config.base_url.chars().count() > 256 {
        return Err(validation("Enter a loopback HTTP address ending in /v1."));
    }
    if !config.model.is_empty() && !valid_optimizer_model_id(&config.model) {
        return Err(validation(
            "Enter the model ID reported by the local server.",
        ));
    }
    if !(1_000..=60_000).contains(&config.timeout_ms) {
        return Err(validation(
            "Set the Context Optimizer timeout between 1 and 60 seconds.",
        ));
    }
    if !config.base_url.is_empty() {
        let normalized = normalize_loopback_v1(&config.base_url)
            .ok_or_else(|| validation("Enter a loopback HTTP address ending in /v1."))?;
        config.base_url = normalized;
    }
    if config.enabled && (config.base_url.is_empty() || config.model.is_empty()) {
        return Err(validation(
            "Enter a local server address and model ID to enable Context Optimizer.",
        ));
    }
    Ok(config)
}

/// Parse a JSON `helperLimitMin` value.
pub fn parse_helper_limit_value(value: &Value) -> Result<Option<u32>, StoreError> {
    let invalid = || validation("helperLimitMin is 30, 60 or 120 (minutes), or null for Off.");
    let number = match value {
        Value::Null => return Ok(None),
        Value::Number(number) => number.as_u64().ok_or_else(invalid)?,
        Value::String(text) if !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()) => {
            text.parse::<u64>().map_err(|_| invalid())?
        }
        _ => return Err(invalid()),
    };
    let number = u32::try_from(number).map_err(|_| invalid())?;
    if HELPER_LIMITS.contains(&number) {
        Ok(Some(number))
    } else {
        Err(invalid())
    }
}

/// A validated compaction settings patch. `None` means "not in this patch";
/// `Some(None)` clears the saved value back to automatic.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompactionPatch {
    pub threshold_ratio: Option<Option<f64>>,
    pub headroom_fraction: Option<Option<f64>>,
}

fn parse_compaction_number(value: &Value, min: f64, max: f64) -> Option<f64> {
    let number = match value {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => text.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    (number.is_finite() && number >= min && number <= max).then_some(number)
}

/// Parse a POST `/api/agent/compaction` body. Unknown keys are ignored, as in
/// the baseline; fields that are present must be a fraction in range or
/// `null`.
pub fn parse_compaction_patch(value: &Value) -> Result<CompactionPatch, StoreError> {
    let object = value
        .as_object()
        .ok_or_else(|| validation("Compaction settings must be an object."))?;
    let mut patch = CompactionPatch::default();
    if let Some(item) = object.get("thresholdRatio") {
        if item.is_null() {
            patch.threshold_ratio = Some(None);
        } else {
            let parsed = parse_compaction_number(item, 0.1, 0.99).ok_or_else(|| {
                validation(
                    "thresholdRatio is a fraction between 0.1 and 0.99, or null for automatic.",
                )
            })?;
            patch.threshold_ratio = Some(Some(parsed));
        }
    }
    if let Some(item) = object.get("headroomFraction") {
        if item.is_null() {
            patch.headroom_fraction = Some(None);
        } else {
            let parsed = parse_compaction_number(item, 0.0, 0.5).ok_or_else(|| {
                validation(
                    "headroomFraction is a fraction between 0 and 0.5, or null for automatic.",
                )
            })?;
            patch.headroom_fraction = Some(Some(parsed));
        }
    }
    Ok(patch)
}

/// Valid compaction choice value, mirroring `compactionNumber`.
pub fn valid_compaction_ratio(value: Option<f64>) -> Option<f64> {
    value.filter(|number| number.is_finite() && (0.1..=0.99).contains(number))
}

/// Valid compaction headroom value, mirroring `compactionNumber`.
pub fn valid_compaction_headroom(value: Option<f64>) -> Option<f64> {
    value.filter(|number| number.is_finite() && (0.0..=0.5).contains(number))
}

// ---------------------------------------------------------------------------
// model-providers.json
// ---------------------------------------------------------------------------

/// One provider preset in the catalog (`PROVIDER_CATALOG`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ProviderPreset {
    pub id: String,
    pub name: String,
    pub base_url: String,
    pub protocol: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url_hint: Option<String>,
}

fn preset(id: &str, name: &str, base_url: &str, protocol: &str) -> ProviderPreset {
    ProviderPreset {
        id: id.into(),
        name: name.into(),
        base_url: base_url.into(),
        protocol: protocol.into(),
        base_url_hint: None,
    }
}

/// The baseline `PROVIDER_CATALOG` in its original order.
pub fn provider_catalog() -> Vec<ProviderPreset> {
    let mut catalog = vec![
        preset(
            "openai",
            "OpenAI",
            "https://api.openai.com/v1",
            "openai-responses",
        ),
        preset(
            "anthropic",
            "Anthropic",
            "https://api.anthropic.com/v1",
            "anthropic",
        ),
        preset(
            "deepseek",
            "DeepSeek",
            "https://api.deepseek.com",
            "openai-chat",
        ),
        preset(
            "openrouter",
            "OpenRouter",
            "https://openrouter.ai/api/v1",
            "openai-chat",
        ),
        preset(
            "baseten",
            "Baseten",
            "https://inference.baseten.co/v1",
            "openai-chat",
        ),
        preset(
            "cerebras",
            "Cerebras",
            "https://api.cerebras.ai/v1",
            "openai-chat",
        ),
        preset(
            "fireworks",
            "Fireworks",
            "https://api.fireworks.ai/inference/v1",
            "openai-chat",
        ),
        preset(
            "google",
            "Google Gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "openai-chat",
        ),
        preset(
            "groq",
            "Groq",
            "https://api.groq.com/openai/v1",
            "openai-chat",
        ),
        preset(
            "huggingface",
            "Hugging Face",
            "https://router.huggingface.co/v1",
            "openai-chat",
        ),
        preset(
            "minimax",
            "MiniMax",
            "https://api.minimax.io/v1",
            "openai-chat",
        ),
        preset(
            "mistral",
            "Mistral",
            "https://api.mistral.ai/v1",
            "openai-chat",
        ),
        preset(
            "moonshotai",
            "Moonshot AI · Kimi",
            "https://api.moonshot.ai/v1",
            "openai-chat",
        ),
        preset(
            "nvidia",
            "NVIDIA",
            "https://integrate.api.nvidia.com/v1",
            "openai-chat",
        ),
        preset("qwen", "Qwen · Model Studio", "", "openai-chat"),
        preset(
            "qwen-us",
            "Qwen · US",
            "https://dashscope-us.aliyuncs.com/compatible-mode/v1",
            "openai-chat",
        ),
        preset(
            "together",
            "Together AI",
            "https://api.together.ai/v1",
            "openai-chat",
        ),
        preset(
            "vercel-ai-gateway",
            "Vercel AI Gateway",
            "https://ai-gateway.vercel.sh/v1",
            "openai-chat",
        ),
        preset("xai", "xAI", "https://api.x.ai/v1", "openai-responses"),
        preset("zai", "Z.AI", "https://api.z.ai/api/paas/v4", "openai-chat"),
    ];
    if let Some(qwen) = catalog.iter_mut().find(|entry| entry.id == "qwen") {
        qwen.base_url_hint = Some(
            "Paste the OpenAI compatible base URL for your workspace and region from Model Studio."
                .into(),
        );
    }
    catalog
}

/// One model exposed by a saved API connection.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct ApiModel {
    pub id: String,
    pub name: String,
    pub context_max: Option<f64>,
    pub max_output: Option<f64>,
    pub vision: Option<bool>,
    pub reasoning: Option<bool>,
}

/// Saved connection including its secret. Only the host's own agent bridge
/// should see this shape; clients get [`PublicModelConnection`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelConnection {
    pub id: String,
    pub kind: String,
    pub provider: Option<String>,
    pub name: String,
    pub base_url: String,
    pub protocol: String,
    pub api_key: String,
    pub models: Vec<ApiModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_format: Option<String>,
}

/// Public connection: the API key is replaced by the `apiKeySet` flag.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct PublicModelConnection {
    pub id: String,
    pub kind: String,
    pub provider: Option<String>,
    pub name: String,
    pub base_url: String,
    pub protocol: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_format: Option<String>,
    pub api_key_set: bool,
    pub models: Vec<ApiModel>,
}

impl From<&ModelConnection> for PublicModelConnection {
    fn from(connection: &ModelConnection) -> Self {
        Self {
            id: connection.id.clone(),
            kind: connection.kind.clone(),
            provider: connection.provider.clone(),
            name: connection.name.clone(),
            base_url: connection.base_url.clone(),
            protocol: connection.protocol.clone(),
            reasoning_format: connection.reasoning_format.clone(),
            api_key_set: !connection.api_key.is_empty(),
            models: connection.models.clone(),
        }
    }
}

/// Response shape of `GET /api/model-providers` and the save/remove routes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ProviderCatalogView {
    pub catalog: Vec<ProviderPreset>,
    pub connections: Vec<PublicModelConnection>,
}

/// Selection of an API model inside a connection.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ModelSelection {
    pub connection_id: String,
    pub model_id: String,
}

/// Borrowed result of resolving a [`ModelSelection`] (port of `resolve`).
#[derive(Debug, Clone, Copy)]
pub struct ResolvedModel<'a> {
    pub connection: &'a ModelConnection,
    pub model: &'a ApiModel,
}

fn text_from(value: Option<&Value>, max: usize) -> String {
    match value.and_then(Value::as_str) {
        Some(text) => text.trim().chars().take(max).collect(),
        None => String::new(),
    }
}

fn numeric_from(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|number| number.is_finite() && *number >= 0.0)
}

fn bool_or_null(value: Option<&Value>) -> Option<bool> {
    value.and_then(Value::as_bool)
}

/// Unsaved connection draft parsed from a request body.
#[derive(Debug, Clone, Default)]
pub struct ModelConnectionDraft {
    pub id: Option<String>,
    pub kind: Option<String>,
    pub provider: Option<String>,
    pub name: Option<String>,
    pub base_url: Option<String>,
    pub protocol: Option<String>,
    pub reasoning_format: Option<String>,
    pub api_key: Option<String>,
    pub clear_key: bool,
    pub models: Vec<Value>,
}

impl ModelConnectionDraft {
    /// Lenient JSON reader mirroring the baseline `text()` coercions.
    pub fn from_value(body: &Value) -> Self {
        let empty = Map::new();
        let object = body.as_object().unwrap_or(&empty);
        let string = |key: &str| object.get(key).and_then(Value::as_str).map(str::to_owned);
        Self {
            id: string("id"),
            kind: string("kind"),
            provider: string("provider"),
            name: string("name"),
            base_url: string("baseUrl"),
            protocol: string("protocol"),
            reasoning_format: string("reasoningFormat"),
            api_key: string("apiKey"),
            clear_key: object
                .get("clearKey")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            models: object
                .get("models")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
        }
    }
}

/// Port of `normalizeBaseUrl`.
pub fn normalize_base_url(value: &str) -> Result<String, StoreError> {
    let text: String = value.trim().chars().take(2048).collect();
    let parsed = (|| -> Option<(String, String, String)> {
        let (scheme, rest) = text.split_once("://")?;
        let scheme = scheme.to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return None;
        }
        if rest.is_empty()
            || rest
                .bytes()
                .any(|byte| byte.is_ascii_control() || byte == b' ')
            || rest.contains('?')
            || rest.contains('#')
        {
            return None;
        }
        let (authority, path) = match rest.find('/') {
            Some(index) => (&rest[..index], &rest[index..]),
            None => (rest, ""),
        };
        if authority.is_empty() || authority.contains('@') {
            return None;
        }
        Some((scheme, authority.to_ascii_lowercase(), path.to_owned()))
    })();
    let Some((scheme, authority, path)) = parsed else {
        return Err(validation("Enter a full http:// or https:// API address."));
    };
    let trimmed_path = path.trim_end_matches('/');
    for suffix in ["/chat/completions", "/responses", "/messages", "/models"] {
        if trimmed_path.ends_with(suffix) {
            return Err(validation(
                "Enter the API base URL, without /chat/completions, /responses, /messages, or /models.",
            ));
        }
    }
    let href = format!("{scheme}://{authority}{trimmed_path}");
    let href = href.trim_end_matches('/').to_owned();
    if href.is_empty() || href == format!("{scheme}://{authority}") && authority.is_empty() {
        return Err(validation(
            "Use an HTTP or HTTPS base URL without credentials, a query, or a fragment.",
        ));
    }
    Ok(href)
}

/// In-memory handle for `model-providers.json`.
#[derive(Debug, Clone)]
pub struct ModelConnectionsStore {
    path: PathBuf,
    connections: Vec<ModelConnection>,
}

impl ModelConnectionsStore {
    /// Open or create `<directory>/model-providers.json`. A file that is not
    /// a JSON array of connections is an error so existing credentials are
    /// never silently erased (baseline: "The model connections file is invalid.").
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, StoreError> {
        let directory = directory.as_ref();
        fs::create_dir_all(directory).map_err(|error| io_error(directory, error))?;
        let path = directory.join(MODEL_CONNECTIONS_FILE);
        let connections = match fs::read_to_string(&path) {
            Ok(text) => {
                let parsed: Value =
                    serde_json::from_str(&text).map_err(|source| StoreError::Json {
                        path: path.clone(),
                        source,
                    })?;
                if !parsed.is_array() {
                    return Err(StoreError::InvalidFile(
                        "The model connections file is invalid.".into(),
                    ));
                }
                serde_json::from_value(parsed).map_err(|error| {
                    StoreError::InvalidFile(format!(
                        "The model connections file is invalid: {error}"
                    ))
                })?
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(io_error(&path, error)),
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if path.exists() {
                let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
            }
        }
        Ok(Self { path, connections })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Connections including their keys, for the host's own agent bridge only.
    pub fn with_secrets(&self) -> &[ModelConnection] {
        &self.connections
    }

    /// Public list shape: catalog plus connections with `apiKeySet`.
    pub fn list(&self) -> ProviderCatalogView {
        ProviderCatalogView {
            catalog: provider_catalog(),
            connections: self
                .connections
                .iter()
                .map(PublicModelConnection::from)
                .collect(),
        }
    }

    fn persist(&mut self, next: Vec<ModelConnection>) -> Result<(), StoreError> {
        let value = serde_json::to_value(&next)?;
        atomic_write_json(&self.path, &value)?;
        self.connections = next;
        Ok(())
    }

    fn draft(&self, draft: &ModelConnectionDraft) -> Result<ModelConnection, StoreError> {
        let has_id = draft
            .id
            .as_deref()
            .map(|id| !id.is_empty())
            .unwrap_or(false);
        let existing = if has_id {
            let id = draft.id.as_deref().unwrap_or("");
            let found = self
                .connections
                .iter()
                .find(|connection| connection.id == id)
                .cloned();
            if found.is_none() {
                return Err(validation(
                    "This connection no longer exists. Close the editor and try again.",
                ));
            }
            found
        } else {
            None
        };
        let kind = if draft.kind.as_deref() == Some("custom") {
            "custom"
        } else {
            "provider"
        };
        let catalog = if kind == "provider" {
            let provider = draft.provider.as_deref().unwrap_or("");
            provider_catalog()
                .into_iter()
                .find(|preset| preset.id == provider)
        } else {
            None
        };
        if kind == "provider" && catalog.is_none() {
            return Err(validation("Choose a model provider."));
        }
        let protocol = draft
            .protocol
            .clone()
            .or_else(|| catalog.as_ref().map(|preset| preset.protocol.clone()))
            .unwrap_or_default();
        if !MODEL_PROTOCOLS.contains(&protocol.as_str()) {
            return Err(validation("Choose a supported API protocol."));
        }
        let reasoning_format = if protocol == "openai-chat" {
            draft
                .reasoning_format
                .clone()
                .or_else(|| {
                    existing
                        .as_ref()
                        .and_then(|conn| conn.reasoning_format.clone())
                })
                .unwrap_or_else(|| "auto".into())
        } else {
            "auto".into()
        };
        if !REASONING_FORMATS.contains(&reasoning_format.as_str()) {
            return Err(validation("Choose a supported reasoning format."));
        }
        let name = {
            let supplied = draft
                .name
                .as_deref()
                .map(|name| name.trim().chars().take(160).collect::<String>())
                .unwrap_or_default();
            if supplied.is_empty() {
                catalog
                    .as_ref()
                    .map(|preset| preset.name.clone())
                    .unwrap_or_default()
            } else {
                supplied
            }
        };
        if name.is_empty() {
            return Err(validation("Give this connection a display name."));
        }
        let base_input = match draft.base_url.as_deref() {
            Some(value) if !value.is_empty() => value,
            _ => catalog
                .as_ref()
                .map(|preset| preset.base_url.as_str())
                .unwrap_or(""),
        };
        let base_url = normalize_base_url(base_input)?;
        let same_destination = existing
            .as_ref()
            .map(|conn| conn.base_url == base_url && conn.protocol == protocol)
            .unwrap_or(false);
        let key_text = draft
            .api_key
            .as_deref()
            .map(|key| key.trim().chars().take(4096).collect::<String>())
            .unwrap_or_default();
        let api_key = if draft.clear_key {
            String::new()
        } else if !key_text.is_empty() {
            key_text
        } else if same_destination {
            existing
                .as_ref()
                .map(|conn| conn.api_key.clone())
                .unwrap_or_default()
        } else {
            String::new()
        };
        if api_key.contains('\r') || api_key.contains('\n') {
            return Err(validation("The API key contains an invalid character."));
        }
        if kind == "provider" && api_key.is_empty() {
            return Err(validation("Enter this provider’s API key."));
        }
        if draft.models.len() > 100 {
            return Err(validation("Add up to 100 models to one connection."));
        }
        let mut models = Vec::with_capacity(draft.models.len());
        for raw in &draft.models {
            let empty = Map::new();
            let row = raw.as_object().unwrap_or(&empty);
            let id = text_from(row.get("id"), 256);
            if id.is_empty() || id.contains('\r') || id.contains('\n') {
                return Err(validation("Every model needs a model ID."));
            }
            let name = {
                let supplied = text_from(row.get("name"), 160);
                if supplied.is_empty() {
                    id.clone()
                } else {
                    supplied
                }
            };
            models.push(ApiModel {
                id,
                name,
                context_max: numeric_from(row.get("contextMax")),
                max_output: numeric_from(row.get("maxOutput")),
                vision: bool_or_null(row.get("vision")),
                reasoning: bool_or_null(row.get("reasoning")),
            });
        }
        let unique = models
            .iter()
            .map(|model| model.id.as_str())
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        if unique != models.len() {
            return Err(validation(
                "Each model ID must be unique within this connection.",
            ));
        }
        let id = existing
            .as_ref()
            .map(|conn| conn.id.clone())
            .unwrap_or_else(|| new_id("connection"));
        Ok(ModelConnection {
            id,
            kind: kind.into(),
            provider: catalog.as_ref().map(|preset| preset.id.clone()),
            name,
            base_url,
            protocol,
            api_key,
            models,
            reasoning_format: (reasoning_format != "auto").then_some(reasoning_format),
        })
    }

    /// Validate a draft and persist it. Returns the public list shape.
    pub fn save(
        &mut self,
        draft: &ModelConnectionDraft,
    ) -> Result<ProviderCatalogView, StoreError> {
        let connection = self.draft(draft)?;
        if connection.models.is_empty() {
            return Err(validation("Choose at least one model or add its ID."));
        }
        let exists = self
            .connections
            .iter()
            .any(|existing| existing.id == connection.id);
        let mut next = self.connections.clone();
        if exists {
            for existing in &mut next {
                if existing.id == connection.id {
                    *existing = connection.clone();
                }
            }
        } else {
            next.push(connection);
        }
        self.persist(next)?;
        Ok(self.list())
    }

    /// Remove a connection by id (a no-op write when the id is absent, as in
    /// the baseline `filter` + `persist`).
    pub fn remove(&mut self, id: &str) -> Result<ProviderCatalogView, StoreError> {
        let next = self
            .connections
            .iter()
            .filter(|connection| connection.id != id)
            .cloned()
            .collect();
        self.persist(next)?;
        Ok(self.list())
    }

    /// Port of `resolve(selection)`.
    pub fn resolve<'a>(
        &'a self,
        selection: &ModelSelection,
    ) -> Result<ResolvedModel<'a>, StoreError> {
        let connection = self
            .connections
            .iter()
            .find(|connection| connection.id == selection.connection_id);
        let model = connection.and_then(|connection| {
            connection
                .models
                .iter()
                .find(|model| model.id == selection.model_id)
        });
        match (connection, model) {
            (Some(connection), Some(model)) => Ok(ResolvedModel { connection, model }),
            _ => Err(validation(
                "This API model is no longer available. Choose another model in the chat picker.",
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// local-models.json
// ---------------------------------------------------------------------------

fn is_absolute_path(path: &str) -> bool {
    Path::new(path).is_absolute()
}

fn valid_local_record(value: &Value) -> bool {
    let Some(id) = value.get("id").and_then(Value::as_str) else {
        return false;
    };
    if !id.starts_with("local-") {
        return false;
    }
    let Some(local) = value.get("local") else {
        return false;
    };
    let path_ok = local
        .get("path")
        .and_then(Value::as_str)
        .map(is_absolute_path)
        .unwrap_or(false);
    let files_ok = local
        .get("files")
        .and_then(Value::as_array)
        .map(|files| !files.is_empty())
        .unwrap_or(false);
    path_ok && files_ok
}

/// In-memory handle for `local-models.json`. Records are kept as JSON objects
/// because the full catalog variant is produced by the model importer; only
/// the fields the baseline store relies on are validated here.
#[derive(Debug, Clone)]
pub struct LocalModelsStore {
    path: PathBuf,
    records: Vec<Value>,
}

impl LocalModelsStore {
    /// Open or create `<directory>/local-models.json`. Unreadable files and
    /// records that fail the baseline filter are ignored, as in
    /// `createLocalModels`.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, StoreError> {
        let directory = directory.as_ref();
        fs::create_dir_all(directory).map_err(|error| io_error(directory, error))?;
        let path = directory.join(LOCAL_MODELS_FILE);
        let mut records = Vec::new();
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
                if let Some(models) = parsed.get("models").and_then(Value::as_array) {
                    records = models
                        .iter()
                        .filter(|record| valid_local_record(record))
                        .cloned()
                        .collect();
                }
            }
        }
        Ok(Self { path, records })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn list(&self) -> &[Value] {
        &self.records
    }

    fn persist(&mut self, next: Vec<Value>) -> Result<(), StoreError> {
        let value = json!({ "schema": 1, "models": next });
        atomic_write_json(&self.path, &value)?;
        self.records = next;
        Ok(())
    }

    /// Add or replace a local model reference. A previous `importedAt` for the
    /// same id is retained; otherwise the current UTC time is written. The
    /// record moves to the end, as in the baseline `filter` + append.
    pub fn add(&mut self, record: Value) -> Result<Vec<Value>, StoreError> {
        if !valid_local_record(&record) {
            return Err(validation(
                "A local model reference needs a local- id, an absolute path and at least one file.",
            ));
        }
        let id = record
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let imported_at = self
            .records
            .iter()
            .find(|existing| existing.get("id").and_then(Value::as_str) == Some(id.as_str()))
            .and_then(|existing| existing.get("importedAt").cloned())
            .unwrap_or_else(|| json!(now_iso8601()));
        let mut record = record;
        if let Some(object) = record.as_object_mut() {
            object.insert("importedAt".into(), imported_at);
        }
        let mut next: Vec<Value> = self
            .records
            .iter()
            .filter(|existing| existing.get("id").and_then(Value::as_str) != Some(id.as_str()))
            .cloned()
            .collect();
        next.push(record);
        self.persist(next)?;
        Ok(self.records.clone())
    }

    /// Remove a local model reference by id.
    pub fn remove(&mut self, id: &str) -> Result<Vec<Value>, StoreError> {
        let next = self
            .records
            .iter()
            .filter(|record| record.get("id").and_then(Value::as_str) != Some(id))
            .cloned()
            .collect();
        self.persist(next)?;
        Ok(self.records.clone())
    }
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (year + i64::from(month <= 2), month as u32, day as u32)
}

/// UTC timestamp in the `Date#toISOString()` shape, without a calendar crate.
pub fn now_iso8601() -> String {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let seconds = duration.as_secs() as i64;
    let millis = duration.subsec_millis();
    let days = seconds.div_euclid(86_400);
    let rem = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{millis:03}Z")
}

fn new_id(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!(
        "{prefix}-{:x}-{nanos:x}-{:x}",
        std::process::id(),
        ID_COUNTER.fetch_add(1, Ordering::Relaxed)
    )
}

// ---------------------------------------------------------------------------
// Chat store (chats/*.json, index.json, conflicts/)
// ---------------------------------------------------------------------------

/// Chat format written by `chat-store.mjs`.
pub const CHAT_FORMAT: u32 = 1;
/// Number of displaced revisions kept per chat.
pub const KEEP_CHAT_CONFLICTS: usize = 5;
/// Message for a chat saved by a newer format version.
pub const CHAT_NEWER_FORMAT_MESSAGE: &str = concat!(
    "This chat was saved by a newer version of ",
    "Str",
    "ata",
    ". Update ",
    "Str",
    "ata",
    " to open it."
);

/// Typed chat-store failure carrying the HTTP status and `code` the baseline
/// returns to the page.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct ChatError {
    pub message: String,
    pub status: u16,
    pub code: String,
}

impl ChatError {
    fn new(message: impl Into<String>, status: u16, code: &str) -> Self {
        Self {
            message: message.into(),
            status,
            code: code.into(),
        }
    }

    fn bad_id() -> Self {
        Self::new("That is not a chat id.", 400, "bad-id")
    }

    fn bad_json() -> Self {
        Self::new("The chat must be JSON.", 400, "bad-json")
    }

    fn newer_format() -> Self {
        Self::new(CHAT_NEWER_FORMAT_MESSAGE, 409, "newer-format")
    }
}

fn chat_store_failure(error: &std::io::Error) -> ChatError {
    #[cfg(unix)]
    {
        match error.raw_os_error() {
            Some(28) | Some(122) | Some(27) => {
                return ChatError::new("The disk is full.", 507, "disk-full")
            }
            Some(13) | Some(1) | Some(30) => {
                return ChatError::new(
                    format!("{} may not write its chat folder.", crate::compat::NAME),
                    403,
                    "permission",
                )
            }
            _ => {}
        }
    }
    if error.kind() == std::io::ErrorKind::PermissionDenied {
        return ChatError::new(
            format!("{} may not write its chat folder.", crate::compat::NAME),
            403,
            "permission",
        );
    }
    ChatError::new(error.to_string(), 500, "write-failed")
}

/// `validChatId`: ASCII id with no traversal, reserved Windows device names,
/// and the store's own file names are rejected.
pub fn valid_chat_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 || !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    if !bytes[1..]
        .iter()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
    {
        return false;
    }
    let lower = id.to_ascii_lowercase();
    let first = lower.split('.').next().unwrap_or("");
    if matches!(
        first,
        "con" | "prn" | "aux" | "nul" | "index" | "import" | "conflicts"
    ) {
        return false;
    }
    for prefix in ["com", "lpt"] {
        if let Some(rest) = first.strip_prefix(prefix) {
            if rest.len() == 1 && rest.bytes().all(|byte| byte.is_ascii_digit()) {
                return false;
            }
        }
    }
    true
}

fn is_chat_temp_name(name: &str) -> bool {
    match name.rfind(".tmp-") {
        Some(index) => {
            let tail = &name[index + 5..];
            let mut parts = tail.split('-');
            let first = parts.next().unwrap_or("");
            let second = parts.next().unwrap_or("");
            !first.is_empty()
                && !second.is_empty()
                && parts.next().is_none()
                && first.bytes().all(|byte| byte.is_ascii_digit())
                && second.bytes().all(|byte| byte.is_ascii_digit())
        }
        None => false,
    }
}

fn chat_entry(id: &str, rev: u64, session: &Value, bytes: u64) -> ChatEntry {
    let string = |key: &str| session.get(key).and_then(Value::as_str).map(str::to_owned);
    let title = session
        .get("title")
        .and_then(Value::as_str)
        .map(|title| title.chars().take(200).collect::<String>())
        .unwrap_or_default();
    ChatEntry {
        id: id.to_owned(),
        rev,
        created_at: string("createdAt"),
        updated_at: string("updatedAt"),
        bytes,
        title,
    }
}

/// One chat in `GET /api/chats` (`entryOf`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct ChatEntry {
    pub id: String,
    pub rev: u64,
    pub created_at: Option<String>,
    pub updated_at: Option<String>,
    pub bytes: u64,
    pub title: String,
}

/// `GET /api/chats` response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct ChatList {
    pub v: u32,
    pub chats: Vec<ChatEntry>,
    pub damaged: Vec<String>,
    pub newer: Vec<String>,
}

impl Default for ChatList {
    fn default() -> Self {
        Self {
            v: CHAT_FORMAT,
            chats: Vec::new(),
            damaged: Vec::new(),
            newer: Vec::new(),
        }
    }
}

/// `PUT /api/chats/:id` response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ChatSaveResult {
    pub id: String,
    pub rev: u64,
    pub bytes: u64,
    pub conflict: bool,
}

/// `DELETE /api/chats/:id` response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ChatRemoveResult {
    pub id: String,
    pub removed: bool,
}

/// One refused session in `POST /api/chats/import`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ChatImportFailure {
    pub id: String,
    pub error: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// `POST /api/chats/import` response.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ChatImportResult {
    pub imported: Vec<String>,
    pub skipped: Vec<String>,
    pub failed: Vec<ChatImportFailure>,
}

fn js_string(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Number(number)) => number.to_string(),
        Some(Value::Bool(value)) => value.to_string(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn chat_rev(value: Option<&Value>) -> u64 {
    let parsed = match value {
        Some(Value::Number(number)) => number.as_f64(),
        Some(Value::String(text)) => text.trim().parse::<f64>().ok(),
        _ => None,
    };
    match parsed {
        Some(number) if number.is_finite() && number >= 1.0 => number as u64,
        _ => 1,
    }
}

/// In-memory handle for `<data>/chats`. Index and damaged/newer sets are
/// rebuilt from the chat files on open; index.json is a derived list.
#[derive(Debug, Clone)]
pub struct ChatStore {
    root: PathBuf,
    conflicts: PathBuf,
    index: BTreeMap<String, ChatEntry>,
    damaged: BTreeSet<String>,
    newer: BTreeSet<String>,
    index_dirty: bool,
}

impl ChatStore {
    /// Open or create `<directory>/chats` (private `0700` on Unix) and load
    /// the chat files. Temporary files left by an interrupted write are
    /// removed; unreadable chat files are listed in `damaged` and left alone;
    /// files with a format above [`CHAT_FORMAT`] are listed in `newer`.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, StoreError> {
        let root = directory.as_ref().join("chats");
        fs::create_dir_all(&root).map_err(|error| io_error(&root, error))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&root, fs::Permissions::from_mode(0o700));
        }
        let conflicts = root.join("conflicts");
        let mut store = Self {
            root,
            conflicts,
            index: BTreeMap::new(),
            damaged: BTreeSet::new(),
            newer: BTreeSet::new(),
            index_dirty: false,
        };
        store.load_sync();
        Ok(store)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn file_of(&self, id: &str) -> PathBuf {
        self.root.join(format!("{id}.json"))
    }

    fn load_sync(&mut self) {
        let names: Vec<String> = fs::read_dir(&self.root)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .map(|entry| entry.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        for name in &names {
            if is_chat_temp_name(name) {
                let _ = fs::remove_file(self.root.join(name));
            }
        }
        let mut ids: Vec<String> = names
            .iter()
            .filter(|name| {
                name.ends_with(".json") && name.as_str() != "index.json" && !name.contains(".tmp-")
            })
            .map(|name| name.trim_end_matches(".json").to_owned())
            .filter(|id| valid_chat_id(id))
            .collect();
        ids.sort();

        let mut saved: BTreeMap<String, ChatEntry> = BTreeMap::new();
        let index_path = self.root.join("index.json");
        let index_mtime = fs::metadata(&index_path)
            .and_then(|meta| meta.modified())
            .ok();
        if let Some(index) = fs::read_to_string(&index_path)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        {
            if index.get("v").and_then(Value::as_u64) == Some(u64::from(CHAT_FORMAT)) {
                if let Some(chats) = index.get("chats").and_then(Value::as_array) {
                    for chat in chats {
                        let Ok(entry) = serde_json::from_value::<ChatEntry>(chat.clone()) else {
                            continue;
                        };
                        if valid_chat_id(&entry.id) {
                            saved.insert(entry.id.clone(), entry);
                        }
                    }
                }
            }
        }

        for id in ids {
            let path = self.file_of(&id);
            if let (Some(known), Some(index_mtime)) = (saved.get(&id), index_mtime) {
                if let Ok(meta) = fs::metadata(&path) {
                    if meta
                        .modified()
                        .ok()
                        .map(|mtime| mtime < index_mtime)
                        .unwrap_or(false)
                        && meta.len() == known.bytes
                    {
                        self.index.insert(id, known.clone());
                        continue;
                    }
                }
            }
            let parsed = fs::read_to_string(&path)
                .ok()
                .and_then(|text| serde_json::from_str::<Value>(&text).ok());
            let Some(parsed) = parsed else {
                self.damaged.insert(id);
                continue;
            };
            if let Some(version) = parsed.get("v").and_then(Value::as_i64) {
                if version > i64::from(CHAT_FORMAT) {
                    self.newer.insert(id);
                    continue;
                }
            }
            let Some(session) = parsed.get("session").filter(|value| value.is_object()) else {
                self.damaged.insert(id);
                continue;
            };
            if parsed.get("v").and_then(Value::as_u64) != Some(u64::from(CHAT_FORMAT))
                || session.get("id").and_then(Value::as_str) != Some(id.as_str())
            {
                self.damaged.insert(id);
                continue;
            }
            let bytes = fs::metadata(&path).map(|meta| meta.len()).unwrap_or(0);
            let rev = chat_rev(parsed.get("rev"));
            self.index
                .insert(id.clone(), chat_entry(&id, rev, session, bytes));
        }
    }

    /// The chats, newest first by `createdAt` then id, plus damaged/newer ids.
    pub fn list(&self) -> ChatList {
        let mut chats: Vec<ChatEntry> = self.index.values().cloned().collect();
        chats.sort_by(|a, b| {
            let left = b.created_at.as_deref().unwrap_or("");
            let right = a.created_at.as_deref().unwrap_or("");
            left.cmp(right).then_with(|| a.id.cmp(&b.id))
        });
        ChatList {
            v: CHAT_FORMAT,
            chats,
            damaged: self.damaged.iter().cloned().collect(),
            newer: self.newer.iter().cloned().collect(),
        }
    }

    pub fn has(&self, id: &str) -> bool {
        self.index.contains_key(id)
    }

    pub fn rev(&self, id: &str) -> u64 {
        self.index.get(id).map(|entry| entry.rev).unwrap_or(0)
    }

    /// The stored file text (`{"v","rev","savedAt","session"}`) or `None`.
    pub fn read(&mut self, id: &str) -> Result<Option<String>, ChatError> {
        if !valid_chat_id(id) || !self.index.contains_key(id) {
            return Ok(None);
        }
        match fs::read_to_string(self.file_of(id)) {
            Ok(text) => Ok(Some(text)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                self.index.remove(id);
                Ok(None)
            }
            Err(error) => Err(chat_store_failure(&error)),
        }
    }

    fn write_atomic(&self, path: &Path, text: &str, sync: bool) -> Result<(), ChatError> {
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("chat");
        let temp = parent.join(format!(
            "{file_name}.tmp-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let write = || -> std::io::Result<()> {
            let mut options = OpenOptions::new();
            options.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            let mut file = options.open(&temp)?;
            file.write_all(text.as_bytes())?;
            if sync {
                file.sync_all()?;
            }
            Ok(())
        };
        if let Err(error) = write() {
            let _ = fs::remove_file(&temp);
            return Err(chat_store_failure(&error));
        }
        let mut last_error = None;
        for attempt in 0..6 {
            match fs::rename(&temp, path) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    let retryable = matches!(error.raw_os_error(), Some(1) | Some(16) | Some(13));
                    last_error = Some(error);
                    if !retryable || attempt >= 5 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(40 * (attempt as u64 + 1)));
                }
            }
        }
        let _ = fs::remove_file(&temp);
        Err(chat_store_failure(
            &last_error.unwrap_or_else(|| std::io::Error::other("rename failed")),
        ))
    }

    fn write_index_best_effort(&mut self) {
        self.index_dirty = false;
        let chats: Vec<ChatEntry> = self.index.values().cloned().collect();
        let value = json!({
            "v": CHAT_FORMAT,
            "savedAt": now_iso8601(),
            "chats": chats,
        });
        let text = serde_json::to_string(&value).unwrap_or_default();
        let path = self.root.join("index.json");
        if self.write_atomic(&path, &text, true).is_err() {
            self.index_dirty = true;
        }
    }

    fn keep_displaced(&self, id: &str, rev: u64) -> Result<(), ChatError> {
        fs::create_dir_all(&self.conflicts).map_err(|error| chat_store_failure(&error))?;
        let source = self.file_of(id);
        let target = self.conflicts.join(format!("{id}.rev{rev}.json"));
        fs::copy(&source, &target).map_err(|error| chat_store_failure(&error))?;
        let prefix = format!("{id}.rev");
        let mut names: Vec<(u64, String)> = fs::read_dir(&self.conflicts)
            .map_err(|error| chat_store_failure(&error))?
            .filter_map(Result::ok)
            .filter_map(|entry| {
                let name = entry.file_name().to_string_lossy().into_owned();
                let rest = name.strip_prefix(&prefix)?;
                let number = rest.strip_suffix(".json")?;
                if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
                    return None;
                }
                Some((number.parse::<u64>().ok()?, name))
            })
            .collect();
        names.sort();
        let keep_from = names.len().saturating_sub(KEEP_CHAT_CONFLICTS);
        for (_, name) in names.into_iter().take(keep_from) {
            let _ = fs::remove_file(self.conflicts.join(name));
        }
        Ok(())
    }

    /// Save one chat. `session_text` is the chat's JSON as received. With a
    /// `base_rev` older than the stored revision, the displaced version is
    /// copied to `conflicts/` before the new one is written. `durable = false`
    /// skips fsync and defers the index rewrite for an already indexed chat.
    pub fn save(
        &mut self,
        id: &str,
        session_text: &str,
        base_rev: Option<u64>,
        durable: bool,
    ) -> Result<ChatSaveResult, ChatError> {
        if !valid_chat_id(id) {
            return Err(ChatError::bad_id());
        }
        if self.newer.contains(id) {
            return Err(ChatError::newer_format());
        }
        let session: Value =
            serde_json::from_str(session_text).map_err(|_| ChatError::bad_json())?;
        if !session.is_object() || session.get("id").and_then(Value::as_str) != Some(id) {
            return Err(ChatError::new(
                "The chat does not match its id.",
                400,
                "bad-chat",
            ));
        }
        let body = session_text.trim();
        let current = self.index.get(id).cloned();
        let rev = current.as_ref().map(|entry| entry.rev).unwrap_or(0) + 1;
        let mut conflict = false;
        if let (Some(current), Some(base_rev)) = (&current, base_rev) {
            if base_rev != current.rev {
                conflict = true;
                self.keep_displaced(id, current.rev)?;
            }
        }
        let saved_at = serde_json::to_string(&now_iso8601()).unwrap_or_else(|_| "\"\"".into());
        let text = format!(
            "{{\"v\":{CHAT_FORMAT},\"rev\":{rev},\"savedAt\":{saved_at},\"session\":{body}}}"
        );
        self.write_atomic(&self.file_of(id), &text, durable)?;
        let bytes = text.len() as u64;
        self.index
            .insert(id.to_owned(), chat_entry(id, rev, &session, bytes));
        self.damaged.remove(id);
        if !durable && current.is_some() {
            self.index_dirty = true;
        } else {
            self.write_index_best_effort();
        }
        Ok(ChatSaveResult {
            id: id.to_owned(),
            rev,
            bytes,
            conflict,
        })
    }

    /// Delete a chat and its conflict copies. A missing chat is already gone.
    pub fn remove(&mut self, id: &str) -> Result<ChatRemoveResult, ChatError> {
        if !valid_chat_id(id) {
            return Err(ChatError::bad_id());
        }
        if self.newer.contains(id) {
            return Err(ChatError::newer_format());
        }
        match fs::remove_file(self.file_of(id)) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(chat_store_failure(&error)),
        }
        let prefix = format!("{id}.rev");
        if let Ok(entries) = fs::read_dir(&self.conflicts) {
            for entry in entries.filter_map(Result::ok) {
                let name = entry.file_name().to_string_lossy().into_owned();
                if let Some(rest) = name.strip_prefix(&prefix) {
                    if let Some(number) = rest.strip_suffix(".json") {
                        if !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()) {
                            let _ = fs::remove_file(entry.path());
                        }
                    }
                }
            }
        }
        let had = self.index.remove(id).is_some();
        self.damaged.remove(id);
        self.write_index_best_effort();
        Ok(ChatRemoveResult {
            id: id.to_owned(),
            removed: had,
        })
    }

    /// Import browser sessions one by one. Existing ids are skipped; the
    /// first disk-full failure stops the import.
    pub fn import_many(&mut self, sessions: &[Value]) -> ChatImportResult {
        let mut result = ChatImportResult::default();
        for session in sessions {
            let id_value = session.get("id");
            let id_text = js_string(id_value);
            let Some(id) = id_value
                .and_then(Value::as_str)
                .filter(|id| valid_chat_id(id))
            else {
                result.failed.push(ChatImportFailure {
                    id: id_text,
                    error: "not a chat id".into(),
                    code: None,
                });
                continue;
            };
            if self.index.contains_key(id) {
                result.skipped.push(id.to_owned());
                continue;
            }
            let text = serde_json::to_string(session).unwrap_or_else(|_| "null".into());
            match self.save(id, &text, None, true) {
                Ok(saved) => result.imported.push(saved.id),
                Err(error) => {
                    let disk_full = error.code == "disk-full";
                    result.failed.push(ChatImportFailure {
                        id: id.to_owned(),
                        error: error.message,
                        code: Some(error.code),
                    });
                    if disk_full {
                        break;
                    }
                }
            }
        }
        result
    }

    /// Persist a deferred index update (never throws; failure keeps it dirty).
    pub fn flush_index(&mut self) {
        if self.index_dirty {
            self.write_index_best_effort();
        }
    }
}

/// Parse the body of `POST /api/chats/import` (`{"sessions": [...]}`).
/// A non-array `sessions` field imports nothing, as in the baseline.
pub fn parse_chat_import_body(body: &str) -> Result<Vec<Value>, ChatError> {
    let value: Value = serde_json::from_str(body)
        .map_err(|_| ChatError::new("The request must be JSON.", 400, "bad-json"))?;
    Ok(value
        .get("sessions")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default())
}

// ---------------------------------------------------------------------------
// runtime-models.mjs: in-memory model instances and memory planning
// ---------------------------------------------------------------------------

/// One `{id, value}` expert parameter in a runtime config.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ExpertSetting {
    pub id: String,
    pub value: Value,
}

/// Optional `extra` part of a runtime config (`headroom` and unknown keys).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeExtra {
    pub headroom: Option<String>,
    #[serde(flatten)]
    pub other: BTreeMap<String, Value>,
}

/// Engine configuration attached to a runtime instance. `beginner` and
/// `expert` are optional so a request missing either is rejected with the
/// baseline "A validated engine configuration is required." message.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beginner: Option<BeginnerConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert: Option<Vec<ExpertSetting>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra: Option<RuntimeExtra>,
    #[serde(flatten)]
    pub other: BTreeMap<String, Value>,
}

/// One GPU as far as runtime planning needs it (`hardware.gpus[]`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeGpu {
    pub id: Option<String>,
    pub vendor: Option<String>,
    pub index: Option<u32>,
    pub name: Option<String>,
    pub vram_gb: f64,
    pub unified: bool,
}

/// `hardware.memory` as far as reservations need it.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeMemory {
    pub total_gb: f64,
}

/// The part of detected hardware the runtime planner reads.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeHardware {
    pub memory: RuntimeMemory,
    pub gpus: Vec<RuntimeGpu>,
}

fn runtime_device_id(gpu: &RuntimeGpu) -> String {
    gpu.id.clone().unwrap_or_else(|| {
        format!(
            "{}:{}",
            gpu.vendor.as_deref().unwrap_or(""),
            gpu.index.unwrap_or(0)
        )
    })
}

/// A library variant as far as runtime planning needs it (`models.library().variants[]`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeVariant {
    pub id: String,
    pub family: String,
    pub name: String,
    pub quant: String,
    pub label: Option<String>,
    pub disk_gb: f64,
    pub context_max: f64,
    pub kv_kb_per_token: Option<f64>,
    pub experts: f64,
    pub installed_at: Option<String>,
    pub state: Option<String>,
    #[serde(flatten)]
    pub other: BTreeMap<String, Value>,
}

/// One serving request counted against an instance (`serving.state().requests`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeRequest {
    pub instance_id: String,
    pub state: String,
}

/// A device share in a reservation (`{id, gb}`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeDeviceShare {
    pub id: String,
    pub gb: f64,
}

/// Placement of one model's weights + KV cache in RAM/VRAM.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeReservation {
    pub minimum_ram_gb: f64,
    pub pageable: bool,
    pub context: f64,
    pub ram_gb: f64,
    pub gpu_gb: f64,
    pub spill_gb: f64,
    pub reserve_gb: f64,
    pub total_gb: f64,
    pub devices: Vec<RuntimeDeviceShare>,
}

/// A GPU row of the host budget (`{id, name, usedGb, budgetGb}`).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeBudgetDevice {
    pub id: String,
    pub name: String,
    pub used_gb: f64,
    pub budget_gb: f64,
}

/// Host-wide memory budget across loaded instances.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeBudget {
    pub ram_gb: f64,
    pub budget_gb: f64,
    pub reserve_gb: f64,
    pub total_gb: f64,
    pub devices: Vec<RuntimeBudgetDevice>,
    pub fits: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeCapabilities {
    pub multiple_models: bool,
    pub device_assignment: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimePrompt {
    pub done: f64,
    pub total: f64,
    pub pct: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeContext {
    pub used_tokens: f64,
    pub max_tokens: f64,
    pub pct: f64,
}

/// A loaded model instance returned by `/api/runtime`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeModel {
    pub id: String,
    pub api_model_id: String,
    pub variant_id: String,
    pub family: String,
    pub name: String,
    pub quant: String,
    pub gpu_ids: Vec<String>,
    pub config: RuntimeConfig,
    pub memory: RuntimeReservation,
    pub loaded_at: String,
    pub status: String,
    pub phase: String,
    pub prompt: RuntimePrompt,
    pub output_tps: f64,
    pub prompt_tps: f64,
    pub context: RuntimeContext,
    pub active: u64,
    pub queued: u64,
}

impl RuntimeModel {
    fn with_activity(&self, requests: &[RuntimeRequest]) -> Self {
        let mut copy = self.clone();
        copy.active = requests
            .iter()
            .filter(|request| request.instance_id == self.id && request.state == "generating")
            .count() as u64;
        copy.queued = requests
            .iter()
            .filter(|request| request.instance_id == self.id && request.state == "queued")
            .count() as u64;
        copy
    }
}

/// `runtimeModels.state()` shape.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimeModelsState {
    pub revision: u64,
    pub mode: String,
    pub capabilities: RuntimeCapabilities,
    pub default_id: Option<String>,
    pub instances: Vec<RuntimeModel>,
    pub memory: RuntimeBudget,
}

/// Body of `POST /api/runtime/plan` and `/api/runtime/load`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RuntimePrepareRequest {
    pub variant_id: String,
    /// `None` means the request had no `gpuIds` array (rejected); `Some(vec![])` is CPU only.
    pub gpu_ids: Option<Vec<String>>,
    pub config: RuntimeConfig,
    pub execution_mode: Option<String>,
}

/// Validated preparation result (`prepare`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RuntimePrepared {
    pub variant_id: String,
    pub family: String,
    pub name: String,
    pub quant: String,
    pub gpu_ids: Vec<String>,
    pub config: RuntimeConfig,
    pub memory: RuntimeReservation,
}

/// `POST /api/runtime/plan` response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RuntimePlan {
    pub memory: RuntimeReservation,
    pub budget: RuntimeBudget,
    pub allowed: bool,
    pub already_loaded: bool,
    pub reloads: bool,
    pub execution_mode: String,
}

/// `POST /api/runtime/load` response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeLoadResponse {
    pub state: RuntimeModelsState,
    pub instance: RuntimeModel,
}

fn runtime_expert_value<'a>(expert: &'a [ExpertSetting], id: &str) -> Option<&'a Value> {
    expert
        .iter()
        .find(|setting| setting.id == id)
        .map(|setting| &setting.value)
}

fn runtime_expert_number(expert: &[ExpertSetting], id: &str) -> Option<f64> {
    match runtime_expert_value(expert, id)? {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse::<f64>().ok(),
        _ => None,
    }
}

fn parse_context_label(label: &str) -> Option<f64> {
    let text = label.trim_start();
    let digits: String = text.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<f64>().ok()
    }
}

fn execution_mode(mode: Option<&str>) -> Result<&str, StoreError> {
    let mode = mode.unwrap_or("single");
    if mode == "single" || mode == "multiple" {
        Ok(mode)
    } else {
        Err(validation("Choose single or multiple model execution."))
    }
}

/// Port of `modelReservation`.
fn model_reservation(
    model: &RuntimeVariant,
    config: &RuntimeConfig,
    hardware: &RuntimeHardware,
    gpu_ids: &[String],
    check_capacity: bool,
) -> Result<RuntimeReservation, StoreError> {
    let label = config
        .beginner
        .as_ref()
        .map(|beginner| {
            if beginner.context_length == "recommended" {
                "128k".to_owned()
            } else {
                beginner.context_length.clone()
            }
        })
        .unwrap_or_else(|| "128k".into());
    let context = parse_context_label(&label)
        .map(|units| units * 1024.0)
        .ok_or_else(|| validation("Choose a supported conversation context."))?;
    if !context.is_finite() || context < 1024.0 || (check_capacity && context > model.context_max) {
        return Err(validation("Choose a supported conversation context."));
    }
    let expert: &[ExpertSetting] = config.expert.as_deref().unwrap_or(&[]);
    let chosen: Vec<&RuntimeGpu> = hardware
        .gpus
        .iter()
        .filter(|gpu| gpu_ids.iter().any(|id| id == &runtime_device_id(gpu)))
        .collect();
    let reserve = if config
        .extra
        .as_ref()
        .and_then(|extra| extra.headroom.as_deref())
        == Some("full")
    {
        2.0_f64.max(hardware.memory.total_gb * 0.125)
    } else {
        4.0_f64.max(hardware.memory.total_gb * 0.25)
    };
    let kv_factor = match runtime_expert_value(expert, "ctx.kvMode").and_then(Value::as_str) {
        Some("FP16") => 2.0,
        Some("Q4_0") => 0.5,
        _ => 1.0,
    };
    let parallel = runtime_expert_number(expert, "server.parallel")
        .unwrap_or(1.0)
        .max(1.0);
    let cache =
        model.kv_kb_per_token.unwrap_or(24.0) * context / (1024.0 * 1024.0) * kv_factor * parallel;
    let fixed = cache + if model.experts > 0.0 { 2.5 } else { 1.2 };
    let weights = model.disk_gb;
    let dedicated: Vec<&RuntimeGpu> = chosen.iter().copied().filter(|gpu| !gpu.unified).collect();
    let gpu_budget: f64 = dedicated
        .iter()
        .map(|gpu| (gpu.vram_gb - 1.0).max(0.0))
        .sum();
    let gpu = (weights + fixed).min(gpu_budget);
    let ram_budget = (hardware.memory.total_gb - reserve).max(0.0);
    let ram = ram_budget.min((weights + fixed - gpu).max(0.0));
    let spill = (weights + fixed - gpu - ram).max(0.0);
    let mmap_off = runtime_expert_value(expert, "mem.mmap").and_then(Value::as_bool) == Some(false);
    let lock_on = runtime_expert_value(expert, "mem.lock").and_then(Value::as_bool) == Some(true);
    if check_capacity && (spill > weights || ((mmap_off || lock_on) && spill > 0.0)) {
        return Err(validation(
            "This setup cannot fit its context and runtime in available memory. Reduce context or use a smaller version.",
        ));
    }
    let share = if dedicated.is_empty() {
        0.0
    } else {
        gpu / dedicated.len() as f64
    };
    let devices = dedicated
        .iter()
        .map(|gpu| RuntimeDeviceShare {
            id: runtime_device_id(gpu),
            gb: share,
        })
        .collect();
    Ok(RuntimeReservation {
        minimum_ram_gb: (fixed - gpu).max(0.0),
        pageable: !mmap_off && !lock_on,
        context,
        ram_gb: ram,
        gpu_gb: gpu,
        spill_gb: spill,
        reserve_gb: reserve,
        total_gb: weights + fixed,
        devices,
    })
}

/// Port of `rebalanceReservations`: hand spare RAM in pageable instances
/// over to spill. Returns `None` when the pool cannot be made to fit.
fn rebalance_reservations(
    mut rows: Vec<RuntimeReservation>,
    hardware: &RuntimeHardware,
) -> Option<Vec<RuntimeReservation>> {
    let reserve = rows
        .iter()
        .map(|row| row.reserve_gb)
        .fold(0.0_f64, f64::max)
        .min(hardware.memory.total_gb)
        .max(0.0);
    let budget = (hardware.memory.total_gb - reserve).max(0.0);
    let excess = (rows.iter().map(|row| row.ram_gb).sum::<f64>() - budget).max(0.0);
    let spare: f64 = rows
        .iter()
        .filter(|row| row.pageable)
        .map(|row| (row.ram_gb - row.minimum_ram_gb).max(0.0))
        .sum();
    if excess > spare + 0.01 {
        return None;
    }
    for row in rows.iter_mut().filter(|row| row.pageable) {
        let reduction = if spare > 0.0 {
            excess * (row.ram_gb - row.minimum_ram_gb).max(0.0) / spare
        } else {
            0.0
        };
        row.ram_gb -= reduction;
        row.spill_gb += reduction;
    }
    Some(rows)
}

/// Port of `reservationBudget`.
fn reservation_budget(rows: &[RuntimeReservation], hardware: &RuntimeHardware) -> RuntimeBudget {
    let reserve_gb = rows
        .iter()
        .map(|row| row.reserve_gb)
        .fold(0.0_f64, f64::max)
        .min(hardware.memory.total_gb)
        .max(0.0);
    let ram_gb: f64 = rows.iter().map(|row| row.ram_gb).sum();
    let devices: Vec<RuntimeBudgetDevice> = hardware
        .gpus
        .iter()
        .filter(|gpu| !gpu.unified)
        .map(|gpu| {
            let id = runtime_device_id(gpu);
            let used_gb = rows
                .iter()
                .map(|row| {
                    row.devices
                        .iter()
                        .find(|share| share.id == id)
                        .map(|share| share.gb)
                        .unwrap_or(0.0)
                })
                .sum();
            RuntimeBudgetDevice {
                id,
                name: gpu.name.clone().unwrap_or_default(),
                used_gb,
                budget_gb: (gpu.vram_gb - 1.0).max(0.0),
            }
        })
        .collect();
    let fits = ram_gb <= hardware.memory.total_gb - reserve_gb + 0.01
        && devices
            .iter()
            .all(|device| device.used_gb <= device.budget_gb + 0.01);
    RuntimeBudget {
        ram_gb,
        budget_gb: (hardware.memory.total_gb - reserve_gb).max(0.0),
        reserve_gb,
        total_gb: hardware.memory.total_gb,
        devices,
        fits,
    }
}

/// In-memory runtime instance store (`createRuntimeModels`).
#[derive(Debug, Clone)]
pub struct RuntimeModels {
    hardware: RuntimeHardware,
    real: bool,
    records: Vec<RuntimeModel>,
    default_id: Option<String>,
    revision: u64,
}

impl RuntimeModels {
    pub fn new(hardware: RuntimeHardware, real: bool) -> Self {
        Self {
            hardware,
            real,
            records: Vec::new(),
            default_id: None,
            revision: 0,
        }
    }

    pub fn hardware(&self) -> &RuntimeHardware {
        &self.hardware
    }

    fn devices(&self, ids: &Option<Vec<String>>) -> Result<Vec<String>, StoreError> {
        let ids = ids
            .as_ref()
            .ok_or_else(|| validation("Choose detected GPUs, or CPU only."))?;
        let unique: BTreeSet<&String> = ids.iter().collect();
        if unique.len() != ids.len()
            || ids.iter().any(|id| {
                !self
                    .hardware
                    .gpus
                    .iter()
                    .any(|gpu| runtime_device_id(gpu) == *id)
            })
        {
            return Err(validation("Choose detected GPUs, or CPU only."));
        }
        Ok(self
            .hardware
            .gpus
            .iter()
            .filter(|gpu| ids.iter().any(|id| id == &runtime_device_id(gpu)))
            .map(runtime_device_id)
            .collect())
    }

    /// Port of `prepare`.
    pub fn prepare(
        &self,
        body: &RuntimePrepareRequest,
        library: &[RuntimeVariant],
    ) -> Result<RuntimePrepared, StoreError> {
        let model = library
            .iter()
            .find(|variant| variant.id == body.variant_id)
            .ok_or_else(|| validation("This model version is unavailable."))?;
        let gpu_ids = self.devices(&body.gpu_ids)?;
        let mut config = body.config.clone();
        let beginner = config
            .beginner
            .clone()
            .ok_or_else(|| validation("A validated engine configuration is required."))?;
        let mut expert = config
            .expert
            .clone()
            .ok_or_else(|| validation("A validated engine configuration is required."))?;
        config.beginner = Some(beginner);
        if gpu_ids.is_empty() {
            if let Some(layers) = expert.iter_mut().find(|setting| setting.id == "gpu.layers") {
                layers.value = json!("CPU only");
            } else {
                expert.push(ExpertSetting {
                    id: "gpu.layers".into(),
                    value: json!("CPU only"),
                });
            }
        } else if runtime_expert_value(&expert, "gpu.layers").and_then(Value::as_str)
            == Some("CPU only")
        {
            return Err(validation(
                "Choose CPU only as the execution device, or enable GPU layers.",
            ));
        }
        if !self.real && !gpu_ids.is_empty() {
            let layers = runtime_expert_value(&expert, "gpu.layers").and_then(Value::as_str);
            if !matches!(layers, None | Some("Automatic") | Some("All layers")) {
                return Err(validation(
                    "Partial GPU layer placement needs a verified allocation plan. Choose Automatic, All layers, or CPU only.",
                ));
            }
        }
        config.expert = Some(expert);
        let memory = model_reservation(model, &config, &self.hardware, &gpu_ids, !self.real)?;
        Ok(RuntimePrepared {
            variant_id: model.id.clone(),
            family: model.family.clone(),
            name: model.name.clone(),
            quant: model.quant.clone(),
            gpu_ids,
            config,
            memory,
        })
    }

    fn matching_index(&self, prepared: &RuntimePrepared) -> Option<usize> {
        self.records.iter().position(|record| {
            record.variant_id == prepared.variant_id && record.gpu_ids == prepared.gpu_ids
        })
    }

    fn state(&self, requests: &[RuntimeRequest]) -> RuntimeModelsState {
        let instances: Vec<RuntimeModel> = self
            .records
            .iter()
            .map(|record| record.with_activity(requests))
            .collect();
        let memory = reservation_budget(
            &self
                .records
                .iter()
                .map(|record| record.memory.clone())
                .collect::<Vec<_>>(),
            &self.hardware,
        );
        RuntimeModelsState {
            revision: self.revision,
            mode: if self.real { "real" } else { "simulated" }.into(),
            capabilities: RuntimeCapabilities {
                multiple_models: !self.real,
                device_assignment: !self.real,
            },
            default_id: self.default_id.clone(),
            instances,
            memory,
        }
    }

    /// `runtimeModels.state()` with activity from `requests`.
    pub fn state_with_requests(&self, requests: &[RuntimeRequest]) -> RuntimeModelsState {
        self.state(requests)
    }

    /// Port of `plan`.
    pub fn plan(
        &self,
        body: &RuntimePrepareRequest,
        library: &[RuntimeVariant],
    ) -> Result<RuntimePlan, StoreError> {
        let mode = execution_mode(body.execution_mode.as_deref())?.to_owned();
        let prepared = self.prepare(body, library)?;
        let matching = self.matching_index(&prepared);
        let identical = matching
            .map(|index| self.records[index].config == prepared.config)
            .unwrap_or(false);
        let mut rows: Vec<RuntimeReservation> = if mode == "multiple" {
            self.records
                .iter()
                .enumerate()
                .filter(|(index, _)| Some(*index) != matching)
                .map(|(_, record)| record.memory.clone())
                .collect()
        } else {
            Vec::new()
        };
        rows.push(prepared.memory.clone());
        let planned = rebalance_reservations(rows.clone(), &self.hardware);
        let budget = reservation_budget(planned.as_deref().unwrap_or(&rows), &self.hardware);
        let allowed = planned.is_some() && budget.fits;
        let memory = planned
            .as_ref()
            .and_then(|rows| rows.last())
            .cloned()
            .unwrap_or_else(|| prepared.memory.clone());
        Ok(RuntimePlan {
            memory,
            budget,
            allowed,
            already_loaded: identical,
            reloads: matching.is_some(),
            execution_mode: mode,
        })
    }

    fn add_instance(&mut self, prepared: RuntimePrepared, api_model_id: String) -> RuntimeModel {
        let id = new_id("runtime");
        let context = prepared.memory.context;
        let record = RuntimeModel {
            id,
            api_model_id,
            variant_id: prepared.variant_id,
            family: prepared.family,
            name: prepared.name,
            quant: prepared.quant,
            gpu_ids: prepared.gpu_ids,
            config: prepared.config,
            memory: prepared.memory,
            loaded_at: now_iso8601(),
            status: "ready".into(),
            phase: "idle".into(),
            prompt: RuntimePrompt::default(),
            output_tps: 0.0,
            prompt_tps: 0.0,
            context: RuntimeContext {
                used_tokens: 0.0,
                max_tokens: context,
                pct: 0.0,
            },
            active: 0,
            queued: 0,
        };
        self.records.push(record.clone());
        record
    }

    /// Port of `load`.
    pub fn load(
        &mut self,
        body: &RuntimePrepareRequest,
        library: &[RuntimeVariant],
        requests: &[RuntimeRequest],
    ) -> Result<RuntimeLoadResponse, StoreError> {
        if self.real {
            return Err(validation(
                "Multiple native engines and GPU assignment are not supported by this host yet.",
            ));
        }
        let mode = execution_mode(body.execution_mode.as_deref())?;
        let prepared = self.prepare(body, library)?;
        let model = library
            .iter()
            .find(|variant| variant.id == prepared.variant_id)
            .ok_or_else(|| validation("This model version is unavailable."))?;
        if model.installed_at.is_none()
            && !matches!(model.state.as_deref(), Some("loaded") | Some("installed"))
        {
            return Err(validation("Download this model version before loading."));
        }
        let matching = self.matching_index(&prepared);
        let matching_id = matching.map(|index| self.records[index].id.clone());
        let identical = matching
            .map(|index| self.records[index].config == prepared.config)
            .unwrap_or(false);
        if identical && (mode == "multiple" || self.records.len() == 1) {
            let index = matching.expect("identical implies matching");
            let instance = self.records[index].with_activity(requests);
            return Ok(RuntimeLoadResponse {
                state: self.state(requests),
                instance,
            });
        }
        let affected: Vec<String> = if mode == "single" {
            self.records
                .iter()
                .map(|record| record.id.clone())
                .collect()
        } else {
            matching_id.iter().cloned().collect()
        };
        let busy = affected.iter().any(|id| {
            requests.iter().any(|request| {
                &request.instance_id == id
                    && (request.state == "queued" || request.state == "generating")
            })
        });
        if busy {
            return Err(validation(if mode == "single" {
                "Finish or cancel model requests before switching models."
            } else {
                "Finish or cancel this model’s requests before reloading it."
            }));
        }
        if mode == "multiple" && matching.is_none() && self.records.len() >= 8 {
            return Err(validation(
                "Unload a model before adding another. This preview supports eight instances.",
            ));
        }
        let mut rows: Vec<RuntimeReservation> = if mode == "multiple" {
            self.records
                .iter()
                .filter(|record| Some(&record.id) != matching_id.as_ref())
                .map(|record| record.memory.clone())
                .collect()
        } else {
            Vec::new()
        };
        rows.push(prepared.memory.clone());
        let Some(planned) = rebalance_reservations(rows.clone(), &self.hardware) else {
            return Err(validation(if mode == "single" {
                "This model cannot fit its context and runtime in available memory. Reduce context or use a smaller version."
            } else {
                "Other loaded models have reserved this memory. Unload one, choose another GPU, or reduce context."
            }));
        };
        let budget = reservation_budget(&planned, &self.hardware);
        if !budget.fits {
            return Err(validation(if mode == "single" {
                "This model cannot fit its context and runtime in available memory. Reduce context or use a smaller version."
            } else {
                "Other loaded models have reserved this memory. Unload one, choose another GPU, or reduce context."
            }));
        }
        // Validation and memory checks precede the switch; failed loads keep
        // the current model.
        if mode == "single" {
            if let Some(keep) = &matching_id {
                self.records.retain(|record| &record.id == keep);
            } else {
                self.records.clear();
            }
        }
        let mut api_model_id = matching_id
            .as_ref()
            .and_then(|id| self.records.iter().find(|record| &record.id == id))
            .map(|record| record.api_model_id.clone())
            .unwrap_or_else(|| prepared.variant_id.clone());
        let mut suffix = 1_u32;
        while matching_id.is_none()
            && self
                .records
                .iter()
                .any(|record| record.api_model_id == api_model_id)
        {
            suffix += 1;
            api_model_id = format!("{}--{suffix}", prepared.variant_id);
        }
        let sibling_ids: Vec<String> = if mode == "multiple" {
            self.records
                .iter()
                .filter(|record| Some(&record.id) != matching_id.as_ref())
                .map(|record| record.id.clone())
                .collect()
        } else {
            Vec::new()
        };
        for (id, memory) in sibling_ids.iter().zip(planned.iter()) {
            if let Some(record) = self.records.iter_mut().find(|record| &record.id == id) {
                record.memory = memory.clone();
            }
        }
        let mut prepared = prepared;
        prepared.memory = planned
            .last()
            .cloned()
            .unwrap_or_else(|| prepared.memory.clone());
        let loaded_at = now_iso8601();
        let instance = if let Some(id) = &matching_id {
            let record = self
                .records
                .iter_mut()
                .find(|record| &record.id == id)
                .expect("matching record remains");
            record.variant_id = prepared.variant_id;
            record.family = prepared.family;
            record.name = prepared.name;
            record.quant = prepared.quant;
            record.gpu_ids = prepared.gpu_ids;
            record.config = prepared.config;
            record.loaded_at = loaded_at;
            record.phase = "idle".into();
            record.prompt = RuntimePrompt::default();
            record.output_tps = 0.0;
            record.prompt_tps = 0.0;
            record.context = RuntimeContext {
                used_tokens: 0.0,
                max_tokens: prepared.memory.context,
                pct: 0.0,
            };
            record.memory = prepared.memory;
            record.clone()
        } else {
            self.add_instance(prepared, api_model_id)
        };
        if mode == "single" {
            self.default_id = Some(instance.id.clone());
        }
        self.revision += 1;
        let instance = instance.with_activity(requests);
        Ok(RuntimeLoadResponse {
            state: self.state(requests),
            instance,
        })
    }

    fn adopt_gpu_ids(&self, config: &RuntimeConfig, real_only_cpu: bool) -> Vec<String> {
        let cpu_only = config
            .expert
            .as_deref()
            .and_then(|expert| runtime_expert_value(expert, "gpu.layers"))
            .and_then(Value::as_str)
            == Some("CPU only");
        if cpu_only && (!real_only_cpu || self.real) {
            Vec::new()
        } else {
            self.hardware.gpus.iter().map(runtime_device_id).collect()
        }
    }

    /// Port of `adopt`: make `variant_id` the remembered runtime instance
    /// (used when the library's `loaded` value changes, e.g. after a demo
    /// load). Invalid legacy configs never fabricate a ready instance.
    pub fn adopt(
        &mut self,
        variant_id: Option<&str>,
        config: &RuntimeConfig,
        library: &[RuntimeVariant],
    ) {
        let Some(variant_id) = variant_id else {
            if self.real {
                self.records.clear();
                self.default_id = None;
            }
            return;
        };
        if self.real {
            self.records
                .retain(|record| record.variant_id == variant_id);
        }
        if let Some(index) = self
            .records
            .iter()
            .position(|record| record.variant_id == variant_id)
        {
            if self.real {
                let gpu_ids = self.adopt_gpu_ids(config, false);
                let body = RuntimePrepareRequest {
                    variant_id: variant_id.to_owned(),
                    gpu_ids: Some(gpu_ids),
                    config: config.clone(),
                    execution_mode: None,
                };
                if let Ok(prepared) = self.prepare(&body, library) {
                    let record = &mut self.records[index];
                    record.family = prepared.family;
                    record.name = prepared.name;
                    record.quant = prepared.quant;
                    record.gpu_ids = prepared.gpu_ids;
                    record.config = prepared.config;
                    record.memory = prepared.memory.clone();
                    record.context.max_tokens = prepared.memory.context;
                }
            }
            self.default_id = Some(self.records[index].id.clone());
            return;
        }
        let Some(model) = library.iter().find(|variant| variant.id == variant_id) else {
            return;
        };
        let gpu_ids = self.adopt_gpu_ids(config, true);
        let body = RuntimePrepareRequest {
            variant_id: model.id.clone(),
            gpu_ids: Some(gpu_ids),
            config: config.clone(),
            execution_mode: None,
        };
        if let Ok(prepared) = self.prepare(&body, library) {
            let record = self.add_instance(prepared, model.id.clone());
            self.default_id = Some(record.id);
        }
    }

    /// Port of `unload`.
    pub fn unload(
        &mut self,
        id: &str,
        requests: &[RuntimeRequest],
    ) -> Result<RuntimeModelsState, StoreError> {
        if !self.records.iter().any(|record| record.id == id) {
            return Err(validation("This model is no longer loaded."));
        }
        let busy = requests.iter().any(|request| {
            request.instance_id == id
                && (request.state == "generating" || request.state == "queued")
        });
        if busy {
            return Err(validation(
                "Finish or cancel this model’s requests before unloading it.",
            ));
        }
        self.records.retain(|record| record.id != id);
        if self.default_id.as_deref() == Some(id) {
            self.default_id = self.records.first().map(|record| record.id.clone());
        }
        self.revision += 1;
        Ok(self.state(requests))
    }

    /// Port of `setDefault`.
    pub fn set_default(
        &mut self,
        id: &str,
        requests: &[RuntimeRequest],
    ) -> Result<RuntimeModelsState, StoreError> {
        if !self.records.iter().any(|record| record.id == id) {
            return Err(validation("This model is no longer loaded."));
        }
        self.default_id = Some(id.to_owned());
        self.revision += 1;
        Ok(self.state(requests))
    }

    /// Port of `resolve`: find the loaded instance for `/v1` requests.
    pub fn resolve<'a>(
        &'a self,
        model_id: Option<&str>,
        chat_default: bool,
    ) -> Result<&'a RuntimeModel, StoreError> {
        if let Some(model_id) = model_id {
            return self
                .records
                .iter()
                .find(|record| record.api_model_id == model_id)
                .ok_or_else(|| {
                    validation("That model ID is not loaded. Choose one from /v1/models.")
                });
        }
        if self.records.is_empty() {
            return Err(validation("No model is loaded."));
        }
        if !chat_default && self.records.len() > 1 {
            return Err(validation(
                "Choose a model ID in your request when multiple models are loaded.",
            ));
        }
        self.default_id
            .as_ref()
            .and_then(|id| self.records.iter().find(|record| &record.id == id))
            .ok_or_else(|| validation("No model is loaded."))
    }

    /// Port of `libraryState`: mark variants with loaded instances and use
    /// the default instance's variant for `loaded`.
    pub fn library_state(&self, library: &ModelCatalog) -> ModelCatalog {
        let ids: BTreeSet<&str> = self
            .records
            .iter()
            .map(|record| record.variant_id.as_str())
            .collect();
        let mut out = library.clone();
        out.loaded = self
            .default_id
            .as_ref()
            .and_then(|id| self.records.iter().find(|record| &record.id == id))
            .map(|record| record.variant_id.clone())
            .or(out.loaded);
        for variant in &mut out.variants {
            if ids.contains(variant.id.as_str()) {
                variant.state = "loaded".into();
            }
        }
        out
    }

    pub fn has_variant(&self, variant_id: &str) -> bool {
        self.records
            .iter()
            .any(|record| record.variant_id == variant_id)
    }
}

// ---------------------------------------------------------------------------
// image-models.json: optional diffusion model selection (offline slice)
// ---------------------------------------------------------------------------

/// One entry of the bundled `image-catalog.json` at baseline `4f07a6b18`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ImageCatalogVariant {
    pub id: String,
    pub label: String,
    pub quant: String,
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
}

/// The compiled-in baseline image catalog.
pub fn image_catalog() -> Vec<ImageCatalogVariant> {
    [
        (
            "q4",
            "Q4",
            "Q4_K_M",
            "qwen-image-2.1-turbo-Q4_K_M.gguf",
            4_199_565_120_u64,
            "8940e8b522af886e0c0f5afddf720e82dd223cb9a43580b5f61c4d740452ac20",
        ),
        (
            "q5",
            "Q5",
            "Q5_K_M",
            "qwen-image-2.1-turbo-Q5_K_M.gguf",
            5_390_223_168_u64,
            "37c51ff446f4db2e131a9d12c003f0c0e824c8b8ba4dcd8c6cd5753f13457f5f",
        ),
        (
            "q6",
            "Q6",
            "Q6_K",
            "qwen-image-2.1-turbo-Q6_K.gguf",
            6_271_551_296_u64,
            "f4560fb47ad863ffed7e32737d3c42988c44bd0c459606777d7ffe2e895d0a70",
        ),
        (
            "q8",
            "Q8",
            "Q8_0",
            "qwen-image-2.1-turbo-Q8_0.gguf",
            7_640_860_480_u64,
            "399d2ddc3636f36456e2f5bfa57187da4e38721bc046430317f42a9eab5b1712",
        ),
    ]
    .into_iter()
    .map(
        |(id, label, quant, file, bytes, sha256)| ImageCatalogVariant {
            id: id.into(),
            label: label.into(),
            quant: quant.into(),
            file: file.into(),
            bytes,
            sha256: sha256.into(),
        },
    )
    .collect()
}

/// One variant row of `GET /api/image-models`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct ImageModelVariant {
    pub id: String,
    pub label: String,
    pub quant: String,
    pub file: String,
    pub bytes: u64,
    pub sha256: String,
    pub download_gb: f64,
    pub download_url: String,
    pub state: String,
    pub progress: Option<Value>,
    pub error: Option<String>,
}

/// `GET /api/image-models`, and the `PATCH`/`apply` responses.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ImageModelLibrary {
    pub mode: String,
    pub family: String,
    pub source_url: String,
    pub revision: String,
    pub selected: String,
    pub applied: String,
    pub generation_available: bool,
    pub variants: Vec<ImageModelVariant>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
struct ImageSaved {
    schema: u32,
    selected: String,
    applied: String,
    installed: BTreeMap<String, Value>,
    installed_by_directory: BTreeMap<String, BTreeMap<String, Value>>,
}

impl Default for ImageSaved {
    fn default() -> Self {
        Self {
            schema: 2,
            selected: "off".into(),
            applied: "off".into(),
            installed: BTreeMap::new(),
            installed_by_directory: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct ImageSavedRaw {
    selected: Option<String>,
    applied: Option<String>,
    installed: Option<BTreeMap<String, Value>>,
    installed_by_directory: Option<BTreeMap<String, BTreeMap<String, Value>>>,
}

const IMAGE_CATALOG_FAMILY: &str = "Qwen-Image-2.1-Turbo";
const IMAGE_CATALOG_REPO: &str = "unsloth/Qwen-Image-2.1-Turbo-GGUF";
const IMAGE_CATALOG_REVISION: &str = "5d1f9f759ea877ae556cda88dbec958b62ad3809";

/// In-memory handle for `image-models.json` (selection and apply only; the
/// download pipeline and `rescan` stay outside this offline slice).
#[derive(Debug, Clone)]
pub struct ImageModelStore {
    path: PathBuf,
    directory: PathBuf,
    real: bool,
    saved: ImageSaved,
    catalog: Vec<ImageCatalogVariant>,
}

impl ImageModelStore {
    /// Open `<data_dir>/image-models.json` for the given models folder.
    /// Unknown/removed selections become `off`; the legacy top-level
    /// `installed` object moves under `installedByDirectory[modelsDir]`.
    pub fn open(
        data_dir: impl AsRef<Path>,
        models_dir: impl AsRef<Path>,
        real: bool,
    ) -> Result<Self, StoreError> {
        let data_dir = data_dir.as_ref();
        fs::create_dir_all(data_dir).map_err(|error| io_error(data_dir, error))?;
        let path = data_dir.join("image-models.json");
        let catalog = image_catalog();
        let choices: BTreeSet<&str> = std::iter::once("off")
            .chain(catalog.iter().map(|variant| variant.id.as_str()))
            .collect();
        let directory = models_dir.as_ref().to_path_buf();
        let mut saved = match fs::read_to_string(&path) {
            Ok(text) => match serde_json::from_str::<ImageSavedRaw>(&text) {
                Ok(previous) => {
                    let selected = previous
                        .selected
                        .filter(|id| choices.contains(id.as_str()))
                        .unwrap_or_else(|| "off".into());
                    let applied = previous
                        .applied
                        .filter(|id| choices.contains(id.as_str()))
                        .unwrap_or_else(|| "off".into());
                    let installed_by_directory =
                        previous.installed_by_directory.unwrap_or_else(|| {
                            let mut map = BTreeMap::new();
                            map.insert(
                                directory.to_string_lossy().into_owned(),
                                previous.installed.unwrap_or_default(),
                            );
                            map
                        });
                    ImageSaved {
                        schema: 2,
                        selected,
                        applied,
                        installed: BTreeMap::new(),
                        installed_by_directory,
                    }
                }
                Err(_) => ImageSaved::default(),
            },
            Err(_) => ImageSaved::default(),
        };
        let mut store = Self {
            path,
            directory,
            real,
            saved: ImageSaved {
                schema: 2,
                selected: saved.selected,
                applied: saved.applied,
                installed: std::mem::take(&mut saved.installed),
                installed_by_directory: std::mem::take(&mut saved.installed_by_directory),
            },
            catalog,
        };
        // A demo's applied state cannot carry over to the real engine, and an
        // applied model whose file is gone falls back to off.
        if store.real
            || !store.catalog.iter().any(|variant| {
                variant.id == store.saved.applied && store.variant_installed(variant)
            })
        {
            store.saved.applied = "off".into();
        }
        Ok(store)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn directory_key(&self) -> String {
        self.directory.to_string_lossy().into_owned()
    }

    fn real_file_matches(&self, variant: &ImageCatalogVariant) -> bool {
        let candidates = [
            self.directory
                .join("image")
                .join(&variant.id)
                .join(&variant.file),
            self.directory.join(&variant.file),
        ];
        candidates.iter().any(|path| {
            let Ok(meta) = fs::metadata(path) else {
                return false;
            };
            if !meta.is_file() || meta.len() != variant.bytes {
                return false;
            }
            use std::io::Read;
            let mut magic = [0u8; 4];
            match fs::File::open(path).and_then(|mut file| file.read_exact(&mut magic)) {
                Ok(()) => &magic == b"GGUF",
                Err(_) => false,
            }
        })
    }

    fn variant_installed(&self, variant: &ImageCatalogVariant) -> bool {
        let key = self.directory_key();
        let Some(entry) = self
            .saved
            .installed_by_directory
            .get(&key)
            .and_then(|entries| entries.get(&variant.id))
        else {
            return false;
        };
        let simulated = entry.get("simulated").and_then(Value::as_bool);
        if !self.real {
            return simulated == Some(true);
        }
        simulated == Some(false)
            && entry.get("sha256").and_then(Value::as_str) == Some(variant.sha256.as_str())
            && self.real_file_matches(variant)
    }

    fn persist(&mut self) -> Result<(), StoreError> {
        let value = serde_json::to_value(&self.saved)?;
        atomic_write_json(&self.path, &value)
    }

    /// Port of `library()`.
    pub fn library(&self) -> ImageModelLibrary {
        let endpoint = std::env::var("HF_ENDPOINT")
            .ok()
            .map(|value| value.trim().trim_end_matches('/').to_owned())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| "https://huggingface.co".into());
        let variants = self
            .catalog
            .iter()
            .map(|variant| {
                let installed = self.variant_installed(variant);
                ImageModelVariant {
                    id: variant.id.clone(),
                    label: variant.label.clone(),
                    quant: variant.quant.clone(),
                    file: variant.file.clone(),
                    bytes: variant.bytes,
                    sha256: variant.sha256.clone(),
                    download_gb: variant.bytes as f64 / 1e9,
                    download_url: format!(
                        "{endpoint}/{IMAGE_CATALOG_REPO}/resolve/{IMAGE_CATALOG_REVISION}/{}",
                        variant.file
                    ),
                    state: if installed { "installed" } else { "available" }.into(),
                    progress: None,
                    error: None,
                }
            })
            .collect();
        ImageModelLibrary {
            mode: if self.real { "real" } else { "simulated" }.into(),
            family: IMAGE_CATALOG_FAMILY.into(),
            source_url: format!("https://huggingface.co/{IMAGE_CATALOG_REPO}"),
            revision: IMAGE_CATALOG_REVISION.into(),
            selected: self.saved.selected.clone(),
            applied: self.saved.applied.clone(),
            generation_available: !self.real,
            variants,
        }
    }

    /// Port of `select` (`PATCH /api/image-models`). Persists the choice and
    /// returns the library; invalid choices do not touch the file.
    pub fn select(&mut self, id: &str) -> Result<ImageModelLibrary, StoreError> {
        let valid = id == "off" || self.catalog.iter().any(|variant| variant.id == id);
        if !valid {
            return Err(validation("Choose Off, Q4, Q5, Q6 or Q8."));
        }
        let previous = self.saved.selected.clone();
        self.saved.selected = id.to_owned();
        if let Err(error) = self.persist() {
            self.saved.selected = previous;
            return Err(error);
        }
        Ok(self.library())
    }

    /// Port of `apply` (`POST /api/image-models/apply`). "Off" always applies;
    /// otherwise the selected variant must be installed and the host must be
    /// in simulated (demo) mode.
    pub fn apply(&mut self) -> Result<ImageModelLibrary, StoreError> {
        let id = self.saved.selected.clone();
        if id != "off" {
            let variant = self
                .catalog
                .iter()
                .find(|variant| variant.id == id)
                .ok_or_else(|| validation("Choose Off, Q4, Q5, Q6 or Q8."))?;
            if !self.variant_installed(variant) {
                return Err(validation(
                    "Download the selected image model version first.",
                ));
            }
            if self.real {
                return Err(validation(
                    "Image generation requires a compatible image engine, text encoder and VAE.",
                ));
            }
        }
        let previous = self.saved.applied.clone();
        self.saved.applied = id;
        if let Err(error) = self.persist() {
            self.saved.applied = previous;
            return Err(error);
        }
        Ok(self.library())
    }

    /// Offline port of the simulated `install`: mark a catalog variant as
    /// installed in the current models directory without downloading or
    /// touching model weights. Real-mode downloads stay outside this slice.
    pub fn install(&mut self, id: &str) -> Result<ImageModelLibrary, StoreError> {
        let variant = self
            .catalog
            .iter()
            .find(|variant| variant.id == id)
            .cloned()
            .ok_or_else(|| validation("Choose an image version to download."))?;
        if self.variant_installed(&variant) {
            return Ok(self.library());
        }
        if self.real {
            return Err(validation(
                "Image downloads are not available in this offline host.",
            ));
        }
        let key = self.directory_key();
        let previous = self.saved.installed_by_directory.get(&key).cloned();
        let entry = json!({
            "simulated": true,
            "sha256": variant.sha256,
            "installedAt": now_iso8601(),
        });
        self.saved
            .installed_by_directory
            .entry(key.clone())
            .or_default()
            .insert(id.to_owned(), entry);
        if let Err(error) = self.persist() {
            match previous {
                Some(entries) => {
                    self.saved.installed_by_directory.insert(key, entries);
                }
                None => {
                    self.saved.installed_by_directory.remove(&key);
                }
            }
            return Err(error);
        }
        Ok(self.library())
    }

    /// Re-check which image variants are installed in the current models
    /// directory. Real mode keeps only entries whose file still exists with
    /// the right size/GGUF magic and recorded sha256; simulated mode keeps its
    /// simulated entries. An applied variant that is no longer installed
    /// falls back to `off`.
    pub fn rescan(&mut self) -> Result<ImageModelLibrary, StoreError> {
        if self.real {
            let key = self.directory_key();
            let current = self
                .saved
                .installed_by_directory
                .get(&key)
                .cloned()
                .unwrap_or_default();
            let mut next = std::collections::BTreeMap::new();
            for variant in &self.catalog {
                let Some(entry) = current.get(&variant.id) else {
                    continue;
                };
                let installed = entry.get("simulated").and_then(Value::as_bool) == Some(false)
                    && entry.get("sha256").and_then(Value::as_str) == Some(variant.sha256.as_str())
                    && self.real_file_matches(variant);
                if installed {
                    next.insert(variant.id.clone(), entry.clone());
                }
            }
            self.saved.installed_by_directory.insert(key, next);
        }
        if self.saved.applied != "off" {
            let still_installed = self
                .catalog
                .iter()
                .find(|variant| variant.id == self.saved.applied)
                .map(|variant| self.variant_installed(variant))
                .unwrap_or(false);
            if !still_installed {
                self.saved.applied = "off".into();
            }
        }
        self.persist()?;
        Ok(self.library())
    }

    /// Port of `cancel` for the simulated host: there is no download job, so
    /// a valid variant id simply returns the current library.
    pub fn cancel(&self, id: &str) -> Result<ImageModelLibrary, StoreError> {
        if !self.catalog.iter().any(|variant| variant.id == id) {
            return Err(validation("Choose an image version to download."));
        }
        Ok(self.library())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64 as TestCounter;

    static TEMP_ID: TestCounter = TestCounter::new(0);
    const FIXED_TIME: &str = "2026-12-21T00:00:00.000Z";

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "bitinf-host-store-{name}-{}-{}",
                std::process::id(),
                TEMP_ID.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn draft(provider: &str, api_key: &str, models: Value) -> ModelConnectionDraft {
        ModelConnectionDraft::from_value(&json!({
            "kind": "provider",
            "provider": provider,
            "apiKey": api_key,
            "models": models,
        }))
    }

    fn local_record(id: &str, path: &str) -> Value {
        json!({
            "id": id,
            "name": "Local",
            "local": { "path": path, "files": [{ "path": path, "bytes": 4 }] }
        })
    }

    // --- state.json --------------------------------------------------------

    #[test]
    fn missing_state_loads_baseline_defaults_and_saves_atomically() {
        let dir = TempDir::new("state-defaults");
        let store = HostStateStore::open(dir.join(STATE_FILE)).unwrap();
        let state = store.state();
        assert_eq!(state.version, 1);
        assert_eq!(state.setup, SetupState::default());
        assert_eq!(state.beginner, BeginnerConfig::default());
        assert!(!state.serving.other_devices);
        assert_eq!(state.serving.api_key, None);
        assert_eq!(state.agent_chat, AgentChatSettings::default());

        store.save().unwrap();
        let text = fs::read_to_string(store.path()).unwrap();
        let value: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["version"], 1);
        assert_eq!(value["setup"]["flowVersion"], 2);
        assert_eq!(value["beginner"]["contextLength"], "recommended");
        assert_eq!(value["agentChat"], json!({}));
        // Pretty JSON, and no temporary file left behind.
        assert!(text.contains("\n  \"setup\""));
        let leftovers: Vec<_> = fs::read_dir(&dir.path)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty());
    }

    #[test]
    fn setup_v1_steps_migrate_to_flow_v2_on_read() {
        let dir = TempDir::new("setup-migration");
        let path = dir.join(STATE_FILE);
        fs::write(
            &path,
            r#"{"version":1,"setup":{"complete":true,"flowVersion":1,"step":4,"history":[{"step":1}]}}"#,
        )
        .unwrap();
        let state = HostStateStore::read_strict(&path).unwrap();
        assert_eq!(state.setup.flow_version, 2);
        assert_eq!(state.setup.step, 3);
        assert!(state.setup.complete);
        assert_eq!(state.setup.history, vec![json!({"step": 1})]);

        let mut already_v2 = SetupState {
            flow_version: 2,
            step: 5,
            ..SetupState::default()
        };
        already_v2.migrate();
        assert_eq!(already_v2.step, 5);
    }

    #[test]
    fn update_is_a_shallow_merge_and_keeps_unknown_keys() {
        let dir = TempDir::new("state-update");
        let mut store = HostStateStore::open(dir.join(STATE_FILE)).unwrap();
        store
            .update(&json!({
                "current": "qwen38-q4_k_m",
                "serving": {"otherDevices": true, "apiKey": "sk-secret"},
                "customOwnerSetting": {"kept": true}
            }))
            .unwrap();
        assert_eq!(store.state().current.as_deref(), Some("qwen38-q4_k_m"));
        assert!(store.state().serving.other_devices);
        assert!(!store.state().serving.pause_serving);
        assert_eq!(
            store.state().extra["customOwnerSetting"],
            json!({"kept": true})
        );

        // A later typed update keeps the unknown key and the earlier fields.
        store.set_helper_limit(&json!(60)).unwrap();
        assert_eq!(store.state().current.as_deref(), Some("qwen38-q4_k_m"));
        assert_eq!(
            store.state().extra["customOwnerSetting"],
            json!({"kept": true})
        );
        assert_eq!(
            HostStateStore::read_strict(store.path()).unwrap(),
            store.state().clone()
        );

        // Non-object patches and ill-typed values are rejected without
        // touching the file.
        let before = fs::read_to_string(store.path()).unwrap();
        assert!(matches!(
            store.update(&json!([1, 2])),
            Err(StoreError::InvalidPatch(_))
        ));
        assert!(store.update(&json!({"beginner": {"priority": 7}})).is_err());
        assert_eq!(fs::read_to_string(store.path()).unwrap(), before);
    }

    #[test]
    fn corrupted_state_falls_back_to_defaults_but_strict_read_reports_it() {
        let dir = TempDir::new("state-corrupt");
        let path = dir.join(STATE_FILE);
        fs::write(&path, "{not json").unwrap();
        let store = HostStateStore::open(&path).unwrap();
        assert_eq!(store.state(), &HostState::default());
        assert!(matches!(
            HostStateStore::read_strict(&path),
            Err(StoreError::Json { .. })
        ));
        assert!(matches!(
            HostStateStore::read_strict(&dir.join("missing.json")),
            Err(StoreError::NotFound { .. })
        ));
    }

    #[test]
    fn redaction_masks_secrets_and_restore_brings_them_back() {
        let mut env = serde_json::Map::new();
        env.insert(crate::compat::ENV_API_TOKEN.into(), json!("tok"));
        env.insert(crate::compat::ENV_KVA.into(), json!("1"));
        let original = json!({
            "serving": {"apiKey": "sk-live", "otherDevices": false},
            "agentChat": {"contextOptimizer": {"enabled": false, "baseUrl": "http://127.0.0.1:8000/v1", "model": "", "timeoutMs": 15000}},
            "env": Value::Object(env),
            "apiKeySet": true,
            "emptyKey": "",
            "nothing": null,
            "list": [{"password": "p"}]
        });
        let redacted = redact_secrets(&original);
        assert_eq!(redacted["serving"]["apiKey"], SECRET_MASK);
        assert_eq!(redacted["env"][crate::compat::ENV_API_TOKEN], SECRET_MASK);
        assert_eq!(redacted["env"][crate::compat::ENV_KVA], "1");
        assert_eq!(redacted["apiKeySet"], true);
        assert_eq!(redacted["emptyKey"], "");
        assert_eq!(redacted["nothing"], Value::Null);
        assert_eq!(redacted["list"][0]["password"], SECRET_MASK);

        let restored = restore_redacted_secrets(&redacted, &original).unwrap();
        assert_eq!(restored, original);

        let error = restore_redacted_secrets(&redacted, &json!({"serving": {}})).unwrap_err();
        assert_eq!(error.to_string(), "Enter a new value for apiKey.");
    }

    #[test]
    fn redacted_state_hides_the_serving_key() {
        let dir = TempDir::new("state-redact");
        let mut store = HostStateStore::open(dir.join(STATE_FILE)).unwrap();
        store
            .update(&json!({"serving": {"apiKey": "sk-host", "otherDevices": true, "pauseServing": false}}))
            .unwrap();
        let text = serde_json::to_string(&store.redacted()).unwrap();
        assert!(!text.contains("sk-host"));
        assert!(text.contains(SECRET_MASK));
        // The file itself still has the real key for the host process.
        assert!(fs::read_to_string(store.path())
            .unwrap()
            .contains("sk-host"));
    }

    // --- model-providers.json ---------------------------------------------

    #[test]
    fn provider_catalog_matches_baseline_order_and_protocols() {
        let catalog = provider_catalog();
        assert_eq!(catalog.len(), 20);
        assert_eq!(catalog[0].id, "openai");
        assert_eq!(catalog[0].protocol, "openai-responses");
        assert_eq!(catalog[19].id, "zai");
        assert_eq!(catalog[14].id, "qwen");
        assert_eq!(catalog[14].base_url, "");
        assert!(catalog[14].base_url_hint.is_some());
        assert!(catalog
            .iter()
            .all(|preset| MODEL_PROTOCOLS.contains(&preset.protocol.as_str())));
    }

    #[test]
    fn connections_save_redact_and_reload_with_secret() {
        let dir = TempDir::new("connections");
        let mut store = ModelConnectionsStore::open(&dir.path).unwrap();
        let models = json!([
            {"id": "deepseek-chat", "name": "DeepSeek Chat", "contextMax": 65536, "vision": false, "reasoning": true},
            {"id": "deepseek-reasoner", "contextMax": -1, "reasoning": "yes"}
        ]);
        let view = store
            .save(&draft("deepseek", "sk-deepseek", models))
            .unwrap();
        assert_eq!(view.catalog.len(), 20);
        assert_eq!(view.connections.len(), 1);
        let connection = &view.connections[0];
        assert_eq!(connection.provider.as_deref(), Some("deepseek"));
        assert_eq!(connection.name, "DeepSeek");
        assert_eq!(connection.base_url, "https://api.deepseek.com");
        assert_eq!(connection.protocol, "openai-chat");
        assert!(connection.api_key_set);
        assert_eq!(connection.models[0].context_max, Some(65536.0));
        assert_eq!(connection.models[0].vision, Some(false));
        assert_eq!(connection.models[1].context_max, None);
        assert_eq!(connection.models[1].reasoning, None);
        assert_eq!(connection.models[1].name, "deepseek-reasoner");
        assert_eq!(connection.reasoning_format, None);

        // The public JSON never contains the secret.
        let public = serde_json::to_string(&view).unwrap();
        assert!(!public.contains("sk-deepseek"));
        assert!(public.contains("\"apiKeySet\":true"));

        // The file is private and holds the secret for the host bridge.
        let text = fs::read_to_string(store.path()).unwrap();
        assert!(text.contains("sk-deepseek"));
        assert!(text.contains("\"baseUrl\": \"https://api.deepseek.com\""));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(store.path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let reopened = ModelConnectionsStore::open(&dir.path).unwrap();
        assert_eq!(reopened.with_secrets(), store.with_secrets());
        assert_eq!(reopened.list(), view);
    }

    #[test]
    fn saving_with_same_destination_keeps_key_and_clear_key_removes_it() {
        let dir = TempDir::new("connections-key");
        let mut store = ModelConnectionsStore::open(&dir.path).unwrap();
        let models = json!([{"id": "m1"}]);
        let view = store
            .save(&draft("openrouter", "sk-first", models.clone()))
            .unwrap();
        let id = view.connections[0].id.clone();

        let keep = ModelConnectionDraft::from_value(&json!({
            "id": id,
            "kind": "provider",
            "provider": "openrouter",
            "apiKey": "",
            "models": [{"id": "m1"}, {"id": "m2"}]
        }));
        store.save(&keep).unwrap();
        assert_eq!(store.with_secrets()[0].api_key, "sk-first");
        assert_eq!(store.with_secrets()[0].models.len(), 2);

        // Changing the destination without a new key is rejected.
        let moved = ModelConnectionDraft::from_value(&json!({
            "id": id,
            "kind": "provider",
            "provider": "openrouter",
            "baseUrl": "https://example.test/v1",
            "apiKey": "",
            "models": [{"id": "m1"}]
        }));
        let error = store.save(&moved).unwrap_err();
        assert_eq!(error.to_string(), "Enter this provider’s API key.");
        assert_eq!(store.with_secrets()[0].api_key, "sk-first");

        let cleared = ModelConnectionDraft::from_value(&json!({
            "id": id,
            "kind": "provider",
            "provider": "openrouter",
            "apiKey": "sk-second",
            "clearKey": true,
            "models": [{"id": "m1"}]
        }));
        let error = store.save(&cleared).unwrap_err();
        assert_eq!(error.to_string(), "Enter this provider’s API key.");
    }

    #[test]
    fn custom_connection_accepts_blank_key_and_preserves_reasoning_format() {
        let dir = TempDir::new("connections-custom");
        let mut store = ModelConnectionsStore::open(&dir.path).unwrap();
        let view = store
            .save(&ModelConnectionDraft::from_value(&json!({
                "kind": "custom",
                "provider": "openai",
                "name": "My gateway",
                "baseUrl": "http://127.0.0.1:9000/v1/",
                "protocol": "openai-chat",
                "reasoningFormat": crate::compat::REASONING_FORMAT_LEGACY,
                "apiKey": "",
                "models": [{"id": "local-model", "name": ""}]
            })))
            .unwrap();
        let connection = &view.connections[0];
        assert_eq!(connection.kind, "custom");
        assert_eq!(connection.provider, None);
        assert_eq!(connection.base_url, "http://127.0.0.1:9000/v1");
        assert_eq!(
            connection.reasoning_format.as_deref(),
            Some(crate::compat::REASONING_FORMAT_LEGACY)
        );
        assert!(!connection.api_key_set);

        let id = connection.id.clone();
        let saved = store
            .save(&ModelConnectionDraft::from_value(&json!({
                "id": id,
                "kind": "custom",
                "name": "My gateway",
                "baseUrl": "http://127.0.0.1:9000/v1",
                "protocol": "openai-chat",
                "apiKey": "",
                "models": [{"id": "local-model"}]
            })))
            .unwrap();
        assert_eq!(
            saved.connections[0].reasoning_format.as_deref(),
            Some(crate::compat::REASONING_FORMAT_LEGACY)
        );
        // Non-chat protocols force auto and omit reasoningFormat.
        let view = store
            .save(&ModelConnectionDraft::from_value(&json!({
                "kind": "custom",
                "name": "Responses gateway",
                "baseUrl": "https://gateway.example/v1",
                "protocol": "openai-responses",
                "reasoningFormat": crate::compat::REASONING_FORMAT_LEGACY,
                "models": [{"id": "m"}]
            })))
            .unwrap();
        assert_eq!(view.connections[1].reasoning_format, None);
    }

    #[test]
    fn connection_validation_matches_baseline_wording() {
        let dir = TempDir::new("connections-invalid");
        let mut store = ModelConnectionsStore::open(&dir.path).unwrap();
        let models = json!([{"id": "m"}]);

        let bad_provider = draft("unknown", "sk", models.clone());
        assert_eq!(
            store.save(&bad_provider).unwrap_err().to_string(),
            "Choose a model provider."
        );
        let no_key = draft("deepseek", "", models.clone());
        assert_eq!(
            store.save(&no_key).unwrap_err().to_string(),
            "Enter this provider’s API key."
        );
        let newline_key = draft("deepseek", "sk\nbad", models.clone());
        assert_eq!(
            store.save(&newline_key).unwrap_err().to_string(),
            "The API key contains an invalid character."
        );
        let no_models = draft("deepseek", "sk", json!([]));
        assert_eq!(
            store.save(&no_models).unwrap_err().to_string(),
            "Choose at least one model or add its ID."
        );
        let duplicate = draft("deepseek", "sk", json!([{"id": "m"}, {"id": "m"}]));
        assert_eq!(
            store.save(&duplicate).unwrap_err().to_string(),
            "Each model ID must be unique within this connection."
        );
        let blank_model = draft("deepseek", "sk", json!([{"id": " \n"}]));
        assert_eq!(
            store.save(&blank_model).unwrap_err().to_string(),
            "Every model needs a model ID."
        );
        let too_many: Vec<Value> = (0..101).map(|i| json!({"id": format!("m{i}")})).collect();
        let too_many = draft("deepseek", "sk", Value::Array(too_many));
        assert_eq!(
            store.save(&too_many).unwrap_err().to_string(),
            "Add up to 100 models to one connection."
        );
        let stale = ModelConnectionDraft::from_value(&json!({
            "id": "gone", "kind": "provider", "provider": "deepseek", "apiKey": "sk", "models": [{"id": "m"}]
        }));
        assert_eq!(
            store.save(&stale).unwrap_err().to_string(),
            "This connection no longer exists. Close the editor and try again."
        );
        let bad_protocol = ModelConnectionDraft::from_value(&json!({
            "kind": "custom", "name": "x", "baseUrl": "https://x.test/v1", "protocol": "grpc", "models": [{"id": "m"}]
        }));
        assert_eq!(
            store.save(&bad_protocol).unwrap_err().to_string(),
            "Choose a supported API protocol."
        );
        let bad_format = ModelConnectionDraft::from_value(&json!({
            "kind": "custom", "name": "x", "baseUrl": "https://x.test/v1", "protocol": "openai-chat", "reasoningFormat": "weird", "models": [{"id": "m"}]
        }));
        assert_eq!(
            store.save(&bad_format).unwrap_err().to_string(),
            "Choose a supported reasoning format."
        );
        let no_name = ModelConnectionDraft::from_value(&json!({
            "kind": "custom", "baseUrl": "https://x.test/v1", "protocol": "openai-chat", "models": [{"id": "m"}]
        }));
        assert_eq!(
            store.save(&no_name).unwrap_err().to_string(),
            "Give this connection a display name."
        );
        // Nothing was written by the rejected drafts.
        assert!(store.with_secrets().is_empty());
        assert!(!dir.join(MODEL_CONNECTIONS_FILE).exists());
    }

    #[test]
    fn base_url_normalization_rejects_endpoint_paths_and_credentials() {
        assert_eq!(
            normalize_base_url("https://api.example.com/v1///").unwrap(),
            "https://api.example.com/v1"
        );
        assert_eq!(
            normalize_base_url("  HTTP://Example.COM:8080/v1  ").unwrap(),
            "http://example.com:8080/v1"
        );
        assert_eq!(
            normalize_base_url("https://api.example.com").unwrap(),
            "https://api.example.com"
        );
        for (input, expected) in [
            ("", "Enter a full http:// or https:// API address."),
            ("api.example.com/v1", "Enter a full http:// or https:// API address."),
            ("ftp://api.example.com/v1", "Enter a full http:// or https:// API address."),
            (
                "https://user:pass@api.example.com/v1",
                "Enter a full http:// or https:// API address.",
            ),
            (
                "https://api.example.com/v1?x=1",
                "Enter a full http:// or https:// API address.",
            ),
            (
                "https://api.example.com/v1#frag",
                "Enter a full http:// or https:// API address.",
            ),
            (
                "https://api.example.com/v1/chat/completions",
                "Enter the API base URL, without /chat/completions, /responses, /messages, or /models.",
            ),
            (
                "https://api.example.com/v1/models/",
                "Enter the API base URL, without /chat/completions, /responses, /messages, or /models.",
            ),
            (
                "https://api.example.com/v1/responses",
                "Enter the API base URL, without /chat/completions, /responses, /messages, or /models.",
            ),
        ] {
            assert_eq!(normalize_base_url(input).unwrap_err().to_string(), expected, "{input}");
        }
    }

    #[test]
    fn resolve_selects_a_saved_model_and_remove_persists() {
        let dir = TempDir::new("connections-resolve");
        let mut store = ModelConnectionsStore::open(&dir.path).unwrap();
        let view = store
            .save(&draft(
                "openai",
                "sk-openai",
                json!([{"id": "gpt-a"}, {"id": "gpt-b"}]),
            ))
            .unwrap();
        let id = view.connections[0].id.clone();
        let resolved = store
            .resolve(&ModelSelection {
                connection_id: id.clone(),
                model_id: "gpt-b".into(),
            })
            .unwrap();
        assert_eq!(resolved.connection.id, id);
        assert_eq!(resolved.model.id, "gpt-b");
        assert_eq!(resolved.connection.protocol, "openai-responses");
        let error = store
            .resolve(&ModelSelection {
                connection_id: id.clone(),
                model_id: "missing".into(),
            })
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "This API model is no longer available. Choose another model in the chat picker."
        );

        let empty = store.remove(&id).unwrap();
        assert!(empty.connections.is_empty());
        assert_eq!(
            ModelConnectionsStore::open(&dir.path)
                .unwrap()
                .with_secrets()
                .len(),
            0
        );
    }

    #[test]
    fn invalid_connections_file_is_reported_not_erased() {
        let dir = TempDir::new("connections-corrupt");
        let path = dir.join(MODEL_CONNECTIONS_FILE);
        fs::write(&path, r#"{"not":"an array"}"#).unwrap();
        let error = ModelConnectionsStore::open(&dir.path).unwrap_err();
        assert_eq!(error.to_string(), "The model connections file is invalid.");
        assert_eq!(fs::read_to_string(&path).unwrap(), r#"{"not":"an array"}"#);

        fs::write(&path, "not json").unwrap();
        assert!(matches!(
            ModelConnectionsStore::open(&dir.path),
            Err(StoreError::Json { .. })
        ));
    }

    // --- local-models.json ------------------------------------------------

    #[cfg(unix)]
    #[test]
    fn local_models_filter_records_add_replace_and_remove() {
        let dir = TempDir::new("local-models");
        let path = dir.join(LOCAL_MODELS_FILE);
        fs::write(
            &path,
            serde_json::to_string(&json!({
                "schema": 1,
                "models": [
                    {
                        "id": "local-good",
                        "name": "Local",
                        "local": { "path": "/models/good.gguf", "files": [{ "path": "/models/good.gguf", "bytes": 4 }] },
                        "importedAt": FIXED_TIME
                    },
                    {"id": "not-local", "local": {"path": "/models/x.gguf", "files": [{}]}},
                    {"id": "local-relative", "local": {"path": "rel.gguf", "files": [{}]}},
                    {"id": "local-empty", "local": {"path": "/models/x.gguf", "files": []}}
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        let mut store = LocalModelsStore::open(&dir.path).unwrap();
        assert_eq!(store.list().len(), 1);
        assert_eq!(store.list()[0]["id"], "local-good");

        let mut imported = store
            .add(local_record("local-2", "/models/two.gguf"))
            .unwrap();
        let second = imported.pop().unwrap();
        assert_eq!(second["id"], "local-2");
        assert!(second["importedAt"].as_str().unwrap().ends_with('Z'));
        assert_eq!(imported[0]["importedAt"], FIXED_TIME);
        assert_eq!(store.list().len(), 2);

        // Re-adding an id keeps its importedAt and moves it to the end.
        store
            .add(local_record("local-good", "/models/good.gguf"))
            .unwrap();
        assert_eq!(store.list().last().unwrap()["id"], "local-good");
        assert_eq!(store.list().last().unwrap()["importedAt"], FIXED_TIME);

        let saved: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(saved["schema"], 1);
        assert_eq!(saved["models"].as_array().unwrap().len(), 2);

        store.remove("local-good").unwrap();
        assert_eq!(store.list().len(), 1);
        assert!(store.add(json!({"id": "local-bad"})).is_err());
        assert!(LocalModelsStore::open(&dir.path).unwrap().list().len() == 1);
    }

    // --- chat settings -----------------------------------------------------

    #[test]
    fn helper_limit_validation_and_persistence() {
        let dir = TempDir::new("helper-limit");
        let mut store = HostStateStore::open(dir.join(STATE_FILE)).unwrap();
        assert_eq!(store.set_helper_limit(&json!(30)).unwrap(), Some(30));
        assert_eq!(store.state().agent_chat.helper_limit_min, Some(30));
        assert_eq!(store.set_helper_limit(&json!("120")).unwrap(), Some(120));
        assert_eq!(store.set_helper_limit(&Value::Null).unwrap(), None);
        assert_eq!(store.state().agent_chat.helper_limit_min, None);
        let error = store.set_helper_limit(&json!(45)).unwrap_err();
        assert_eq!(
            error.to_string(),
            "helperLimitMin is 30, 60 or 120 (minutes), or null for Off."
        );
        assert!(store.set_helper_limit(&json!(true)).is_err());
        let reloaded = HostStateStore::read_strict(store.path()).unwrap();
        assert_eq!(reloaded.agent_chat.helper_limit_min, None);
    }

    #[test]
    fn context_optimizer_validation_normalizes_and_persists() {
        let dir = TempDir::new("optimizer");
        let mut store = HostStateStore::open(dir.join(STATE_FILE)).unwrap();
        let saved = store
            .set_context_optimizer(&json!({
                "enabled": true,
                "baseUrl": "http://localhost:8000/v1/",
                "model": "qwen3.6-35b",
                "timeoutMs": 30000
            }))
            .unwrap();
        assert_eq!(saved.base_url, "http://127.0.0.1:8000/v1");
        assert_eq!(saved.timeout_ms, 30000);
        assert_eq!(
            store.state().agent_chat.context_optimizer.as_ref(),
            Some(&saved)
        );
        assert_eq!(
            HostStateStore::read_strict(store.path())
                .unwrap()
                .agent_chat
                .context_optimizer,
            Some(saved.clone())
        );

        let defaults = context_optimizer_from_json(&json!({})).unwrap();
        assert_eq!(defaults, ContextOptimizerSettings::default());

        for (value, expected) in [
            (json!({"extra": 1}), "Invalid Context Optimizer settings."),
            (
                json!({"enabled": true, "baseUrl": "", "model": ""}),
                "Enter a local server address and model ID to enable Context Optimizer.",
            ),
            (
                json!({"baseUrl": "http://example.com/v1"}),
                "Enter a loopback HTTP address ending in /v1.",
            ),
            (
                json!({"baseUrl": "https://127.0.0.1/v1"}),
                "Enter a loopback HTTP address ending in /v1.",
            ),
            (
                json!({"baseUrl": "http://127.0.0.1:8000/v2"}),
                "Enter a loopback HTTP address ending in /v1.",
            ),
            (
                json!({"baseUrl": "http://user@127.0.0.1/v1"}),
                "Enter a loopback HTTP address ending in /v1.",
            ),
            (
                json!({"model": "bad model!"}),
                "Enter the model ID reported by the local server.",
            ),
            (
                json!({"timeoutMs": 500}),
                "Set the Context Optimizer timeout between 1 and 60 seconds.",
            ),
        ] {
            let error = store.set_context_optimizer(&value).unwrap_err();
            assert_eq!(error.to_string(), expected, "{value}");
        }
        // Failures left the saved config intact.
        assert_eq!(
            store.state().agent_chat.context_optimizer.as_ref(),
            Some(&saved)
        );
        let normalized =
            context_optimizer_from_json(&json!({"baseUrl": "http://[::1]:8080/v1"})).unwrap();
        assert_eq!(normalized.base_url, "http://[::1]:8080/v1");
    }

    #[test]
    fn compaction_patch_validates_and_persists_only_given_fields() {
        let dir = TempDir::new("compaction");
        let mut store = HostStateStore::open(dir.join(STATE_FILE)).unwrap();
        store
            .set_compaction(&json!({"thresholdRatio": 0.5}))
            .unwrap();
        assert_eq!(store.state().agent_chat.threshold_ratio, Some(0.5));
        assert_eq!(store.state().agent_chat.headroom_fraction, None);

        store
            .set_compaction(
                &json!({"thresholdRatio": "0.7", "headroomFraction": 0.25, "ignored": 1}),
            )
            .unwrap();
        assert_eq!(store.state().agent_chat.threshold_ratio, Some(0.7));
        assert_eq!(store.state().agent_chat.headroom_fraction, Some(0.25));

        store
            .set_compaction(&json!({"thresholdRatio": null}))
            .unwrap();
        assert_eq!(store.state().agent_chat.threshold_ratio, None);
        assert_eq!(store.state().agent_chat.headroom_fraction, Some(0.25));

        for (value, expected) in [
            (
                json!({"thresholdRatio": 0.05}),
                "thresholdRatio is a fraction between 0.1 and 0.99, or null for automatic.",
            ),
            (
                json!({"thresholdRatio": true}),
                "thresholdRatio is a fraction between 0.1 and 0.99, or null for automatic.",
            ),
            (
                json!({"headroomFraction": 0.75}),
                "headroomFraction is a fraction between 0 and 0.5, or null for automatic.",
            ),
        ] {
            let error = store.set_compaction(&value).unwrap_err();
            assert_eq!(error.to_string(), expected, "{value}");
        }
        let reloaded = HostStateStore::read_strict(store.path()).unwrap();
        assert_eq!(reloaded.agent_chat.threshold_ratio, None);
        assert_eq!(reloaded.agent_chat.headroom_fraction, Some(0.25));
    }

    #[test]
    fn timestamp_helper_uses_the_iso_shape() {
        let stamp = now_iso8601();
        assert_eq!(stamp.len(), 24, "{stamp}");
        assert!(stamp.ends_with('Z'));
        assert_eq!(&stamp[4..5], "-");
        assert_eq!(&stamp[10..11], "T");
    }
    // --- chats -------------------------------------------------------------

    fn chat_session(id: &str, title: &str, created_at: &str) -> Value {
        json!({
            "id": id,
            "title": title,
            "createdAt": created_at,
            "updatedAt": created_at,
            "messages": [{"role": "user", "content": "hello"}]
        })
    }

    #[test]
    fn valid_chat_ids_follow_the_baseline_rules() {
        for good in ["chat-a", "A1", "a_b.c", "w_abc-123"] {
            assert!(valid_chat_id(good), "{good}");
        }
        for bad in [
            "",
            "-leading",
            "a/b",
            "a\\b",
            "chat id",
            "index",
            "Index.json",
            "import",
            "conflicts",
            "con",
            "con.txt",
            "COM1",
            "lpt9.log",
            &"a".repeat(129),
        ] {
            assert!(!valid_chat_id(bad), "{}", &bad[..bad.len().min(20)]);
        }
        assert!(valid_chat_id(&"a".repeat(128)));
        assert!(valid_chat_id("com10"));
    }

    #[test]
    fn chat_store_saves_versions_conflicts_and_index() {
        let dir = TempDir::new("chats");
        let mut store = ChatStore::open(&dir.path).unwrap();
        let session = chat_session("chat-a", "First", "2026-12-20T00:00:00.000Z");
        let text = serde_json::to_string(&session).unwrap();

        let saved = store.save("chat-a", &text, None, true).unwrap();
        assert_eq!(saved.id, "chat-a");
        assert_eq!(saved.rev, 1);
        assert!(!saved.conflict);
        let file = dir.join("chats/chat-a.json");
        let stored = fs::read_to_string(&file).unwrap();
        assert_eq!(saved.bytes, stored.len() as u64);
        let envelope: Value = serde_json::from_str(&stored).unwrap();
        assert_eq!(envelope["v"], 1);
        assert_eq!(envelope["rev"], 1);
        assert!(envelope["savedAt"].as_str().unwrap().ends_with('Z'));
        assert_eq!(envelope["session"], session);
        assert_eq!(
            store.read("chat-a").unwrap().as_deref(),
            Some(stored.as_str())
        );
        assert!(store.has("chat-a"));
        assert_eq!(store.rev("chat-a"), 1);

        let list = store.list();
        assert_eq!(list.v, 1);
        assert_eq!(list.chats.len(), 1);
        assert_eq!(list.chats[0].title, "First");
        assert_eq!(list.chats[0].rev, 1);
        assert_eq!(list.chats[0].bytes, saved.bytes);
        assert_eq!(
            list.chats[0].created_at.as_deref(),
            Some("2026-12-20T00:00:00.000Z")
        );
        assert!(list.damaged.is_empty() && list.newer.is_empty());

        // Saving from an older base revision keeps the displaced copy.
        let mut second = session.clone();
        second["title"] = json!("Second");
        let saved = store
            .save("chat-a", &second.to_string(), Some(0), true)
            .unwrap();
        assert_eq!(saved.rev, 2);
        assert!(saved.conflict);
        let conflict = dir.join("chats/conflicts/chat-a.rev1.json");
        let displaced: Value =
            serde_json::from_str(&fs::read_to_string(&conflict).unwrap()).unwrap();
        assert_eq!(displaced["rev"], 1);
        assert_eq!(displaced["session"]["title"], "First");

        // A matching base revision does not conflict.
        let saved = store
            .save("chat-a", &second.to_string(), Some(2), true)
            .unwrap();
        assert_eq!(saved.rev, 3);
        assert!(!saved.conflict);

        // A checkpoint skips fsync and defers the index rewrite.
        let saved = store
            .save("chat-a", &second.to_string(), None, false)
            .unwrap();
        assert_eq!(saved.rev, 4);
        let index: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("chats/index.json")).unwrap())
                .unwrap();
        assert_eq!(index["chats"][0]["rev"], 3);
        store.flush_index();
        let index: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("chats/index.json")).unwrap())
                .unwrap();
        assert_eq!(index["chats"][0]["rev"], 4);
        assert_eq!(index["chats"][0]["title"], "Second");

        // Reopening rebuilds the same index from the chat files.
        let reopened = ChatStore::open(&dir.path).unwrap();
        assert_eq!(reopened.list(), store.list());
        assert_eq!(reopened.rev("chat-a"), 4);

        // Validation failures do not touch the stored chat.
        let before = fs::read_to_string(&file).unwrap();
        for (id, text, status, code, message) in [
            (
                "index",
                text.as_str(),
                400,
                "bad-id",
                "That is not a chat id.",
            ),
            ("chat-a", "{", 400, "bad-json", "The chat must be JSON."),
            (
                "chat-a",
                r#"{"id":"other"}"#,
                400,
                "bad-chat",
                "The chat does not match its id.",
            ),
            (
                "chat-a",
                "[]",
                400,
                "bad-chat",
                "The chat does not match its id.",
            ),
        ] {
            let error = store.save(id, text, None, true).unwrap_err();
            assert_eq!(
                (error.status, error.code.as_str()),
                (status, code),
                "{id} {text}"
            );
            assert_eq!(error.message, message);
        }
        assert_eq!(fs::read_to_string(&file).unwrap(), before);

        let removed = store.remove("chat-a").unwrap();
        assert_eq!(removed.id, "chat-a");
        assert!(removed.removed);
        assert!(!file.exists());
        assert!(!dir.join("chats/conflicts/chat-a.rev1.json").exists());
        assert!(!store.remove("chat-a").unwrap().removed);
        assert_eq!(store.read("chat-a").unwrap(), None);
        assert!(store.list().chats.is_empty());
    }

    #[test]
    fn chat_store_keeps_five_conflicts_and_orders_newest_first() {
        let dir = TempDir::new("chat-conflicts");
        let mut store = ChatStore::open(&dir.path).unwrap();
        let session = chat_session("chat-c", "C", "2026-12-20T00:00:00.000Z");
        let text = session.to_string();
        store.save("chat-c", &text, None, true).unwrap();
        for _ in 0..6 {
            store.save("chat-c", &text, Some(0), true).unwrap();
        }
        let conflicts = dir.join("chats/conflicts");
        let mut names: Vec<String> = fs::read_dir(&conflicts)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "chat-c.rev2.json",
                "chat-c.rev3.json",
                "chat-c.rev4.json",
                "chat-c.rev5.json",
                "chat-c.rev6.json"
            ]
        );
        // Newest createdAt first, then id.
        let older = chat_session("chat-a", "A", "2026-12-19T00:00:00.000Z");
        store
            .save("chat-a", &older.to_string(), None, true)
            .unwrap();
        let same = chat_session("chat-b", "B", "2026-12-20T00:00:00.000Z");
        store.save("chat-b", &same.to_string(), None, true).unwrap();
        let ids: Vec<String> = store.list().chats.into_iter().map(|chat| chat.id).collect();
        assert_eq!(ids, vec!["chat-b", "chat-c", "chat-a"]);
    }

    #[test]
    fn chat_store_imports_sessions_and_reports_failures() {
        let dir = TempDir::new("chat-import");
        let mut store = ChatStore::open(&dir.path).unwrap();
        assert_eq!(store.read("chat-a").unwrap(), None);
        let sessions = vec![
            chat_session("chat-a", "A", "2026-12-20T00:00:00.000Z"),
            chat_session("chat-b", "B", "2026-12-21T00:00:00.000Z"),
            chat_session("chat-a", "A again", "2026-12-22T00:00:00.000Z"),
            json!({"id": "bad/id"}),
            json!({"id": 5}),
            json!({"no": "id"}),
        ];
        let result = store.import_many(&sessions);
        assert_eq!(result.imported, vec!["chat-a", "chat-b"]);
        assert_eq!(result.skipped, vec!["chat-a"]);
        assert_eq!(result.failed.len(), 3);
        assert_eq!(result.failed[0].id, "bad/id");
        assert_eq!(result.failed[0].error, "not a chat id");
        assert_eq!(result.failed[0].code, None);
        assert_eq!(result.failed[1].id, "5");
        assert_eq!(result.failed[2].id, "");
        assert_eq!(store.rev("chat-a"), 1);
        assert_eq!(store.rev("chat-b"), 1);
        assert_eq!(store.list().chats.len(), 2);

        let body = parse_chat_import_body(
            r#"{"sessions":[{"id":"chat-c","title":"C","createdAt":"2026-12-21T00:00:00.000Z"}]}"#,
        )
        .unwrap();
        assert_eq!(body.len(), 1);
        assert_eq!(store.import_many(&body).imported, vec!["chat-c"]);
        assert!(parse_chat_import_body(r#"{"sessions":"nope"}"#)
            .unwrap()
            .is_empty());
        assert!(parse_chat_import_body("{}").unwrap().is_empty());
        let error = parse_chat_import_body("not json").unwrap_err();
        assert_eq!(error.status, 400);
        assert_eq!(error.code, "bad-json");
        assert_eq!(error.message, "The request must be JSON.");

        // The failed id keeps its original id when it already exists.
        let mut store_newer = store.clone();
        fs::write(
            dir.join("chats/chats-new.json"),
            r#"{"v":2,"session":{"id":"chats-new"}}"#,
        )
        .unwrap();
        let _ = &mut store_newer;
        let mut reopened = ChatStore::open(&dir.path).unwrap();
        assert_eq!(reopened.list().newer, vec!["chats-new"]);
        let error = reopened.save("chats-new", "{}", None, true).unwrap_err();
        assert_eq!((error.status, error.code.as_str()), (409, "newer-format"));
        assert_eq!(error.message, CHAT_NEWER_FORMAT_MESSAGE);
        assert_eq!(reopened.remove("chats-new").unwrap_err().status, 409);
        assert!(dir.join("chats/chats-new.json").exists());
    }

    #[test]
    fn chat_store_reports_damaged_files_and_cleans_temp_files() {
        let dir = TempDir::new("chat-damaged");
        let chats = dir.join("chats");
        fs::create_dir_all(&chats).unwrap();
        fs::write(chats.join("broken.json"), "{not json").unwrap();
        fs::write(
            chats.join("wrong-id.json"),
            r#"{"v":1,"rev":1,"session":{"id":"other"}}"#,
        )
        .unwrap();
        fs::write(
            chats.join("future.json"),
            r#"{"v":2,"rev":1,"session":{"id":"future"}}"#,
        )
        .unwrap();
        fs::write(chats.join("chat-a.json.tmp-123-4"), "partial").unwrap();
        let store = ChatStore::open(&dir.path).unwrap();
        let list = store.list();
        assert_eq!(list.damaged, vec!["broken", "wrong-id"]);
        assert_eq!(list.newer, vec!["future"]);
        assert!(list.chats.is_empty());
        assert!(!chats.join("chat-a.json.tmp-123-4").exists());
        assert!(chats.join("broken.json").exists());
        assert!(chats.join("future.json").exists());
    }

    // --- runtime models ----------------------------------------------------

    fn runtime_hardware() -> RuntimeHardware {
        RuntimeHardware {
            memory: RuntimeMemory { total_gb: 64.0 },
            gpus: vec![
                RuntimeGpu {
                    id: Some("gpu0".into()),
                    name: Some("GPU zero".into()),
                    vram_gb: 16.0,
                    ..Default::default()
                },
                RuntimeGpu {
                    id: Some("gpu1".into()),
                    name: Some("GPU one".into()),
                    vram_gb: 8.0,
                    ..Default::default()
                },
            ],
        }
    }

    fn runtime_config() -> RuntimeConfig {
        RuntimeConfig {
            beginner: Some(BeginnerConfig {
                context_length: "32k".into(),
                ..Default::default()
            }),
            expert: Some(vec![
                ExpertSetting {
                    id: "gpu.layers".into(),
                    value: json!("Automatic"),
                },
                ExpertSetting {
                    id: "ctx.kvMode".into(),
                    value: json!("INT8"),
                },
                ExpertSetting {
                    id: "server.parallel".into(),
                    value: json!(1),
                },
            ]),
            extra: None,
            other: BTreeMap::new(),
        }
    }

    fn runtime_variants() -> Vec<RuntimeVariant> {
        let variant = |id: &str, name: &str, disk_gb: f64| RuntimeVariant {
            id: id.into(),
            family: "Test family".into(),
            name: name.into(),
            quant: "Q4_K_M".into(),
            disk_gb,
            context_max: 131072.0,
            kv_kb_per_token: Some(24.0),
            experts: 0.0,
            installed_at: Some("2026-12-21T00:00:00.000Z".into()),
            state: Some("installed".into()),
            ..Default::default()
        };
        vec![
            variant("m1", "Model One", 8.0),
            variant("m2", "Model Two", 4.0),
        ]
    }

    fn runtime_body(
        variant_id: &str,
        gpu_ids: Option<Vec<&str>>,
        mode: Option<&str>,
    ) -> RuntimePrepareRequest {
        RuntimePrepareRequest {
            variant_id: variant_id.into(),
            gpu_ids: gpu_ids.map(|ids| ids.into_iter().map(str::to_owned).collect()),
            config: runtime_config(),
            execution_mode: mode.map(str::to_owned),
        }
    }

    #[test]
    fn runtime_prepare_computes_the_baseline_reservation() {
        let store = RuntimeModels::new(runtime_hardware(), false);
        let library = runtime_variants();
        let prepared = store
            .prepare(&runtime_body("m1", Some(vec!["gpu0"]), None), &library)
            .unwrap();
        assert_eq!(prepared.variant_id, "m1");
        assert_eq!(prepared.gpu_ids, vec!["gpu0"]);
        let memory = &prepared.memory;
        assert!((memory.context - 32768.0).abs() < f64::EPSILON);
        // fixed = 24*32768/1024^2 + 1.2 = 1.95, weights = 8, total = 9.95.
        assert!((memory.total_gb - 9.95).abs() < 1e-9);
        assert!((memory.gpu_gb - 9.95).abs() < 1e-9);
        assert!((memory.ram_gb).abs() < 1e-9);
        assert!((memory.spill_gb).abs() < 1e-9);
        assert!((memory.reserve_gb - 16.0).abs() < 1e-9);
        assert!((memory.minimum_ram_gb).abs() < 1e-9);
        assert!(memory.pageable);
        assert_eq!(memory.devices.len(), 1);
        assert_eq!(memory.devices[0].id, "gpu0");
        assert!((memory.devices[0].gb - 9.95).abs() < 1e-9);

        // CPU only is written into gpu.layers when no GPU is selected.
        let cpu = store
            .prepare(&runtime_body("m1", Some(vec![]), None), &library)
            .unwrap();
        assert_eq!(cpu.gpu_ids, Vec::<String>::new());
        assert_eq!(
            runtime_expert_value(cpu.config.expert.as_deref().unwrap(), "gpu.layers"),
            Some(&json!("CPU only"))
        );
        assert!((cpu.memory.ram_gb - 9.95).abs() < 1e-9);
        assert!((cpu.memory.minimum_ram_gb - 1.95).abs() < 1e-9);
        assert!(cpu.memory.devices.is_empty());

        // A missing gpu.layers entry is added on CPU-only.
        let mut no_layers = runtime_body("m1", Some(vec![]), None);
        no_layers.config.expert = Some(vec![ExpertSetting {
            id: "ctx.kvMode".into(),
            value: json!("FP16"),
        }]);
        let prepared = store.prepare(&no_layers, &library).unwrap();
        assert_eq!(
            runtime_expert_value(prepared.config.expert.as_deref().unwrap(), "gpu.layers"),
            Some(&json!("CPU only"))
        );
        // FP16 doubles the KV cache: fixed = 1.5 + 1.2 = 2.7.
        assert!((prepared.memory.total_gb - 10.7).abs() < 1e-9);

        for (body, expected) in [
            (
                runtime_body("missing", Some(vec!["gpu0"]), None),
                "This model version is unavailable.",
            ),
            (
                runtime_body("m1", None, None),
                "Choose detected GPUs, or CPU only.",
            ),
            (
                runtime_body("m1", Some(vec!["gpu0", "gpu0"]), None),
                "Choose detected GPUs, or CPU only.",
            ),
            (
                runtime_body("m1", Some(vec!["nope"]), None),
                "Choose detected GPUs, or CPU only.",
            ),
        ] {
            assert_eq!(
                store.prepare(&body, &library).unwrap_err().to_string(),
                expected
            );
        }
        let mut missing = runtime_body("m1", Some(vec!["gpu0"]), None);
        missing.config.beginner = None;
        assert_eq!(
            store.prepare(&missing, &library).unwrap_err().to_string(),
            "A validated engine configuration is required."
        );
        let mut missing = runtime_body("m1", Some(vec!["gpu0"]), None);
        missing.config.expert = None;
        assert_eq!(
            store.prepare(&missing, &library).unwrap_err().to_string(),
            "A validated engine configuration is required."
        );
        let mut too_long = runtime_body("m1", Some(vec!["gpu0"]), None);
        too_long.config.beginner.as_mut().unwrap().context_length = "99999k".into();
        assert_eq!(
            store.prepare(&too_long, &library).unwrap_err().to_string(),
            "Choose a supported conversation context."
        );
        let mut partial = runtime_body("m1", Some(vec!["gpu0"]), None);
        partial.config.expert.as_mut().unwrap()[0].value = json!("Half");
        assert_eq!(
            store.prepare(&partial, &library).unwrap_err().to_string(),
            "Partial GPU layer placement needs a verified allocation plan. Choose Automatic, All layers, or CPU only."
        );
        let mut conflict = runtime_body("m1", Some(vec!["gpu0"]), None);
        conflict.config.expert.as_mut().unwrap()[0].value = json!("CPU only");
        assert_eq!(
            store.prepare(&conflict, &library).unwrap_err().to_string(),
            "Choose CPU only as the execution device, or enable GPU layers."
        );
    }

    #[test]
    fn runtime_plan_and_load_track_instances_requests_and_defaults() {
        let library = runtime_variants();
        let mut store = RuntimeModels::new(runtime_hardware(), false);
        let body = runtime_body("m1", Some(vec!["gpu0"]), Some("single"));

        let plan = store.plan(&body, &library).unwrap();
        assert!(plan.allowed);
        assert!(plan.budget.fits);
        assert!(!plan.already_loaded && !plan.reloads);
        assert_eq!(plan.execution_mode, "single");
        assert!((plan.budget.budget_gb - 48.0).abs() < 1e-9);
        assert!((plan.budget.reserve_gb - 16.0).abs() < 1e-9);
        assert_eq!(plan.budget.devices.len(), 2);
        assert_eq!(plan.budget.devices[0].id, "gpu0");
        assert!((plan.budget.devices[0].used_gb - 9.95).abs() < 1e-9);
        assert!((plan.budget.devices[0].budget_gb - 15.0).abs() < 1e-9);
        assert!((plan.budget.devices[1].budget_gb - 7.0).abs() < 1e-9);

        let loaded = store.load(&body, &library, &[]).unwrap();
        let first_id = loaded.instance.id.clone();
        assert!(first_id.starts_with("runtime-"));
        assert_eq!(loaded.instance.api_model_id, "m1");
        assert_eq!(loaded.instance.variant_id, "m1");
        assert_eq!(loaded.instance.status, "ready");
        assert_eq!(loaded.instance.phase, "idle");
        assert_eq!(loaded.instance.gpu_ids, vec!["gpu0"]);
        assert_eq!(loaded.instance.context.max_tokens, 32768.0);
        assert_eq!(loaded.instance.active, 0);
        assert_eq!(loaded.state.revision, 1);
        assert_eq!(loaded.state.default_id.as_deref(), Some(first_id.as_str()));
        assert_eq!(loaded.state.instances.len(), 1);
        assert_eq!(loaded.state.mode, "simulated");
        assert!(loaded.state.capabilities.multiple_models);
        assert!(loaded.state.capabilities.device_assignment);

        // Identical load with a single instance is a no-op.
        let again = store.load(&body, &library, &[]).unwrap();
        assert_eq!(again.instance.id, first_id);
        assert_eq!(again.state.revision, 1);

        let plan = store.plan(&body, &library).unwrap();
        assert!(plan.already_loaded && plan.reloads);

        // Single-mode switch replaces the loaded model.
        let second = store
            .load(
                &runtime_body("m2", Some(vec!["gpu1"]), Some("single")),
                &library,
                &[],
            )
            .unwrap();
        let second_id = second.instance.id.clone();
        assert_ne!(second_id, first_id);
        assert_eq!(second.state.instances.len(), 1);
        assert_eq!(second.state.default_id.as_deref(), Some(second_id.as_str()));

        // Multiple mode adds a second instance and keeps the default.
        let multiple = store
            .load(
                &runtime_body("m1", Some(vec!["gpu0"]), Some("multiple")),
                &library,
                &[],
            )
            .unwrap();
        let first_multi_id = multiple.instance.id.clone();
        assert_eq!(multiple.instance.api_model_id, "m1");
        assert_eq!(multiple.state.instances.len(), 2);
        assert_eq!(
            multiple.state.default_id.as_deref(),
            Some(second_id.as_str())
        );
        let multiple_again = store
            .load(
                &runtime_body("m1", Some(vec!["gpu0"]), Some("multiple")),
                &library,
                &[],
            )
            .unwrap();
        assert_eq!(multiple_again.instance.id, first_multi_id);
        assert_eq!(multiple_again.state.instances.len(), 2);

        // set_default / unload / resolve.
        let state = store.set_default(&first_multi_id, &[]).unwrap();
        assert_eq!(state.default_id.as_deref(), Some(first_multi_id.as_str()));
        let instance = store.resolve(Some("m1"), false).unwrap();
        assert_eq!(instance.id, first_multi_id);
        assert_eq!(
            store
                .resolve(Some("missing"), false)
                .unwrap_err()
                .to_string(),
            "That model ID is not loaded. Choose one from /v1/models."
        );
        assert_eq!(
            store.resolve(None, false).unwrap_err().to_string(),
            "Choose a model ID in your request when multiple models are loaded."
        );
        assert_eq!(store.resolve(None, true).unwrap().id, first_multi_id);

        let busy = vec![RuntimeRequest {
            instance_id: first_multi_id.clone(),
            state: "generating".into(),
        }];
        assert_eq!(
            store
                .unload(&first_multi_id, &busy)
                .unwrap_err()
                .to_string(),
            "Finish or cancel this model’s requests before unloading it."
        );
        assert_eq!(
            store
                .load(
                    &runtime_body("m2", Some(vec!["gpu1"]), Some("single")),
                    &library,
                    &busy
                )
                .unwrap_err()
                .to_string(),
            "Finish or cancel model requests before switching models."
        );
        let state = store.unload(&second_id, &[]).unwrap();
        assert_eq!(state.instances.len(), 1);
        assert_eq!(state.default_id.as_deref(), Some(first_multi_id.as_str()));
        assert_eq!(
            store.unload("gone", &[]).unwrap_err().to_string(),
            "This model is no longer loaded."
        );
        assert!(store.has_variant("m1"));
        assert!(!store.has_variant("m2"));

        // Busy counts are reflected in state.
        let state = store.state_with_requests(&busy);
        let active = state
            .instances
            .iter()
            .find(|instance| instance.id == first_multi_id)
            .unwrap();
        assert_eq!(active.active, 1);
        let queued = vec![RuntimeRequest {
            instance_id: first_multi_id.clone(),
            state: "queued".into(),
        }];
        let state = store.state_with_requests(&queued);
        let row = state
            .instances
            .iter()
            .find(|instance| instance.id == first_multi_id)
            .unwrap();
        assert_eq!(row.queued, 1);
        assert_eq!(row.active, 0);

        // libraryState marks loaded variants.
        let library_catalog = ModelCatalog {
            loaded: None,
            variants: vec![
                crate::host_api::ModelVariant {
                    id: "m1".into(),
                    state: "installed".into(),
                    ..Default::default()
                },
                crate::host_api::ModelVariant {
                    id: "other".into(),
                    state: "installed".into(),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let projected = store.library_state(&library_catalog);
        assert_eq!(projected.loaded.as_deref(), Some("m1"));
        assert_eq!(projected.variants[0].state, "loaded");
        assert_eq!(projected.variants[1].state, "installed");
    }

    #[test]
    fn runtime_load_rejects_uninstalled_and_real_mode_and_adopts() {
        let library = runtime_variants();
        let mut store = RuntimeModels::new(runtime_hardware(), false);
        let body = runtime_body("m1", Some(vec!["gpu0"]), None);
        let mut available = library.clone();
        available[0].installed_at = None;
        available[0].state = Some("available".into());
        assert_eq!(
            store.load(&body, &available, &[]).unwrap_err().to_string(),
            "Download this model version before loading."
        );
        assert_eq!(
            store
                .load(
                    &runtime_body("m1", Some(vec!["gpu0"]), Some("bogus")),
                    &library,
                    &[]
                )
                .unwrap_err()
                .to_string(),
            "Choose single or multiple model execution."
        );

        let mut real = RuntimeModels::new(runtime_hardware(), true);
        assert_eq!(
            real.load(&body, &library, &[]).unwrap_err().to_string(),
            "Multiple native engines and GPU assignment are not supported by this host yet."
        );

        // adopt builds a default instance from the remembered loaded variant.
        let config = RuntimeConfig {
            beginner: Some(BeginnerConfig::default()),
            expert: Some(vec![ExpertSetting {
                id: "gpu.layers".into(),
                value: json!("All layers"),
            }]),
            extra: None,
            other: BTreeMap::new(),
        };
        let mut adopting = RuntimeModels::new(runtime_hardware(), false);
        adopting.adopt(Some("m1"), &config, &library);
        let state = adopting.state_with_requests(&[]);
        assert_eq!(state.instances.len(), 1);
        assert_eq!(state.instances[0].variant_id, "m1");
        assert_eq!(state.instances[0].gpu_ids, vec!["gpu0", "gpu1"]);
        assert_eq!(
            state.default_id.as_deref(),
            Some(state.instances[0].id.as_str())
        );
        assert_eq!(state.revision, 0);
        // Adopting None in simulated mode leaves the instances alone.
        adopting.adopt(None, &config, &library);
        assert_eq!(adopting.state_with_requests(&[]).instances.len(), 1);
        // An invalid legacy config does not fabricate a ready instance.
        let mut broken = RuntimeConfig::default();
        let mut fresh = RuntimeModels::new(runtime_hardware(), false);
        fresh.adopt(Some("m1"), &broken, &library);
        assert!(fresh.state_with_requests(&[]).instances.is_empty());
        broken.expert = Some(Vec::new());
        fresh.adopt(Some("m1"), &broken, &library);
        assert!(fresh.state_with_requests(&[]).instances.is_empty());
    }

    // --- image models ------------------------------------------------------

    fn write_image_state(dir: &TempDir, models_dir: &Path, value: Value) {
        fs::write(
            dir.join("image-models.json"),
            serde_json::to_string(&value).unwrap(),
        )
        .unwrap();
        let _ = models_dir;
    }

    #[test]
    fn image_model_selection_persists_and_applies_installed_variant() {
        let dir = TempDir::new("image-models");
        let models = dir.join("models");
        fs::create_dir_all(&models).unwrap();
        let mut store = ImageModelStore::open(&dir.path, &models, false).unwrap();
        let library = store.library();
        assert_eq!(library.mode, "simulated");
        assert_eq!(library.family, "Qwen-Image-2.1-Turbo");
        assert_eq!(library.selected, "off");
        assert_eq!(library.applied, "off");
        assert!(library.generation_available);
        assert_eq!(library.variants.len(), 4);
        assert_eq!(library.variants[0].id, "q4");
        assert_eq!(library.variants[0].bytes, 4_199_565_120);
        assert_eq!(library.variants[0].state, "available");
        assert!((library.variants[0].download_gb - 4.19956512).abs() < 1e-12);
        assert!(library.variants[0].download_url.contains(
            "unsloth/Qwen-Image-2.1-Turbo-GGUF/resolve/5d1f9f759ea877ae556cda88dbec958b62ad3809/qwen-image-2.1-turbo-Q4_K_M.gguf"
        ));
        assert_eq!(
            library.source_url,
            "https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF"
        );
        assert_eq!(library.revision, "5d1f9f759ea877ae556cda88dbec958b62ad3809");

        let library = store.select("q4").unwrap();
        assert_eq!(library.selected, "q4");
        assert_eq!(library.applied, "off");
        let saved: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("image-models.json")).unwrap())
                .unwrap();
        assert_eq!(saved["schema"], 2);
        assert_eq!(saved["selected"], "q4");
        assert_eq!(saved["applied"], "off");
        assert_eq!(
            ImageModelStore::open(&dir.path, &models, false)
                .unwrap()
                .library()
                .selected,
            "q4"
        );

        let error = store.apply().unwrap_err();
        assert_eq!(
            error.to_string(),
            "Download the selected image model version first."
        );
        let before = fs::read_to_string(dir.join("image-models.json")).unwrap();
        let error = store.select("q9").unwrap_err();
        assert_eq!(error.to_string(), "Choose Off, Q4, Q5, Q6 or Q8.");
        assert_eq!(
            fs::read_to_string(dir.join("image-models.json")).unwrap(),
            before
        );

        // A simulated installed record lets the selection apply.
        let key = models.to_string_lossy().into_owned();
        let mut saved: Value = serde_json::from_str(&before).unwrap();
        saved["installedByDirectory"] = json!({ key: { "q4": { "simulated": true } } });
        fs::write(
            dir.join("image-models.json"),
            serde_json::to_string(&saved).unwrap(),
        )
        .unwrap();
        let mut store = ImageModelStore::open(&dir.path, &models, false).unwrap();
        let library = store.library();
        assert_eq!(library.variants[0].state, "installed");
        assert_eq!(library.variants[1].state, "available");
        let applied = store.apply().unwrap();
        assert_eq!(applied.applied, "q4");
        assert_eq!(
            ImageModelStore::open(&dir.path, &models, false)
                .unwrap()
                .library()
                .applied,
            "q4"
        );

        // Off always applies.
        store.select("off").unwrap();
        assert_eq!(store.apply().unwrap().applied, "off");
    }

    #[test]
    fn image_model_legacy_installed_and_real_mode_normalisation() {
        let dir = TempDir::new("image-legacy");
        let models = dir.join("models");
        fs::create_dir_all(&models).unwrap();
        // Legacy top-level installed object maps onto the current models dir.
        write_image_state(
            &dir,
            &models,
            json!({
                "schema": 2,
                "selected": "q5",
                "applied": "q5",
                "installed": { "q5": { "simulated": true } }
            }),
        );
        let store = ImageModelStore::open(&dir.path, &models, false).unwrap();
        let library = store.library();
        assert_eq!(library.selected, "q5");
        assert_eq!(library.applied, "q5");
        assert_eq!(library.variants[1].state, "installed");
        assert_eq!(library.variants[0].state, "available");

        // Unknown saved selection falls back to off.
        write_image_state(
            &dir,
            &models,
            json!({"schema": 2, "selected": "q3", "applied": "gone", "installedByDirectory": {}}),
        );
        let store = ImageModelStore::open(&dir.path, &models, false).unwrap();
        assert_eq!(store.library().selected, "off");
        assert_eq!(store.library().applied, "off");

        // Corrupt file: defaults.
        fs::write(dir.join("image-models.json"), "{oops").unwrap();
        let store = ImageModelStore::open(&dir.path, &models, false).unwrap();
        assert_eq!(store.library().selected, "off");
        assert_eq!(store.library().applied, "off");

        // Real mode drops an applied simulated record; generation is off.
        let key = models.to_string_lossy().into_owned();
        write_image_state(
            &dir,
            &models,
            json!({
                "schema": 2,
                "selected": "q4",
                "applied": "q4",
                "installedByDirectory": { key: { "q4": { "simulated": true } } }
            }),
        );
        let mut real = ImageModelStore::open(&dir.path, &models, true).unwrap();
        let library = real.library();
        assert_eq!(library.mode, "real");
        assert!(!library.generation_available);
        assert_eq!(library.applied, "off");
        assert_eq!(library.variants[0].state, "available");
        assert_eq!(
            real.apply().unwrap_err().to_string(),
            "Download the selected image model version first."
        );
    }
    // --- setup -------------------------------------------------------------

    #[test]
    fn setup_step_and_complete_persist_the_baseline_shape() {
        let dir = TempDir::new("setup-flow");
        let mut store = HostStateStore::open(dir.join(STATE_FILE)).unwrap();
        let setup = store
            .apply_setup_step(&json!({
                "step": 4,
                "flowVersion": 1,
                "dismissed": true,
                "choices": {"model": "m1", "keep": true}
            }))
            .unwrap();
        assert_eq!(setup.flow_version, 2);
        assert_eq!(setup.step, 3);
        assert!(!setup.complete);
        assert_eq!(setup.dismissed, Some(true));
        assert_eq!(setup.choices.as_ref().unwrap()["model"], "m1");
        assert_eq!(setup.history.len(), 1);
        assert_eq!(setup.history[0]["step"], 3);
        assert!(setup.history[0]["at"].as_str().unwrap().ends_with('Z'));

        let setup = store
            .apply_setup_step(&json!({"step": 3, "flowVersion": 2, "choices": {"extra": 2}}))
            .unwrap();
        assert_eq!(setup.step, 3);
        assert_eq!(setup.dismissed, Some(false));
        assert_eq!(setup.choices.as_ref().unwrap().len(), 3);
        assert!(setup.choices.as_ref().unwrap().contains_key("keep"));
        assert_eq!(setup.history.len(), 2);

        let setup = store.apply_setup_step(&json!({"step": 99})).unwrap();
        assert_eq!(setup.step, 4);
        let setup = store.apply_setup_step(&json!({"step": 0})).unwrap();
        assert_eq!(setup.step, 1);
        assert!(store.apply_setup_step(&json!([1])).is_err());

        let error = store.complete_setup(false).unwrap_err();
        assert_eq!(error.to_string(), "Load a model before completing setup.");
        assert!(!store.state().setup.complete);

        let saved = store.complete_setup(true).unwrap();
        assert!(saved.complete);
        assert_eq!(saved.dismissed, Some(false));
        assert_eq!(saved.step, 4);
        assert_eq!(saved.flow_version, 2);
        assert!(saved.completed_at.as_deref().unwrap().ends_with('Z'));
        assert_eq!(saved.history.len(), 4);
        assert_eq!(saved.choices.as_ref().unwrap()["extra"], 2);
        let reloaded = HostStateStore::read_strict(store.path()).unwrap();
        assert_eq!(reloaded.setup, saved);
    }
}
