//! Port slice: release feed, catalog (feed models/drafters/engines) and tuning
//! preset parsing from Upstream's `terminal/control/feed.py`,
//! `feed_models.py` and `presets.py`.
//!
//! The reference documents are signed JSON. This module is pure offline code:
//! it validates the document shape, turns known entries into typed values,
//! leaves unknown entries of a known kind out with one line in `skipped`, and
//! drops malformed per-model entries into `models_dropped` while keeping the
//! rest of the feed usable, exactly like the Python implementation.
//!
//! No network, signing, filesystem or engine selection is done here.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::OnceLock;

use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Feed schema version understood by this port.
pub const SCHEMA_VERSION: u64 = 1;
pub const FEED_NAME: &str = crate::legacy_compat::FEED_FILE;
pub const AARCH64_FEED_NAME: &str = crate::legacy_compat::AARCH64_FEED_FILE;
pub const SIGNATURE_SUFFIX: &str = ".sig";
pub const FORMATS: [&str; 3] = ["tar.gz", "tar.xz", "zip"];
pub const PLATFORMS: [&str; 5] = [
    "windows-x86_64",
    "linux-x86_64",
    "linux-aarch64",
    "macos-arm64",
    "macos-x86_64",
];
pub const TAURI_TARGETS: [(&str, &str); 5] = [
    ("windows-x86_64", "windows-x86_64"),
    ("linux-x86_64", "linux-x86_64"),
    ("linux-aarch64", "linux-aarch64"),
    ("macos-arm64", "darwin-aarch64"),
    ("macos-x86_64", "darwin-x86_64"),
];
/// Engine backend families known to this Control (`targets.BACKEND_MATRIX`).
pub const BACKENDS: [&str; 5] = ["metal", "cuda", "hip", "sycl", "cpu"];
/// Families a `models` entry may name that this Control knows how to install.
pub const MODEL_FAMILIES_INSTALLABLE: [&str; 2] = ["qwen4exp", "qwen35moe"];
pub const MODEL_DRAFTERS: [&str; 2] = ["mtp", "none"];
/// Prefix of a model family that names its own model shape.
pub const SHAPE_FAMILY_PREFIX: &str = "qwen4exp_";
/// The shape whose component id is not derived from the shape name.
pub const INKLING_SHAPE: &str = "inkling2";
/// Component ids already reserved for other components; a shape never becomes one.
pub const RESERVED_SHAPE_COMPONENTS: [&str; 8] = [
    crate::legacy_compat::ENGINE_ID,
    crate::legacy_compat::DSV41_ID,
    crate::legacy_compat::CONTROL_ID,
    crate::legacy_compat::VISION_ID,
    crate::legacy_compat::DEVICE_ID,
    crate::legacy_compat::TERMINAL_ID,
    crate::legacy_compat::APP_ID,
    crate::legacy_compat::DRAFTER_ID,
];

/// Preset schema of this Control.
pub const PRESET_SCHEMA: &str = crate::legacy_compat::PRESET_SCHEMA;
pub const RECHECK_SET: &str = "recheck/1";
pub const DEFAULT_LAST_OK_DAYS: u64 = 90;

// --------------------------------------------------------------------------- errors

/// A feed or an entry in it cannot be trusted or used. `exit_code` is the
/// CLI code the Python exception carried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeedError {
    /// A malformed feed or known entry (Python `FeedError`, exit code 5).
    Invalid(String),
    /// The feed's host did not answer (Python `FeedUnreachable`, exit code 6).
    Unreachable(String),
    /// A feed older than the one already accepted (Python `FeedDowngrade`).
    Downgrade {
        message: String,
        sequence: u64,
        accepted: u64,
    },
}

impl FeedError {
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::Invalid(message.into())
    }

    pub fn unreachable(message: impl Into<String>) -> Self {
        Self::Unreachable(message.into())
    }

    pub fn message(&self) -> &str {
        match self {
            Self::Invalid(message)
            | Self::Unreachable(message)
            | Self::Downgrade { message, .. } => message,
        }
    }

    pub fn exit_code(&self) -> i32 {
        match self {
            Self::Invalid(_) | Self::Downgrade { .. } => 5,
            Self::Unreachable(_) => 6,
        }
    }

    pub fn is_downgrade(&self) -> bool {
        matches!(self, Self::Downgrade { .. })
    }
}

impl fmt::Display for FeedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for FeedError {}

/// A preset is missing or invalid; the message is for the user
/// (Python `PresetError`, a `ValueError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresetError(pub String);

impl PresetError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }

    pub fn message(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PresetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PresetError {}

// --------------------------------------------------------------------------- engine / control / drafter / app

/// One engine package of the release feed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct EnginePackage {
    pub version: String,
    pub platform: String,
    pub backend: String,
    pub variant: String,
    pub archs: Vec<String>,
    pub min_driver: BTreeMap<String, String>,
    pub min_runtime: Option<String>,
    pub build_id: String,
    pub url: String,
    pub format: String,
    pub size: u64,
    pub sha256: String,
    pub manifest_sha256: String,
    pub installed_bytes: u64,
    pub notes: String,
    /// The engine of one model shape (`shape_engines`); empty for the rest.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub shape: String,
    /// Capability words of the package manifest; `None` when the feed carries none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub features: Option<Vec<String>>,
}

impl EnginePackage {
    /// `"{version} {platform}-{backend}[-{variant}]"`.
    pub fn label(&self) -> String {
        format!(
            "{} {}-{}{}",
            self.version,
            self.platform,
            self.backend,
            if self.variant.is_empty() {
                String::new()
            } else {
                format!("-{}", self.variant)
            }
        )
    }

    /// The engine's canonical identifier is its label.
    pub fn id(&self) -> String {
        self.label()
    }

    /// Alternative references accepted by [`Feed::find_engine`]: the
    /// `version@platform-backend[-variant]` and slash forms, the
    /// `platform-backend[-variant]` build name and the bare version.
    pub fn aliases(&self) -> Vec<String> {
        let suffix = if self.variant.is_empty() {
            format!("{}-{}", self.platform, self.backend)
        } else {
            format!("{}-{}-{}", self.platform, self.backend, self.variant)
        };
        vec![
            format!("{}@{}", self.version, suffix),
            format!("{}/{}", self.version, suffix),
            suffix,
            self.version.clone(),
        ]
    }

    /// Whether `reference` names this engine by id or one of its aliases
    /// (case-insensitive, surrounding whitespace ignored).
    pub fn matches_reference(&self, reference: &str) -> bool {
        let wanted = reference.trim();
        self.id().eq_ignore_ascii_case(wanted)
            || self
                .aliases()
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(wanted))
    }

    /// Field-for-field equivalent of the Python `to_dict` (which leaves out
    /// `notes`; `shape` and `features` appear only when set).
    pub fn to_dict(&self) -> Value {
        let mut value = serde_json::to_value(self).unwrap_or(Value::Null);
        if let Some(object) = value.as_object_mut() {
            object.remove("notes");
        }
        value
    }
}

/// A DFlash2 drafter file the feed hosts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct DrafterPackage {
    pub name: String,
    pub version: String,
    pub url: String,
    pub size: u64,
    pub sha256: String,
    pub backends: Vec<String>,
    pub base: String,
    pub licence: String,
    pub notes: String,
}

impl DrafterPackage {
    pub fn label(&self) -> String {
        format!("drafter {} {}", self.name, self.version)
    }

    pub fn to_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// One pinned file of a feed model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct ModelFile {
    pub name: String,
    pub size: u64,
    pub sha256: String,
    /// Place in the Hugging Face repository; empty when the file sits at the top.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub path: String,
}

impl ModelFile {
    /// `path` when present, else `name`.
    pub fn repo_path(&self) -> &str {
        if self.path.is_empty() {
            &self.name
        } else {
            &self.path
        }
    }

    pub fn to_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// One size (quant) of a feed model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct ModelQuant {
    pub name: String,
    pub about: String,
    pub ram_gb: f64,
    pub arena_gb: f64,
    pub files: Vec<ModelFile>,
}

impl ModelQuant {
    /// Exact bytes of every file of this quant.
    pub fn download_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }

    pub fn to_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// A model Upstream lists after the built-in ones (`models` feed member).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct FeedModel {
    pub id: String,
    pub title: String,
    pub by: String,
    pub about: String,
    pub licence: String,
    pub licence_url: String,
    pub family: String,
    pub repo: String,
    pub revision: String,
    pub quants: Vec<ModelQuant>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<ModelFile>,
    pub pictures: bool,
    pub drafter: String,
    pub context: u64,
    pub min_engine: String,
    #[serde(skip_serializing_if = "is_zero_u64")]
    pub kv_bytes_per_token: u64,
    #[serde(skip_serializing_if = "is_zero_u64")]
    pub mtp_drafts: u64,
    #[serde(skip_serializing_if = "is_zero_f64")]
    pub state_gb: f64,
}

impl Default for FeedModel {
    fn default() -> Self {
        Self {
            id: String::new(),
            title: String::new(),
            by: String::new(),
            about: String::new(),
            licence: String::new(),
            licence_url: String::new(),
            family: String::new(),
            repo: String::new(),
            revision: String::new(),
            quants: Vec::new(),
            mmproj: None,
            pictures: false,
            drafter: "none".to_string(),
            context: 0,
            min_engine: String::new(),
            kv_bytes_per_token: 0,
            mtp_drafts: 0,
            state_gb: 0.0,
        }
    }
}

impl FeedModel {
    pub fn label(&self) -> String {
        format!("model {}", self.id)
    }

    /// The model shape whose own engine runs it, or `None` for the Upstream engine.
    pub fn shape(&self) -> Option<&str> {
        shape_of_family(&self.family)
    }

    /// Alternative references accepted by [`Feed::find_model`]: its label and
    /// its display title.
    pub fn aliases(&self) -> Vec<String> {
        let mut out = vec![self.label()];
        if !self.title.is_empty() {
            out.push(self.title.clone());
        }
        out
    }

    /// Whether `reference` names this model by id (case-insensitive) or alias.
    pub fn matches_reference(&self, reference: &str) -> bool {
        let wanted = reference.trim();
        self.id.eq_ignore_ascii_case(wanted)
            || self
                .aliases()
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(wanted))
    }

    pub fn to_dict(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// The runtime component (Control) archive entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct ControlPackage {
    pub version: String,
    pub platform: String,
    pub url: String,
    pub format: String,
    pub size: u64,
    pub sha256: String,
    pub installed_bytes: u64,
    pub entry: String,
}

impl Default for ControlPackage {
    fn default() -> Self {
        Self {
            version: String::new(),
            platform: String::new(),
            url: String::new(),
            format: String::new(),
            size: 0,
            sha256: String::new(),
            installed_bytes: 0,
            entry: crate::legacy_compat::CONTROL_ENTRY.to_string(),
        }
    }
}

impl ControlPackage {
    pub fn label(&self) -> String {
        format!("control {} {}", self.version, self.platform)
    }
}

/// One platform entry of the desktop app release. The Python class keeps
/// these as plain dicts; the fields are the same (`target` is the feed's
/// Tauri target key that produced this entry).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct AppPlatformEntry {
    pub url: String,
    pub signature: String,
    pub sha256: String,
    pub size: i64,
    pub target: String,
}

/// The `app` release member.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct AppRelease {
    pub version: String,
    pub notes: String,
    pub pub_date: String,
    pub platforms: BTreeMap<String, AppPlatformEntry>,
}

impl AppRelease {
    pub fn for_platform(&self, platform: &str) -> Option<&AppPlatformEntry> {
        self.platforms.get(platform)
    }
}

/// The parsed release feed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct Feed {
    pub sequence: u64,
    pub channel: String,
    pub generated_at: String,
    pub expires_at: Option<String>,
    pub app: Option<AppRelease>,
    pub control: Vec<ControlPackage>,
    pub engine: Vec<EnginePackage>,
    /// Where the feed was read from (base for relative URLs).
    pub source: String,
    /// Who signed it.
    pub key_id: String,
    /// Exact bytes of the document (not part of feed JSON).
    #[serde(skip)]
    pub raw: Vec<u8>,
    /// Entries of a kind this Control does not know, one plain line each.
    pub skipped: Vec<String>,
    pub drafters: Vec<DrafterPackage>,
    pub models: Vec<FeedModel>,
    /// One plain line for each malformed or repeated model entry.
    pub models_dropped: Vec<String>,
    /// The detached signature that went with `raw` (filled by the fetch path).
    #[serde(skip)]
    pub signature: Vec<u8>,
    pub shape_engines: Vec<EnginePackage>,
}

impl Feed {
    /// Parse a feed payload strictly, except for the two lenient members the
    /// Python parser keeps lenient: unknown known-kind entries are skipped and
    /// malformed model entries are dropped with a line.
    pub fn parse(payload: &[u8], source: &str, key_id: &str) -> Result<Self, FeedError> {
        parse_feed(payload, source, key_id)
    }

    /// Engines matching `reference` by id (label) or alias.
    pub fn engines_matching(&self, reference: &str) -> Vec<&EnginePackage> {
        let wanted = reference.trim();
        let exact: Vec<&EnginePackage> = self
            .engine
            .iter()
            .filter(|package| package.id().eq_ignore_ascii_case(wanted))
            .collect();
        if !exact.is_empty() {
            return exact;
        }
        self.engine
            .iter()
            .filter(|package| package.matches_reference(wanted))
            .collect()
    }

    /// The one engine named by id or alias; no match and an ambiguous alias
    /// are validation errors.
    pub fn find_engine(&self, reference: &str) -> Result<&EnginePackage, FeedError> {
        let found = self.engines_matching(reference);
        lookup_one(found, reference, "engine", "id")
    }

    /// Models matching `reference` by id or alias (label, title).
    pub fn models_matching(&self, reference: &str) -> Vec<&FeedModel> {
        let wanted = reference.trim();
        let exact: Vec<&FeedModel> = self
            .models
            .iter()
            .filter(|model| model.id == wanted)
            .collect();
        if !exact.is_empty() {
            return exact;
        }
        self.models
            .iter()
            .filter(|model| model.matches_reference(wanted))
            .collect()
    }

    /// The one model named by id or alias; no match and an ambiguous alias
    /// are validation errors.
    pub fn find_model(&self, reference: &str) -> Result<&FeedModel, FeedError> {
        let found = self.models_matching(reference);
        lookup_one(found, reference, "model", "id")
    }

    /// The channel guard of `verify_and_parse`.
    pub fn check_channel(&self, channel: &str) -> Result<(), FeedError> {
        if self.channel != channel {
            return Err(FeedError::invalid(format!(
                "the feed is for the {} channel, this PC follows {}",
                py_repr_string(&self.channel),
                py_repr_string(channel)
            )));
        }
        Ok(())
    }

    /// Whether the feed is expired by the supplied clock. A missing or
    /// unparseable expiry is not expired (the parser validated it already).
    pub fn is_expired_at(&self, now: DateTime<Utc>) -> bool {
        self.expires_at
            .as_deref()
            .and_then(parse_timestamp)
            .is_some_and(|expires| expires < now)
    }

    /// The downgrade guard of `verify_and_parse`: a feed older than the last
    /// accepted sequence is refused with [`FeedError::Downgrade`].
    pub fn check_sequence(&self, last_sequence: Option<u64>) -> Result<(), FeedError> {
        if let Some(accepted) = last_sequence {
            if self.sequence < accepted {
                return Err(FeedError::Downgrade {
                    message: format!(
                        "the update feed is older than the one already accepted (sequence {} < {accepted}); refusing a replayed feed",
                        self.sequence
                    ),
                    sequence: self.sequence,
                    accepted,
                });
            }
        }
        Ok(())
    }
}

fn lookup_one<'a, T>(
    found: Vec<&'a T>,
    reference: &str,
    kind: &str,
    noun: &str,
) -> Result<&'a T, FeedError> {
    match found.len() {
        0 => Err(FeedError::invalid(format!(
            "no {kind} called '{}'",
            reference.trim()
        ))),
        1 => Ok(found[0]),
        count => Err(FeedError::invalid(format!(
            "'{}' matches {count} {kind}s; use the {noun}",
            reference.trim()
        ))),
    }
}

// --------------------------------------------------------------------------- versions and timestamps

/// Parse a strict feed version (`0.1.46` or `0.1.46.1`) into a 4-tuple.
pub fn version_key(value: &str) -> Result<[u64; 4], FeedError> {
    let bad = || {
        FeedError::invalid(format!(
            "{} is not a version number (expected like 0.1.46 or 0.1.46.1)",
            py_repr_string(value)
        ))
    };
    let parts: Vec<&str> = value.split('.').collect();
    if parts.len() != 3 && parts.len() != 4 {
        return Err(bad());
    }
    let mut key = [0u64; 4];
    for (index, part) in parts.iter().enumerate() {
        if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(bad());
        }
        key[index] = part.parse::<u64>().map_err(|_| bad())?;
    }
    Ok(key)
}

fn version_key_value(value: &Value) -> Result<[u64; 4], FeedError> {
    match value {
        Value::String(text) => version_key(text),
        other => Err(FeedError::invalid(format!(
            "{} is not a version number (expected like 0.1.46 or 0.1.46.1)",
            py_repr(Some(other))
        ))),
    }
}

/// Installed app versions may carry a pre-release (`0.2.0-beta`); the suffix
/// sorts below the same number without it. Feed versions stay strict.
pub fn app_version_key(value: &str) -> Result<[u64; 5], FeedError> {
    let bad = || {
        FeedError::invalid(format!(
            "{} is not a version number (expected like 0.2.0 or 0.2.0-beta)",
            py_repr_string(value)
        ))
    };
    let (base, dash, pre) = match value.find('-') {
        Some(index) => (&value[..index], true, &value[index + 1..]),
        None => (value, false, ""),
    };
    if dash && (pre.is_empty() || !pre.chars().all(|c| c.is_ascii_alphanumeric() || c == '.')) {
        return Err(bad());
    }
    let key = version_key(base).map_err(|_| bad())?;
    Ok([key[0], key[1], key[2], key[3], u64::from(!dash)])
}

/// Parse an ISO-8601-like timestamp the way Python's `datetime.fromisoformat`
/// does for feed timestamps: a missing timezone is UTC.
pub fn parse_timestamp(value: &str) -> Option<DateTime<Utc>> {
    let text = value.replace('Z', "+00:00");
    if let Ok(parsed) = DateTime::parse_from_rfc3339(&text) {
        return Some(parsed.with_timezone(&Utc));
    }
    for format in [
        "%Y-%m-%dT%H:%M:%S%.f%:z",
        "%Y-%m-%dT%H:%M:%S%.f%z",
        "%Y-%m-%dT%H:%M%:z",
        "%Y-%m-%dT%H:%M%z",
        "%Y-%m-%d %H:%M:%S%.f%:z",
        "%Y-%m-%d %H:%M:%S%.f%z",
        "%Y-%m-%d %H:%M%:z",
        "%Y-%m-%d %H:%M%z",
    ] {
        if let Ok(parsed) = DateTime::parse_from_str(&text, format) {
            return Some(parsed.with_timezone(&Utc));
        }
    }
    for format in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ] {
        if let Ok(parsed) = NaiveDateTime::parse_from_str(&text, format) {
            return Some(parsed.and_utc());
        }
    }
    if let Ok(date) = NaiveDate::parse_from_str(&text, "%Y-%m-%d") {
        return date.and_hms_opt(0, 0, 0).map(|naive| naive.and_utc());
    }
    None
}

// --------------------------------------------------------------------------- small JSON helpers

fn invalid(message: impl Into<String>) -> FeedError {
    FeedError::invalid(message)
}

fn decode_utf8_sig(payload: &[u8]) -> Option<&str> {
    let bytes = payload.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(payload);
    std::str::from_utf8(bytes).ok()
}

fn decode_json(payload: &[u8]) -> Option<Value> {
    let text = decode_utf8_sig(payload)?;
    serde_json::from_str::<Value>(text).ok()
}

fn py_repr_string(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(value.len() + 2);
    out.push(quote);
    for c in value.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn py_repr(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::String(text)) => py_repr_string(text),
        Some(Value::Bool(true)) => "True".to_string(),
        Some(Value::Bool(false)) => "False".to_string(),
        Some(other) => other.to_string(),
    }
}

fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_none_or(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// `str(value or default)`: missing, null and falsy values give `default`.
fn str_or_default(value: Option<&Value>, default: &str) -> String {
    match value {
        None | Some(Value::Null) => default.to_string(),
        Some(value) if !py_truthy(value) => default.to_string(),
        Some(value) => py_str(value),
    }
}

fn need_str<'a>(
    object: &'a Map<String, Value>,
    key: &str,
    where_: &str,
) -> Result<&'a str, FeedError> {
    match object.get(key) {
        Some(Value::String(text)) => Ok(text),
        _ => Err(invalid(format!("the feed's {where_} has no valid {key}"))),
    }
}

fn json_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                Some(int)
            } else {
                number.as_u64().and_then(|int| i64::try_from(int).ok())
            }
        }
        _ => None,
    }
}

fn need_int(object: &Map<String, Value>, key: &str, where_: &str) -> Result<i64, FeedError> {
    object
        .get(key)
        .and_then(json_int)
        .ok_or_else(|| invalid(format!("the feed's {where_} has no valid {key}")))
}

fn json_number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        _ => None,
    }
}

/// A finite number in `[low, high]`; `default` applies when the key is missing.
fn number_in(value: Option<&Value>, default: Option<f64>, low: f64, high: f64) -> Option<f64> {
    let number = match value {
        Some(value) => json_number(value)?,
        None => default?,
    };
    if low <= number && number <= high {
        Some(number)
    } else {
        None
    }
}

fn hex64(value: Option<&Value>, where_: &str) -> Result<String, FeedError> {
    if let Some(Value::String(text)) = value {
        if text.len() == 64 && text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Ok(text.to_ascii_lowercase());
        }
    }
    Err(invalid(format!("the feed's {where_} has no valid sha256")))
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
}

fn skip_if(
    skipped: &mut Option<&mut Vec<String>>,
    what: &str,
    reason: &str,
) -> Result<(), FeedError> {
    match skipped.as_mut() {
        None => Err(invalid(format!("the update feed lists {what}, {reason}"))),
        Some(lines) => {
            lines.push(format!(
                concat!(
                    "The update feed lists {what}, {reason}: skipped (a newer Str",
                    "ata may use it)."
                ),
                what = what,
                reason = reason
            ));
            Ok(())
        }
    }
}

fn reborrow<'a>(skipped: &'a mut Option<&mut Vec<String>>) -> Option<&'a mut Vec<String>> {
    match skipped.as_mut() {
        Some(lines) => Some(&mut **lines),
        None => None,
    }
}

// --------------------------------------------------------------------------- names and shapes

fn static_regex<'a>(slot: &'a OnceLock<Regex>, pattern: &str) -> &'a Regex {
    slot.get_or_init(|| Regex::new(pattern).expect("static regular expression"))
}

fn model_id_ok(value: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    static_regex(&RE, r"^[a-z0-9][a-z0-9.-]{1,39}$").is_match(value)
}

fn model_family_ok(value: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    static_regex(&RE, r"^[a-z0-9_]{2,32}$").is_match(value)
}

fn model_repo_ok(value: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    static_regex(
        &RE,
        r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$",
    )
    .is_match(value)
}

fn model_revision_ok(value: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    static_regex(&RE, r"^[0-9a-f]{40}$").is_match(value)
}

fn model_quant_ok(value: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    static_regex(&RE, r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$").is_match(value)
}

fn shape_name_ok(value: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    static_regex(&RE, r"^[a-z][a-z0-9_]{1,21}[a-z0-9]$").is_match(value)
}

fn preset_id_ok(value: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    static_regex(&RE, r"^[0-9a-f]{32}$").is_match(value)
}

/// The component id of a model shape (`q4_lite` -> `upstream-q4-lite`).
pub fn shape_component_id(shape: &str) -> String {
    if shape == INKLING_SHAPE {
        crate::legacy_compat::INKLING_ID.to_string()
    } else {
        format!(
            "{}-{}",
            crate::legacy_compat::PREFIX,
            shape.replace('_', "-")
        )
    }
}

/// Is `shape` a name this Control accepts for a model shape?
pub fn valid_shape(shape: &str) -> bool {
    shape_name_ok(shape)
        && !shape.contains("__")
        && !RESERVED_SHAPE_COMPONENTS.contains(&shape_component_id(shape).as_str())
}

/// `qwen4exp_q4_lite` -> `q4_lite`; `None` for `qwen4exp` and other families.
pub fn shape_of_family(family: &str) -> Option<&str> {
    let shape = family.strip_prefix(SHAPE_FAMILY_PREFIX)?;
    if valid_shape(shape) {
        Some(shape)
    } else {
        None
    }
}

// --------------------------------------------------------------------------- entry parsers

/// Parse one `engine` entry strictly (unknown platform/backend/format is an
/// error, as for a direct caller of `_engine_package` in Python).
pub fn engine_package_from_value(item: &Value) -> Result<EnginePackage, FeedError> {
    engine_package_impl(item, None)?.ok_or_else(|| {
        FeedError::invalid(concat!(
            "the update feed lists an engine that this Str",
            "ata does not know"
        ))
    })
}

/// Parse one `engine` entry leniently-by-kind: an unknown platform, backend or
/// archive format is appended to `skipped` and yields `None`.
pub fn engine_package_from_value_lenient(
    item: &Value,
    skipped: &mut Vec<String>,
) -> Result<Option<EnginePackage>, FeedError> {
    let mut slot = Some(skipped);
    engine_package_impl(item, reborrow(&mut slot))
}

fn engine_package_impl(
    item: &Value,
    mut skipped: Option<&mut Vec<String>>,
) -> Result<Option<EnginePackage>, FeedError> {
    let object = item
        .as_object()
        .ok_or_else(|| invalid("an engine entry in the feed is not an object"))?;
    let where_ = format!("engine entry {}", py_repr(object.get("version")));
    let version = need_str(object, "version", &where_)?;
    version_key(version)?;
    let platform = need_str(object, "platform", &where_)?;
    let backend = need_str(object, "backend", &where_)?;
    let variant = str_or_default(object.get("variant"), "");
    let variant_suffix = match object.get("variant") {
        Some(value) if py_truthy(value) => format!("-{}", py_str(value)),
        _ => String::new(),
    };
    let label = format!("{version} {platform}-{backend}{variant_suffix}");

    if !PLATFORMS.contains(&platform) {
        skip_if(
            &mut skipped,
            &format!("engine {label}"),
            &format!(
                concat!("for a platform this Str", "ata does not know ({platform})"),
                platform = platform
            ),
        )?;
        return Ok(None);
    }
    if !BACKENDS.contains(&backend) {
        skip_if(
            &mut skipped,
            &format!("engine {label}"),
            &format!(
                concat!("for a backend this Str", "ata does not know ({backend})"),
                backend = backend
            ),
        )?;
        return Ok(None);
    }
    let raw_archs = match object.get("archs") {
        Some(Value::Array(items)) => items,
        _ => {
            return Err(invalid(format!(
                "the feed's {where_} needs a list of archs"
            )));
        }
    };
    let mut archs = Vec::with_capacity(raw_archs.len());
    for arch in raw_archs {
        match arch {
            Value::String(text) if !text.is_empty() => archs.push(text.clone()),
            _ => {
                return Err(invalid(format!(
                    "the feed's {where_} needs a list of archs"
                )));
            }
        }
    }
    if backend != "cpu" && archs.is_empty() {
        return Err(invalid(format!(
            "the feed's {where_} needs a list of archs"
        )));
    }

    let mut min_driver = BTreeMap::new();
    if let Some(value) = object.get("min_driver") {
        if py_truthy(value) {
            let map = value
                .as_object()
                .ok_or_else(|| invalid(format!("the feed's {where_} has an invalid min_driver")))?;
            for (key, value) in map {
                let text = value.as_str().ok_or_else(|| {
                    invalid(format!("the feed's {where_} has an invalid min_driver"))
                })?;
                min_driver.insert(key.clone(), text.to_string());
            }
        }
    }

    let format = need_str(object, "format", &where_)?;
    if !FORMATS.contains(&format) {
        skip_if(
            &mut skipped,
            &format!("engine {label}"),
            &format!(
                concat!(
                    "in an archive format this Str",
                    "ata does not know ({format})"
                ),
                format = format
            ),
        )?;
        return Ok(None);
    }
    let size = need_int(object, "size", &where_)?;
    let installed_bytes = need_int(object, "installed_bytes", &where_)?;
    if size <= 0 || installed_bytes <= 0 {
        return Err(invalid(format!(
            "the feed's {where_} declares a size that cannot be a real file"
        )));
    }
    let min_runtime = match object.get("min_runtime") {
        None | Some(Value::Null) => None,
        Some(value) => {
            version_key_value(value)?;
            match value {
                Value::String(text) => Some(text.clone()),
                _ => None,
            }
        }
    };
    let build_id = need_str(object, "build_id", &where_)?;
    let url = need_str(object, "url", &where_)?;
    let sha256 = hex64(object.get("sha256"), &where_)?;
    let manifest_sha256 = hex64(object.get("manifest_sha256"), &where_)?;
    let notes = str_or_default(object.get("notes"), "");
    let features = match object.get("features") {
        Some(Value::Array(items)) => Some(
            items
                .iter()
                .filter_map(|value| value.as_str().map(str::to_string))
                .collect(),
        ),
        _ => None,
    };

    Ok(Some(EnginePackage {
        version: version.to_string(),
        platform: platform.to_string(),
        backend: backend.to_string(),
        variant,
        archs,
        min_driver,
        min_runtime,
        build_id: build_id.to_string(),
        url: url.to_string(),
        format: format.to_string(),
        size: size as u64,
        sha256,
        manifest_sha256,
        installed_bytes: installed_bytes as u64,
        notes,
        shape: String::new(),
        features,
    }))
}

fn control_package(
    item: &Value,
    version: &str,
    skipped: &mut Option<&mut Vec<String>>,
) -> Result<Option<ControlPackage>, FeedError> {
    let object = item
        .as_object()
        .ok_or_else(|| invalid("a control entry in the feed is not an object"))?;
    let platform = need_str(object, "platform", "control entry")?;
    if !PLATFORMS.contains(&platform) {
        skip_if(
            skipped,
            &format!("Control {version} {platform}"),
            concat!("for a platform this Str", "ata does not know"),
        )?;
        return Ok(None);
    }
    let format = need_str(object, "format", "control entry")?;
    if !FORMATS.contains(&format) {
        skip_if(
            skipped,
            &format!("Control {version} {platform}"),
            &format!(
                concat!(
                    "in an archive format this Str",
                    "ata does not know ({format})"
                ),
                format = format
            ),
        )?;
        return Ok(None);
    }
    let size = need_int(object, "size", "control entry")?;
    let installed_bytes = need_int(object, "installed_bytes", "control entry")?;
    if size <= 0 || installed_bytes <= 0 {
        return Err(invalid(
            "the feed's control entry declares a size that cannot be a real file",
        ));
    }
    Ok(Some(ControlPackage {
        version: version.to_string(),
        platform: platform.to_string(),
        url: need_str(object, "url", "control entry")?.to_string(),
        format: format.to_string(),
        size: size as u64,
        sha256: hex64(object.get("sha256"), "control entry")?,
        installed_bytes: installed_bytes as u64,
        entry: str_or_default(object.get("entry"), crate::legacy_compat::CONTROL_ENTRY),
    }))
}

fn drafter_package(item: &Value) -> Result<DrafterPackage, FeedError> {
    let object = item
        .as_object()
        .ok_or_else(|| invalid("a drafter entry in the feed is not an object"))?;
    let where_ = format!("drafter entry {}", py_repr(object.get("name")));
    let name = need_str(object, "name", &where_)?;
    if name.contains('/') || name.contains('\\') || name.starts_with('.') {
        return Err(invalid(format!(
            "the feed's {where_} has a name that is not a plain file name"
        )));
    }
    let size = need_int(object, "size", &where_)?;
    if size <= 0 {
        return Err(invalid(format!(
            "the feed's {where_} declares a size that cannot be a real file"
        )));
    }
    let raw_backends = match object.get("backends") {
        Some(Value::Array(items)) if !items.is_empty() => items,
        _ => {
            return Err(invalid(format!(
                "the feed's {where_} needs a list of backends"
            )));
        }
    };
    let mut backends = Vec::with_capacity(raw_backends.len());
    for backend in raw_backends {
        match backend {
            Value::String(text) if !text.is_empty() => backends.push(text.clone()),
            _ => {
                return Err(invalid(format!(
                    "the feed's {where_} needs a list of backends"
                )));
            }
        }
    }
    Ok(DrafterPackage {
        name: name.to_string(),
        version: str_or_default(object.get("version"), ""),
        url: need_str(object, "url", &where_)?.to_string(),
        size: size as u64,
        sha256: hex64(object.get("sha256"), &where_)?,
        backends,
        base: str_or_default(object.get("base"), ""),
        licence: str_or_default(object.get("licence"), ""),
        notes: str_or_default(object.get("notes"), ""),
    })
}

fn model_text(
    object: &Map<String, Value>,
    key: &str,
    where_: &str,
    limit: usize,
    required: bool,
) -> Result<String, FeedError> {
    let value = object.get(key);
    let value = match value {
        None | Some(Value::Null) if !required => return Ok(String::new()),
        None => return Err(invalid(format!("the feed's {where_} has no valid {key}"))),
        Some(value) => value,
    };
    let text = match value {
        Value::String(text) => text,
        _ => return Err(invalid(format!("the feed's {where_} has no valid {key}"))),
    };
    if (required && text.trim().is_empty())
        || text.chars().count() > limit
        || text.chars().any(|c| (c as u32) < 32)
    {
        return Err(invalid(format!("the feed's {where_} has no valid {key}")));
    }
    Ok(text.trim().to_string())
}

fn model_file(item: &Value, where_: &str) -> Result<ModelFile, FeedError> {
    let object = item.as_object().ok_or_else(|| {
        invalid(format!(
            "the feed's {where_} lists a file that is not an object"
        ))
    })?;
    let name = need_str(object, "name", where_)?;
    if name.contains('/')
        || name.contains('\\')
        || name.starts_with('.')
        || !name.to_ascii_lowercase().ends_with(".gguf")
    {
        return Err(invalid(format!(
            "the feed's {where_} has a file name that is not a plain .gguf name"
        )));
    }
    let size = need_int(object, "size", where_)?;
    if size <= 0 {
        return Err(invalid(format!(
            "the feed's {where_} declares a size that cannot be a real file"
        )));
    }
    let mut path = String::new();
    match object.get("path") {
        None | Some(Value::Null) => {}
        Some(Value::String(value)) => {
            let segments: Vec<&str> = value.split('/').collect();
            let bad = value.is_empty()
                || value.starts_with('/')
                || value.starts_with('.')
                || value.contains('\\')
                || segments.contains(&"..")
                || segments.last().copied() != Some(name);
            if bad {
                return Err(invalid(format!(
                    "the feed's {where_} has a file path that does not end in the file's name"
                )));
            }
            path = value.clone();
        }
        Some(_) => {
            return Err(invalid(format!(
                "the feed's {where_} has a file path that does not end in the file's name"
            )));
        }
    }
    Ok(ModelFile {
        name: name.to_string(),
        size: size as u64,
        sha256: hex64(object.get("sha256"), where_)?,
        path,
    })
}

/// Parse one `models.packages` entry strictly. Any fault is a [`FeedError`];
/// the `models` member parser drops that entry and continues.
pub fn model_from_value(item: &Value) -> Result<FeedModel, FeedError> {
    let object = item
        .as_object()
        .ok_or_else(|| invalid("a model entry in the feed is not an object"))?;
    let ident_value = object.get("id");
    let where_ = format!("model entry {}", py_repr(ident_value));
    let ident = match ident_value {
        Some(Value::String(text))
            if model_id_ok(text) && !text.ends_with('-') && !text.ends_with('.') =>
        {
            text
        }
        _ => {
            return Err(invalid(format!("the feed's {where_} has no valid id")));
        }
    };
    let family = need_str(object, "family", &where_)?;
    if !model_family_ok(family) {
        return Err(invalid(format!("the feed's {where_} has no valid family")));
    }
    if family.starts_with(SHAPE_FAMILY_PREFIX) && shape_of_family(family).is_none() {
        let shape = &family[SHAPE_FAMILY_PREFIX.len()..];
        return Err(invalid(format!(
            "the feed's {where_} names a model shape that is not a valid name ({})",
            py_repr_string(shape)
        )));
    }
    let repo = need_str(object, "repo", &where_)?;
    if !model_repo_ok(repo) || repo.contains("..") {
        return Err(invalid(format!("the feed's {where_} has no valid repo")));
    }
    let revision = need_str(object, "revision", &where_)?;
    if !model_revision_ok(revision) {
        return Err(invalid(format!(
            "the feed's {where_} needs the repository's pinned revision (40 hex digits)"
        )));
    }
    let licence_url = need_str(object, "licence_url", &where_)?;
    if !licence_url.starts_with("https://") || licence_url.chars().any(char::is_whitespace) {
        return Err(invalid(format!(
            "the feed's {where_} needs an https licence_url"
        )));
    }
    let drafter = match object.get("drafter") {
        None => "none",
        Some(Value::String(value)) if value == "mtp" || value == "none" => value.as_str(),
        Some(value) => {
            return Err(invalid(format!(
                "the feed's {where_} has an unknown drafter {}",
                py_repr(Some(value))
            )));
        }
    };
    let context = match object.get("context") {
        None => 0,
        Some(value) => json_int(value)
            .filter(|context| (0..=4_194_304).contains(context))
            .ok_or_else(|| invalid(format!("the feed's {where_} has no valid context")))?,
    };
    let min_engine = match object.get("min_engine") {
        None => String::new(),
        Some(Value::String(text)) if text.is_empty() => String::new(),
        Some(Value::String(text)) => {
            version_key(text)?;
            text.clone()
        }
        Some(value) if !py_truthy(value) => String::new(),
        Some(value) => {
            version_key_value(value)?;
            String::new()
        }
    };
    let pictures = match object.get("pictures") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(invalid(format!(
                "the feed's {where_} has no valid pictures flag"
            )));
        }
    };
    let mmproj = match object.get("mmproj") {
        None | Some(Value::Null) => None,
        Some(value) => Some(model_file(value, &where_)?),
    };
    if pictures && mmproj.is_none() {
        return Err(invalid(format!(
            "the feed's {where_} offers pictures but lists no mmproj file"
        )));
    }
    let raw_quants = match object.get("quants") {
        Some(Value::Array(items)) if !items.is_empty() => items,
        _ => {
            return Err(invalid(format!("the feed's {where_} lists no quants")));
        }
    };
    let mut quants: Vec<ModelQuant> = Vec::with_capacity(raw_quants.len());
    let mut seen_quants: HashSet<String> = HashSet::new();
    let mut seen_files: HashSet<String> = HashSet::new();
    for quant in raw_quants {
        let quant_object = quant.as_object().ok_or_else(|| {
            invalid(format!(
                "the feed's {where_} has a quant that is not an object"
            ))
        })?;
        let quant_name = match quant_object.get("name") {
            Some(Value::String(text)) if model_quant_ok(text) && !seen_quants.contains(text) => {
                text
            }
            _ => {
                return Err(invalid(format!(
                    "the feed's {where_} has a quant without a valid, unique name"
                )));
            }
        };
        seen_quants.insert(quant_name.clone());
        let quant_where = format!("{where_} quant {}", py_repr_string(quant_name));
        let raw_files = match quant_object.get("files") {
            Some(Value::Array(items)) if !items.is_empty() => items,
            _ => {
                return Err(invalid(format!("the feed's {quant_where} lists no files")));
            }
        };
        let mut files = Vec::with_capacity(raw_files.len());
        for file in raw_files {
            files.push(model_file(file, &quant_where)?);
        }
        let mut names_in_quant: HashSet<&str> = HashSet::new();
        for file in &files {
            if !names_in_quant.insert(file.name.as_str()) {
                return Err(invalid(format!(
                    "the feed's {quant_where} lists a file twice"
                )));
            }
        }
        for file in &files {
            if !seen_files.insert(file.name.clone()) {
                return Err(invalid(format!(
                    "the feed's {quant_where} reuses the file name {} of another quant",
                    py_repr_string(&file.name)
                )));
            }
        }
        let ram_gb = number_in(quant_object.get("ram_gb"), None, 0.001, 4096.0);
        let arena_gb = number_in(quant_object.get("arena_gb"), Some(0.0), 0.0, 4096.0);
        let (Some(ram_gb), Some(arena_gb)) = (ram_gb, arena_gb) else {
            return Err(invalid(format!(
                "the feed's {quant_where} has no valid ram_gb or arena_gb"
            )));
        };
        let about = model_text(quant_object, "about", &quant_where, 400, false)?;
        quants.push(ModelQuant {
            name: quant_name.clone(),
            about,
            ram_gb,
            arena_gb,
            files,
        });
    }
    if let Some(mmproj) = &mmproj {
        if seen_files.contains(&mmproj.name) {
            return Err(invalid(format!(
                "the feed's {where_} uses the mmproj file name for a model file"
            )));
        }
    }
    let default_drafts = if drafter == "mtp" { 2 } else { 0 };
    let kv = object
        .get("kv_bytes_per_token")
        .map_or(Some(0), json_int)
        .filter(|value| *value >= 0);
    let drafts = match object.get("mtp_drafts") {
        None => Some(default_drafts),
        Some(value) => json_int(value),
    }
    .filter(|value| (0..=8).contains(value));
    let state_gb = number_in(object.get("state_gb"), Some(0.0), 0.0, 64.0);
    let (Some(kv), Some(drafts), Some(state_gb)) = (kv, drafts, state_gb) else {
        return Err(invalid(format!(
            "the feed's {where_} has an invalid kv_bytes_per_token, mtp_drafts or state_gb"
        )));
    };
    if family == "qwen35moe" && kv <= 0 {
        return Err(invalid(format!(
            "the feed's {where_} (family qwen35moe) needs kv_bytes_per_token"
        )));
    }
    let title = model_text(object, "title", &where_, 80, true)?;
    let by = model_text(object, "by", &where_, 160, true)?;
    let about = model_text(object, "about", &where_, 400, false)?;
    let licence = model_text(object, "licence", &where_, 120, true)?;
    Ok(FeedModel {
        id: ident.to_string(),
        title,
        by,
        about,
        licence,
        licence_url: licence_url.to_string(),
        family: family.to_string(),
        repo: repo.to_string(),
        revision: revision.to_string(),
        quants,
        mmproj,
        pictures,
        drafter: drafter.to_string(),
        context: context as u64,
        min_engine,
        kv_bytes_per_token: kv as u64,
        mtp_drafts: drafts as u64,
        state_gb,
    })
}

/// The `models` member, leniently by entry: the well-formed models and one
/// plain line for each entry left out. A member of the wrong shape is
/// ignored whole with one line. Never refuses the feed.
pub fn parse_models_member(raw: Option<&Value>) -> (Vec<FeedModel>, Vec<String>) {
    let mut dropped = Vec::new();
    let raw = match raw {
        None | Some(Value::Null) => return (Vec::new(), dropped),
        Some(raw) => raw,
    };
    let packages = match raw {
        Value::Object(object) => match object.get("packages") {
            Some(Value::Array(items)) => items,
            _ => {
                dropped.push(
                    "The update feed's models member is not a list of models: ignored.".to_string(),
                );
                return (Vec::new(), dropped);
            }
        },
        _ => {
            dropped.push(
                "The update feed's models member is not a list of models: ignored.".to_string(),
            );
            return (Vec::new(), dropped);
        }
    };
    let mut out: Vec<FeedModel> = Vec::new();
    for item in packages {
        match model_from_value(item) {
            Ok(model) => {
                if out.iter().any(|existing| existing.id == model.id) {
                    dropped.push(format!(
                        "The update feed lists the model {} twice: the second one is skipped.",
                        py_repr_string(&model.id)
                    ));
                    continue;
                }
                out.push(model);
            }
            Err(error) => {
                let label = item.as_object().and_then(|object| object.get("id"));
                dropped.push(format!(
                    "The update feed lists a model ({}) that is not well-formed, so it is skipped: {error}",
                    py_repr(label)
                ));
            }
        }
    }
    (out, dropped)
}

fn parse_app_member(
    raw: &Value,
    skipped: &mut Option<&mut Vec<String>>,
) -> Result<AppRelease, FeedError> {
    let object = raw
        .as_object()
        .ok_or_else(|| invalid("the feed's app member is not an object"))?;
    let version = need_str(object, "version", "app entry")?;
    app_version_key(version)?;
    let platforms = object
        .get("platforms")
        .and_then(Value::as_object)
        .filter(|platforms| !platforms.is_empty())
        .ok_or_else(|| invalid("the feed's app entry lists no platforms"))?;
    let mut parsed = BTreeMap::new();
    for (target, entry) in platforms {
        let Some(platform) = platform_for_tauri_target(target) else {
            skip_if(
                skipped,
                &format!("the app for {target}"),
                concat!("a platform this Str", "ata does not know"),
            )?;
            continue;
        };
        let entry_object = entry.as_object().ok_or_else(|| {
            invalid(format!(
                "the feed's app entry for {} is not an object",
                py_repr_string(target)
            ))
        })?;
        parsed.insert(
            platform.to_string(),
            AppPlatformEntry {
                url: need_str(entry_object, "url", "app entry")?.to_string(),
                signature: need_str(entry_object, "signature", "app entry")?.to_string(),
                sha256: hex64(entry_object.get("sha256"), "app entry")?,
                size: need_int(entry_object, "size", "app entry")?,
                target: target.clone(),
            },
        );
    }
    Ok(AppRelease {
        version: version.to_string(),
        notes: str_or_default(object.get("notes"), ""),
        pub_date: str_or_default(object.get("pub_date"), ""),
        platforms: parsed,
    })
}

fn platform_for_tauri_target(target: &str) -> Option<&'static str> {
    let base = target.split("-nsis").next().unwrap_or(target);
    let base = base.split("-msi").next().unwrap_or(base);
    TAURI_TARGETS
        .iter()
        .find_map(|(platform, tauri)| (*tauri == base).then_some(*platform))
}

fn parse_control_member(
    raw: &Value,
    skipped: &mut Option<&mut Vec<String>>,
) -> Result<Vec<ControlPackage>, FeedError> {
    let object = raw
        .as_object()
        .ok_or_else(|| invalid("the feed's control member is not an object"))?;
    let version = need_str(object, "version", "control entry")?;
    version_key(version)?;
    let mut out = Vec::new();
    let packages = match object.get("packages") {
        None | Some(Value::Null) => None,
        Some(value) if !py_truthy(value) => None,
        Some(value) => Some(
            value
                .as_array()
                .ok_or_else(|| invalid("the feed's control member lists no packages"))?,
        ),
    };
    if let Some(packages) = packages {
        for item in packages {
            if let Some(package) = control_package(item, version, skipped)? {
                out.push(package);
            }
        }
    }
    Ok(out)
}

fn parse_engine_member(
    raw: &Value,
    skipped: &mut Option<&mut Vec<String>>,
) -> Result<Vec<EnginePackage>, FeedError> {
    let object = raw
        .as_object()
        .ok_or_else(|| invalid("the feed's engine member lists no packages"))?;
    let packages = object
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("the feed's engine member lists no packages"))?;
    let mut out = Vec::new();
    let mut seen: HashSet<(String, String, String, String)> = HashSet::new();
    for item in packages {
        if let Some(package) = engine_package_impl(item, reborrow(skipped))? {
            let ident = (
                package.version.clone(),
                package.platform.clone(),
                package.backend.clone(),
                package.variant.clone(),
            );
            if !seen.insert(ident) {
                return Err(invalid(format!(
                    "the feed lists engine {} twice",
                    package.label()
                )));
            }
            out.push(package);
        }
    }
    Ok(out)
}

fn parse_shape_engine_member(
    raw: &Value,
    skipped: &mut Option<&mut Vec<String>>,
) -> Result<Vec<EnginePackage>, FeedError> {
    let object = raw
        .as_object()
        .ok_or_else(|| invalid("the feed's shape_engines member lists no packages"))?;
    let packages = object
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("the feed's shape_engines member lists no packages"))?;
    let mut out = Vec::new();
    let mut seen: HashSet<(String, String, String, String, String)> = HashSet::new();
    for item in packages {
        let entry_object = item
            .as_object()
            .ok_or_else(|| invalid("a shape engine entry in the feed is not an object"))?;
        let shape = entry_object
            .get("shape")
            .and_then(Value::as_str)
            .filter(|shape| valid_shape(shape));
        let Some(shape) = shape else {
            skip_if(
                skipped,
                &format!(
                    "an engine for the model shape {}",
                    py_repr(entry_object.get("shape"))
                ),
                concat!("a shape name this Str", "ata does not accept"),
            )?;
            continue;
        };
        if let Some(mut package) = engine_package_impl(item, reborrow(skipped))? {
            package.shape = shape.to_string();
            let ident = (
                package.shape.clone(),
                package.version.clone(),
                package.platform.clone(),
                package.backend.clone(),
                package.variant.clone(),
            );
            if !seen.insert(ident) {
                return Err(invalid(format!(
                    "the feed lists the engine for {} {} twice",
                    package.shape,
                    package.label()
                )));
            }
            out.push(package);
        }
    }
    Ok(out)
}

fn parse_drafter_member(raw: &Value) -> Result<Vec<DrafterPackage>, FeedError> {
    let object = raw
        .as_object()
        .ok_or_else(|| invalid("the feed's drafters member lists no packages"))?;
    let packages = object
        .get("packages")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("the feed's drafters member lists no packages"))?;
    let mut out = Vec::new();
    let mut names = HashSet::new();
    for item in packages {
        let drafter = drafter_package(item)?;
        if !names.insert(drafter.name.clone()) {
            return Err(invalid("the feed lists a drafter twice"));
        }
        out.push(drafter);
    }
    Ok(out)
}

/// Parse a feed document strictly, except for the two lenient members Python
/// keeps lenient: unknown entries of a known kind are skipped with a line and
/// malformed model entries are dropped with a line.
pub fn parse_feed(payload: &[u8], source: &str, key_id: &str) -> Result<Feed, FeedError> {
    let data = decode_json(payload).ok_or_else(|| invalid("the update feed is not valid JSON"))?;
    let object = match &data {
        Value::Object(object) => object,
        _ => {
            return Err(invalid("the update feed has an unsupported schema_version"));
        }
    };
    let schema_ok = matches!(
        object.get("schema_version"),
        Some(Value::Number(number)) if number.as_f64() == Some(SCHEMA_VERSION as f64)
    );
    if !schema_ok {
        return Err(invalid("the update feed has an unsupported schema_version"));
    }
    let sequence = object
        .get("sequence")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("the update feed has no sequence number"))?;
    let channel = need_str(object, "channel", "header")?;
    let generated_at = need_str(object, "generated_at", "header")?;
    if parse_timestamp(generated_at).is_none() {
        return Err(invalid("the feed's generated_at is not a timestamp"));
    }
    let expires_at = match object.get("expires_at") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => {
            if parse_timestamp(text).is_none() {
                return Err(invalid("the feed's expires_at is not a timestamp"));
            }
            Some(text.clone())
        }
        Some(value) => {
            let text = py_str(value);
            if parse_timestamp(&text).is_none() {
                return Err(invalid("the feed's expires_at is not a timestamp"));
            }
            Some(text)
        }
    };

    let mut skipped_lines: Vec<String> = Vec::new();
    let mut skip_slot: Option<&mut Vec<String>> = Some(&mut skipped_lines);
    let app = match object.get("app") {
        None | Some(Value::Null) => None,
        Some(raw) => Some(parse_app_member(raw, &mut skip_slot)?),
    };
    let control = match object.get("control") {
        None | Some(Value::Null) => Vec::new(),
        Some(raw) => parse_control_member(raw, &mut skip_slot)?,
    };
    let engine = match object.get("engine") {
        None | Some(Value::Null) => Vec::new(),
        Some(raw) => parse_engine_member(raw, &mut skip_slot)?,
    };
    let shape_engines = match object.get("shape_engines") {
        None | Some(Value::Null) => Vec::new(),
        Some(raw) => parse_shape_engine_member(raw, &mut skip_slot)?,
    };
    let drafters = match object.get("drafters") {
        None | Some(Value::Null) => Vec::new(),
        Some(raw) => parse_drafter_member(raw)?,
    };
    let (models, models_dropped) = parse_models_member(object.get("models"));

    Ok(Feed {
        sequence,
        channel: channel.to_string(),
        generated_at: generated_at.to_string(),
        expires_at,
        app,
        control,
        engine,
        source: source.to_string(),
        key_id: key_id.to_string(),
        raw: payload.to_vec(),
        skipped: skipped_lines,
        drafters,
        models,
        models_dropped,
        signature: Vec::new(),
        shape_engines,
    })
}

// --------------------------------------------------------------------------- presets

/// The tuner block of a saved preset; unknown keys are preserved in `extra`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct PresetTuner {
    pub mode: String,
    pub version: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seconds: Option<f64>,
    pub outcome: Value,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The user's choices a preset was made for.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct PresetChoices {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub model_file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub kv: String,
    pub vision: bool,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub goal: String,
    pub reserve_mib: i64,
    #[serde(rename = "use", skip_serializing_if = "String::is_empty")]
    pub r#use: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub family: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u64>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The settings the tuner found: engine arguments, environment and
/// per-request defaults (values keep whatever JSON shape the tuner stored).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(default)]
pub struct PresetSettings {
    pub args: BTreeMap<String, Value>,
    pub env: BTreeMap<String, Value>,
    pub per_request: BTreeMap<String, Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// The re-check state of a preset.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct PresetRecheck {
    pub request_set: String,
    pub last_ok: Option<String>,
    pub last_ok_epoch: Option<f64>,
    pub last_result: Value,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for PresetRecheck {
    fn default() -> Self {
        Self {
            request_set: RECHECK_SET.to_string(),
            last_ok: None,
            last_ok_epoch: None,
            last_result: Value::Null,
            extra: BTreeMap::new(),
        }
    }
}

/// A saved tuning preset (`presets/*.json`). The open-ended measurement and
/// identity blocks stay `serde_json::Value` so a preset written by a newer
/// Upstream keeps every field; unknown top-level keys are kept in `extra`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Preset {
    pub schema: String,
    pub id: String,
    pub name: String,
    pub created: String,
    pub created_epoch: f64,
    pub tuner: PresetTuner,
    pub choices: PresetChoices,
    pub identity: Value,
    pub slot: String,
    pub settings: PresetSettings,
    pub answers: Value,
    pub baseline: Value,
    pub measured: Value,
    pub noise: Value,
    pub evidence: Value,
    pub recheck: PresetRecheck,
    pub previous: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active: Option<bool>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for Preset {
    fn default() -> Self {
        Self {
            schema: PRESET_SCHEMA.to_string(),
            id: String::new(),
            name: String::new(),
            created: String::new(),
            created_epoch: 0.0,
            tuner: PresetTuner::default(),
            choices: PresetChoices::default(),
            identity: Value::Null,
            slot: String::new(),
            settings: PresetSettings::default(),
            answers: Value::Null,
            baseline: Value::Null,
            measured: Value::Null,
            noise: Value::Null,
            evidence: Value::Null,
            recheck: PresetRecheck::default(),
            previous: None,
            active: None,
            extra: BTreeMap::new(),
        }
    }
}

impl Preset {
    /// Is this preset the active one for its slot (as `list_presets` marks it)?
    pub fn is_active(&self) -> bool {
        self.active.unwrap_or(false)
    }

    /// Parse a preset document from a JSON value (`import_preset` shape).
    pub fn from_value(value: &Value) -> Result<Self, PresetError> {
        preset_from_value(value)
    }

    /// Parse a preset document from bytes.
    pub fn parse(payload: &[u8]) -> Result<Self, PresetError> {
        parse_preset(payload)
    }
}

/// Is `id` a preset id (32 lowercase hex digits, as `_path` requires)?
pub fn is_valid_preset_id(id: &str) -> bool {
    preset_id_ok(id)
}

/// Parse a preset from an already decoded JSON value. The schema must be
/// [`PRESET_SCHEMA`] and the id must be a preset id; unknown fields are kept.
pub fn preset_from_value(value: &Value) -> Result<Preset, PresetError> {
    let object = value
        .as_object()
        .ok_or_else(|| PresetError::new(concat!("that file is not a Str", "ata preset")))?;
    if object.get("schema").and_then(Value::as_str) != Some(PRESET_SCHEMA) {
        return Err(PresetError::new(concat!(
            "that file is not a Str",
            "ata preset"
        )));
    }
    let preset: Preset = serde_json::from_value(value.clone()).map_err(|error| {
        PresetError::new(format!(
            concat!("that file is not a Str", "ata preset: {error}"),
            error = error
        ))
    })?;
    if !is_valid_preset_id(&preset.id) {
        return Err(PresetError::new("that is not a preset id"));
    }
    Ok(preset)
}

/// Parse a preset JSON document from bytes (UTF-8 with an optional BOM).
/// Mirrors `presets.load`: a document that is not valid JSON, not an object
/// or of another schema is "that preset does not exist".
pub fn parse_preset(payload: &[u8]) -> Result<Preset, PresetError> {
    let value =
        decode_json(payload).ok_or_else(|| PresetError::new("that preset does not exist"))?;
    let object = value
        .as_object()
        .ok_or_else(|| PresetError::new("that preset does not exist"))?;
    if object.get("schema").and_then(Value::as_str) != Some(PRESET_SCHEMA) {
        return Err(PresetError::new("that preset does not exist"));
    }
    let preset: Preset = serde_json::from_value(value)
        .map_err(|error| PresetError::new(format!("that preset does not exist: {error}")))?;
    if !is_valid_preset_id(&preset.id) {
        return Err(PresetError::new("that is not a preset id"));
    }
    Ok(preset)
}

/// Tolerant catalog reading (`list_presets`): values that are not presets of
/// this schema (or are not well-formed) are skipped, valid ones are returned
/// newest first by `created_epoch`.
pub fn parse_preset_list(values: &[Value]) -> Vec<Preset> {
    let mut presets: Vec<Preset> = values
        .iter()
        .filter_map(|value| preset_from_value(value).ok())
        .collect();
    presets.sort_by(|left, right| {
        right
            .created_epoch
            .partial_cmp(&left.created_epoch)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    presets
}

/// A preset by exact id, id prefix (at least 4 characters) or exact name
/// (case-insensitive), as `presets.find`. An exact id wins over the other
/// forms; a name match wins over a prefix match; an ambiguous result is an
/// error.
pub fn find_preset<'a>(presets: &'a [Preset], reference: &str) -> Result<&'a Preset, PresetError> {
    if let Some(exact) = presets.iter().find(|preset| preset.id == reference) {
        return Ok(exact);
    }
    let wanted = reference.to_lowercase();
    let by_name: Vec<&Preset> = presets
        .iter()
        .filter(|preset| preset.name.to_lowercase() == wanted)
        .collect();
    let found: Vec<&Preset> = if by_name.is_empty() {
        if reference.chars().count() < 4 {
            Vec::new()
        } else {
            presets
                .iter()
                .filter(|preset| preset.id.starts_with(reference))
                .collect()
        }
    } else {
        by_name
    };
    match found.len() {
        0 => Err(PresetError::new(format!("no preset called '{reference}'"))),
        1 => Ok(found[0]),
        count => Err(PresetError::new(format!(
            "'{reference}' matches {count} presets; use the id"
        ))),
    }
}

/// The presets whose `choices` JSON contains `model` (case-insensitive
/// substring), like `list_presets(model=...)`.
pub fn filter_presets_by_model<'a>(presets: &'a [Preset], model: &str) -> Vec<&'a Preset> {
    if model.is_empty() {
        return presets.iter().collect();
    }
    let wanted = model.to_lowercase();
    presets
        .iter()
        .filter(|preset| {
            serde_json::to_string(&preset.choices)
                .map(|choices| choices.to_lowercase().contains(&wanted))
                .unwrap_or(false)
        })
        .collect()
}

/// Validate and normalise a new preset name (`rename` rules): trimmed, 1 to
/// 80 characters, no CR, LF or NUL.
pub fn validate_preset_name(name: &str) -> Result<String, PresetError> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.chars().count() > 80
        || trimmed.contains('\r')
        || trimmed.contains('\n')
        || trimmed.contains('\0')
    {
        return Err(PresetError::new("choose a name of 1 to 80 characters"));
    }
    Ok(trimmed.to_string())
}

// --------------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const REV: &str = "0123456789abcdef0123456789abcdef01234567";
    const SHA_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const SHA_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const SHA_C: &str = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

    fn engine_json() -> Value {
        json!({
            "version": "0.2.12",
            "platform": "linux-x86_64",
            "backend": "cuda",
            "variant": "cuda13",
            "archs": ["sm_86"],
            "min_driver": {"nvidia": "570.0"},
            "min_runtime": "0.1.40",
            "build_id": "b1",
            "format": "tar.gz",
            "url": "engine.tar.gz",
            "size": 10,
            "sha256": SHA_A.to_uppercase(),
            "manifest_sha256": SHA_B,
            "installed_bytes": 20,
            "notes": "",
            "features": [concat!("str", "ata_on_main"), 7, concat!("str", "ata_tiers")],
            "future_field": true
        })
    }

    fn control_json() -> Value {
        json!({
            "platform": "linux-x86_64",
            "format": "tar.gz",
            "url": "control.tar.gz",
            "size": 10,
            "sha256": SHA_A,
            "installed_bytes": 20,
            "entry": crate::legacy_compat::CONTROL_ENTRY
        })
    }

    fn model_json() -> Value {
        json!({
            "id": "qwen4-test",
            "title": "Qwen4 Test",
            "by": "Qwen",
            "about": "a test model",
            "licence": "Apache 2.0",
            "licence_url": "https://huggingface.co/test/qwen4-test",
            "family": "qwen4exp",
            "repo": "test/Qwen4-Test-GGUF",
            "revision": REV,
            "pictures": true,
            "drafter": "mtp",
            "context": 131072,
            "min_engine": "0.2.12",
            "mmproj": {"name": "mmproj-F16.gguf", "size": 900, "sha256": SHA_C},
            "quants": [{
                "name": "Q4_K_M",
                "about": "4-bit",
                "ram_gb": 48,
                "arena_gb": 30.5,
                "files": [
                    {
                        "name": "Qwen4-Test-Q4_K_M-00001-of-00002.gguf",
                        "path": "Q4_K_M/Qwen4-Test-Q4_K_M-00001-of-00002.gguf",
                        "size": 1000,
                        "sha256": SHA_A.to_uppercase()
                    },
                    {
                        "name": "Qwen4-Test-Q4_K_M-00002-of-00002.gguf",
                        "path": "Q4_K_M/Qwen4-Test-Q4_K_M-00002-of-00002.gguf",
                        "size": 500,
                        "sha256": SHA_B
                    }
                ]
            }]
        })
    }

    fn feed_doc(members: Value) -> Value {
        let mut doc = json!({
            "schema_version": 1,
            "feed": concat!("str", "ata-updates"),
            "channel": "stable",
            "sequence": 1,
            "generated_at": "2026-11-06T00:00:00Z",
            "expires_at": null
        });
        if let (Some(base), Some(extra)) = (doc.as_object_mut(), members.as_object()) {
            for (key, value) in extra {
                base.insert(key.clone(), value.clone());
            }
        }
        doc
    }

    fn parse_doc(doc: &Value) -> Result<Feed, FeedError> {
        parse_feed(
            doc.to_string().as_bytes(),
            concat!("x/str", "ata-feed.json"),
            "k",
        )
    }

    fn preset_json(id: &str, name: &str, epoch: f64) -> Value {
        json!({
            "schema": PRESET_SCHEMA,
            "id": id,
            "name": name,
            "created": "2026-11-06T00:00:00+0000",
            "created_epoch": epoch,
            "tuner": {"mode": "quick", "version": "1", "seconds": 12.5, "outcome": "ok"},
            "choices": {
                "model": "qwen4-test",
                "quant": "Q4_K_M",
                "model_file": "/models/qwen4-test.gguf",
                "context": 131072,
                "kv": "int8",
                "vision": true,
                "goal": "room",
                "reserve_mib": 512,
                "use": "chat",
                "family": "flash-next",
                "concurrency": 2
            },
            "identity": {"hardware": {"hard": {"cpu": "arm64"}}},
            "slot": "slot-abc",
            "settings": {"args": {"--ctx": "131072"}, "env": {"FOO": "bar"}, "per_request": {"temperature": 0.7}},
            "answers": {"class": "exact", "fields": []},
            "baseline": {"args": {}, "decode_tok_s": 10.0},
            "measured": {"decode_tok_s": 12.0},
            "noise": {"aa_gap": 0.1},
            "evidence": {"arms": [], "notes": "fixture"},
            "recheck": {"request_set": RECHECK_SET, "last_ok": null, "last_ok_epoch": null, "last_result": null},
            "previous": null,
            "future_key": {"kept": true}
        })
    }

    #[test]
    fn parses_complete_feed_fixture_field_by_field() {
        let doc = feed_doc(json!({
            "app": {
                "version": "0.2.8-beta",
                "notes": "notes",
                "pub_date": "2026-11-01T00:00:00Z",
                "platforms": {
                    "windows-x86_64": {"url": "app.exe", "signature": "sig", "sha256": SHA_A, "size": 5},
                    "darwin-aarch64": {"url": "app.dmg", "signature": "sig2", "sha256": SHA_B, "size": 6}
                }
            },
            "control": {"version": "0.2.8", "packages": [control_json()]},
            "engine": {"packages": [engine_json()]},
            "shape_engines": {"packages": [{
                "shape": "q4_lite",
                "version": "0.2.12",
                "platform": "linux-x86_64",
                "backend": "cuda",
                "variant": "cuda13",
                "archs": ["sm_86"],
                "min_driver": {},
                "min_runtime": null,
                "build_id": "sb",
                "format": "tar.gz",
                "url": "shape.tar.gz",
                "size": 7,
                "sha256": SHA_A,
                "manifest_sha256": SHA_B,
                "installed_bytes": 8
            }]},
            "drafters": {"packages": [{
                "name": "dflash2-qwen4.gguf", "version": "1", "url": "drafter.gguf",
                "size": 12, "sha256": SHA_C, "backends": ["metal"], "notes": "n"
            }]},
            "models": {"packages": [model_json()], "next_release": 2},
            "something_else": [1, 2, 3]
        }));
        let feed = parse_doc(&doc).expect("complete feed parses");

        assert_eq!(feed.sequence, 1);
        assert_eq!(feed.channel, "stable");
        assert_eq!(feed.generated_at, "2026-11-06T00:00:00Z");
        assert_eq!(feed.expires_at, None);
        assert_eq!(feed.source, concat!("x/str", "ata-feed.json"));
        assert_eq!(feed.key_id, "k");
        assert_eq!(feed.raw, doc.to_string().into_bytes());
        assert!(feed.skipped.is_empty(), "{:?}", feed.skipped);
        assert!(feed.models_dropped.is_empty(), "{:?}", feed.models_dropped);

        let app = feed.app.as_ref().expect("app");
        assert_eq!(app.version, "0.2.8-beta");
        assert_eq!(app.notes, "notes");
        let windows = app.for_platform("windows-x86_64").expect("windows app");
        assert_eq!(windows.target, "windows-x86_64");
        assert_eq!(windows.size, 5);
        let mac = app.for_platform("macos-arm64").expect("mac app");
        assert_eq!(mac.target, "darwin-aarch64");

        assert_eq!(feed.control.len(), 1);
        assert_eq!(feed.control[0].label(), "control 0.2.8 linux-x86_64");
        assert_eq!(feed.control[0].entry, crate::legacy_compat::CONTROL_ENTRY);

        let engine = &feed.engine[0];
        assert_eq!(engine.label(), "0.2.12 linux-x86_64-cuda-cuda13");
        assert_eq!(engine.variant, "cuda13");
        assert_eq!(
            engine.min_driver.get("nvidia").map(String::as_str),
            Some("570.0")
        );
        assert_eq!(engine.min_runtime.as_deref(), Some("0.1.40"));
        assert_eq!(engine.sha256, SHA_A.to_lowercase(), "hashes are normalised");
        assert_eq!(engine.manifest_sha256, SHA_B);
        assert_eq!(engine.notes, "");
        assert_eq!(
            engine.features,
            Some(vec![
                concat!("str", "ata_on_main").to_string(),
                concat!("str", "ata_tiers").to_string()
            ])
        );
        assert_eq!(engine.features.as_ref().unwrap().len(), 2);
        assert!(engine.to_dict().get("notes").is_none());
        assert_eq!(engine.to_dict()["size"], json!(10));

        assert_eq!(feed.shape_engines.len(), 1);
        assert_eq!(feed.shape_engines[0].shape, "q4_lite");
        assert_eq!(
            feed.shape_engines[0].label(),
            "0.2.12 linux-x86_64-cuda-cuda13"
        );

        assert_eq!(feed.drafters.len(), 1);
        assert_eq!(feed.drafters[0].label(), "drafter dflash2-qwen4.gguf 1");
        assert_eq!(feed.drafters[0].backends, vec!["metal"]);

        assert_eq!(feed.models.len(), 1);
        let model = &feed.models[0];
        assert_eq!(model.id, "qwen4-test");
        assert_eq!(model.label(), "model qwen4-test");
        assert_eq!(model.shape(), None);
        assert_eq!(model.title, "Qwen4 Test");
        assert_eq!(model.by, "Qwen");
        assert_eq!(model.about, "a test model");
        assert_eq!(model.licence, "Apache 2.0");
        assert_eq!(model.family, "qwen4exp");
        assert_eq!(model.repo, "test/Qwen4-Test-GGUF");
        assert_eq!(model.revision, REV);
        assert_eq!(model.drafter, "mtp");
        assert_eq!(model.context, 131072);
        assert_eq!(model.min_engine, "0.2.12");
        assert!(model.pictures);
        assert_eq!(model.mtp_drafts, 2, "mtp drafter defaults to two drafts");
        assert_eq!(model.kv_bytes_per_token, 0);
        assert_eq!(model.state_gb, 0.0);
        let mmproj = model.mmproj.as_ref().expect("mmproj");
        assert_eq!(mmproj.name, "mmproj-F16.gguf");
        assert_eq!(mmproj.repo_path(), "mmproj-F16.gguf");
        let quant = &model.quants[0];
        assert_eq!(quant.name, "Q4_K_M");
        assert_eq!(quant.about, "4-bit");
        assert_eq!(quant.ram_gb, 48.0);
        assert_eq!(quant.arena_gb, 30.5);
        assert_eq!(quant.download_bytes(), 1500);
        assert_eq!(quant.files.len(), 2);
        assert_eq!(quant.files[0].sha256, SHA_A);
        assert_eq!(
            quant.files[0].repo_path(),
            "Q4_K_M/Qwen4-Test-Q4_K_M-00001-of-00002.gguf"
        );
        assert_eq!(quant.files[1].size, 500);

        let dict = model.to_dict();
        assert_eq!(dict["id"], json!("qwen4-test"));
        assert_eq!(dict["quants"][0]["files"][1]["sha256"], json!(SHA_B));
        assert!(dict.get("kv_bytes_per_token").is_none());
        assert_eq!(dict["mtp_drafts"], json!(2));
        assert!(dict.get("state_gb").is_none());
        assert_eq!(dict["mmproj"]["name"], json!("mmproj-F16.gguf"));

        let round_trip: FeedModel = serde_json::from_value(dict).expect("serde round-trip");
        assert_eq!(round_trip, *model);
    }

    #[test]
    fn unknown_entries_are_skipped_with_lines_and_the_rest_still_parses() {
        let mut unknown_platform = engine_json();
        unknown_platform["platform"] = json!("freebsd-riscv");
        unknown_platform["url"] = json!("u1");
        let mut unknown_backend = engine_json();
        unknown_backend["backend"] = json!("npu");
        unknown_backend["url"] = json!("u2");
        let mut unknown_format = engine_json();
        unknown_format["format"] = json!("7z");
        unknown_format["url"] = json!("u3");
        let mut unknown_engine_variant = engine_json();
        unknown_engine_variant["variant"] = json!("cuda14-new");
        unknown_engine_variant["url"] = json!("u4");

        let mut unknown_control_platform = control_json();
        unknown_control_platform["platform"] = json!("linux-m68k");
        unknown_control_platform["url"] = json!("c2");
        let mut unknown_control_format = control_json();
        unknown_control_format["format"] = json!("rar");
        unknown_control_format["url"] = json!("c3");

        let doc = feed_doc(json!({
            "app": {
                "version": "0.2.8",
                "platforms": {
                    "windows-x86_64": {"url": "a", "signature": "s", "sha256": SHA_A, "size": 5},
                    "plan9-mips": {"url": "b", "signature": "s", "sha256": SHA_A, "size": 5}
                }
            },
            "engine": {"packages": [engine_json(), unknown_platform, unknown_backend, unknown_format, unknown_engine_variant]},
            "control": {"version": "0.2.8", "packages": [control_json(), unknown_control_platform, unknown_control_format]},
            "dsv41": {"packages": [engine_json()]}
        }));
        let feed = parse_doc(&doc).expect("unknown entries do not refuse the feed");
        assert_eq!(feed.engine.len(), 2, "only the known two survive");
        assert_eq!(feed.engine[1].variant, "cuda14-new");
        assert_eq!(feed.control.len(), 1);
        assert_eq!(feed.skipped.len(), 6, "{:?}", feed.skipped);
        for line in &feed.skipped {
            assert!(line.contains("skipped"), "{line}");
            assert!(!line.contains('\n'), "{line}");
        }
        assert!(feed
            .skipped
            .iter()
            .any(|line| line.contains("freebsd-riscv")));
        assert!(feed.skipped.iter().any(|line| line.contains("backend")));
        assert!(feed.skipped.iter().any(|line| line.contains("7z")));
        assert!(feed.skipped.iter().any(|line| line.contains("plan9-mips")));
        assert!(feed
            .app
            .as_ref()
            .unwrap()
            .for_platform("plan9-mips")
            .is_none());

        let only_unknown = feed_doc(json!({"engine": {"packages": [unknown_platform]}}));
        let feed = parse_doc(&only_unknown)
            .expect("a feed of only unknown entries is empty, not an error");
        assert!(feed.engine.is_empty());
        assert_eq!(feed.skipped.len(), 1);
    }

    #[test]
    fn malformed_known_entries_refuse_the_feed() {
        let missing_archs = json!({"engine": {"packages": [{
            "version": "0.2.12", "platform": "linux-x86_64", "backend": "cuda"
        }]}});
        assert!(parse_doc(&feed_doc(missing_archs)).is_err());
        let bad_version = json!({"engine": {"packages": [{
            "version": "x.y", "platform": "linux-x86_64", "backend": "cuda", "archs": ["sm_86"],
            "min_driver": {}, "min_runtime": null, "build_id": "b", "format": "tar.gz", "url": "u",
            "size": 10, "sha256": SHA_A, "manifest_sha256": SHA_B, "installed_bytes": 20
        }]}});
        assert!(parse_doc(&feed_doc(bad_version)).is_err());

        for (key, value) in [
            ("sha256", json!("zz")),
            ("size", json!(0)),
            ("archs", json!([])),
            ("manifest_sha256", json!("abc")),
            ("installed_bytes", json!(0)),
            ("archs", json!([""])),
            ("min_runtime", json!("newest")),
        ] {
            let mut engine = engine_json();
            engine[key] = value;
            let result = parse_doc(&feed_doc(json!({"engine": {"packages": [engine]}})));
            assert!(
                result.is_err(),
                "engine {key} should refuse the feed: {result:?}"
            );
        }
        let mut bad_control = control_json();
        bad_control["size"] = json!(0);
        assert!(parse_doc(&feed_doc(json!({
            "control": {"version": "0.2.8", "packages": [bad_control]}
        })))
        .is_err());

        let duplicate = parse_doc(&feed_doc(json!({
            "engine": {"packages": [engine_json(), engine_json()]}
        })));
        match duplicate {
            Err(FeedError::Invalid(message)) => assert!(message.contains("twice"), "{message}"),
            other => panic!("expected duplicate error, got {other:?}"),
        }

        let direct = engine_package_from_value(&{
            let mut engine = engine_json();
            engine["platform"] = json!("freebsd-riscv");
            engine
        });
        assert!(
            direct.is_err(),
            "strict direct parse still refuses unknown platforms"
        );
    }

    #[test]
    fn a_cpu_engine_may_have_no_archs_but_a_gpu_engine_may_not() {
        let mut cpu = engine_json();
        cpu["backend"] = json!("cpu");
        cpu["archs"] = json!([]);
        let feed = parse_doc(&feed_doc(json!({"engine": {"packages": [cpu]}})))
            .expect("cpu without archs");
        assert!(feed.engine[0].archs.is_empty());

        let mut cuda = engine_json();
        cuda["archs"] = json!([]);
        assert!(parse_doc(&feed_doc(json!({"engine": {"packages": [cuda]}}))).is_err());
    }

    #[test]
    fn malformed_model_entries_are_dropped_one_by_one_and_the_rest_works() {
        let mut no_sha = model_json();
        no_sha["quants"][0]["files"][0]
            .as_object_mut()
            .unwrap()
            .remove("sha256");
        let mut zero_size = model_json();
        zero_size["quants"][0]["files"][0]["size"] = json!(0);
        let mut slash_name = model_json();
        slash_name["quants"][0]["files"][0]["name"] = json!("../x.gguf");
        let mut pictures_without_mmproj = model_json();
        pictures_without_mmproj["mmproj"] = Value::Null;
        let mut http_licence = model_json();
        http_licence["licence_url"] = json!("http://example.com/l");
        let mut short_revision = model_json();
        short_revision["revision"] = json!("main");
        let mut unknown_drafter = model_json();
        unknown_drafter["drafter"] = json!("medusa");
        let mut needs_kv = model_json();
        needs_kv["family"] = json!("qwen35moe");
        let mut no_quants = model_json();
        no_quants["quants"] = json!([]);
        let mut bad_min_engine = model_json();
        bad_min_engine["min_engine"] = json!("newest");
        let mut bad_id = model_json();
        bad_id["id"] = json!("Qwen4");
        let mut bad_shape_family = model_json();
        bad_shape_family["family"] = json!("qwen4exp_a");

        let packages = vec![
            json!("qwen4"),
            no_sha,
            zero_size,
            slash_name,
            pictures_without_mmproj,
            http_licence,
            short_revision,
            unknown_drafter,
            needs_kv,
            no_quants,
            bad_min_engine,
            bad_id,
            bad_shape_family,
            model_json(),
            {
                let mut good = model_json();
                good["id"] = json!("qwen4-fine");
                good["title"] = json!("Qwen4 Fine");
                good
            },
        ];
        let feed = parse_doc(&feed_doc(json!({
            "models": {"packages": packages},
            "engine": {"packages": [engine_json()]}
        })))
        .expect("bad model entries do not refuse the feed");
        let ids: Vec<&str> = feed.models.iter().map(|model| model.id.as_str()).collect();
        assert_eq!(ids, vec!["qwen4-test", "qwen4-fine"]);
        assert_eq!(feed.models_dropped.len(), 13, "{:#?}", feed.models_dropped);
        for line in &feed.models_dropped {
            assert!(!line.contains('\n'), "{line}");
            assert!(line.contains("skipped") || line.contains("twice"), "{line}");
        }
        assert_eq!(feed.engine.len(), 1, "the rest of the feed is untouched");
    }

    #[test]
    fn repeated_model_id_quant_and_file_are_dropped() {
        let mut second = model_json();
        second["title"] = json!("again");
        let twice = parse_doc(&feed_doc(json!({
            "models": {"packages": [model_json(), second]}
        })))
        .unwrap();
        assert_eq!(twice.models.len(), 1);
        assert_eq!(twice.models[0].title, "Qwen4 Test");
        assert_eq!(twice.models_dropped.len(), 1);
        assert!(twice.models_dropped[0].contains("twice"));

        let mut dup_quant = model_json();
        let first_quant = dup_quant["quants"][0].clone();
        dup_quant["quants"]
            .as_array_mut()
            .unwrap()
            .push(first_quant);
        let feed = parse_doc(&feed_doc(json!({"models": {"packages": [dup_quant]}}))).unwrap();
        assert!(feed.models.is_empty());
        assert_eq!(feed.models_dropped.len(), 1);
        assert!(feed.models_dropped[0].contains("without a valid, unique name"));

        let mut same_file = model_json();
        let mut second_quant = same_file["quants"][0].clone();
        second_quant["name"] = json!("Q5");
        same_file["quants"]
            .as_array_mut()
            .unwrap()
            .push(second_quant);
        let feed = parse_doc(&feed_doc(json!({"models": {"packages": [same_file]}}))).unwrap();
        assert!(feed.models.is_empty());
        assert_eq!(feed.models_dropped.len(), 1);
        assert!(feed.models_dropped[0].contains("reuses the file name"));
    }

    #[test]
    fn wrong_shape_models_member_is_ignored_whole() {
        for member in [
            json!("none"),
            json!(["x"]),
            json!({"packages": "no"}),
            json!({"nothing": 1}),
        ] {
            let feed = parse_doc(&feed_doc(json!({
                "models": member,
                "engine": {"packages": [engine_json()]}
            })))
            .unwrap();
            assert!(feed.models.is_empty());
            assert_eq!(feed.models_dropped.len(), 1, "{:?}", feed.models_dropped);
            assert_eq!(feed.engine.len(), 1);
            assert!(feed.skipped.is_empty());
        }
        let absent =
            parse_doc(&feed_doc(json!({"engine": {"packages": [engine_json()]}}))).unwrap();
        assert!(absent.models.is_empty());
        assert!(absent.models_dropped.is_empty());
    }

    #[test]
    fn model_validation_rules_are_enforced() {
        let valid = model_from_value(&model_json()).expect("valid fixture");
        assert_eq!(valid.mtp_drafts, 2);
        let mut no_mtp = model_json();
        no_mtp["drafter"] = json!("none");
        let parsed = model_from_value(&no_mtp).unwrap();
        assert_eq!(parsed.mtp_drafts, 0);
        assert_eq!(parsed.mmproj.as_ref().unwrap().name, "mmproj-F16.gguf");

        let mut qwen = model_json();
        qwen["family"] = json!("qwen35moe");
        qwen["kv_bytes_per_token"] = json!(90112);
        qwen.as_object_mut().unwrap().remove("mmproj");
        qwen["pictures"] = json!(false);
        let parsed = model_from_value(&qwen).unwrap();
        assert_eq!(parsed.kv_bytes_per_token, 90112);

        let mut shape_model = model_json();
        shape_model["family"] = json!("qwen4exp_q4_lite");
        let parsed = model_from_value(&shape_model).unwrap();
        assert_eq!(parsed.shape(), Some("q4_lite"));

        let mut mmproj_conflict = model_json();
        mmproj_conflict["mmproj"]["name"] = json!("Qwen4-Test-Q4_K_M-00001-of-00002.gguf");
        assert!(model_from_value(&mmproj_conflict).is_err());

        for (key, value) in [
            ("context", json!(-1)),
            ("context", json!(true)),
            ("context", json!(4_194_305)),
            ("pictures", json!("yes")),
            ("drafter", Value::Null),
            ("min_engine", json!("0.2")),
            ("mtp_drafts", json!(9)),
            ("mtp_drafts", json!(true)),
            ("kv_bytes_per_token", json!(-1)),
            ("state_gb", json!(65)),
        ] {
            let mut model = model_json();
            model[key] = value;
            assert!(model_from_value(&model).is_err(), "{key} should reject");
        }

        let mut bad_path = model_json();
        bad_path["quants"][0]["files"][0]["path"] = json!("../evil/other.gguf");
        assert!(model_from_value(&bad_path).is_err());
        let mut bad_path_2 = model_json();
        bad_path_2["quants"][0]["files"][0]["path"] = json!("Q4_K_M/other.gguf");
        assert!(model_from_value(&bad_path_2).is_err());
        let mut bad_file = model_json();
        bad_file["mmproj"]["name"] = json!("readme.txt");
        assert!(model_from_value(&bad_file).is_err());
        let mut bad_sha = model_json();
        bad_sha["quants"][0]["files"][0]["sha256"] = json!(SHA_A[..63].to_string());
        assert!(model_from_value(&bad_sha).is_err());
        let mut tiny_ram = model_json();
        tiny_ram["quants"][0]["ram_gb"] = json!(0.0001);
        assert!(model_from_value(&tiny_ram).is_err());
        let mut bad_arena = model_json();
        bad_arena["quants"][0]["arena_gb"] = json!(5000);
        assert!(model_from_value(&bad_arena).is_err());
        let mut bad_quant_name = model_json();
        bad_quant_name["quants"][0]["name"] = json!("Q4 K");
        assert!(model_from_value(&bad_quant_name).is_err());
        let mut missing_title = model_json();
        missing_title["title"] = json!("   ");
        assert!(model_from_value(&missing_title).is_err());
        let mut newline_title = model_json();
        newline_title["title"] = json!("line\nbreak");
        assert!(model_from_value(&newline_title).is_err());
        let mut missing_licence_url = model_json();
        missing_licence_url
            .as_object_mut()
            .unwrap()
            .remove("licence_url");
        assert!(model_from_value(&missing_licence_url).is_err());
    }

    #[test]
    fn versions_and_timestamps_follow_the_reference_rules() {
        assert_eq!(version_key("0.1.46").unwrap(), [0, 1, 46, 0]);
        assert_eq!(version_key("0.1.46.1").unwrap(), [0, 1, 46, 1]);
        assert_eq!(version_key("1.2.3.0").unwrap(), [1, 2, 3, 0]);
        for bad in ["", "0.1", "0.1.2.3.4", "x.y.z", "0.1.46-beta", "1.2.3."] {
            assert!(version_key(bad).is_err(), "{bad} should be refused");
        }
        let pre = app_version_key("0.2.0-beta").unwrap();
        let release = app_version_key("0.2.0").unwrap();
        assert_eq!(pre, [0, 2, 0, 0, 0]);
        assert_eq!(release, [0, 2, 0, 0, 1]);
        assert!(release > pre);
        for bad in ["0.2.0-", "0.2.0-beta!", "0.2-x", "0.2.0-beta-1"] {
            assert!(app_version_key(bad).is_err(), "{bad} should be refused");
        }
        assert!(parse_timestamp("2026-10-28T00:00:00Z").is_some());
        assert!(parse_timestamp("2026-10-28T00:00:00").is_some());
        assert!(parse_timestamp("2026-10-28").is_some());
        assert!(parse_timestamp("2026-10-28T01:00:00+02:00").is_some());
        assert!(parse_timestamp("not a time").is_none());

        let mut bad_generated = feed_doc(json!({}));
        bad_generated["generated_at"] = json!("yesterday");
        assert!(parse_doc(&bad_generated).is_err());
        let mut bad_expires = feed_doc(json!({}));
        bad_expires["expires_at"] = json!("never");
        assert!(parse_doc(&bad_expires).is_err());
        let mut bad_schema = feed_doc(json!({}));
        bad_schema["schema_version"] = json!(2);
        assert!(parse_doc(&bad_schema).is_err());
        let mut bad_sequence = feed_doc(json!({}));
        bad_sequence["sequence"] = json!(-1);
        assert!(parse_doc(&bad_sequence).is_err());
        let mut bad_sequence_type = feed_doc(json!({}));
        bad_sequence_type["sequence"] = json!(true);
        assert!(parse_doc(&bad_sequence_type).is_err());
        assert!(parse_feed(b"{ not json", "x", "k").is_err());
        assert!(parse_feed(b"{ not json".as_slice(), "x", "k").is_err());

        let bom_feed = {
            let mut bytes = vec![0xEF, 0xBB, 0xBF];
            bytes.extend_from_slice(feed_doc(json!({})).to_string().as_bytes());
            bytes
        };
        assert_eq!(parse_feed(&bom_feed, "x", "k").unwrap().channel, "stable");
    }

    #[test]
    fn model_hashes_and_numbers_accept_json_ints_and_floats_where_python_does() {
        let mut model = model_json();
        model["quants"][0]["ram_gb"] = json!(48);
        model["state_gb"] = json!(0);
        let parsed = model_from_value(&model).unwrap();
        assert_eq!(parsed.quants[0].ram_gb, 48.0);
        assert_eq!(parsed.state_gb, 0.0);

        model["quants"][0]["ram_gb"] = json!(48.5);
        assert!(model_from_value(&model).is_ok());
        model["quants"][0]["ram_gb"] = json!(true);
        assert!(model_from_value(&model).is_err());
        model["quants"][0]["ram_gb"] = json!("48");
        assert!(model_from_value(&model).is_err());
    }

    #[test]
    fn feed_lookups_find_by_id_or_alias_and_refuse_ambiguity() {
        let mut variant_two = engine_json();
        variant_two["variant"] = json!("cuda12");
        variant_two["url"] = json!("engine2.tar.gz");
        let mut second_engine = engine_json();
        second_engine["version"] = json!("0.2.13");
        second_engine["variant"] = json!("cuda13");
        let mut second_model = model_json();
        second_model["id"] = json!("qwen4-second");
        second_model["title"] = json!("Qwen4 Second");
        let doc = feed_doc(json!({
            "engine": {"packages": [engine_json(), variant_two, second_engine]},
            "models": {"packages": [model_json(), second_model]}
        }));
        let feed = parse_doc(&doc).unwrap();

        assert_eq!(
            feed.find_engine("0.2.12 linux-x86_64-cuda-cuda13")
                .unwrap()
                .version,
            "0.2.12"
        );
        assert_eq!(
            feed.find_engine("0.2.12@linux-x86_64-cuda-cuda12")
                .unwrap()
                .variant,
            "cuda12"
        );
        assert_eq!(
            feed.find_engine("0.2.12/linux-x86_64-cuda-cuda12")
                .unwrap()
                .variant,
            "cuda12"
        );
        assert_eq!(feed.find_engine("0.2.13").unwrap().version, "0.2.13");
        let ambiguous = feed.find_engine("linux-x86_64-cuda-cuda13").unwrap_err();
        assert_eq!(ambiguous.exit_code(), 5);
        assert!(
            ambiguous.message().contains("matches 2 engines"),
            "{ambiguous}"
        );
        assert!(feed
            .find_engine("0.9.9")
            .unwrap_err()
            .message()
            .contains("no engine called"));

        assert_eq!(feed.find_model("qwen4-test").unwrap().title, "Qwen4 Test");
        assert_eq!(
            feed.find_model("model qwen4-test").unwrap().id,
            "qwen4-test"
        );
        assert_eq!(feed.find_model("QWEN4 TEST").unwrap().id, "qwen4-test");
        assert!(feed
            .find_model("missing")
            .unwrap_err()
            .message()
            .contains("no model called"));

        let mut duplicate_title = model_json();
        duplicate_title["id"] = json!("qwen4-third");
        let duplicate = parse_doc(&feed_doc(json!({
            "models": {"packages": [model_json(), duplicate_title]}
        })))
        .unwrap();
        let err = duplicate.find_model("Qwen4 Test").unwrap_err();
        assert!(err.message().contains("matches 2 models"), "{err}");
        assert_eq!(
            duplicate.find_model("qwen4-third").unwrap().id,
            "qwen4-third"
        );
    }

    #[test]
    fn feed_channel_expiry_and_downgrade_guards() {
        let mut doc = feed_doc(json!({}));
        doc["expires_at"] = json!("2026-11-07T00:00:00Z");
        let feed = parse_doc(&doc).unwrap();
        feed.check_channel("stable").unwrap();
        let err = feed.check_channel("beta").unwrap_err();
        assert!(err.message().contains("channel"), "{err}");
        assert!(feed.check_sequence(None).is_ok());
        assert!(feed.check_sequence(Some(1)).is_ok());
        let down = feed.check_sequence(Some(2)).unwrap_err();
        assert!(down.is_downgrade());
        assert_eq!(
            down,
            FeedError::Downgrade {
                message: "the update feed is older than the one already accepted (sequence 1 < 2); refusing a replayed feed".to_string(),
                sequence: 1,
                accepted: 2,
            }
        );
        let before = parse_timestamp("2026-11-06T23:59:59Z").unwrap();
        let after = parse_timestamp("2026-11-07T00:00:01Z").unwrap();
        assert!(!feed.is_expired_at(before));
        assert!(feed.is_expired_at(after));
        let mut no_expiry = feed_doc(json!({}));
        no_expiry["expires_at"] = Value::Null;
        let no_expiry = parse_doc(&no_expiry).unwrap();
        assert!(!no_expiry.is_expired_at(after));
    }

    #[test]
    fn preset_document_parses_and_keeps_unknown_fields() {
        let value = preset_json(
            "0123456789abcdef0123456789abcdef",
            "Q4 K_M 128K – Full speed",
            1762300000.5,
        );
        let preset = preset_from_value(&value).expect("preset parses");
        assert_eq!(preset.schema, PRESET_SCHEMA);
        assert_eq!(preset.id, "0123456789abcdef0123456789abcdef");
        assert_eq!(preset.name, "Q4 K_M 128K – Full speed");
        assert_eq!(preset.created_epoch, 1762300000.5);
        assert_eq!(preset.tuner.mode, "quick");
        assert_eq!(preset.tuner.seconds, Some(12.5));
        assert_eq!(preset.choices.model.as_deref(), Some("qwen4-test"));
        assert_eq!(preset.choices.context, Some(131072));
        assert_eq!(preset.choices.reserve_mib, 512);
        assert_eq!(preset.choices.r#use, "chat");
        assert_eq!(preset.choices.concurrency, Some(2));
        assert_eq!(preset.choices.kv, "int8");
        assert!(preset.choices.vision);
        assert_eq!(preset.choices.goal, "room");
        assert_eq!(preset.slot, "slot-abc");
        assert_eq!(preset.settings.args.get("--ctx"), Some(&json!("131072")));
        assert_eq!(preset.settings.env.get("FOO"), Some(&json!("bar")));
        assert_eq!(
            preset.settings.per_request.get("temperature"),
            Some(&json!(0.7))
        );
        assert_eq!(preset.identity["hardware"]["hard"]["cpu"], json!("arm64"));
        assert_eq!(preset.measured["decode_tok_s"], json!(12.0));
        assert_eq!(preset.recheck.request_set, RECHECK_SET);
        assert_eq!(preset.previous, None);
        assert!(!preset.is_active());
        assert_eq!(preset.extra.get("future_key"), Some(&json!({"kept": true})));

        let round_trip = serde_json::to_value(&preset).unwrap();
        assert_eq!(round_trip["future_key"], json!({"kept": true}));
        assert_eq!(round_trip["choices"]["use"], json!("chat"));
        assert!(round_trip.get("active").is_none());
        let again: Preset = serde_json::from_value(round_trip).unwrap();
        assert_eq!(again, preset);

        let direct = parse_preset(value.to_string().as_bytes()).expect("parse_preset");
        assert_eq!(direct, preset);
        let mut with_bom = vec![0xEF, 0xBB, 0xBF];
        with_bom.extend_from_slice(value.to_string().as_bytes());
        assert_eq!(parse_preset(&with_bom).unwrap(), preset);
    }

    #[test]
    fn preset_parse_errors_are_user_facing_validation_errors() {
        let mut not_preset = preset_json("0123456789abcdef0123456789abcdef", "n", 1.0);
        not_preset["schema"] = json!("other/1");
        let err = preset_from_value(&not_preset).unwrap_err();
        assert_eq!(
            err.message(),
            concat!("that file is not a Str", "ata preset")
        );
        assert_eq!(
            err.to_string(),
            concat!("that file is not a Str", "ata preset")
        );
        assert!(parse_preset(not_preset.to_string().as_bytes()).is_err());

        let mut bad_id = preset_json("NOT-AN-ID", "n", 1.0);
        assert_eq!(
            preset_from_value(&bad_id).unwrap_err().message(),
            "that is not a preset id"
        );
        bad_id["id"] = json!("0123456789ABCDEF0123456789abcdef");
        assert!(preset_from_value(&bad_id).is_err());
        assert!(parse_preset(b"not json").is_err());
        assert!(parse_preset(b"[]").is_err());
        let mut bad_type = preset_json("0123456789abcdef0123456789abcdef", "n", 1.0);
        bad_type["choices"]["vision"] = json!("yes");
        assert!(preset_from_value(&bad_type).is_err());
    }

    #[test]
    fn tolerant_preset_list_skips_non_presets_and_sorts_newest_first() {
        let mut wrong_schema = preset_json("ff23456789abcdef0123456789abcdef", "Old", 5.0);
        wrong_schema["schema"] = json!("other/1");
        let mut malformed_id = preset_json("not-an-id", "Bad", 9.0);
        malformed_id["name"] = json!("Bad");
        let values = vec![
            json!("not an object"),
            wrong_schema,
            malformed_id,
            preset_json("0123456789abcdef0123456789abcdef", "Older", 10.0),
            preset_json("abcdef0123456789abcdef0123456789", "Newer", 20.0),
        ];
        let presets = parse_preset_list(&values);
        let names: Vec<&str> = presets.iter().map(|preset| preset.name.as_str()).collect();
        assert_eq!(names, vec!["Newer", "Older"]);
        assert_eq!(presets[0].created_epoch, 20.0);
    }

    #[test]
    fn preset_lookup_by_id_prefix_and_name_refuses_ambiguity() {
        let first = preset_from_value(&preset_json(
            "0123456789abcdef0123456789abcdef",
            "Q4 K_M 128K – Full speed",
            10.0,
        ))
        .unwrap();
        let mut second_value = preset_json("abcdef0123456789abcdef0123456789", "Other", 20.0);
        second_value["choices"]["model"] = json!("other-model");
        second_value["choices"]["model_file"] = json!("/models/other-model.gguf");
        let second = preset_from_value(&second_value).unwrap();
        let presets = vec![first.clone(), second.clone()];

        assert_eq!(find_preset(&presets, &first.id).unwrap(), &first);
        assert_eq!(find_preset(&presets, "01234567").unwrap(), &first);
        assert_eq!(
            find_preset(&presets, "q4 k_m 128k – full speed").unwrap(),
            &first
        );
        assert_eq!(find_preset(&presets, "other").unwrap(), &second);
        assert!(find_preset(&presets, "0123").is_ok());
        assert_eq!(
            find_preset(&presets, "012").unwrap_err().message(),
            "no preset called '012'"
        );
        assert_eq!(
            find_preset(&presets, "nope").unwrap_err().message(),
            "no preset called 'nope'"
        );

        let mut duplicate_name = preset_json("11111111111111111111111111111111", "Other", 30.0);
        duplicate_name["choices"]["model"] = json!("third-model");
        duplicate_name["choices"]["model_file"] = json!("/models/third-model.gguf");
        let duplicate_name = preset_from_value(&duplicate_name).unwrap();
        let with_duplicate = vec![first, second, duplicate_name];
        let err = find_preset(&with_duplicate, "Other").unwrap_err();
        assert_eq!(err.message(), "'Other' matches 2 presets; use the id");
        let prefix_ambiguous = vec![
            preset_from_value(&preset_json("abcdef00000000000000000000000000", "A", 1.0)).unwrap(),
            preset_from_value(&preset_json("abcdef11111111111111111111111111", "B", 2.0)).unwrap(),
        ];
        assert_eq!(
            find_preset(&prefix_ambiguous, "abcdef")
                .unwrap_err()
                .message(),
            "'abcdef' matches 2 presets; use the id"
        );

        let by_model = filter_presets_by_model(&with_duplicate, "QWEN4-TEST");
        assert_eq!(by_model.len(), 1);
        assert_eq!(by_model[0].name, "Q4 K_M 128K – Full speed");
        assert_eq!(filter_presets_by_model(&with_duplicate, "").len(), 3);

        assert_eq!(validate_preset_name("  name  ").unwrap(), "name");
        for bad in ["", "   ", "a\nb", "a\rb", "a\0b", &"x".repeat(81)] {
            assert_eq!(
                validate_preset_name(bad).unwrap_err().message(),
                "choose a name of 1 to 80 characters"
            );
        }
        assert!(validate_preset_name(&"x".repeat(80)).is_ok());
    }
}
