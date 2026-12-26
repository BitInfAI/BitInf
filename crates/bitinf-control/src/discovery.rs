//! Read-only model discovery: install folders, remembered installs and run configs.
//!
//! Ports the install-discovery logic of Upstream's `terminal/control/discovery.py`
//! (reference commit 4f07a6b18) together with the config-listing rules from
//! `terminal/control/models.py` that `terminal/tests/terminal/test_discovery.py`
//! exercises. Everything here only reads the filesystem: nothing is created, copied
//! or moved, and no process environment is mutated (tests pass an explicit
//! [`Platform`], production callers use [`Platform::current`]).

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use bitinf_core::{ModelEntry, ModelList};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Largest run config a place may hold (models.py `MAX_CONFIG_BYTES`).
pub const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
/// Largest number of run configs one place may hold before it is refused
/// (models.py `MAX_CONFIGS`).
pub const MAX_CONFIGS: usize = 128;
/// How many remembered installs from a settings file are considered
/// (discovery.py `_installs_in` slice `[:20]`).
pub const MAX_REMEMBERED_INSTALLS: usize = 20;

const MAX_SETTINGS_READ_BYTES: u64 = 1024 * 1024;
const CONFIG_PREFIX: &str = crate::legacy_compat::CONFIG_PREFIX;
const CONFIG_SUFFIX: &str = ".json";
const SHARED_SETTINGS_SUFFIX: &str = ".shared-settings.json";
const EMPTY_CONFIG_NAME: &str = crate::legacy_compat::EMPTY_CONFIG_NAME;

/// The environment, home directory and platform shape that path resolution reads.
///
/// Keeping these in one value lets the tests pass a mock desktop layout without
/// touching the process environment (and therefore without racing other tests).
#[derive(Debug, Clone)]
pub struct Platform {
    /// Whether Windows path layouts are used (Python `windows=` flag).
    pub windows: bool,
    /// The user's home folder (Python `Path.home()` / `home=`).
    pub home: PathBuf,
    /// Environment variables (Python `environ`).
    pub env: EnvMap,
}

/// An environment variable map: name to value.
pub type EnvMap = BTreeMap<String, String>;

impl Platform {
    /// The platform this process runs on, read from the real environment.
    pub fn current() -> Self {
        let windows = cfg!(windows);
        let env: EnvMap = std::env::vars().collect();
        let home = if windows {
            env.get("USERPROFILE")
                .filter(|value| !value.is_empty())
                .or_else(|| env.get("HOME").filter(|value| !value.is_empty()))
                .map(PathBuf::from)
                .unwrap_or_default()
        } else {
            env.get("HOME")
                .filter(|value| !value.is_empty())
                .map(PathBuf::from)
                .unwrap_or_default()
        };
        Self { windows, home, env }
    }

    /// Build a platform view for tests or for a simulated desktop layout.
    pub fn new(windows: bool, home: impl AsRef<Path>, env: EnvMap) -> Self {
        Self {
            windows,
            home: home.as_ref().to_path_buf(),
            env,
        }
    }

    /// A non-empty environment variable value; an empty value counts as unset,
    /// matching Python's truthiness checks (`environ.get(key) or default`).
    pub fn env_value(&self, key: &str) -> Option<&str> {
        self.env
            .get(key)
            .map(String::as_str)
            .filter(|value| !value.is_empty())
    }
}

/// Where an install folder was found. `as_str` yields the Python source label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// `UPSTREAM_DATA_DIR/install`, the installer's own folder.
    Datadir,
    /// An explicit argument or `UPSTREAM_INSTALL_DIR`; the only place looked at.
    Explicit,
    /// The running folder itself or the running control component's own store.
    Here,
    /// A folder earlier installs recorded in a settings file.
    Remembered,
    /// The desktop app's install folder (and installs named by its settings file).
    App,
    /// No place has run configs: the app's install folder, where a new model goes.
    Default,
}

impl Source {
    /// The label used in Upstream's JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Datadir => "datadir",
            Self::Explicit => "explicit",
            Self::Here => "here",
            Self::Remembered => "remembered",
            Self::App => "app",
            Self::Default => "default",
        }
    }
}

impl fmt::Display for Source {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One install folder that holds run configs, or the explicit folder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Place {
    pub path: PathBuf,
    pub source: Source,
    pub configs: usize,
}

/// One model found by scanning a place's `upstream-*.json` run configs.
///
/// `component_status` is `"unverified"` for a readable, well-formed run config:
/// inspecting whether the engine and tokenizer files exist is the models slice's
/// job. A config that fails to read or parse stays listed as `"invalid"` with the
/// reason in `error`, so one bad file never hides the other models.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredModel {
    pub id: String,
    pub name: Option<String>,
    pub config: Option<PathBuf>,
    pub install_dir: PathBuf,
    pub source: Source,
    pub component_status: String,
    pub error: Option<String>,
}

impl DiscoveredModel {
    /// Map onto the shared `bitinf-core` entry shape.
    pub fn to_model_entry(&self) -> ModelEntry {
        ModelEntry {
            id: self.id.clone(),
            name: self.name.clone(),
            component_status: self.component_status.clone(),
            source_config: self.config.as_deref().map(path_string),
            error: self.error.clone(),
        }
    }
}

/// The result of looking for installs and listing their run configs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Discovery {
    /// The main install folder and how it was found.
    pub install_dir: PathBuf,
    pub install_dir_source: Source,
    /// Every place that holds run configs, main one first.
    pub places: Vec<Place>,
    /// Models from every place, main place first; a duplicate id keeps the
    /// entry from the main place.
    pub models: Vec<DiscoveredModel>,
}

impl Discovery {
    /// Map onto the shared `bitinf-core` list shape.
    pub fn to_model_list(&self) -> ModelList {
        let install_dirs = if self.places.is_empty() {
            vec![path_string(&self.install_dir)]
        } else {
            self.places
                .iter()
                .map(|place| path_string(&place.path))
                .collect()
        };
        ModelList {
            models: self
                .models
                .iter()
                .map(DiscoveredModel::to_model_entry)
                .collect(),
            install_dir: Some(path_string(&self.install_dir)),
            install_dirs,
        }
    }
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

// --------------------------------------------------------------------------------------------- folders

/// The per-user component folder (`engine_component.components_dir`).
pub fn components_dir(platform: &Platform) -> PathBuf {
    if let Some(dir) = platform.env_value(crate::legacy_compat::ENV_COMPONENTS_DIR) {
        return PathBuf::from(dir);
    }
    if platform.windows {
        let base = platform
            .env_value("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join("AppData").join("Local"));
        base.join(concat!("Str", "ata")).join("components")
    } else {
        let base = platform
            .env_value("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join(".local").join("share"));
        base.join(crate::legacy_compat::DATA_DIR_NAME)
            .join("components")
    }
}

/// Python `Path.parent` semantics: a single relative component has parent `.`,
/// and the parent of a root is the root itself.
fn parent_dir(path: &Path) -> PathBuf {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        Some(_) => PathBuf::from("."),
        None => path.to_path_buf(),
    }
}

/// The install folder the desktop app uses and the Terminal shares.
pub fn app_install_dir(platform: &Platform) -> PathBuf {
    parent_dir(&components_dir(platform)).join("install")
}

/// The desktop app's own settings file (`app-settings.json` beside the install).
pub fn app_settings_file(platform: &Platform) -> PathBuf {
    parent_dir(&components_dir(platform)).join("app-settings.json")
}

/// True inside the desktop app's own processes (`UPSTREAM_SETTINGS_FILE` set).
pub fn in_app_mode(platform: &Platform) -> bool {
    platform
        .env_value(crate::legacy_compat::ENV_SETTINGS_FILE)
        .is_some()
}

/// The person's Documents folder(s), deduplicated, in lookup order.
pub fn documents_dirs(platform: &Platform) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    if let Some(explicit) = platform.env_value(crate::legacy_compat::ENV_DOCUMENTS_DIR) {
        out.push(PathBuf::from(explicit));
    }
    if platform.windows {
        let user = platform
            .env_value("USERPROFILE")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.clone());
        out.push(user.join("Documents"));
        for key in ["OneDrive", "OneDriveConsumer", "OneDriveCommercial"] {
            if let Some(dir) = platform.env_value(key) {
                out.push(PathBuf::from(dir).join("Documents"));
            }
        }
    } else {
        if let Some(xdg) = platform.env_value("XDG_DOCUMENTS_DIR") {
            out.push(PathBuf::from(xdg));
        }
        out.push(platform.home.join("Documents"));
    }
    let mut deduplicated: Vec<PathBuf> = Vec::with_capacity(out.len());
    for path in out {
        if !deduplicated.contains(&path) {
            deduplicated.push(path);
        }
    }
    deduplicated
}

/// The settings file this process uses: the app's (`UPSTREAM_SETTINGS_FILE`), else
/// the command-line Upstream's (`%APPDATA%` / `~/.config`).
pub fn own_settings_file(platform: &Platform) -> PathBuf {
    if let Some(file) = platform.env_value(crate::legacy_compat::ENV_SETTINGS_FILE) {
        return PathBuf::from(file);
    }
    if platform.windows {
        let base = platform
            .env_value("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join("AppData").join("Roaming"));
        base.join(concat!("Str", "ata")).join("settings.json")
    } else {
        let base = platform
            .env_value("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| platform.home.join(".config"));
        base.join(crate::legacy_compat::DATA_DIR_NAME)
            .join("settings.json")
    }
}

// --------------------------------------------------------------------------------------------- settings files

/// Read a settings file as a JSON object, tolerating everything a user's disk may
/// hold: missing/unreadable files, invalid UTF-8, malformed JSON, non-object JSON.
/// At most 1 MiB is read, as in Upstream's `_read_json`.
pub fn read_json(path: &Path) -> Map<String, Value> {
    read_up_to(path, MAX_SETTINGS_READ_BYTES)
        .ok()
        .and_then(|bytes| parse_json_value(&bytes).ok())
        .and_then(|value| match value {
            Value::Object(map) => Some(map),
            _ => None,
        })
        .unwrap_or_default()
}

fn read_up_to(path: &Path, limit: u64) -> std::io::Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    let mut limited = file.take(limit);
    let mut buf = Vec::new();
    limited.read_to_end(&mut buf)?;
    Ok(buf)
}

/// Decode UTF-8 (optionally with a BOM) and parse JSON. `Err(())` covers every
/// malformed-file case.
fn parse_json_value(bytes: &[u8]) -> Result<Value, ()> {
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let text = std::str::from_utf8(bytes).map_err(|_| ())?;
    serde_json::from_str(text).map_err(|_| ())
}

/// True when `path` sits inside a Trash / Recycle Bin folder, so a remembered
/// install that was deleted with the file manager is not looked at.
pub fn in_trash(path: &Path) -> bool {
    // Split on both kinds of separators: a Windows-shaped path read on POSIX has
    // no POSIX separators for `Path::components` to split on.
    let mut parts: Vec<String> = Vec::new();
    for component in path.components() {
        let raw = component.as_os_str().to_string_lossy();
        for piece in raw.split('\\') {
            parts.push(piece.to_lowercase());
        }
    }
    for (index, part) in parts.iter().enumerate() {
        let part = part.as_str();
        if matches!(
            part,
            ".trash" | "$recycle.bin" | "recycler" | "$recycle.bin.old"
        ) || part.starts_with(".trash-")
        {
            return true;
        }
        if part == "trash"
            && matches!(
                parts.get(index + 1).map(String::as_str),
                Some("files" | "info" | "expunged")
            )
        {
            return true;
        }
    }
    false
}

/// Expand a leading `~` against the platform's home folder. A named user (`~bob`)
/// is left alone, as in Upstream's use of `Path.expanduser()`.
pub fn expand_tilde(path: &Path, platform: &Platform) -> PathBuf {
    let text = path.to_string_lossy();
    if text == "~" {
        return platform.home.clone();
    }
    if let Some(rest) = text.strip_prefix("~/") {
        return platform.home.join(rest);
    }
    if platform.windows {
        if let Some(rest) = text.strip_prefix("~\\") {
            return platform.home.join(rest);
        }
    }
    path.to_path_buf()
}

/// The install folders a settings object remembers: absolute, existing or not,
/// not in a trash folder, deduplicated, at most the first 20 entries.
pub fn installs_in(settings: &Map<String, Value>, platform: &Platform) -> Vec<PathBuf> {
    let items = match settings.get("installs") {
        Some(Value::Array(items)) => items,
        _ => return Vec::new(),
    };
    let mut found: Vec<PathBuf> = Vec::new();
    for raw in items.iter().take(MAX_REMEMBERED_INSTALLS) {
        let Some(raw) = raw.as_str() else { continue };
        if raw.is_empty() {
            continue;
        }
        let path = expand_tilde(Path::new(raw), platform);
        if path.is_absolute() && !found.contains(&path) && !in_trash(&path) {
            found.push(path);
        }
    }
    found
}

// --------------------------------------------------------------------------------------------- run configs

/// Whether a directory entry's name is a run config: `upstream-<tag>.json`, with a
/// non-empty tag, and never the shared settings file.
pub fn is_run_config(path: &Path) -> bool {
    let Some(name) = path.file_name() else {
        return false;
    };
    let name = name.to_string_lossy();
    name.starts_with(CONFIG_PREFIX)
        && name.ends_with(CONFIG_SUFFIX)
        && !name.ends_with(SHARED_SETTINGS_SUFFIX)
        && name.chars().count() > EMPTY_CONFIG_NAME.chars().count()
}

/// All run config files in `directory` (name-matched, sorted); an unreadable
/// directory reads as empty.
pub fn config_files(directory: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else {
            return Vec::new();
        };
        let path = entry.path();
        if is_run_config(&path) {
            files.push(path);
        }
    }
    files.sort();
    files
}

/// Whether `directory` holds at least one run config; an unreadable directory
/// counts as empty.
pub fn has_configs(directory: &Path) -> bool {
    let Ok(entries) = fs::read_dir(directory) else {
        return false;
    };
    for entry in entries {
        let Ok(entry) = entry else {
            return false;
        };
        if is_run_config(&entry.path()) {
            return true;
        }
    }
    false
}

/// Model id syntax from models.py `MODEL_ID`: lowercase ASCII letters, digits,
/// `_`, `-` and single dots; first character alphanumeric; at most 128 chars.
pub fn valid_model_id(id: &str) -> bool {
    let mut chars = id.chars();
    match chars.next() {
        Some(first) if first.is_ascii_lowercase() || first.is_ascii_digit() => {}
        _ => return false,
    }
    if id.chars().count() > 128 || id.contains("..") {
        return false;
    }
    id.chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-' | '.'))
}

/// The model id a run config file name denotes, when its name matches
/// `upstream-<tag>.json` and `<tag>` is a valid model id.
pub fn model_id_from_config(path: &Path) -> Option<String> {
    if !is_run_config(path) {
        return None;
    }
    let name = path.file_name()?.to_string_lossy();
    let id = name
        .strip_prefix(CONFIG_PREFIX)?
        .strip_suffix(CONFIG_SUFFIX)?;
    if valid_model_id(id) {
        Some(id.to_string())
    } else {
        None
    }
}

/// `model_name` shortened the way models.py `_short` does: non-printable
/// characters become spaces and the result is cut to 120 characters.
fn short_string(value: Option<&Value>) -> Option<String> {
    let value = value?.as_str()?;
    Some(
        value
            .chars()
            .map(|c| if printable(c) { c } else { ' ' })
            .take(120)
            .collect(),
    )
}

fn printable(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    if c.is_control() || c == '\u{7f}' || c.is_whitespace() {
        return false;
    }
    !matches!(
        c,
        '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{feff}'
    )
}

/// Read and validate one run config, with the same messages models.py `_read`
/// uses. Symlinks and non-regular files are refused; readers never follow a
/// config symlink.
fn read_run_config(path: &Path) -> Result<Map<String, Value>, String> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|_| "run config is unreadable or invalid JSON".to_string())?;
    if metadata.file_type().is_symlink() {
        return Err("run config must not be a symlink".to_string());
    }
    if !metadata.file_type().is_file() {
        return Err("run config must be a regular file under 1 MiB".to_string());
    }
    if metadata.len() > MAX_CONFIG_BYTES {
        return Err("run config exceeds 1 MiB".to_string());
    }
    let bytes = read_up_to(path, MAX_CONFIG_BYTES + 1)
        .map_err(|_| "run config is unreadable or invalid JSON".to_string())?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err("run config exceeds 1 MiB".to_string());
    }
    let value = parse_json_value(&bytes)
        .map_err(|_| "run config is unreadable or invalid JSON".to_string())?;
    let Value::Object(map) = value else {
        return Err("run config lacks engine, tokenizer or string arguments".to_string());
    };
    let exe_ok = map
        .get("exe")
        .and_then(Value::as_str)
        .is_some_and(|value| !value.is_empty());
    let tokenizer_ok = map
        .get("tokenizer")
        .and_then(Value::as_str)
        .is_some_and(|value| !value.is_empty());
    let args_ok = map
        .get("args")
        .and_then(Value::as_array)
        .is_some_and(|args| args.iter().all(Value::is_string));
    if !exe_ok || !tokenizer_ok || !args_ok {
        return Err("run config lacks engine, tokenizer or string arguments".to_string());
    }
    Ok(map)
}

// --------------------------------------------------------------------------------------------- places

/// The install folder of the control component that is running: components sit
/// at `<store>/components/control/<version>` and that store's run configs live in
/// `<store>/install`. `None` for anything else (a source checkout, an old
/// Terminal folder).
pub fn component_store_install(here: &Path) -> Option<PathBuf> {
    let control_dir = here.parent()?;
    let name = control_dir.file_name()?;
    if !name.to_string_lossy().eq_ignore_ascii_case("control") {
        return None;
    }
    // Python: `here.parents[1].parent / "install"`.
    let components = control_dir.parent().unwrap_or(Path::new(""));
    let store_root = components.parent().unwrap_or(components);
    Some(store_root.join("install"))
}

fn path_exists(path: &Path) -> bool {
    path.exists()
}

/// `path.resolve()` (non-strict): canonicalize what exists, otherwise lexically
/// normalize the absolute form.
fn resolve_lenient(path: &Path) -> PathBuf {
    if let Ok(canonical) = fs::canonicalize(path) {
        return canonical;
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    lexical_normalize(&absolute)
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                // `path` is absolute here, so popping at the root is a no-op.
                out.pop();
            }
            Component::Normal(part) => out.push(part),
        }
    }
    out
}

fn path_key(path: &Path, windows: bool) -> String {
    let text = resolve_lenient(path).to_string_lossy().into_owned();
    if windows {
        text.to_lowercase()
    } else {
        text
    }
}

/// Treat an empty path as `.`, the way Python's `Path("")` does.
fn normalized_empty(path: PathBuf) -> PathBuf {
    if path.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        path
    }
}

/// Every folder that holds run configs, in priority order:
/// `datadir`, `here` (and the running control component's own store),
/// `remembered`, `app`, and (outside the desktop app) the app settings' installs.
///
/// An explicit folder (argument or `UPSTREAM_INSTALL_DIR`) is the only one looked
/// at; it is returned even when it holds no configs. Everywhere else, only
/// folders holding at least one config are returned.
pub fn places(platform: &Platform, here: Option<&Path>, explicit: Option<&Path>) -> Vec<Place> {
    let explicit_raw: Option<PathBuf> = match explicit {
        Some(path) => Some(path.to_path_buf()),
        None => platform
            .env
            .get(crate::legacy_compat::ENV_INSTALL_DIR)
            .map(PathBuf::from),
    };
    if let Some(raw) = explicit_raw {
        let path = expand_tilde(&normalized_empty(raw), platform);
        let configs = config_files(&path).len();
        return vec![Place {
            path,
            source: Source::Explicit,
            configs,
        }];
    }

    let mut candidates: Vec<(PathBuf, Source)> = Vec::new();
    if let Some(data_root) = platform.env_value(crate::legacy_compat::ENV_DATA_DIR) {
        candidates.push((
            expand_tilde(Path::new(data_root), platform).join("install"),
            Source::Datadir,
        ));
    }
    if let Some(here) = here {
        let here = normalized_empty(here.to_path_buf());
        candidates.push((here.clone(), Source::Here));
        if let Some(own_store) = component_store_install(&here) {
            candidates.push((own_store, Source::Here));
        }
    }
    let own_settings = own_settings_file(platform);
    candidates.extend(
        installs_in(&read_json(&own_settings), platform)
            .into_iter()
            .map(|path| (path, Source::Remembered)),
    );
    candidates.push((app_install_dir(platform), Source::App));
    if !in_app_mode(platform) {
        let app_settings = app_settings_file(platform);
        candidates.extend(
            installs_in(&read_json(&app_settings), platform)
                .into_iter()
                .map(|path| (path, Source::App)),
        );
    }

    let mut out: Vec<Place> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (path, source) in candidates {
        let key = path_key(&path, platform.windows);
        if !seen.insert(key) {
            continue;
        }
        let configs = config_files(&path).len();
        if configs == 0 {
            continue;
        }
        let shown = match source {
            Source::Here => path,
            _ => {
                if path_exists(&path) {
                    resolve_lenient(&path)
                } else {
                    path
                }
            }
        };
        out.push(Place {
            path: shown,
            source,
            configs,
        });
    }
    out
}

/// The main install folder and how it was found. With no run config anywhere it
/// is the app's folder, where a new model would be installed (`default`).
pub fn find_install(
    platform: &Platform,
    here: Option<&Path>,
    explicit: Option<&Path>,
) -> (PathBuf, Source) {
    let found = places(platform, here, explicit);
    if let Some(first) = found.first() {
        return (first.path.clone(), first.source);
    }
    (app_install_dir(platform), Source::Default)
}

// --------------------------------------------------------------------------------------------- model listing

fn scan_model_configs(directory: &Path) -> Result<Vec<(String, PathBuf)>, ()> {
    let entries = fs::read_dir(directory).map_err(|_| ())?;
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|_| ())?;
        let path = entry.path();
        if let Some(id) = model_id_from_config(&path) {
            found.push((id, path));
        }
    }
    found.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(found)
}

fn place_issue(place: &Place, error: &str) -> DiscoveredModel {
    DiscoveredModel {
        id: place
            .path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
        name: None,
        config: None,
        install_dir: place.path.clone(),
        source: place.source,
        component_status: "invalid".to_string(),
        error: Some(error.to_string()),
    }
}

/// Scan every place's `upstream-*.json` run configs and return the discovered
/// model entries with their place source labels.
///
/// Mirrors `models.list_installed`: places are visited in priority order, ids
/// are sorted within a place, and an id already seen in a main place is skipped.
/// A place with more than 128 configs yields one invalid entry instead of its
/// models; an unreadable config yields an invalid entry for that id. Malformed
/// JSON, invalid UTF-8 and a missing engine/tokenizer/args never abort the scan.
pub fn discover(platform: &Platform, here: Option<&Path>, explicit: Option<&Path>) -> Discovery {
    let found_places = places(platform, here, explicit);
    let (install_dir, install_dir_source) = find_install(platform, here, explicit);
    let mut models: Vec<DiscoveredModel> = Vec::new();
    for place in &found_places {
        let entries = match scan_model_configs(&place.path) {
            Ok(entries) => entries,
            Err(()) => {
                models.push(place_issue(place, "cannot read installed model directory"));
                continue;
            }
        };
        if entries.len() > MAX_CONFIGS {
            models.push(place_issue(
                place,
                "more than 128 model configs need inspection",
            ));
            continue;
        }
        for (id, path) in entries {
            if models.iter().any(|model| model.id == id) {
                continue;
            }
            match read_run_config(&path) {
                Ok(config) => {
                    let name = short_string(config.get("model_name"))
                        .filter(|name| !name.is_empty())
                        .unwrap_or_else(|| id.clone());
                    models.push(DiscoveredModel {
                        id,
                        name: Some(name),
                        config: Some(path),
                        install_dir: place.path.clone(),
                        source: place.source,
                        component_status: "unverified".to_string(),
                        error: None,
                    });
                }
                Err(error) => models.push(DiscoveredModel {
                    id,
                    name: None,
                    config: Some(path),
                    install_dir: place.path.clone(),
                    source: place.source,
                    component_status: "invalid".to_string(),
                    error: Some(error),
                }),
            }
        }
    }
    Discovery {
        install_dir,
        install_dir_source,
        places: found_places,
        models,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of(pairs: &[(&str, &str)]) -> EnvMap {
        pairs
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect()
    }

    fn platform(windows: bool, home: &Path, pairs: &[(&str, &str)]) -> Platform {
        Platform::new(windows, home, env_of(pairs))
    }

    fn base() -> (tempfile::TempDir, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let base = fs::canonicalize(tmp.path()).unwrap();
        (tmp, base)
    }

    fn write_file(path: &Path, content: &[u8]) {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).unwrap();
            }
        }
        fs::write(path, content).unwrap();
    }

    fn write_config(path: &Path) {
        write_file(path, br#"{"exe":"e","tokenizer":"t","args":[]}"#);
    }

    /// The mock desktop layout from `GuiLayout.setUp`: POSIX folders with
    /// `XDG_DATA_HOME`/`XDG_CONFIG_HOME` pointing into the temp dir.
    fn gui_platform(base: &Path) -> Platform {
        let local = base.join("local");
        let config = base.join("config");
        let home = base.join("home");
        Platform::new(
            false,
            &home,
            env_of(&[
                ("XDG_DATA_HOME", local.to_str().unwrap()),
                ("XDG_CONFIG_HOME", config.to_str().unwrap()),
                ("HOME", home.to_str().unwrap()),
                ("XDG_DOCUMENTS_DIR", ""),
            ]),
        )
    }

    fn ids(discovery: &Discovery) -> Vec<&str> {
        discovery
            .models
            .iter()
            .map(|model| model.id.as_str())
            .collect()
    }

    #[test]
    fn app_install_is_found_by_default_and_models_are_listed() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let install = app_install_dir(&p);
        assert_eq!(install, base.join(concat!("local/str", "ata/install")));
        write_file(
            &install.join(concat!("str", "ata-gyro-gyro-s.json")),
            concat!("{\"exe\":\"component:str", "ata-engine\",\"tokenizer\":\"t\",\"args\":[],\"model_name\":\"qwen3.8-flash-next-gyro-gyro-s\"}").as_bytes(),
        );
        write_file(
            &app_settings_file(&p),
            format!(
                r#"{{"data_dir":"{}","installs":["{}"]}}"#,
                base.join("docs").display(),
                install.display()
            )
            .as_bytes(),
        );
        let terminal = base.join("terminal");
        fs::create_dir_all(&terminal).unwrap();

        let found = places(&p, Some(&terminal), None);
        assert_eq!(
            found,
            vec![Place {
                path: install.clone(),
                source: Source::App,
                configs: 1
            }]
        );
        let (dir, source) = find_install(&p, Some(&terminal), None);
        assert_eq!(dir, install);
        assert_eq!(source, Source::App);

        let discovery = discover(&p, Some(&terminal), None);
        assert_eq!(discovery.install_dir, install);
        assert_eq!(discovery.install_dir_source, Source::App);
        assert_eq!(ids(&discovery), vec!["gyro-gyro-s"]);
        let model = &discovery.models[0];
        assert_eq!(
            model.name.as_deref(),
            Some("qwen3.8-flash-next-gyro-gyro-s")
        );
        assert_eq!(model.source, Source::App);
        assert_eq!(
            model.config,
            Some(install.join(concat!("str", "ata-gyro-gyro-s.json")))
        );
        assert_eq!(model.component_status, "unverified");
        assert!(model.error.is_none());
        assert_eq!(model.to_model_entry().id, "gyro-gyro-s");
        assert_eq!(discovery.to_model_list().models.len(), 1);
    }

    #[test]
    fn explicit_install_dir_is_the_only_place() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        write_config(&app_install_dir(&p).join(concat!("str", "ata-app.json")));
        let other = base.join("other");
        fs::create_dir_all(&other).unwrap();

        let found = places(&p, None, Some(&other));
        assert_eq!(
            found,
            vec![Place {
                path: other.clone(),
                source: Source::Explicit,
                configs: 0
            }]
        );
        let (dir, source) = find_install(&p, None, Some(&other));
        assert_eq!(dir, other);
        assert_eq!(source, Source::Explicit);
        let discovery = discover(&p, None, Some(&other));
        assert!(discovery.models.is_empty());
        assert_eq!(discovery.places.len(), 1);

        // The explicit folder does not need to exist.
        let missing = base.join("missing");
        let found = places(&p, None, Some(&missing));
        assert_eq!(found[0].path, missing);
        assert_eq!(found[0].configs, 0);
    }

    #[test]
    fn bitinf_install_dir_env_acts_as_explicit_and_tilde_expands() {
        let (_tmp, base) = base();
        let home = base.join("home");
        let dir = base.join("env-install");
        write_config(&dir.join(concat!("str", "ata-env.json")));
        let p = Platform::new(
            false,
            &home,
            env_of(&[(crate::legacy_compat::ENV_INSTALL_DIR, dir.to_str().unwrap())]),
        );
        let found = places(&p, None, None);
        assert_eq!(
            found,
            vec![Place {
                path: dir.clone(),
                source: Source::Explicit,
                configs: 1
            }]
        );
        assert_eq!(find_install(&p, None, None), (dir, Source::Explicit));

        let tilde_home = base.join("tilde-home");
        let tilde_platform = platform(false, &tilde_home, &[]);
        let found = places(&tilde_platform, None, Some(Path::new("~/inst")));
        assert_eq!(found[0].path, tilde_home.join("inst"));
        assert_eq!(found[0].source, Source::Explicit);
    }

    #[cfg(unix)]
    #[test]
    fn remembered_older_install_and_app_install_are_both_listed() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let app = app_install_dir(&p);
        write_config(&app.join(concat!("str", "ata-gyro-gyro-s.json")));
        let old = base.join(concat!("T-Str", "ata"));
        write_config(&old.join(concat!("str", "ata-qwen-iq3_xxs.json")));
        let own = own_settings_file(&p);
        assert_eq!(own, base.join(concat!("config/str", "ata/settings.json")));
        write_file(
            &own,
            format!(r#"{{"installs":["{}"]}}"#, old.display()).as_bytes(),
        );
        let terminal = base.join("terminal");
        fs::create_dir_all(&terminal).unwrap();

        let found = places(&p, Some(&terminal), None);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].source, Source::Remembered);
        assert_eq!(found[0].path, old);
        assert_eq!(found[1].source, Source::App);
        assert_eq!(found[1].path, app);
        let (_, source) = find_install(&p, Some(&terminal), None);
        assert_eq!(source, Source::Remembered);

        let discovery = discover(&p, Some(&terminal), None);
        assert_eq!(ids(&discovery), vec!["qwen-iq3_xxs", "gyro-gyro-s"]);
        assert_eq!(discovery.models[0].source, Source::Remembered);
        assert_eq!(discovery.models[1].source, Source::App);
        assert_eq!(discovery.install_dir_source, Source::Remembered);
        // No model_name in the config: the id is the name.
        assert_eq!(discovery.models[0].name.as_deref(), Some("qwen-iq3_xxs"));
    }

    #[cfg(unix)]
    #[test]
    fn inside_the_app_an_older_install_is_still_not_adopted() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let install = app_install_dir(&p);
        write_config(&install.join(concat!("str", "ata-gyro-gyro-s.json")));
        let old = base.join(concat!("T-Str", "ata"));
        write_config(&old.join(concat!("str", "ata-x.json")));
        write_file(
            &own_settings_file(&p),
            format!(r#"{{"installs":["{}"]}}"#, old.display()).as_bytes(),
        );
        let app_settings = app_settings_file(&p);
        write_file(
            &app_settings,
            format!(
                r#"{{"installs":["{}"],"data_dir":"{}"}}"#,
                install.display(),
                base.join("docs").display()
            )
            .as_bytes(),
        );
        let mut env = p.env.clone();
        env.insert(
            crate::legacy_compat::ENV_SETTINGS_FILE.to_string(),
            app_settings.to_str().unwrap().to_string(),
        );
        let app_platform = Platform::new(false, &p.home, env);
        assert!(in_app_mode(&app_platform));

        let found = places(&app_platform, None, None);
        assert_eq!(
            found,
            vec![Place {
                path: install.clone(),
                source: Source::Remembered,
                configs: 1
            }]
        );
        let discovery = discover(&app_platform, None, None);
        assert_eq!(ids(&discovery), vec!["gyro-gyro-s"]);
    }

    #[test]
    fn in_app_mode_needs_a_non_empty_settings_file_variable() {
        let home = Path::new("/home/someone");
        assert!(!in_app_mode(&platform(false, home, &[])));
        assert!(!in_app_mode(&platform(
            false,
            home,
            &[(crate::legacy_compat::ENV_SETTINGS_FILE, "")]
        )));
        assert!(in_app_mode(&platform(
            false,
            home,
            &[(
                crate::legacy_compat::ENV_SETTINGS_FILE,
                "/tmp/app-settings.json"
            )]
        )));
    }

    #[cfg(unix)]
    #[test]
    fn running_component_store_owns_the_place_list() {
        let (_tmp, base) = base();
        let local = base.join("local");
        let roaming = base.join("roaming");
        let p = Platform::new(
            true,
            base.join("home"),
            env_of(&[
                ("LOCALAPPDATA", local.to_str().unwrap()),
                ("APPDATA", roaming.to_str().unwrap()),
            ]),
        );
        let store = local.join(concat!("Str", "ata"));
        let control = store
            .join("components")
            .join("control")
            .join("0.1.66-windows-x86_64-cuda-cuda13");
        fs::create_dir_all(&control).unwrap();
        let own = store.join("install");
        write_file(
            &own.join(concat!("str", "ata-iq3_s.json")),
            concat!("{\"exe\":\"component:str", "ata-engine\",\"args\":[]}").as_bytes(),
        );
        let checkout = base
            .join("repos")
            .join(concat!("Str", "ata"))
            .join("terminal");
        write_file(
            &checkout.join(concat!("str", "ata-iq3_s.json")),
            format!(
                r#"{{"exe":"{}","args":[]}}"#,
                checkout.join(concat!("engine/str", "ata.exe")).display()
            )
            .as_bytes(),
        );
        let settings = roaming.join(concat!("Str", "ata")).join("settings.json");
        write_file(
            &settings,
            format!(
                r#"{{"installs":["{}","{}"]}}"#,
                checkout.display(),
                own.display()
            )
            .as_bytes(),
        );

        let found = places(&p, Some(&control), None);
        assert_eq!(
            found.iter().map(|place| place.source).collect::<Vec<_>>(),
            vec![Source::Here, Source::Remembered]
        );
        assert_eq!(found[0].path, own);
        assert_eq!(found[1].path, checkout);
        let (dir, source) = find_install(&p, Some(&control), None);
        assert_eq!(dir, own);
        assert_eq!(source, Source::Here);

        let plain = places(&p, Some(&checkout), None);
        assert_eq!(
            plain.iter().map(|place| place.source).collect::<Vec<_>>(),
            vec![Source::Here, Source::Remembered]
        );
        assert_eq!(plain[0].path, checkout);
        assert_eq!(plain[1].path, own);
    }

    #[test]
    fn component_store_install_only_applies_to_a_control_child() {
        assert_eq!(
            component_store_install(Path::new("/store/components/control/0.1.66")),
            Some(PathBuf::from("/store/install"))
        );
        assert_eq!(
            component_store_install(Path::new("/store/components/Control/0.1.66")),
            Some(PathBuf::from("/store/install"))
        );
        assert_eq!(
            component_store_install(Path::new(concat!("/store/repos/Str", "ata/terminal"))),
            None
        );
        assert_eq!(component_store_install(Path::new("/store/control")), None);
        assert_eq!(
            component_store_install(Path::new("control/1.0")),
            Some(PathBuf::from("install"))
        );
    }

    #[test]
    fn datadir_install_comes_before_the_app_install() {
        let (_tmp, base) = base();
        let data = base.join("data");
        let local = base.join("local");
        let p = Platform::new(
            false,
            base.join("home"),
            env_of(&[
                ("XDG_DATA_HOME", local.to_str().unwrap()),
                (crate::legacy_compat::ENV_DATA_DIR, data.to_str().unwrap()),
            ]),
        );
        write_config(&data.join("install").join(concat!("str", "ata-data.json")));
        write_config(&app_install_dir(&p).join(concat!("str", "ata-app.json")));

        let found = places(&p, None, None);
        assert_eq!(
            found.iter().map(|place| place.source).collect::<Vec<_>>(),
            vec![Source::Datadir, Source::App]
        );
        assert_eq!(found[0].path, data.join("install"));
        let (dir, source) = find_install(&p, None, None);
        assert_eq!(dir, data.join("install"));
        assert_eq!(source, Source::Datadir);
        let discovery = discover(&p, None, None);
        assert_eq!(ids(&discovery), vec!["data", "app"]);
        assert_eq!(discovery.models[0].source, Source::Datadir);
        assert_eq!(discovery.models[1].source, Source::App);
    }

    #[test]
    fn find_install_defaults_to_app_folder_when_no_configs_exist() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let terminal = base.join("terminal");
        fs::create_dir_all(&terminal).unwrap();
        assert!(places(&p, Some(&terminal), None).is_empty());

        let (dir, source) = find_install(&p, Some(&terminal), None);
        assert_eq!(dir, app_install_dir(&p));
        assert_eq!(source, Source::Default);

        let discovery = discover(&p, Some(&terminal), None);
        assert!(discovery.models.is_empty());
        assert_eq!(discovery.install_dir, app_install_dir(&p));
        assert_eq!(discovery.install_dir_source, Source::Default);
        let list = discovery.to_model_list();
        assert_eq!(
            list.install_dir.as_deref(),
            Some(app_install_dir(&p).to_string_lossy().as_ref())
        );
        assert_eq!(list.install_dirs.len(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn remembered_installs_tolerate_bad_entries_trash_and_caps() {
        let (_tmp, base) = base();
        let home = base.join("home");
        let p = platform(false, &home, &[("HOME", home.to_str().unwrap())]);
        let old = base.join("old");
        let tilde_expanded = home.join("tilde-install");
        let raw = format!(
            r#"{{
                "installs": ["{}", "relative/path", 42, "", null, "~/tilde-install", "{}", "{}/.Trash/files/x", "C:\\$Recycle.Bin\\foo", "{}"]
            }}"#,
            old.display(),
            old.display(),
            base.display(),
            tilde_expanded.display()
        );
        let settings: Map<String, Value> = serde_json::from_str(&raw).unwrap();
        assert_eq!(installs_in(&settings, &p), vec![old, tilde_expanded]);

        let not_a_list: Map<String, Value> =
            serde_json::from_str(r#"{"installs":"/somewhere"}"#).unwrap();
        assert!(installs_in(&not_a_list, &p).is_empty());
        assert!(installs_in(&Map::new(), &p).is_empty());

        let mut entries: Vec<Value> = (0..25)
            .map(|i| Value::String(format!("/nonexistent/old-{i}")))
            .collect();
        entries.extend([Value::String(relative_path_string()), Value::from(7)]);
        let mut capped = Map::new();
        capped.insert("installs".to_string(), Value::Array(entries));
        let got = installs_in(&capped, &p);
        assert_eq!(got.len(), MAX_REMEMBERED_INSTALLS);
        assert_eq!(got[0], PathBuf::from("/nonexistent/old-0"));
        assert_eq!(got[19], PathBuf::from("/nonexistent/old-19"));
    }

    fn relative_path_string() -> String {
        "relative/settings/path".to_string()
    }

    #[test]
    fn trash_folders_are_recognised() {
        assert!(in_trash(Path::new("/home/u/.local/share/Trash/files/old")));
        assert!(in_trash(Path::new("/home/u/.local/share/Trash/info/x")));
        assert!(in_trash(Path::new("/x/trash/files/old")));
        assert!(in_trash(Path::new("/x/trash/expunged/old")));
        assert!(in_trash(Path::new("/home/u/projects/.Trash/old")));
        assert!(in_trash(Path::new("/mnt/disk/.Trash-1000/files/old")));
        assert!(in_trash(Path::new("/mnt/disk/$RECYCLE.BIN/S-1-5/old")));
        assert!(in_trash(Path::new("C:\\$Recycle.Bin\\S-1-5-21\\old")));
        assert!(in_trash(Path::new("/x/recycler/old")));
        assert!(in_trash(Path::new("/x/$Recycle.Bin.old/old")));
        assert!(!in_trash(Path::new("/x/trash/other/old")));
        assert!(!in_trash(Path::new("/home/u/trashy/old")));
        assert!(!in_trash(Path::new("/home/u/old")));
    }

    #[test]
    fn malformed_settings_files_are_ignored() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let own = own_settings_file(&p);
        write_file(&own, b"{not json");
        assert!(read_json(&own).is_empty());
        write_file(&own, &[0xff, 0xfe, 0x00]);
        assert!(read_json(&own).is_empty());
        write_file(&own, b"[1,2,3]");
        assert!(read_json(&own).is_empty());
        write_file(&own, b"{}");
        assert!(read_json(&own).is_empty());
        assert!(read_json(&base.join("absent.json")).is_empty());

        write_config(&app_install_dir(&p).join(concat!("str", "ata-app.json")));
        let discovery = discover(&p, None, None);
        assert_eq!(discovery.install_dir_source, Source::App);
        assert_eq!(ids(&discovery), vec!["app"]);
    }

    #[test]
    fn read_json_handles_bom_and_size_limit() {
        let (_tmp, base) = base();
        let path = base.join("settings.json");
        let mut with_bom = vec![0xEF, 0xBB, 0xBF];
        with_bom.extend_from_slice(br#"{"installs":["x"]}"#);
        write_file(&path, &with_bom);
        assert_eq!(
            read_json(&path)
                .get("installs")
                .and_then(Value::as_array)
                .map(Vec::len),
            Some(1)
        );

        write_file(&path, b"not json");
        assert!(read_json(&path).is_empty());
        write_file(&path, b"\"string\"");
        assert!(read_json(&path).is_empty());

        // Over 1 MiB: the bounded read is truncated mid-object, so nothing parses.
        let mut big = b"{\"installs\":[\"".to_vec();
        big.extend(std::iter::repeat_n(b'a', 1024 * 1024 + 10));
        big.extend_from_slice(b"\"]}");
        write_file(&path, &big);
        assert!(read_json(&path).is_empty());
    }

    #[test]
    fn config_matching_follows_the_filename_rules() {
        let (_tmp, base) = base();
        let dir = base.join("inst");
        for name in [
            concat!("str", "ata-b.json"),
            concat!("str", "ata-a.json"),
            concat!("str", "ata-BAD.json"),
            concat!("str", "ata-two-words.json"),
            concat!("str", "ata-x.shared-settings.json"),
            crate::legacy_compat::EMPTY_CONFIG_NAME,
            concat!("str", "ata-y.json.txt"),
            concat!("xstr", "ata-z.json"),
            concat!("str", "ata-nojson"),
            concat!("str", "ata-dots.v1.json"),
            concat!("str", "ata-a..b.json"),
        ] {
            write_config(&dir.join(name));
        }
        let names: Vec<String> = config_files(&dir)
            .iter()
            .filter_map(|path| {
                path.file_name()
                    .map(|name| name.to_string_lossy().into_owned())
            })
            .collect();
        assert_eq!(
            names,
            vec![
                concat!("str", "ata-BAD.json"),
                concat!("str", "ata-a..b.json"),
                concat!("str", "ata-a.json"),
                concat!("str", "ata-b.json"),
                concat!("str", "ata-dots.v1.json"),
                concat!("str", "ata-two-words.json"),
            ]
        );
        assert!(has_configs(&dir));
        assert!(is_run_config(&dir.join(concat!("str", "ata-BAD.json"))));
        assert!(model_id_from_config(&dir.join(concat!("str", "ata-BAD.json"))).is_none());
        assert!(is_run_config(&dir.join(concat!("str", "ata-a..b.json"))));
        assert!(model_id_from_config(&dir.join(concat!("str", "ata-a..b.json"))).is_none());
        assert!(!is_run_config(
            &dir.join(concat!("str", "ata-x.shared-settings.json"))
        ));
        assert!(!is_run_config(
            &dir.join(crate::legacy_compat::EMPTY_CONFIG_NAME)
        ));
        assert!(!is_run_config(&dir.join(concat!("str", "ata-y.json.txt"))));
        assert!(!is_run_config(&dir.join(concat!("xstr", "ata-z.json"))));
        assert_eq!(
            model_id_from_config(&dir.join(concat!("str", "ata-dots.v1.json"))).as_deref(),
            Some("dots.v1")
        );
        assert!(config_files(&base.join("missing")).is_empty());
        assert!(!has_configs(&base.join("missing")));
        // A regular file is not a directory holding configs.
        assert!(!has_configs(&dir.join(concat!("str", "ata-a.json"))));
    }

    #[test]
    fn place_presence_uses_the_broader_filename_rule() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        write_config(&app_install_dir(&p).join(concat!("str", "ata-BAD.json")));
        let found = places(&p, None, None);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].configs, 1);
        assert_eq!(found[0].source, Source::App);
        let discovery = discover(&p, None, None);
        assert!(discovery.models.is_empty());
        assert_eq!(discovery.install_dir_source, Source::App);
    }

    #[test]
    fn valid_model_ids_follow_the_models_py_regex() {
        for id in [
            "a",
            "gyro-gyro-s",
            "qwen3.8",
            "deepseek-v4.1-flash",
            "a_b-1.2",
            "0",
            "x.",
        ] {
            assert!(valid_model_id(id), "{id} should be valid");
        }
        for id in ["", "Gyro", "-a", ".a", "a..b", "a/b", "a b", "a\\b", "é"] {
            assert!(!valid_model_id(id), "{id} should be invalid");
        }
        let long = "a".repeat(128);
        assert!(valid_model_id(&long));
        assert!(!valid_model_id(&format!("{long}a")));
    }

    #[test]
    fn malformed_configs_become_invalid_entries_without_hiding_others() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let install = app_install_dir(&p);
        write_config(&install.join(concat!("str", "ata-good.json")));
        write_file(&install.join(concat!("str", "ata-bad.json")), b"{not json");
        write_file(
            &install.join(concat!("str", "ata-shape.json")),
            br#"{"exe":"","tokenizer":"t","args":[]}"#,
        );
        write_file(
            &install.join(concat!("str", "ata-args.json")),
            br#"{"exe":"e","tokenizer":"t","args":[1]}"#,
        );
        write_file(&install.join(concat!("str", "ata-array.json")), b"[]");
        write_file(
            &install.join(concat!("str", "ata-binary.json")),
            &[0xff, 0xfe, 0x00],
        );
        write_file(
            &install.join(concat!("str", "ata-huge.json")),
            &vec![b' '; (MAX_CONFIG_BYTES + 1) as usize],
        );

        let discovery = discover(&p, None, None);
        assert_eq!(
            ids(&discovery),
            vec!["args", "array", "bad", "binary", "good", "huge", "shape"]
        );
        for model in &discovery.models {
            assert_eq!(model.source, Source::App);
            assert_eq!(model.install_dir, install);
            assert!(model.config.is_some());
            if model.id == "good" {
                assert_eq!(model.component_status, "unverified");
                assert!(model.error.is_none());
                assert_eq!(model.name.as_deref(), Some("good"));
            } else {
                assert_eq!(model.component_status, "invalid");
                assert!(model.error.is_some());
                assert_eq!(model.name, None);
            }
        }
        let error_of = |id: &str| {
            discovery
                .models
                .iter()
                .find(|model| model.id == id)
                .and_then(|model| model.error.as_deref())
        };
        assert_eq!(
            error_of("bad"),
            Some("run config is unreadable or invalid JSON")
        );
        assert_eq!(
            error_of("binary"),
            Some("run config is unreadable or invalid JSON")
        );
        assert_eq!(
            error_of("shape"),
            Some("run config lacks engine, tokenizer or string arguments")
        );
        assert_eq!(
            error_of("args"),
            Some("run config lacks engine, tokenizer or string arguments")
        );
        assert_eq!(
            error_of("array"),
            Some("run config lacks engine, tokenizer or string arguments")
        );
        assert_eq!(error_of("huge"), Some("run config exceeds 1 MiB"));

        let bad = discovery
            .models
            .iter()
            .find(|model| model.id == "bad")
            .unwrap();
        let entry = bad.to_model_entry();
        assert_eq!(entry.id, "bad");
        assert_eq!(entry.component_status, "invalid");
        assert_eq!(entry.error, bad.error);
        assert!(entry.source_config.is_some());
        assert_eq!(entry.name, None);
    }

    #[test]
    fn model_names_are_shortened_and_bounded() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let install = app_install_dir(&p);
        write_file(
            &install.join(concat!("str", "ata-named.json")),
            format!(
                r#"{{"exe":"e","tokenizer":"t","args":[],"model_name":"a{}b\u001b\u007f"}}"#,
                "x".repeat(130)
            )
            .as_bytes(),
        );
        write_file(
            &install.join(concat!("str", "ata-blank.json")),
            br#"{"exe":"e","tokenizer":"t","args":[],"model_name":""}"#,
        );
        let discovery = discover(&p, None, None);
        let named = discovery
            .models
            .iter()
            .find(|model| model.id == "named")
            .unwrap();
        let name = named.name.as_deref().unwrap();
        assert_eq!(name.chars().count(), 120);
        assert!(name.starts_with("ax"));
        assert_eq!(
            discovery
                .models
                .iter()
                .find(|model| model.id == "blank")
                .and_then(|model| model.name.as_deref()),
            Some("blank")
        );
    }

    #[cfg(unix)]
    #[test]
    fn duplicate_model_ids_take_the_main_place() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let old = base.join("old");
        write_file(
            &old.join(concat!("str", "ata-shared.json")),
            br#"{"exe":"e","tokenizer":"t","args":[],"model_name":"from-old"}"#,
        );
        write_file(
            &own_settings_file(&p),
            format!(r#"{{"installs":["{}"]}}"#, old.display()).as_bytes(),
        );
        let app = app_install_dir(&p);
        write_file(
            &app.join(concat!("str", "ata-shared.json")),
            br#"{"exe":"e","tokenizer":"t","args":[],"model_name":"from-app"}"#,
        );
        let discovery = discover(&p, None, None);
        assert_eq!(ids(&discovery), vec!["shared"]);
        let model = &discovery.models[0];
        assert_eq!(model.source, Source::Remembered);
        assert_eq!(model.name.as_deref(), Some("from-old"));
        assert_eq!(
            model.config,
            Some(old.join(concat!("str", "ata-shared.json")))
        );
        assert_eq!(discovery.install_dir_source, Source::Remembered);
        // Both places are still reported.
        assert_eq!(discovery.places.len(), 2);
    }

    #[test]
    fn more_than_128_configs_mark_the_place_invalid() {
        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let install = app_install_dir(&p);
        for i in 0..=MAX_CONFIGS {
            write_config(&install.join(format!(concat!("str", "ata-m{i:03}.json"), i = i)));
        }
        let discovery = discover(&p, None, None);
        assert_eq!(discovery.models.len(), 1);
        let model = &discovery.models[0];
        assert_eq!(model.id, "install");
        assert_eq!(model.component_status, "invalid");
        assert_eq!(
            model.error.as_deref(),
            Some("more than 128 model configs need inspection")
        );
        assert!(model.config.is_none());
        assert_eq!(model.source, Source::App);
    }

    #[test]
    fn platform_directories_follow_posix_and_windows_layouts() {
        let (_tmp, base) = base();
        let home = base.join("home");
        let posix = platform(false, &home, &[]);
        assert_eq!(
            components_dir(&posix),
            home.join(concat!(".local/share/str", "ata/components"))
        );
        assert_eq!(
            app_install_dir(&posix),
            home.join(concat!(".local/share/str", "ata/install"))
        );
        assert_eq!(
            app_settings_file(&posix),
            home.join(concat!(".local/share/str", "ata/app-settings.json"))
        );
        assert_eq!(
            own_settings_file(&posix),
            home.join(concat!(".config/str", "ata/settings.json"))
        );

        let win = platform(true, &home, &[]);
        assert_eq!(
            components_dir(&win),
            home.join(concat!("AppData/Local/Str", "ata/components"))
        );
        assert_eq!(
            app_install_dir(&win),
            home.join(concat!("AppData/Local/Str", "ata/install"))
        );
        assert_eq!(
            app_settings_file(&win),
            home.join(concat!("AppData/Local/Str", "ata/app-settings.json"))
        );
        assert_eq!(
            own_settings_file(&win),
            home.join(concat!("AppData/Roaming/Str", "ata/settings.json"))
        );

        let custom = base.join("custom");
        let local = base.join("local");
        let roaming = base.join("roaming");
        let mounted = base.join("app-settings.json");
        let win_env = Platform::new(
            true,
            &home,
            env_of(&[
                (
                    crate::legacy_compat::ENV_COMPONENTS_DIR,
                    custom.to_str().unwrap(),
                ),
                ("APPDATA", roaming.to_str().unwrap()),
                ("LOCALAPPDATA", local.to_str().unwrap()),
                (
                    crate::legacy_compat::ENV_SETTINGS_FILE,
                    mounted.to_str().unwrap(),
                ),
            ]),
        );
        assert_eq!(components_dir(&win_env), custom);
        assert_eq!(app_install_dir(&win_env), base.join("install"));
        assert_eq!(app_settings_file(&win_env), base.join("app-settings.json"));
        assert_eq!(own_settings_file(&win_env), mounted);
        assert!(in_app_mode(&win_env));

        let xdg_data = base.join("xdgdata");
        let xdg_config = base.join("xdgconfig");
        let posix_env = Platform::new(
            false,
            &home,
            env_of(&[
                ("XDG_DATA_HOME", xdg_data.to_str().unwrap()),
                ("XDG_CONFIG_HOME", xdg_config.to_str().unwrap()),
            ]),
        );
        assert_eq!(
            components_dir(&posix_env),
            xdg_data.join(concat!("str", "ata/components"))
        );
        assert_eq!(
            own_settings_file(&posix_env),
            xdg_config.join(concat!("str", "ata/settings.json"))
        );
    }

    #[test]
    fn documents_dirs_deduplicate_and_expand_platform_locations() {
        let (_tmp, base) = base();
        let home = base.join("home");
        let docs = base.join("docs");
        let posix = Platform::new(
            false,
            &home,
            env_of(&[("XDG_DOCUMENTS_DIR", docs.to_str().unwrap())]),
        );
        assert_eq!(
            documents_dirs(&posix),
            vec![docs.clone(), home.join("Documents")]
        );

        let other = base.join("other");
        let posix_explicit = Platform::new(
            false,
            &home,
            env_of(&[
                (
                    crate::legacy_compat::ENV_DOCUMENTS_DIR,
                    other.to_str().unwrap(),
                ),
                ("XDG_DOCUMENTS_DIR", docs.to_str().unwrap()),
            ]),
        );
        assert_eq!(
            documents_dirs(&posix_explicit),
            vec![other.clone(), docs.clone(), home.join("Documents")]
        );

        let one_drive = base.join("onedrive");
        let win = Platform::new(
            true,
            &home,
            env_of(&[
                ("USERPROFILE", home.to_str().unwrap()),
                ("OneDrive", one_drive.to_str().unwrap()),
            ]),
        );
        assert_eq!(
            documents_dirs(&win),
            vec![home.join("Documents"), one_drive.join("Documents")]
        );

        // UPSTREAM_DOCUMENTS_DIR equal to the home Documents entry is kept once.
        let duplicated = Platform::new(
            false,
            &home,
            env_of(&[
                (
                    crate::legacy_compat::ENV_DOCUMENTS_DIR,
                    home.join("Documents").to_str().unwrap(),
                ),
                ("XDG_DOCUMENTS_DIR", docs.to_str().unwrap()),
            ]),
        );
        assert_eq!(
            documents_dirs(&duplicated),
            vec![home.join("Documents"), docs]
        );
    }

    #[test]
    fn source_labels_match_the_python_sources() {
        assert_eq!(Source::Datadir.as_str(), "datadir");
        assert_eq!(Source::Explicit.as_str(), "explicit");
        assert_eq!(Source::Here.as_str(), "here");
        assert_eq!(Source::Remembered.as_str(), "remembered");
        assert_eq!(Source::App.as_str(), "app");
        assert_eq!(Source::Default.as_str(), "default");
        assert_eq!(Source::Remembered.to_string(), "remembered");
        assert_eq!(
            serde_json::to_string(&Source::Datadir).unwrap(),
            "\"datadir\""
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_places_are_deduplicated_and_symlinked_configs_are_invalid() {
        use std::os::unix::fs::symlink;

        let (_tmp, base) = base();
        let p = gui_platform(&base);
        let real = base.join("real");
        write_config(&real.join(concat!("str", "ata-x.json")));
        let link = base.join("link");
        symlink(&real, &link).unwrap();
        write_file(
            &own_settings_file(&p),
            format!(
                r#"{{"installs":["{}","{}"]}}"#,
                real.display(),
                link.display()
            )
            .as_bytes(),
        );
        let app = app_install_dir(&p);
        write_config(&app.join(concat!("str", "ata-y.json")));

        let found = places(&p, None, None);
        assert_eq!(
            found.iter().map(|place| place.source).collect::<Vec<_>>(),
            vec![Source::Remembered, Source::App]
        );
        assert_eq!(found[0].path, real);

        let target = base.join("target.json");
        write_config(&target);
        symlink(&target, app.join(concat!("str", "ata-linked.json"))).unwrap();
        let discovery = discover(&p, None, None);
        let linked = discovery
            .models
            .iter()
            .find(|model| model.id == "linked")
            .unwrap();
        assert_eq!(linked.component_status, "invalid");
        assert_eq!(
            linked.error.as_deref(),
            Some("run config must not be a symlink")
        );
        let x = discovery
            .models
            .iter()
            .find(|model| model.id == "x")
            .unwrap();
        assert_eq!(x.source, Source::Remembered);
        assert_eq!(
            ids(&discovery),
            vec!["x", "linked", "y"],
            "sorted within each place, places in priority order"
        );
    }
}
