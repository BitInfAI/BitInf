//! Real, read-only model component inspection.
//!
//! Ports the file component half of Upstream's `upstream models list` / `models.py`
//! (`_read`, `_inspect_one`, `_summary`, `_missing_parts`, `list_installed`) and
//! the corresponding part of `doctor.py::inspect` (engine, tokenizer files,
//! path-valued arguments, and vision files).
//!
//! Reference: `/Users/supre/Documents/tmp/upstream` at Upstream baseline
//! `4f07a6b18`, files `terminal/control/models.py`,
//! `terminal/control/doctor.py`.
//!
//! Semantics carried over verbatim:
//!
//! * A run config is a regular, non-symlink file of at most 1 MiB, UTF-8 JSON
//!   (a UTF-8 BOM is accepted), with nonempty string `exe` and `tokenizer` and
//!   an `args` array of strings. Anything else makes the model row `invalid`.
//! * `model_name` and `backend` are shortened (`_short`): characters Python
//!   would call non-printable become spaces, truncated to 120 characters. The
//!   display name falls back to the model id when `model_name` is missing,
//!   non-string or empty.
//! * Engine: a nonempty regular file; on Unix it must also carry an execute
//!   bit, otherwise the component is `invalid` with
//!   `"engine file is not executable"`.
//! * Tokenizer: `vocab.json`, `merges.txt` and `token_type.json` must each be
//!   nonempty regular files beside the resolved tokenizer path.
//! * Arguments: `--pack` (directory), `--native` (file), `--ple-gguf` (file),
//!   `--expert-profile` (file), `--mtp` (directory, with Upstream's draft-depth
//!   and switch exceptions), `--control-vector-scaled` (file, trailing
//!   `:<float>` scale stripped) and `--loop-adapter` (file) are checked.
//!   Another occurrence of the same flag is checked again, as in Upstream.
//! * Relative paths resolve against the config's `cwd` when it is a nonempty
//!   string, else against the run config's folder; `~` expands to the home
//!   directory.
//! * `vision` objects check `exe`, `mmproj`, `model`; the `hy4flash` /
//!   `inkling2_loop` `--vision <file>` spelling is checked when `vision` is
//!   not an object.
//! * Required components that are `missing` or `invalid` become
//!   `COMPONENT_MISSING` / `COMPONENT_INVALID` error issues. `component_status`
//!   is `present` when there are no such issues, else `missing_or_invalid`.
//!   Invalid configs have `component_status: invalid` and an `error`.
//! * Only `--mtp` can be optional: Upstream makes it optional when its drafting
//!   choice is `off`. Hardware-dependent DFlash2 detection is not part of this
//!   pure file port, so every other `--mtp` stays required (Upstream's own
//!   "unknown keeps it required" fallback).
//!
//! Deliberately not ported here (they are not pure component-file checks):
//! engine component references and integrity signatures, `components/...`
//! path rebasing, local-build manifests, GPU/device probes, the Python
//! `monitor_tui` module, retired-model special cases, and engine execution.
//! Files are only read; nothing is written, started or modified.

use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::config::{RunConfig, MAX_CONFIG_BYTES};
use crate::discovery;
use crate::models::ComponentStatus;

/// JSON scope used by the local model inventory.
pub const SCOPE_LOCAL_RUN_CONFIGS: &str = "local_run_configs";
/// Maximum run configs one folder may hold before inspection refuses it.
pub const MAX_CONFIGS: usize = discovery::MAX_CONFIGS;
/// At most this many missing parts are reported per model (`models.py::_missing_parts`).
pub const MISSING_PARTS_LIMIT: usize = 12;
/// At most this many issue codes are copied into a summary.
pub const ISSUE_CODES_LIMIT: usize = 32;
/// Upstream marks every inspected model as not yet checked against an engine.
pub const EXECUTION_COMPATIBILITY_UNVERIFIED: &str = "unverified";

const UNREADABLE_CONFIG: &str = "run config is unreadable or invalid JSON";
const INVALID_CONFIG_SHAPE: &str = "run config lacks engine, tokenizer or string arguments";
const SYMLINK_CONFIG: &str = "run config must not be a symlink";
const NON_REGULAR_CONFIG: &str = "run config must be a regular file under 1 MiB";
const TOO_LARGE_CONFIG: &str = "run config exceeds 1 MiB";
const UNREADABLE_DIRECTORY: &str = "cannot read installed model directory";
const TOO_MANY_CONFIGS: &str = "more than 128 model configs need inspection";
const REQUIRED_UNAVAILABLE: &str = "required component unavailable";

/// Per-component status as `doctor.py::_item` spells it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentState {
    /// Present and usable for this file-level check.
    Ok,
    /// A required component is absent (or an empty file / wrong kind).
    Missing,
    /// A required component is unusable (engine not executable, missing
    /// argument value, vision entry without a path).
    Invalid,
    /// An optional component (an `--mtp` folder Upstream will not load) is absent.
    OptionalMissing,
}

impl ComponentState {
    /// The snake-case word Upstream uses in JSON.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Missing => "missing",
            Self::Invalid => "invalid",
            Self::OptionalMissing => "optional_missing",
        }
    }
}

/// One checked component from `doctor.py::inspect`'s `components` list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Component {
    pub name: String,
    pub status: ComponentState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    pub kind: String,
    pub required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// One error issue produced for a required component.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Issue {
    pub code: String,
    pub severity: String,
    pub component: String,
    pub message: String,
}

/// One entry of the model summary's `missing` list (`models.py::_missing_parts`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingPart {
    /// The component's name, shortened like `_short`.
    pub part: String,
    /// The file or folder name of the component path, when the component has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    /// `missing` or `invalid`.
    pub status: ComponentState,
}

/// The result of inspecting one run config.
///
/// This combines the per-model summary (`models.py::_summary` / the `invalid`
/// branch of `list_installed`) with the full component report, so callers that
/// only need the status read `component_status` while callers that need the
/// details read `components`, `issues`, `missing` and `issue_codes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelInspection {
    /// Model id from the run config file name (or supplied by the caller);
    /// `None` when a decoded [`RunConfig`] has no path or explicit id.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Display name: shortened `model_name`, falling back to `id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_config: Option<String>,
    /// SHA-256 of the raw config bytes; present when read from a file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default)]
    pub context_tokens: Option<u64>,
    pub component_status: ComponentStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub execution_compatibility: String,
    pub issue_codes: Vec<String>,
    pub missing: Vec<MissingPart>,
    pub components: Vec<Component>,
    pub issues: Vec<Issue>,
    /// True when no required component is missing or invalid.
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_dir_source: Option<String>,
}

/// Result of listing and inspecting every run config in one install folder.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstalledModels {
    pub scope: String,
    pub install_dir: String,
    pub models: Vec<ModelInspection>,
    pub model_count: usize,
    pub discovery_limit: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PathKind {
    File,
    Directory,
    FileWithScale,
}

impl PathKind {
    const fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Directory => "directory",
            Self::FileWithScale => "file_with_scale",
        }
    }
}

fn path_flag_kind(flag: &str) -> Option<PathKind> {
    match flag {
        "--pack" => Some(PathKind::Directory),
        "--native" | "--ple-gguf" | "--expert-profile" | "--loop-adapter" => Some(PathKind::File),
        "--mtp" => Some(PathKind::Directory),
        "--control-vector-scaled" => Some(PathKind::FileWithScale),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Config reading (models.py::_read)
// ---------------------------------------------------------------------------

fn validate_config(cfg: &Map<String, Value>) -> Result<(), String> {
    let nonempty_string = |key: &str| {
        cfg.get(key)
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty())
    };
    let args_ok = cfg
        .get("args")
        .and_then(Value::as_array)
        .is_some_and(|items| items.iter().all(Value::is_string));
    if nonempty_string("exe") && nonempty_string("tokenizer") && args_ok {
        Ok(())
    } else {
        Err(INVALID_CONFIG_SHAPE.to_string())
    }
}

/// Read one run config with the checks and messages of `models.py::_read`.
fn read_config(path: &Path) -> Result<(Vec<u8>, Map<String, Value>), String> {
    let metadata = fs::symlink_metadata(path).map_err(|_| UNREADABLE_CONFIG.to_string())?;
    if metadata.file_type().is_symlink() {
        return Err(SYMLINK_CONFIG.to_string());
    }
    if !metadata.file_type().is_file() {
        return Err(NON_REGULAR_CONFIG.to_string());
    }
    if metadata.len() > MAX_CONFIG_BYTES as u64 {
        return Err(TOO_LARGE_CONFIG.to_string());
    }
    let file = File::open(path).map_err(|_| UNREADABLE_CONFIG.to_string())?;
    let details = file.metadata().map_err(|_| UNREADABLE_CONFIG.to_string())?;
    if !details.file_type().is_file() || details.len() > MAX_CONFIG_BYTES as u64 {
        return Err(NON_REGULAR_CONFIG.to_string());
    }
    let mut raw = Vec::new();
    file.take((MAX_CONFIG_BYTES + 1) as u64)
        .read_to_end(&mut raw)
        .map_err(|_| UNREADABLE_CONFIG.to_string())?;
    if raw.len() > MAX_CONFIG_BYTES {
        return Err(TOO_LARGE_CONFIG.to_string());
    }
    let text = std::str::from_utf8(&raw).map_err(|_| UNREADABLE_CONFIG.to_string())?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let value: Value = serde_json::from_str(text).map_err(|_| UNREADABLE_CONFIG.to_string())?;
    let Value::Object(cfg) = value else {
        return Err(INVALID_CONFIG_SHAPE.to_string());
    };
    validate_config(&cfg)?;
    Ok((raw, cfg))
}

// ---------------------------------------------------------------------------
// Name extraction, paths and small helpers
// ---------------------------------------------------------------------------

/// `models.py::_short`: replace Python-non-printable characters with spaces
/// and keep at most 120 characters.
fn short(text: &str) -> String {
    text.chars()
        .map(|c| if python_printable(c) { c } else { ' ' })
        .take(120)
        .collect()
}

fn python_printable(c: char) -> bool {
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

fn short_value(value: Option<&Value>) -> Option<String> {
    value.and_then(Value::as_str).map(short)
}

/// Display name for a decoded run config: shortened `model_name`, falling
/// back to `model_id` when the name is missing or empty.
pub fn display_name(config: &RunConfig, model_id: Option<&str>) -> Option<String> {
    config
        .model_name
        .as_deref()
        .map(short)
        .filter(|name| !name.is_empty())
        .or_else(|| model_id.map(str::to_owned))
}

fn name_from_map(cfg: &Map<String, Value>, model_id: Option<&str>) -> Option<String> {
    short_value(cfg.get("model_name"))
        .filter(|name| !name.is_empty())
        .or_else(|| model_id.map(str::to_owned))
}

fn home_dir() -> Option<PathBuf> {
    for key in ["HOME", "USERPROFILE"] {
        if let Some(value) = env::var_os(key) {
            if !value.is_empty() {
                return Some(PathBuf::from(value));
            }
        }
    }
    None
}

/// `Path(raw).expanduser()` for the common `~` / `~/...` spellings.
fn expand_user(raw: &str) -> PathBuf {
    let tilde_sep = raw.starts_with("~/") || raw.starts_with("~\\");
    if raw == "~" || tilde_sep {
        if let Some(home) = home_dir() {
            let rest = if raw == "~" { "" } else { &raw[2..] };
            return if rest.is_empty() {
                home
            } else {
                home.join(rest)
            };
        }
    }
    PathBuf::from(raw)
}

/// `doctor.py::_location` without engine references and `components/...`
/// rebasing (both need the component manager and are outside this pure port).
fn location(raw: &str, cfg: &Map<String, Value>, config_path: Option<&Path>) -> PathBuf {
    let value = expand_user(raw);
    if value.is_absolute() {
        return value;
    }
    let base = match cfg.get("cwd").and_then(Value::as_str) {
        Some(cwd) if !cwd.is_empty() => PathBuf::from(cwd),
        _ => config_path
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_default(),
    };
    base.join(value)
}

fn is_nonempty_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|metadata| metadata.is_file() && metadata.len() > 0)
        .unwrap_or(false)
}

fn is_directory(path: &Path) -> bool {
    fs::metadata(path)
        .map(|metadata| metadata.is_dir())
        .unwrap_or(false)
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .map(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

/// `doctor.py::_item`.
fn item(name: &str, path: &Path, kind: PathKind, required: bool) -> Component {
    let valid = match kind {
        PathKind::File | PathKind::FileWithScale => is_nonempty_file(path),
        PathKind::Directory => is_directory(path),
    };
    let status = if valid {
        ComponentState::Ok
    } else if required {
        ComponentState::Missing
    } else {
        ComponentState::OptionalMissing
    };
    Component {
        name: name.to_string(),
        status,
        path: Some(path.to_string_lossy().into_owned()),
        kind: kind.as_str().to_string(),
        required,
        reason: None,
    }
}

// ---------------------------------------------------------------------------
// Argument/context helpers
// ---------------------------------------------------------------------------

fn args_from(cfg: &Map<String, Value>) -> Vec<String> {
    cfg.get("args")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// `models.py::_arg`: the word after the first occurrence of `flag`.
fn arg_word<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    let index = args.iter().position(|arg| arg == flag)?;
    args.get(index + 1).map(String::as_str)
}

fn context_flags(arch: Option<&str>) -> &'static [&'static str] {
    match arch {
        Some("hy4-flash") => &["--context"],
        Some("ling32") => &["--ctx"],
        Some("qwen4exp_q4_lite") => &["--max-ctx", "--max-context", "--ctx"],
        _ => &["--max-context"],
    }
}

/// `models.py::context_word` + `context_tokens` in `_summary`.
fn context_tokens(cfg: &Map<String, Value>, args: &[String]) -> Option<u64> {
    let arch = cfg.get("arch").and_then(Value::as_str);
    for flag in context_flags(arch) {
        if let Some(word) = arg_word(args, flag) {
            let usable =
                (1..=8).contains(&word.len()) && word.bytes().all(|byte| byte.is_ascii_digit());
            if !usable {
                return None;
            }
            let value = word.parse::<u64>().ok()?;
            return (1..=16_777_216).contains(&value).then_some(value);
        }
    }
    None
}

/// `drafting.normalize`: only the string modes needed for the `--mtp`
/// optionality check; anything unknown is `auto`.
fn drafting_mode(cfg: &Map<String, Value>) -> &str {
    let text = cfg
        .get("drafting")
        .and_then(Value::as_str)
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();
    match text.as_str() {
        "auto" | "mtp" | "dflash2" | "off" | "manual" => match text.as_str() {
            "mtp" => "mtp",
            "dflash2" => "dflash2",
            "off" => "off",
            "manual" => "manual",
            _ => "auto",
        },
        _ => "auto",
    }
}

/// Upstream's `_drafter_needs_mtp` without the hardware-dependent DFlash2
/// choice: only an explicit `off` drafting choice drops the requirement.
/// Unknown choices therefore keep `--mtp` required, as Upstream's fallback does.
fn drafter_needs_mtp(cfg: &Map<String, Value>) -> bool {
    drafting_mode(cfg) != "off"
}

/// Python `str(raw).isdigit()` for the string args a validated config holds.
fn is_digit_word(word: &str) -> bool {
    !word.is_empty() && word.chars().all(|c| c.is_numeric())
}

fn arch_is_vision_switch(cfg: &Map<String, Value>) -> bool {
    matches!(
        cfg.get("arch").and_then(Value::as_str),
        Some("hy4flash") | Some("inkling2_loop")
    )
}

// ---------------------------------------------------------------------------
// Component report
// ---------------------------------------------------------------------------

struct ComponentReport {
    components: Vec<Component>,
    issues: Vec<Issue>,
    ok: bool,
}

fn inspect_components_in(cfg: &Map<String, Value>, config_path: Option<&Path>) -> ComponentReport {
    let args = args_from(cfg);
    let mut components: Vec<Component> = Vec::new();

    let exe_raw = cfg.get("exe").and_then(Value::as_str).unwrap_or_default();
    let exe = location(exe_raw, cfg, config_path);
    let mut engine = item("engine", &exe, PathKind::File, true);
    #[cfg(unix)]
    if engine.status == ComponentState::Ok && !is_executable(&exe) {
        engine.status = ComponentState::Invalid;
        engine.reason = Some("engine file is not executable".to_string());
    }
    components.push(engine);

    let tokenizer_raw = cfg
        .get("tokenizer")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let tokenizer = location(tokenizer_raw, cfg, config_path);
    for child in ["vocab.json", "merges.txt", "token_type.json"] {
        components.push(item(
            &format!("tokenizer/{child}"),
            &tokenizer.join(child),
            PathKind::File,
            true,
        ));
    }

    for index in 0..args.len() {
        let arg = args[index].clone();
        let Some(original_kind) = path_flag_kind(&arg) else {
            continue;
        };
        let Some(raw_arg) = args.get(index + 1) else {
            components.push(Component {
                name: arg,
                status: ComponentState::Invalid,
                path: None,
                kind: original_kind.as_str().to_string(),
                required: true,
                reason: Some("missing argument value".to_string()),
            });
            continue;
        };
        if arg == "--mtp" && (is_digit_word(raw_arg) || raw_arg.starts_with("--")) {
            // Qwen3.6: --mtp 2 is the draft depth; a Hy4-Flash GGUF writes
            // --mtp as a switch followed by --draft-tokens.
            continue;
        }
        let mut kind = original_kind;
        let mut raw = raw_arg.clone();
        if kind == PathKind::FileWithScale {
            if let Some((candidate, scale)) = raw.rsplit_once(':') {
                if scale.trim().parse::<f64>().is_ok() {
                    raw = candidate.to_string();
                }
            }
            kind = PathKind::File;
        }
        let required = if arg == "--mtp" {
            drafter_needs_mtp(cfg)
        } else {
            true
        };
        components.push(item(
            arg.trim_start_matches('-'),
            &location(&raw, cfg, config_path),
            kind,
            required,
        ));
    }

    match cfg.get("vision") {
        Some(Value::Object(vision)) => {
            for key in ["exe", "mmproj", "model"] {
                let raw = vision.get(key).and_then(Value::as_str);
                match raw {
                    Some(text) if !text.is_empty() => components.push(item(
                        &format!("vision/{key}"),
                        &location(text, cfg, config_path),
                        PathKind::File,
                        true,
                    )),
                    _ => components.push(Component {
                        name: format!("vision/{key}"),
                        status: ComponentState::Invalid,
                        path: None,
                        kind: "file".to_string(),
                        required: true,
                        reason: Some("missing path".to_string()),
                    }),
                }
            }
        }
        _ if arch_is_vision_switch(cfg) && args.iter().any(|arg| arg == "--vision") => {
            if let Some(index) = args.iter().position(|arg| arg == "--vision") {
                if let Some(raw) = args.get(index + 1) {
                    if !raw.is_empty() && !raw.starts_with("--") {
                        components.push(item(
                            "vision/mmproj",
                            &location(raw, cfg, config_path),
                            PathKind::File,
                            true,
                        ));
                    }
                }
            }
        }
        _ => {}
    }

    let mut issues = Vec::new();
    for component in &components {
        if component.required
            && matches!(
                component.status,
                ComponentState::Missing | ComponentState::Invalid
            )
        {
            issues.push(Issue {
                code: format!(
                    "COMPONENT_{}",
                    component.status.as_str().to_ascii_uppercase()
                ),
                severity: "error".to_string(),
                component: component.name.clone(),
                message: component
                    .reason
                    .clone()
                    .unwrap_or_else(|| REQUIRED_UNAVAILABLE.to_string()),
            });
        }
    }
    let ok = !issues.iter().any(|issue| issue.severity == "error");
    ComponentReport {
        components,
        issues,
        ok,
    }
}

fn path_basename(path: &str) -> &str {
    let trimmed = path.trim_end_matches(['/', '\\']);
    match trimmed.rsplit(['/', '\\']).next() {
        Some(name) => name,
        None => trimmed,
    }
}

fn missing_parts(components: &[Component]) -> Vec<MissingPart> {
    components
        .iter()
        .filter(|component| {
            component.required
                && matches!(
                    component.status,
                    ComponentState::Missing | ComponentState::Invalid
                )
        })
        .take(MISSING_PARTS_LIMIT)
        .map(|component| MissingPart {
            part: short(&component.name),
            file: component
                .path
                .as_deref()
                .map(|path| short(path_basename(path))),
            status: component.status,
        })
        .collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut text = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut text, "{byte:02x}");
    }
    text
}

fn execution_compatibility() -> String {
    EXECUTION_COMPATIBILITY_UNVERIFIED.to_string()
}

// ---------------------------------------------------------------------------
// Public inspection API
// ---------------------------------------------------------------------------

fn inspect_object(
    cfg: &Map<String, Value>,
    id: Option<String>,
    config_path: Option<&Path>,
    raw: Option<&[u8]>,
) -> ModelInspection {
    let args = args_from(cfg);
    let report = inspect_components_in(cfg, config_path);
    let component_status = ComponentStatus::from_components_ok(report.ok);
    let issue_codes = report
        .issues
        .iter()
        .map(|issue| issue.code.clone())
        .take(ISSUE_CODES_LIMIT)
        .collect();
    let missing = missing_parts(&report.components);
    let name = name_from_map(cfg, id.as_deref());
    let backend = short_value(cfg.get("backend"));
    let tokens = context_tokens(cfg, &args);
    ModelInspection {
        id,
        name,
        source_config: config_path.map(|path| path.to_string_lossy().into_owned()),
        source_sha256: raw.map(sha256_hex),
        backend,
        context_tokens: tokens,
        component_status,
        error: None,
        execution_compatibility: execution_compatibility(),
        issue_codes,
        missing,
        components: report.components,
        issues: report.issues,
        ok: report.ok,
        install_dir: None,
        install_dir_source: None,
    }
}

fn invalid_inspection(
    id: Option<String>,
    source_config: Option<String>,
    error: String,
) -> ModelInspection {
    ModelInspection {
        id,
        name: None,
        source_config,
        source_sha256: None,
        backend: None,
        context_tokens: None,
        component_status: ComponentStatus::Invalid,
        error: Some(error),
        execution_compatibility: execution_compatibility(),
        issue_codes: Vec::new(),
        missing: Vec::new(),
        components: Vec::new(),
        issues: Vec::new(),
        ok: false,
        install_dir: None,
        install_dir_source: None,
    }
}

/// Inspect one run-config file exactly as `_inspect_one` does, minus engine
/// execution and the non-file checks.
///
/// * Unreadable / malformed configs yield `component_status: invalid` with the
///   same `error` words Upstream uses.
/// * Readable configs yield `present` or `missing_or_invalid`, `missing`
///   entries, error `issues` / `issue_codes`, the full component list, the
///   display `name` and the raw-config SHA-256.
pub fn inspect_path(path: &Path) -> ModelInspection {
    let id = discovery::model_id_from_config(path);
    let source = path.to_string_lossy().into_owned();
    match read_config(path) {
        Ok((raw, cfg)) => inspect_object(&cfg, id, Some(path), Some(&raw)),
        Err(error) => invalid_inspection(id, Some(source), error),
    }
}

/// Inspect a decoded [`RunConfig`] without reading a file.
///
/// Relative component paths resolve against `cwd` in the config when present,
/// else against the process working directory (there is no config folder).
/// `source_config` and `source_sha256` stay `None`; the id is `None` unless a
/// caller uses [`inspect_run_config_at`].
pub fn inspect_run_config(config: &RunConfig) -> ModelInspection {
    inspect_run_config_at(config, None, None)
}

/// Inspect a decoded [`RunConfig`] with optional context a typed config does
/// not carry: an explicit model id and the config path (used for relative
/// paths, `source_config`, and deriving the id when none is supplied).
pub fn inspect_run_config_at(
    config: &RunConfig,
    model_id: Option<&str>,
    config_path: Option<&Path>,
) -> ModelInspection {
    let id = model_id
        .map(str::to_owned)
        .or_else(|| config_path.and_then(discovery::model_id_from_config));
    let source = config_path.map(|path| path.to_string_lossy().into_owned());
    let value = config.to_value();
    let Value::Object(cfg) = value else {
        return invalid_inspection(id, source, INVALID_CONFIG_SHAPE.to_string());
    };
    if let Err(error) = validate_config(&cfg) {
        return invalid_inspection(id, source, error);
    }
    inspect_object(&cfg, id, config_path, None)
}

/// List and inspect every `upstream-<id>.json` run config in one install folder.
///
/// Mirrors the single-place part of `models.py::list_installed`: entries are
/// sorted by model id, configs that fail to read become `invalid` rows while
/// the other models are still inspected, and a folder holding more than
/// [`MAX_CONFIGS`] configs becomes one `invalid` install row. A missing or
/// non-directory path yields an empty inventory, as Upstream's
/// `entries = _paths(place) if place.is_dir() else []` does.
pub fn list_installed(directory: &Path) -> InstalledModels {
    let dir_text = directory.to_string_lossy().into_owned();
    let mut result = InstalledModels {
        scope: SCOPE_LOCAL_RUN_CONFIGS.to_string(),
        install_dir: dir_text.clone(),
        models: Vec::new(),
        model_count: 0,
        discovery_limit: MAX_CONFIGS,
    };
    if !directory.is_dir() {
        return result;
    }
    match collect_configs(directory) {
        Ok(entries) => {
            for (_id, path) in entries {
                let mut inspection = inspect_path(&path);
                inspection.install_dir = Some(dir_text.clone());
                inspection.install_dir_source = Some("explicit".to_string());
                result.models.push(inspection);
            }
        }
        Err(error) => {
            let id = directory
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mut row = invalid_inspection(Some(id), None, error);
            row.install_dir = Some(dir_text.clone());
            row.install_dir_source = Some("explicit".to_string());
            result.models.push(row);
        }
    }
    result.model_count = result.models.len();
    result
}

fn collect_configs(directory: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let read = fs::read_dir(directory).map_err(|_| UNREADABLE_DIRECTORY.to_string())?;
    let mut entries = Vec::new();
    for entry in read {
        let entry = entry.map_err(|_| UNREADABLE_DIRECTORY.to_string())?;
        let path = entry.path();
        if let Some(id) = discovery::model_id_from_config(&path) {
            entries.push((id, path));
        }
    }
    if entries.len() > MAX_CONFIGS {
        return Err(TOO_MANY_CONFIGS.to_string());
    }
    entries.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::path::PathBuf;
    use tempfile::TempDir;

    fn write_file(path: &Path, text: &str) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, text).unwrap();
    }

    #[cfg(unix)]
    fn make_executable(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(not(unix))]
    fn make_executable(_path: &Path) {}

    fn valid_engine(path: &Path) -> PathBuf {
        write_file(path, "#!/bin/sh\nexit 0\n");
        make_executable(path);
        path.to_path_buf()
    }

    fn tokenizer_at(directory: &Path) -> PathBuf {
        for name in ["vocab.json", "merges.txt", "token_type.json"] {
            write_file(&directory.join(name), "x");
        }
        directory.to_path_buf()
    }

    fn text(path: &Path) -> String {
        path.to_string_lossy().into_owned()
    }

    fn write_config(directory: &Path, name: &str, value: &Value) -> PathBuf {
        let path = directory.join(name);
        write_file(&path, &serde_json::to_string_pretty(value).unwrap());
        path
    }

    fn simple_config(exe: &Path, tokenizer: &Path, args: Vec<String>) -> Value {
        json!({
            "exe": text(exe),
            "tokenizer": text(tokenizer),
            "args": args,
        })
    }

    #[test]
    fn present_model_checks_engine_tokenizer_args_and_vision() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));
        let pack = root.join("pack");
        fs::create_dir_all(&pack).unwrap();
        let native = root.join("native.bin");
        write_file(&native, "n");
        let expert = root.join("expert.json");
        write_file(&expert, "{}");
        let control = root.join("control.bin");
        write_file(&control, "c");
        let loop_adapter = root.join("loop.bin");
        write_file(&loop_adapter, "l");
        let vision_exe = root.join("vision.exe");
        write_file(&vision_exe, "v");
        let mmproj = root.join("mmproj.bin");
        write_file(&mmproj, "m");
        let vision_model = root.join("vision-model.bin");
        write_file(&vision_model, "v");

        let args = vec![
            "--pack".to_string(),
            text(&pack),
            "--native".to_string(),
            text(&native),
            "--expert-profile".to_string(),
            text(&expert),
            "--ple-gguf".to_string(),
            text(&native),
            "--control-vector-scaled".to_string(),
            format!("{}:1.5", text(&control)),
            "--loop-adapter".to_string(),
            text(&loop_adapter),
            "--max-context".to_string(),
            "8192".to_string(),
            "--unknown".to_string(),
            "ignored".to_string(),
        ];
        let mut config = simple_config(&engine, &tokenizer, args);
        config["model_name"] = json!("My Model\u{1b} One");
        config["backend"] = json!("cuda");
        config["arch"] = json!("qwen4");
        config["vision"] = json!({
            "exe": text(&vision_exe),
            "mmproj": text(&mmproj),
            "model": text(&vision_model),
        });
        let path = write_config(root, concat!("str", "ata-test-one.json"), &config);

        let inspection = inspect_path(&path);
        assert_eq!(inspection.component_status, ComponentStatus::Present);
        assert!(inspection.ok);
        assert!(inspection.error.is_none());
        assert_eq!(inspection.id.as_deref(), Some("test-one"));
        assert_eq!(inspection.name.as_deref(), Some("My Model  One"));
        assert_eq!(inspection.backend.as_deref(), Some("cuda"));
        assert_eq!(inspection.context_tokens, Some(8192));
        assert_eq!(inspection.missing, Vec::new());
        assert_eq!(inspection.issue_codes, Vec::<String>::new());
        assert_eq!(inspection.execution_compatibility, "unverified");
        assert_eq!(inspection.components.len(), 13);
        assert!(inspection
            .components
            .iter()
            .all(|component| component.status == ComponentState::Ok && component.required));
        let control_component = inspection
            .components
            .iter()
            .find(|component| component.name == "control-vector-scaled")
            .unwrap();
        assert_eq!(control_component.kind, "file");
        assert_eq!(
            control_component.path.as_deref(),
            Some(text(&control).as_str())
        );
        let pack_component = inspection
            .components
            .iter()
            .find(|component| component.name == "pack")
            .unwrap();
        assert_eq!(pack_component.kind, "directory");
        let digest = inspection.source_sha256.as_deref().unwrap();
        assert_eq!(digest.len(), 64);
        assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[cfg(unix)]
    #[test]
    fn engine_without_execute_bit_is_invalid() {
        use std::os::unix::fs::PermissionsExt;
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = root.join("engine.bin");
        write_file(&engine, "engine bytes");
        fs::set_permissions(&engine, fs::Permissions::from_mode(0o644)).unwrap();
        let tokenizer = tokenizer_at(&root.join("tok"));
        let path = write_config(
            root,
            concat!("str", "ata-noexec.json"),
            &simple_config(&engine, &tokenizer, Vec::new()),
        );

        let inspection = inspect_path(&path);
        assert_eq!(
            inspection.component_status,
            ComponentStatus::MissingOrInvalid
        );
        assert!(!inspection.ok);
        assert_eq!(inspection.name.as_deref(), Some("noexec"));
        assert_eq!(inspection.missing.len(), 1);
        assert_eq!(inspection.missing[0].part, "engine");
        assert_eq!(inspection.missing[0].file.as_deref(), Some("engine.bin"));
        assert_eq!(inspection.missing[0].status, ComponentState::Invalid);
        assert_eq!(inspection.issue_codes, vec!["COMPONENT_INVALID"]);
        assert_eq!(inspection.issues[0].code, "COMPONENT_INVALID");
        assert_eq!(inspection.issues[0].component, "engine");
        assert_eq!(
            inspection.issues[0].message,
            "engine file is not executable"
        );
        let engine_component = inspection
            .components
            .iter()
            .find(|component| component.name == "engine")
            .unwrap();
        assert_eq!(
            engine_component.reason.as_deref(),
            Some("engine file is not executable")
        );
    }

    #[test]
    fn relative_paths_resolve_against_the_config_folder() {
        let temp = TempDir::new().unwrap();
        let config_dir = temp.path().join("cfg");
        fs::create_dir_all(&config_dir).unwrap();
        let engine = valid_engine(&config_dir.join("engine").join("engine.bin"));
        let tokenizer = tokenizer_at(&config_dir.join("tok"));
        let pack = config_dir.join("pack");
        fs::create_dir_all(&pack).unwrap();
        assert!(engine.is_file() && tokenizer.is_dir() && pack.is_dir());
        let config = json!({
            "exe": "engine/engine.bin",
            "tokenizer": "tok",
            "args": ["--pack", "pack"],
        });
        let path = write_config(&config_dir, concat!("str", "ata-relative.json"), &config);

        let inspection = inspect_path(&path);
        assert_eq!(inspection.component_status, ComponentStatus::Present);
        assert!(inspection.missing.is_empty());
        assert_eq!(inspection.components.len(), 5);
    }

    #[test]
    fn cwd_overrides_the_config_folder_and_off_makes_mtp_optional() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("bin").join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));
        let work = root.join("work");
        let pack = work.join("pack");
        fs::create_dir_all(&pack).unwrap();
        let config_dir = root.join("cfg");
        fs::create_dir_all(&config_dir).unwrap();
        let config = json!({
            "exe": text(&engine),
            "tokenizer": text(&tokenizer),
            "cwd": text(&work),
            "drafting": "off",
            "args": ["--pack", "pack", "--mtp", "missing-mtp"],
        });
        let path = write_config(&config_dir, concat!("str", "ata-cwd.json"), &config);

        let inspection = inspect_path(&path);
        assert_eq!(inspection.component_status, ComponentStatus::Present);
        assert!(inspection.ok);
        assert!(inspection.issue_codes.is_empty());
        assert!(inspection.missing.is_empty());
        let mtp = inspection
            .components
            .iter()
            .find(|component| component.name == "mtp")
            .unwrap();
        assert_eq!(mtp.status, ComponentState::OptionalMissing);
        assert!(!mtp.required);
        let pack_component = inspection
            .components
            .iter()
            .find(|component| component.name == "pack")
            .unwrap();
        assert_eq!(pack_component.status, ComponentState::Ok);
        assert_eq!(
            pack_component.path.as_deref(),
            Some(text(&work.join("pack")).as_str())
        );
    }

    #[test]
    fn missing_tokenizer_child_and_required_mtp_are_reported() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = root.join("tok");
        write_file(&tokenizer.join("vocab.json"), "v");
        write_file(&tokenizer.join("token_type.json"), "t");
        let config = simple_config(
            &engine,
            &tokenizer,
            vec!["--mtp".to_string(), "missing-mtp".to_string()],
        );
        let path = write_config(root, concat!("str", "ata-missing.json"), &config);

        let inspection = inspect_path(&path);
        assert_eq!(
            inspection.component_status,
            ComponentStatus::MissingOrInvalid
        );
        assert_eq!(
            inspection.issue_codes,
            vec!["COMPONENT_MISSING", "COMPONENT_MISSING"]
        );
        assert_eq!(inspection.missing.len(), 2);
        assert_eq!(inspection.missing[0].part, "tokenizer/merges.txt");
        assert_eq!(inspection.missing[0].file.as_deref(), Some("merges.txt"));
        assert_eq!(inspection.missing[0].status, ComponentState::Missing);
        assert_eq!(inspection.missing[1].part, "mtp");
        assert_eq!(inspection.missing[1].file.as_deref(), Some("missing-mtp"));
        assert_eq!(inspection.missing[1].status, ComponentState::Missing);
        let merges = inspection
            .components
            .iter()
            .find(|component| component.name == "tokenizer/merges.txt")
            .unwrap();
        assert_eq!(merges.status, ComponentState::Missing);
        assert_eq!(
            inspection.issues[0].message,
            "required component unavailable"
        );
    }

    #[test]
    fn mtp_depth_and_switch_spellings_are_skipped() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));
        let control = root.join("vec.bin");
        write_file(&control, "vec");
        let config = simple_config(
            &engine,
            &tokenizer,
            vec![
                "--control-vector-scaled".to_string(),
                format!("{}:1.5", text(&control)),
                "--mtp".to_string(),
                "2".to_string(),
                "--mtp".to_string(),
                "--draft-tokens".to_string(),
            ],
        );
        let path = write_config(root, concat!("str", "ata-mtp-depth.json"), &config);

        let inspection = inspect_path(&path);
        assert_eq!(inspection.component_status, ComponentStatus::Present);
        assert!(inspection.missing.is_empty());
        assert!(inspection
            .components
            .iter()
            .all(|component| component.name != "mtp"));
        let control_component = inspection
            .components
            .iter()
            .find(|component| component.name == "control-vector-scaled")
            .unwrap();
        assert_eq!(control_component.status, ComponentState::Ok);
        assert_eq!(control_component.kind, "file");
        assert_eq!(
            control_component.path.as_deref(),
            Some(text(&control).as_str())
        );
    }

    #[test]
    fn flag_without_a_value_is_an_invalid_component_without_a_path() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));
        let config = simple_config(&engine, &tokenizer, vec!["--native".to_string()]);
        let path = write_config(root, concat!("str", "ata-dangling-flag.json"), &config);

        let inspection = inspect_path(&path);
        assert_eq!(
            inspection.component_status,
            ComponentStatus::MissingOrInvalid
        );
        assert_eq!(inspection.issue_codes, vec!["COMPONENT_INVALID"]);
        let component = inspection
            .components
            .iter()
            .find(|component| component.name == "--native")
            .unwrap();
        assert_eq!(component.status, ComponentState::Invalid);
        assert_eq!(component.kind, "file");
        assert!(component.required);
        assert!(component.path.is_none());
        assert_eq!(component.reason.as_deref(), Some("missing argument value"));
        assert_eq!(inspection.missing.len(), 1);
        assert_eq!(inspection.missing[0].part, "--native");
        assert!(inspection.missing[0].file.is_none());
        assert_eq!(inspection.missing[0].status, ComponentState::Invalid);
        assert_eq!(inspection.issues[0].message, "missing argument value");
    }

    #[test]
    fn vision_object_and_arch_vision_switch_are_both_checked() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));
        let mmproj = root.join("mmproj.bin");
        write_file(&mmproj, "m");

        let mut switch_config = simple_config(
            &engine,
            &tokenizer,
            vec!["--vision".to_string(), text(&mmproj)],
        );
        switch_config["arch"] = json!("hy4flash");
        let switch_path = write_config(
            root,
            concat!("str", "ata-vision-switch.json"),
            &switch_config,
        );
        let switch = inspect_path(&switch_path);
        assert_eq!(switch.component_status, ComponentStatus::Present);
        let component = switch
            .components
            .iter()
            .find(|component| component.name == "vision/mmproj")
            .unwrap();
        assert_eq!(component.status, ComponentState::Ok);

        let mut object_config = simple_config(&engine, &tokenizer, Vec::new());
        object_config["vision"] = json!({
            "exe": "",
            "mmproj": text(&mmproj),
            "model": text(&mmproj),
        });
        let object_path = write_config(
            root,
            concat!("str", "ata-vision-object.json"),
            &object_config,
        );
        let object = inspect_path(&object_path);
        assert_eq!(object.component_status, ComponentStatus::MissingOrInvalid);
        assert_eq!(object.issue_codes, vec!["COMPONENT_INVALID"]);
        let exe = object
            .components
            .iter()
            .find(|component| component.name == "vision/exe")
            .unwrap();
        assert_eq!(exe.status, ComponentState::Invalid);
        assert_eq!(exe.reason.as_deref(), Some("missing path"));
        assert!(exe.path.is_none());
        assert_eq!(object.missing.len(), 1);
        assert_eq!(object.missing[0].part, "vision/exe");
        assert!(object.missing[0].file.is_none());
    }

    #[test]
    fn invalid_configs_get_bitinf_error_words() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let absent = inspect_path(&root.join(concat!("str", "ata-absent.json")));
        assert_eq!(absent.component_status, ComponentStatus::Invalid);
        assert_eq!(
            absent.error.as_deref(),
            Some("run config is unreadable or invalid JSON")
        );
        assert_eq!(absent.id.as_deref(), Some("absent"));
        assert!(absent
            .source_config
            .as_deref()
            .unwrap()
            .ends_with(concat!("str", "ata-absent.json")));

        let broken = root.join(concat!("str", "ata-broken.json"));
        write_file(&broken, "{not json");
        let broken = inspect_path(&broken);
        assert_eq!(broken.component_status, ComponentStatus::Invalid);
        assert_eq!(
            broken.error.as_deref(),
            Some("run config is unreadable or invalid JSON")
        );

        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));
        let missing_tokenizer = write_config(
            root,
            concat!("str", "ata-no-tokenizer.json"),
            &json!({"exe": text(&engine), "args": []}),
        );
        let missing_tokenizer = inspect_path(&missing_tokenizer);
        assert_eq!(missing_tokenizer.component_status, ComponentStatus::Invalid);
        assert_eq!(
            missing_tokenizer.error.as_deref(),
            Some("run config lacks engine, tokenizer or string arguments")
        );

        let bad_args = write_config(
            root,
            concat!("str", "ata-bad-args.json"),
            &json!({
                "exe": text(&engine),
                "tokenizer": text(&tokenizer),
                "args": ["ok", 3],
            }),
        );
        let bad_args = inspect_path(&bad_args);
        assert_eq!(bad_args.component_status, ComponentStatus::Invalid);
        assert_eq!(
            bad_args.error.as_deref(),
            Some("run config lacks engine, tokenizer or string arguments")
        );

        let not_object = root.join(concat!("str", "ata-array.json"));
        write_file(&not_object, "[]");
        let not_object = inspect_path(&not_object);
        assert_eq!(not_object.component_status, ComponentStatus::Invalid);
        assert_eq!(
            not_object.error.as_deref(),
            Some("run config lacks engine, tokenizer or string arguments")
        );

        let oversized = root.join(concat!("str", "ata-big.json"));
        fs::write(&oversized, vec![b' '; MAX_CONFIG_BYTES + 1]).unwrap();
        let oversized = inspect_path(&oversized);
        assert_eq!(oversized.component_status, ComponentStatus::Invalid);
        assert_eq!(oversized.error.as_deref(), Some("run config exceeds 1 MiB"));

        #[cfg(unix)]
        {
            let target = write_config(
                root,
                concat!("str", "ata-target.json"),
                &simple_config(&engine, &tokenizer, Vec::new()),
            );
            let link = root.join(concat!("str", "ata-link.json"));
            std::os::unix::fs::symlink(&target, &link).unwrap();
            let link = inspect_path(&link);
            assert_eq!(link.component_status, ComponentStatus::Invalid);
            assert_eq!(
                link.error.as_deref(),
                Some("run config must not be a symlink")
            );
            assert_eq!(link.id.as_deref(), Some("link"));
        }
    }

    #[test]
    fn bom_non_string_names_and_empty_model_name_fall_back_to_id() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));
        let non_string = json!({
            "exe": text(&engine),
            "tokenizer": text(&tokenizer),
            "model_name": 7,
            "backend": 3,
            "args": [],
        });
        let path = root.join(concat!("str", "ata-odd-names.json"));
        let body = format!("\u{feff}{}", serde_json::to_string(&non_string).unwrap());
        write_file(&path, &body);
        let inspection = inspect_path(&path);
        assert_eq!(inspection.component_status, ComponentStatus::Present);
        assert_eq!(inspection.name.as_deref(), Some("odd-names"));
        assert!(inspection.backend.is_none());

        let empty_name = write_config(
            root,
            concat!("str", "ata-empty-name.json"),
            &json!({
                "exe": text(&engine),
                "tokenizer": text(&tokenizer),
                "model_name": "",
                "args": [],
            }),
        );
        let empty_name = inspect_path(&empty_name);
        assert_eq!(empty_name.component_status, ComponentStatus::Present);
        assert_eq!(empty_name.name.as_deref(), Some("empty-name"));
    }

    #[test]
    fn short_names_match_models_py_short() {
        assert_eq!(short("a\u{1b}b\u{7f}c"), "a b c");
        assert_eq!(short("  kept  "), "  kept  ");
        assert_eq!(short(&"x".repeat(200)).chars().count(), 120);
        assert_eq!(short(""), "");

        let empty = RunConfig::new(Some(String::new()), None, Vec::new());
        assert_eq!(
            display_name(&empty, Some("fallback")),
            Some("fallback".to_string())
        );
        let blank = RunConfig::new(Some("  ".to_string()), None, Vec::new());
        assert_eq!(
            display_name(&blank, Some("fallback")),
            Some("  ".to_string())
        );
        let normal = RunConfig::new(Some("Name".to_string()), None, Vec::new());
        assert_eq!(
            display_name(&normal, Some("fallback")),
            Some("Name".to_string())
        );
    }

    #[test]
    fn decoded_run_config_is_inspected_with_path_or_without() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));

        let absolute = RunConfig::from_value(json!({
            "exe": text(&engine),
            "tokenizer": text(&tokenizer),
            "model_name": "Decoded Model",
            "args": ["--max-context", "4096"],
        }))
        .unwrap();
        let direct = inspect_run_config(&absolute);
        assert_eq!(direct.component_status, ComponentStatus::Present);
        assert_eq!(direct.id, None);
        assert_eq!(direct.name.as_deref(), Some("Decoded Model"));
        assert_eq!(direct.source_config, None);
        assert_eq!(direct.source_sha256, None);
        assert_eq!(direct.context_tokens, Some(4096));
        assert!(direct.ok);

        let relative = RunConfig::from_value(json!({
            "exe": "engine.bin",
            "tokenizer": "tok",
            "args": [],
        }))
        .unwrap();
        let config_path = root.join(concat!("str", "ata-decoded-rel.json"));
        let with_path = inspect_run_config_at(&relative, None, Some(&config_path));
        assert_eq!(with_path.component_status, ComponentStatus::Present);
        assert_eq!(with_path.id.as_deref(), Some("decoded-rel"));
        assert_eq!(with_path.name.as_deref(), Some("decoded-rel"));
        assert_eq!(
            with_path.source_config.as_deref(),
            Some(text(&config_path).as_str())
        );
        assert!(with_path.source_sha256.is_none());

        let invalid = RunConfig::from_value(json!({"args": []})).unwrap();
        let invalid = inspect_run_config(&invalid);
        assert_eq!(invalid.component_status, ComponentStatus::Invalid);
        assert_eq!(
            invalid.error.as_deref(),
            Some("run config lacks engine, tokenizer or string arguments")
        );
    }

    #[test]
    fn list_installed_inspects_each_config_sorted_and_keeps_invalid_rows() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        let engine = valid_engine(&root.join("engine.bin"));
        let tokenizer = tokenizer_at(&root.join("tok"));

        for id in ["b", "a"] {
            let mut config = simple_config(&engine, &tokenizer, Vec::new());
            config["model_name"] = json!(format!("Model {id}"));
            write_config(
                root,
                &format!(concat!("str", "ata-{id}.json"), id = id),
                &config,
            );
        }
        write_file(&root.join(concat!("str", "ata-bad.json")), "{");
        write_file(
            &root.join(concat!("str", "ata-x.shared-settings.json")),
            "{}",
        );
        write_file(&root.join(crate::legacy_compat::EMPTY_CONFIG_NAME), "{}");
        write_file(&root.join("other.json"), "{}");
        let link_target = root.join(concat!("str", "ata-bad.json"));
        assert!(link_target.is_file());

        let list = list_installed(root);
        assert_eq!(list.scope, "local_run_configs");
        assert_eq!(list.install_dir, text(root));
        assert_eq!(list.discovery_limit, 128);
        assert_eq!(list.model_count, 3);
        let ids: Vec<_> = list
            .models
            .iter()
            .map(|model| model.id.as_deref().unwrap())
            .collect();
        assert_eq!(ids, vec!["a", "b", "bad"]);
        assert_eq!(list.models[0].name.as_deref(), Some("Model a"));
        assert_eq!(list.models[1].name.as_deref(), Some("Model b"));
        assert_eq!(list.models[0].component_status, ComponentStatus::Present);
        assert_eq!(list.models[1].component_status, ComponentStatus::Present);
        assert_eq!(list.models[2].component_status, ComponentStatus::Invalid);
        assert_eq!(
            list.models[2].error.as_deref(),
            Some("run config is unreadable or invalid JSON")
        );
        assert!(list.models[2].source_config.is_some());
        for model in &list.models {
            assert_eq!(model.install_dir.as_deref(), Some(text(root).as_str()));
            assert_eq!(model.install_dir_source.as_deref(), Some("explicit"));
        }

        let absent = list_installed(&root.join("does-not-exist"));
        assert_eq!(absent.model_count, 0);
        assert!(absent.models.is_empty());
    }

    #[test]
    fn too_many_configs_is_one_invalid_install_row() {
        let temp = TempDir::new().unwrap();
        let root = temp.path();
        for index in 0..=MAX_CONFIGS {
            write_file(
                &root.join(format!(
                    concat!("str", "ata-m{index:03}.json"),
                    index = index
                )),
                "{}",
            );
        }
        let list = list_installed(root);
        assert_eq!(list.model_count, 1);
        let row = &list.models[0];
        assert_eq!(row.component_status, ComponentStatus::Invalid);
        assert_eq!(
            row.error.as_deref(),
            Some("more than 128 model configs need inspection")
        );
        assert_eq!(
            row.id.as_deref(),
            Some(root.file_name().unwrap().to_string_lossy().as_ref())
        );
        assert_eq!(row.install_dir.as_deref(), Some(text(root).as_str()));
    }
}
