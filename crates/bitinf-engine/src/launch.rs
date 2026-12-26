//! Build the engine command from a run config.
//!
//! Reference behavior (baseline `4f07a6b18`):
//!
//! * the control package's `models.py::_read` requires a nonempty string
//!   `exe`, a nonempty string `tokenizer` and a string array `args`.
//! * engine initialization in `terminal/serve/server.py` starts
//!   `[exe, "--serve", *args]` with the config's `cwd` and environment. The
//!   `tokenizer` is loaded by the server process itself; it is not an engine
//!   argv entry.
//! * `child_env` derives the card visibility variables from `backend` and the
//!   config's `gpu` list, then applies the config's `env` last.
//!
//! This slice turns that run-config subset into an [`EngineProfile`]. It is
//! pure: it never probes the filesystem, starts a process or reads GPU state.
//! Relative path resolution is lexical and uses the config's `cwd` first,
//! then the directory that held the config file, matching the component
//! lookup in the control package's `doctor.py` / `inspect.rs`. Engine arguments are
//! passed through unchanged so the engine resolves path-valued arguments
//! against `EngineProfile::cwd` exactly as the reference does.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use bitinf_control::config::RunConfig as ControlRunConfig;
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

use crate::boundary::{Backend, BoundaryError, EngineProfile, MAX_GPU_ID};

/// The error `models.py::_read` returns when the run config lacks its base
/// launch fields.
pub const INVALID_CONFIG_SHAPE: &str = "run config lacks engine, tokenizer or string arguments";

/// The launch-relevant part of a run config.
///
/// `exe`, `tokenizer` and `args` are the shape `models.py::_read` validates.
/// `cwd`, `backend`, `gpu_ids` and `env` are the fields `server.py` uses to
/// start the engine. Unknown run-config fields (ports, logs, model names and
/// feature switches) are intentionally left to other slices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunConfig {
    /// Engine executable, before relative-path resolution.
    pub exe: PathBuf,
    /// Tokenizer directory (consumed by the server, not by engine argv).
    pub tokenizer: PathBuf,
    /// Complete engine arguments after `--serve`, in config order.
    pub args: Vec<String>,
    /// Working directory for the engine process.
    pub cwd: Option<PathBuf>,
    /// Engine backend used to derive visibility variables.
    pub backend: Backend,
    /// GPU ordinals in the config's order.
    pub gpu_ids: Vec<u32>,
    /// Environment overlay applied after the derived visibility variables.
    pub env: BTreeMap<String, String>,
}

/// A resolved engine command plus the server-side tokenizer location it
/// launches with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineLaunch {
    /// Command profile (`program`, `--serve` arguments, env and cwd).
    pub profile: EngineProfile,
    /// Resolved tokenizer directory retained for the server's tokenizer.
    pub tokenizer: PathBuf,
}

impl EngineLaunch {
    /// Full argv including the program as `argv[0]`.
    pub fn argv(&self) -> Vec<String> {
        self.profile.argv()
    }
}

impl RunConfig {
    /// Build a run config with no cwd, GPU ids or environment overlay.
    pub fn new<I, S>(
        exe: impl Into<PathBuf>,
        tokenizer: impl Into<PathBuf>,
        args: I,
        backend: Backend,
    ) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            exe: exe.into(),
            tokenizer: tokenizer.into(),
            args: args.into_iter().map(Into::into).collect(),
            cwd: None,
            backend,
            gpu_ids: Vec::new(),
            env: BTreeMap::new(),
        }
    }

    /// Set the engine working directory.
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Set GPU ordinals in the engine's stage/visibility order.
    pub fn with_gpu_ids(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        self.gpu_ids = ids.into_iter().collect();
        self
    }

    /// Replace the engine arguments after `--serve`.
    pub fn with_args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args = args.into_iter().map(Into::into).collect();
        self
    }

    /// Add one environment entry; later entries for the same name win.
    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Parse run-config JSON text. A UTF-8 BOM is accepted, as with
    /// `models.py`'s `utf-8-sig` read.
    pub fn from_json_str(text: &str) -> Result<Self, BoundaryError> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let value: Value = serde_json::from_str(text).map_err(|error| {
            BoundaryError::InvalidConfig(format!("run config is not valid JSON: {error}"))
        })?;
        Self::from_value(value)
    }

    /// Parse a run-config JSON value.
    ///
    /// `exe`, `tokenizer` and `args` must have the exact shape
    /// `models.py::_read` accepts. `cwd` is an optional string; `backend` is
    /// an optional backend name (absent/empty behaves like the generic
    /// CUDA-visible branch); `gpu` accepts one integer, an array of integers
    /// or a comma-separated string, and `gpu_ids` is accepted as an alias;
    /// `env` is an optional object whose scalar values are stringified the
    /// way `child_env`'s `str(v)` does.
    pub fn from_value(value: Value) -> Result<Self, BoundaryError> {
        let object = value.as_object().ok_or_else(|| {
            BoundaryError::InvalidConfig("run config must be one JSON object".to_owned())
        })?;
        Self::from_object(object)
    }

    /// Resolve the config into an [`EngineProfile`], leaving relative paths
    /// relative when no base directory is available.
    pub fn build_profile(&self) -> Result<EngineProfile, BoundaryError> {
        Ok(self.build_launch_inner(None)?.profile)
    }

    /// Resolve the config into an [`EngineProfile`] using `config_dir` (the
    /// folder that held the run-config file) for relative paths.
    pub fn build_profile_at(
        &self,
        config_dir: impl AsRef<Path>,
    ) -> Result<EngineProfile, BoundaryError> {
        Ok(self.build_launch_inner(Some(config_dir.as_ref()))?.profile)
    }

    /// Build the profile and the resolved server-side tokenizer path.
    pub fn build_launch(&self) -> Result<EngineLaunch, BoundaryError> {
        self.build_launch_inner(None)
    }

    /// Build the profile and the resolved server-side tokenizer path using
    /// `config_dir` for relative paths.
    pub fn build_launch_at(
        &self,
        config_dir: impl AsRef<Path>,
    ) -> Result<EngineLaunch, BoundaryError> {
        self.build_launch_inner(Some(config_dir.as_ref()))
    }

    /// Full argv including the program as `argv[0]`.
    pub fn argv(&self) -> Result<Vec<String>, BoundaryError> {
        Ok(self.build_profile()?.argv())
    }

    /// Full argv including the program as `argv[0]`, resolving relative paths
    /// against `config_dir` where the config gives no `cwd`.
    pub fn argv_at(&self, config_dir: impl AsRef<Path>) -> Result<Vec<String>, BoundaryError> {
        Ok(self.build_profile_at(config_dir)?.argv())
    }

    /// The tokenizer path exactly as it was configured.
    pub fn tokenizer_path(&self) -> &Path {
        &self.tokenizer
    }

    /// Resolve the tokenizer the same way engine paths are resolved: against
    /// `cwd` when present and relative, otherwise against `config_dir`.
    pub fn resolved_tokenizer(&self, config_dir: Option<&Path>) -> PathBuf {
        let config_dir = config_dir.map(expand_user);
        let cwd = resolve_cwd(self.cwd.as_deref(), config_dir.as_deref());
        let base = cwd.as_deref().or(config_dir.as_deref());
        resolve_location(&self.tokenizer, base)
    }

    fn from_object(object: &Map<String, Value>) -> Result<Self, BoundaryError> {
        let exe = required_launch_string(object, "exe")?;
        let tokenizer = required_launch_string(object, "tokenizer")?;
        let args = match object.get("args") {
            Some(Value::Array(items)) => items
                .iter()
                .map(|item| item.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(shape_error)?,
            _ => return Err(shape_error()),
        };

        let cwd = match object.get("cwd") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) if text.is_empty() => None,
            Some(Value::String(text)) => Some(PathBuf::from(text)),
            Some(other) => {
                return Err(invalid_field(
                    "cwd",
                    format!("expected a string, found {}", json_type(other)),
                ))
            }
        };

        let backend = match object.get("backend") {
            None | Some(Value::Null) => Backend::Cuda,
            Some(Value::String(text)) if text.trim().is_empty() => Backend::Cuda,
            Some(Value::String(text)) => Backend::from_str(text)?,
            Some(other) => {
                return Err(invalid_field(
                    "backend",
                    format!("expected a string, found {}", json_type(other)),
                ))
            }
        };

        let gpu_value = object.get("gpu").or_else(|| object.get("gpu_ids"));
        let mut gpu_ids = Vec::new();
        if let Some(value) = gpu_value {
            collect_gpu_ids(value, "gpu", &mut gpu_ids)?;
        }

        let env = match object.get("env") {
            None | Some(Value::Null) => BTreeMap::new(),
            Some(Value::Object(entries)) => {
                let mut env = BTreeMap::new();
                for (key, value) in entries {
                    let converted = env_value(value).ok_or_else(|| {
                        invalid_field(
                            &format!("env.{key}"),
                            "expected a string, number, boolean or null".to_owned(),
                        )
                    })?;
                    env.insert(key.clone(), converted);
                }
                env
            }
            Some(other) => {
                return Err(invalid_field(
                    "env",
                    format!("expected an object, found {}", json_type(other)),
                ))
            }
        };

        Ok(Self {
            exe: PathBuf::from(exe),
            tokenizer: PathBuf::from(tokenizer),
            args,
            cwd,
            backend,
            gpu_ids,
            env,
        })
    }

    fn build_launch_inner(&self, config_dir: Option<&Path>) -> Result<EngineLaunch, BoundaryError> {
        let config_dir = config_dir.map(expand_user);
        self.validate()?;

        let cwd = resolve_cwd(self.cwd.as_deref(), config_dir.as_deref());
        let base = cwd.as_deref().or(config_dir.as_deref());
        let program = resolve_location(&self.exe, base);
        let tokenizer = resolve_location(&self.tokenizer, base);

        let mut env = visibility_env(self.backend, &self.gpu_ids);
        // child_env applies cfg["env"] after its derived visibility names.
        for (key, value) in &self.env {
            env.insert(key.clone(), value.clone());
        }

        let mut args = Vec::with_capacity(1 + self.args.len());
        args.push("--serve".to_owned());
        args.extend(self.args.iter().cloned());

        Ok(EngineLaunch {
            profile: EngineProfile {
                program,
                args,
                env,
                cwd,
                timeout: None,
            },
            tokenizer,
        })
    }

    fn validate(&self) -> Result<(), BoundaryError> {
        if self.exe.as_os_str().is_empty() {
            return Err(BoundaryError::InvalidConfig(
                "engine executable path is empty".to_owned(),
            ));
        }
        if self.tokenizer.as_os_str().is_empty() {
            return Err(BoundaryError::InvalidConfig(
                "tokenizer path is empty".to_owned(),
            ));
        }
        let mut seen = BTreeSet::new();
        for &id in &self.gpu_ids {
            if id > MAX_GPU_ID {
                return Err(BoundaryError::InvalidConfig(format!(
                    "GPU id {id} is outside the supported range 0-{MAX_GPU_ID}"
                )));
            }
            if !seen.insert(id) {
                return Err(BoundaryError::InvalidConfig(format!(
                    "GPU id {id} is listed more than once; each card must be named once"
                )));
            }
        }
        Ok(())
    }
}

impl TryFrom<Value> for RunConfig {
    type Error = BoundaryError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        Self::from_value(value)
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

impl TryFrom<&ControlRunConfig> for RunConfig {
    type Error = BoundaryError;

    fn try_from(config: &ControlRunConfig) -> Result<Self, Self::Error> {
        Self::from_value(config.to_value())
    }
}

impl TryFrom<ControlRunConfig> for RunConfig {
    type Error = BoundaryError;

    fn try_from(config: ControlRunConfig) -> Result<Self, Self::Error> {
        Self::from_value(config.to_value())
    }
}

/// Parse run-config JSON text into the launch subset.
pub fn parse_run_config(text: &str) -> Result<RunConfig, BoundaryError> {
    RunConfig::from_json_str(text)
}

/// Resolve a run config into an [`EngineProfile`] without a config folder.
pub fn engine_profile(config: &RunConfig) -> Result<EngineProfile, BoundaryError> {
    config.build_profile()
}

/// Resolve a run config into an [`EngineProfile`], using `config_dir` (the
/// folder that held the config file) for relative paths.
pub fn engine_profile_at(
    config: &RunConfig,
    config_dir: impl AsRef<Path>,
) -> Result<EngineProfile, BoundaryError> {
    config.build_profile_at(config_dir)
}

/// Parse run-config JSON and resolve it into an [`EngineProfile`].
///
/// `config_dir` is the folder that held the config file, when known.
pub fn engine_profile_from_json(
    text: &str,
    config_dir: Option<&Path>,
) -> Result<EngineProfile, BoundaryError> {
    let config = parse_run_config(text)?;
    match config_dir {
        Some(directory) => config.build_profile_at(directory),
        None => config.build_profile(),
    }
}

/// Parse run-config JSON and resolve it into an [`EngineLaunch`] (profile
/// plus the server-side tokenizer path).
pub fn engine_launch_from_json(
    text: &str,
    config_dir: Option<&Path>,
) -> Result<EngineLaunch, BoundaryError> {
    let config = parse_run_config(text)?;
    match config_dir {
        Some(directory) => config.build_launch_at(directory),
        None => config.build_launch(),
    }
}

fn shape_error() -> BoundaryError {
    BoundaryError::InvalidConfig(INVALID_CONFIG_SHAPE.to_owned())
}

fn required_launch_string(object: &Map<String, Value>, key: &str) -> Result<String, BoundaryError> {
    match object.get(key) {
        Some(Value::String(text)) if !text.is_empty() => Ok(text.clone()),
        _ => Err(shape_error()),
    }
}

fn invalid_field(field: &str, message: String) -> BoundaryError {
    BoundaryError::InvalidConfig(format!("invalid run config field `{field}`: {message}"))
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

fn collect_gpu_ids(value: &Value, field: &str, out: &mut Vec<u32>) -> Result<(), BoundaryError> {
    match value {
        Value::Null => Ok(()),
        Value::Number(_) => {
            out.push(single_gpu_id(value, field)?);
            Ok(())
        }
        Value::String(text) => {
            for part in text.split(',') {
                let part = part.trim();
                if part.is_empty() {
                    continue;
                }
                let id = part.parse::<u32>().map_err(|_| {
                    invalid_field(
                        field,
                        format!("GPU id {part:?} is not a non-negative integer"),
                    )
                })?;
                out.push(id);
            }
            Ok(())
        }
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::Number(_) | Value::String(_) => {
                        out.push(single_gpu_id(item, field)?);
                    }
                    other => {
                        return Err(invalid_field(
                            field,
                            format!(
                                "expected non-negative integers, found {} in the list",
                                json_type(other)
                            ),
                        ))
                    }
                }
            }
            Ok(())
        }
        other => Err(invalid_field(
            field,
            format!(
                "expected an integer, an array of integers or a comma-separated string, found {}",
                json_type(other)
            ),
        )),
    }
}

fn single_gpu_id(value: &Value, field: &str) -> Result<u32, BoundaryError> {
    match value {
        Value::Number(number) => {
            let raw = number.as_u64().ok_or_else(|| {
                invalid_field(field, "GPU ids must be non-negative integers".to_owned())
            })?;
            u32::try_from(raw).map_err(|_| {
                invalid_field(
                    field,
                    format!("GPU id {raw} does not fit in a 32-bit ordinal"),
                )
            })
        }
        Value::String(text) => text.trim().parse::<u32>().map_err(|_| {
            invalid_field(
                field,
                format!("GPU id {:?} is not a non-negative integer", text.trim()),
            )
        }),
        other => Err(invalid_field(
            field,
            format!("expected a GPU id, found {}", json_type(other)),
        )),
    }
}

fn env_value(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        // child_env does str(v), so Python spellings are preserved here.
        Value::Bool(true) => Some("True".to_owned()),
        Value::Bool(false) => Some("False".to_owned()),
        Value::Null => Some("None".to_owned()),
        Value::Array(_) | Value::Object(_) => None,
    }
}

fn visibility_env(backend: Backend, gpu_ids: &[u32]) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    if gpu_ids.is_empty() {
        return env;
    }
    let ids = gpu_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    match backend {
        Backend::Cuda => {
            env.insert("CUDA_DEVICE_ORDER".to_owned(), "PCI_BUS_ID".to_owned());
            env.insert("CUDA_VISIBLE_DEVICES".to_owned(), ids);
        }
        Backend::Hip => {
            env.insert("HIP_VISIBLE_DEVICES".to_owned(), ids);
        }
        Backend::Sycl => {
            env.insert("ZE_AFFINITY_MASK".to_owned(), ids);
            env.insert(
                "ONEAPI_DEVICE_SELECTOR".to_owned(),
                "level_zero:gpu".to_owned(),
            );
        }
        Backend::Metal | Backend::Cpu => {}
    }
    env
}

fn resolve_cwd(cwd: Option<&Path>, config_dir: Option<&Path>) -> Option<PathBuf> {
    let cwd = cwd.filter(|path| !path.as_os_str().is_empty())?;
    let expanded = expand_user(cwd);
    if expanded.is_absolute() {
        Some(expanded)
    } else if let Some(directory) = config_dir {
        Some(directory.join(expanded))
    } else {
        Some(expanded)
    }
}

fn resolve_location(raw: &Path, base: Option<&Path>) -> PathBuf {
    let expanded = expand_user(raw);
    if expanded.is_absolute() {
        expanded
    } else if let Some(base) = base {
        base.join(expanded)
    } else {
        expanded
    }
}

/// Expand `~`, `~/...` and `~\\...` using the same home lookup as
/// `inspect.rs`/`doctor.py`.
fn expand_user(raw: &Path) -> PathBuf {
    let Some(text) = raw.to_str() else {
        return raw.to_path_buf();
    };
    let tilde_separator = text.starts_with("~/") || text.starts_with("~\\");
    if text != "~" && !tilde_separator {
        return raw.to_path_buf();
    }
    let Some(home) = home_dir() else {
        return raw.to_path_buf();
    };
    if text == "~" {
        home
    } else {
        home.join(&text[2..])
    }
}

fn home_dir() -> Option<PathBuf> {
    ["HOME", "USERPROFILE"].iter().find_map(|key| {
        std::env::var_os(key)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::config::RunConfig as ControlRunConfig;
    use serde_json::json;

    fn sample_json() -> Value {
        json!({
            "exe": "/opt/engine/bin/engine",
            "tokenizer": "/models/qwen/tokenizer",
            "args": [
                "--pack", "/models/qwen/pack",
                "--native", "/models/qwen/model.gguf",
                "--max-context", "32768",
                "--kv", "int8"
            ],
            "cwd": "/srv/engine",
            "backend": "cuda",
            "gpu": [2, 0],
            "env": {"ENGINE_FOO": "bar"}
        })
    }

    #[test]
    fn parses_run_config_fields_and_passthrough_values() {
        let config = RunConfig::from_value(sample_json()).expect("valid config");
        assert_eq!(config.exe, PathBuf::from("/opt/engine/bin/engine"));
        assert_eq!(config.tokenizer, PathBuf::from("/models/qwen/tokenizer"));
        assert_eq!(
            config.args,
            vec![
                "--pack",
                "/models/qwen/pack",
                "--native",
                "/models/qwen/model.gguf",
                "--max-context",
                "32768",
                "--kv",
                "int8",
            ]
        );
        assert_eq!(config.cwd.as_deref(), Some(Path::new("/srv/engine")));
        assert_eq!(config.backend, Backend::Cuda);
        assert_eq!(config.gpu_ids, vec![2, 0]);
        assert_eq!(
            config.env.get("ENGINE_FOO").map(String::as_str),
            Some("bar")
        );
    }

    #[test]
    fn cuda_launch_is_serve_plus_args_with_visibility_and_env_overlay() {
        let mut value = sample_json();
        value["env"] = json!({
            "ENGINE_FOO": "bar",
            "CUDA_VISIBLE_DEVICES": "7"
        });
        let config = RunConfig::from_value(value).expect("valid config");
        let launch = config.build_launch().expect("launch builds");

        assert_eq!(
            launch.argv(),
            vec![
                "/opt/engine/bin/engine",
                "--serve",
                "--pack",
                "/models/qwen/pack",
                "--native",
                "/models/qwen/model.gguf",
                "--max-context",
                "32768",
                "--kv",
                "int8",
            ]
        );
        assert_eq!(
            launch.profile.cwd.as_deref(),
            Some(Path::new("/srv/engine"))
        );
        assert_eq!(launch.profile.timeout, None);
        assert_eq!(launch.tokenizer, PathBuf::from("/models/qwen/tokenizer"));
        assert_eq!(
            launch
                .profile
                .env
                .get("CUDA_DEVICE_ORDER")
                .map(String::as_str),
            Some("PCI_BUS_ID")
        );
        assert_eq!(
            launch
                .profile
                .env
                .get("CUDA_VISIBLE_DEVICES")
                .map(String::as_str),
            Some("7"),
            "the config env overlay wins over the derived card list"
        );
        assert_eq!(
            launch.profile.env.get("ENGINE_FOO").map(String::as_str),
            Some("bar")
        );
        assert!(
            !launch.profile.args.iter().any(|arg| arg == "--tokenizer"),
            "the tokenizer is server-side in the reference; argv stays [exe, --serve, *args]"
        );
        assert!(
            !launch
                .profile
                .args
                .iter()
                .any(|arg| arg == "/models/qwen/tokenizer"),
            "tokenizer must not leak into the engine arguments"
        );
    }

    #[test]
    fn relative_paths_use_cwd_first_then_the_config_directory() {
        let with_cwd = RunConfig::new(
            "bin/engine",
            "tokenizer",
            ["--native", "models/qwen.gguf", "--mtp", "draft"],
            Backend::Cuda,
        )
        .with_cwd("work");
        let launch = with_cwd
            .build_launch_at("/srv/engine/install")
            .expect("relative paths resolve");
        assert_eq!(
            launch.profile.program,
            PathBuf::from("/srv/engine/install/work/bin/engine")
        );
        assert_eq!(
            launch.profile.cwd,
            Some(PathBuf::from("/srv/engine/install/work"))
        );
        assert_eq!(
            launch.tokenizer,
            PathBuf::from("/srv/engine/install/work/tokenizer")
        );
        assert_eq!(
            launch.profile.args,
            vec!["--serve", "--native", "models/qwen.gguf", "--mtp", "draft"],
            "args stay verbatim; the engine resolves them against the resolved cwd"
        );

        let without_cwd = RunConfig::new(
            "bin/engine",
            "tokenizer",
            ["--native", "model.gguf"],
            Backend::Cpu,
        );
        let launch = without_cwd
            .build_profile_at("/srv/engine/config")
            .expect("config-dir fallback");
        assert_eq!(
            launch.program,
            PathBuf::from("/srv/engine/config/bin/engine")
        );
        assert_eq!(launch.cwd, None);
        assert_eq!(launch.args, vec!["--serve", "--native", "model.gguf"]);

        assert_eq!(
            without_cwd.resolved_tokenizer(Some(Path::new("/srv/engine/config"))),
            PathBuf::from("/srv/engine/config/tokenizer")
        );
    }

    #[test]
    fn absolute_paths_ignore_the_config_directory() {
        let config = RunConfig::from_value(sample_json()).expect("valid config");
        let launch = config
            .build_launch_at("/somewhere/else")
            .expect("absolute paths stay absolute");
        assert_eq!(
            launch.profile.program,
            PathBuf::from("/opt/engine/bin/engine")
        );
        assert_eq!(launch.tokenizer, PathBuf::from("/models/qwen/tokenizer"));
        assert_eq!(launch.profile.cwd, Some(PathBuf::from("/srv/engine")));
    }

    #[test]
    fn backend_visibility_matches_child_env_and_config_env_wins() {
        let hip = RunConfig::new("engine", "tok", [] as [&str; 0], Backend::Hip)
            .with_gpu_ids([1, 3])
            .build_profile()
            .expect("hip profile");
        assert_eq!(
            hip.env.get("HIP_VISIBLE_DEVICES").map(String::as_str),
            Some("1,3")
        );
        assert!(!hip.env.contains_key("CUDA_VISIBLE_DEVICES"));

        let sycl = RunConfig::new("engine", "tok", [] as [&str; 0], Backend::Sycl)
            .with_gpu_ids([0, 3])
            .with_env("ONEAPI_DEVICE_SELECTOR", "opencl:gpu")
            .build_profile()
            .expect("sycl profile");
        assert_eq!(
            sycl.env.get("ZE_AFFINITY_MASK").map(String::as_str),
            Some("0,3")
        );
        assert_eq!(
            sycl.env.get("ONEAPI_DEVICE_SELECTOR").map(String::as_str),
            Some("opencl:gpu")
        );

        for backend in [Backend::Metal, Backend::Cpu] {
            let profile = RunConfig::new("engine", "tok", [] as [&str; 0], backend)
                .with_gpu_ids([0, 1])
                .build_profile()
                .expect("metal/cpu profile");
            assert!(
                profile.env.is_empty(),
                "{backend} derives no card variables"
            );
        }

        let no_cards = RunConfig::new("engine", "tok", [] as [&str; 0], Backend::Cuda)
            .build_profile()
            .expect("profile without cards");
        assert!(no_cards.env.is_empty());
    }

    #[test]
    fn gpu_field_accepts_bitinf_number_list_and_comma_spellings() {
        for (gpu, expected) in [
            (json!(2), vec![2]),
            (json!("0, 2"), vec![0, 2]),
            (json!([0, "2"]), vec![0, 2]),
            (json!(null), vec![]),
        ] {
            let mut value = sample_json();
            value["gpu"] = gpu;
            let config = RunConfig::from_value(value).expect("gpu spelling accepted");
            assert_eq!(config.gpu_ids, expected);
        }

        let mut aliased = sample_json();
        aliased.as_object_mut().expect("object").remove("gpu");
        aliased["gpu_ids"] = json!([4, 5]);
        let config = RunConfig::from_value(aliased).expect("gpu_ids alias");
        assert_eq!(config.gpu_ids, vec![4, 5]);
    }

    #[test]
    fn env_scalars_are_stringified_like_child_env() {
        let mut value = sample_json();
        value["env"] = json!({"A": 7, "B": true, "C": false, "D": null, "E": "text"});
        let config = RunConfig::from_value(value).expect("env accepted");
        assert_eq!(config.env.get("A").map(String::as_str), Some("7"));
        assert_eq!(config.env.get("B").map(String::as_str), Some("True"));
        assert_eq!(config.env.get("C").map(String::as_str), Some("False"));
        assert_eq!(config.env.get("D").map(String::as_str), Some("None"));
        assert_eq!(config.env.get("E").map(String::as_str), Some("text"));
    }

    #[test]
    fn invalid_configs_are_rejected_with_readable_messages() {
        let base = sample_json();

        let mut missing_tokenizer = base.clone();
        missing_tokenizer
            .as_object_mut()
            .expect("object")
            .remove("tokenizer");
        let error = RunConfig::from_value(missing_tokenizer).expect_err("missing tokenizer");
        assert_eq!(error.to_string(), INVALID_CONFIG_SHAPE);

        let mut empty_exe = base.clone();
        empty_exe["exe"] = json!("");
        assert_eq!(
            RunConfig::from_value(empty_exe)
                .expect_err("empty exe")
                .to_string(),
            INVALID_CONFIG_SHAPE
        );

        let mut non_string_arg = base.clone();
        non_string_arg["args"] = json!(["--native", 1]);
        assert_eq!(
            RunConfig::from_value(non_string_arg)
                .expect_err("non-string arg")
                .to_string(),
            INVALID_CONFIG_SHAPE
        );

        let mut unknown_backend = base.clone();
        unknown_backend["backend"] = json!("vulkan");
        let error = RunConfig::from_value(unknown_backend).expect_err("unknown backend");
        assert!(error.to_string().contains("unknown engine backend"));
        assert!(error.to_string().contains("vulkan"));

        let mut bad_gpu = base.clone();
        bad_gpu["gpu"] = json!([0, -1]);
        let error = RunConfig::from_value(bad_gpu).expect_err("negative gpu");
        assert!(error.to_string().contains("non-negative integers"));

        let mut bad_env = base.clone();
        bad_env["env"] = json!({"NESTED": {"x": 1}});
        let error = RunConfig::from_value(bad_env).expect_err("nested env");
        assert!(error
            .to_string()
            .contains("invalid run config field `env.NESTED`"));

        let duplicate =
            RunConfig::new("engine", "tok", [] as [&str; 0], Backend::Cuda).with_gpu_ids([0, 1, 0]);
        let error = duplicate.build_profile().expect_err("duplicate gpu");
        assert!(error.to_string().contains("listed more than once"));

        let too_large = RunConfig::new("engine", "tok", [] as [&str; 0], Backend::Cuda)
            .with_gpu_ids([MAX_GPU_ID + 1]);
        let error = too_large.build_profile().expect_err("gpu too large");
        assert!(error.to_string().contains("outside the supported range"));

        let empty_tokenizer = RunConfig::new("engine", "", [] as [&str; 0], Backend::Cpu);
        let error = empty_tokenizer
            .build_profile()
            .expect_err("empty tokenizer");
        assert!(error.to_string().contains("tokenizer path is empty"));
    }

    #[test]
    fn json_text_accepts_bom_and_serde_deserialize() {
        let text = format!("\u{feff}{}", sample_json());
        let config = parse_run_config(&text).expect("BOM json");
        assert_eq!(config.gpu_ids, vec![2, 0]);

        let via_serde: RunConfig =
            serde_json::from_value(sample_json()).expect("serde deserialize");
        assert_eq!(via_serde, config);
    }

    #[test]
    fn converts_from_bitinf_control_run_config() {
        let control = ControlRunConfig::from_json_str(
            r#"{
                "exe": "bin/engine",
                "tokenizer": "tokenizer",
                "args": ["--native", "model.gguf"],
                "cwd": "work",
                "backend": "hip",
                "gpu": "1,0",
                "env": {"ENGINE_FOO": "bar"},
                "model_name": "demo"
            }"#,
        )
        .expect("control config");
        let config = RunConfig::try_from(&control).expect("launch config");
        assert_eq!(config.backend, Backend::Hip);
        assert_eq!(config.gpu_ids, vec![1, 0]);
        let profile = config
            .build_profile_at("/srv/engine")
            .expect("profile from control config");
        assert_eq!(
            profile.program,
            PathBuf::from("/srv/engine/work/bin/engine")
        );
        assert_eq!(profile.cwd, Some(PathBuf::from("/srv/engine/work")));
        assert_eq!(
            profile.env.get("HIP_VISIBLE_DEVICES").map(String::as_str),
            Some("1,0")
        );
        assert_eq!(
            profile.args,
            vec!["--serve", "--native", "model.gguf"],
            "control config args survive the conversion unchanged"
        );
    }

    #[test]
    fn json_entry_point_builds_profile_and_retains_tokenizer() {
        let text = serde_json::to_string(&sample_json()).expect("json text");
        let profile = engine_profile_from_json(&text, Some(Path::new("/srv/install")))
            .expect("profile from json");
        assert_eq!(profile.program, PathBuf::from("/opt/engine/bin/engine"));
        assert_eq!(profile.args[0], "--serve");

        let launch = engine_launch_from_json(&text, Some(Path::new("/srv/install")))
            .expect("launch from json");
        assert_eq!(launch.tokenizer, PathBuf::from("/models/qwen/tokenizer"));
    }

    #[test]
    fn argv_helpers_include_program_and_serve() {
        let config = RunConfig::new("engine", "tokenizer", ["--mtp"], Backend::Cpu);
        assert_eq!(
            config.argv().expect("argv"),
            vec!["engine", "--serve", "--mtp"]
        );
        let joined = Path::new("/srv/install").join("engine");
        assert_eq!(
            config.argv_at("/srv/install").expect("argv at"),
            vec![
                joined.to_string_lossy().into_owned(),
                "--serve".into(),
                "--mtp".into()
            ]
        );
    }
}
