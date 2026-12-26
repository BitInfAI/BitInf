//! Offline extension helpers for model component inspection.
//!
//! Reference: Upstream `4f07a6b18`, `terminal/control/models.py`,
//! `doctor.py`, `engine_component.py`, and `shape_engine.py`, plus the
//! file-inspection slice in [`crate::inspect`].
//!
//! This module fills the gaps that can be decided without running an engine or
//! a GPU probe:
//!
//! * `component:<id>[/<program>]` run-config engine references are parsed and
//!   resolved against local `engine-component.json` packages. The component ids
//!   and shape-to-component rules follow `shape_engine.py`; package discovery
//!   follows `engine_component.scan` / `read_manifest` and the pinned-folder
//!   rule. A reference that cannot be resolved yields Upstream's doctor marker
//!   (`<components>/engine/(no engine for this PC)`) unless an installed
//!   package failed its integrity check, in which case the package folder and
//!   doctor's integrity sentence are kept.
//! * Per-file SHA-256 metadata in an `engine-component.json` manifest is
//!   checked offline, in Upstream's quick form (entrypoint hash, all sizes) or
//!   full form (all files hashed). Run configs themselves have no `sha256`
//!   schema at the baseline: `doctor.py::inspect` always reports
//!   [`RUN_CONFIG_INTEGRITY_UNVERIFIED`], so no run-config hash rule is
//!   invented here.
//! * `--mtp` optionality is decided with an injected
//!   [`Dflash2Predicate`], which stands in for Upstream's hardware-dependent
//!   `_drafter_is_dflash2`. An explicit `drafting: "off"` remains optional
//!   without asking the predicate; a hand-disabled `"mtp": false` keeps `--mtp`
//!   required, as in Upstream's fallback.
//!
//! Deliberately not decided offline here (documented gaps):
//!
//! * no live OS/GPU/arch/driver probes. `platform`, `backend`, CUDA/HIP archs,
//!   runtime and NVIDIA driver must be supplied in [`EngineResolutionContext`];
//!   missing platform or backend yields [`EngineLookup::Undecidable`].
//! * Upstream's signature verification is not ported. A compatible signed package
//!   makes the result undecidable rather than "ok" or "missing".
//! * equal-version package tie-breaks (CUDA 12/13, HIP main-card preference) are
//!   not ported; equal newest versions yield [`EngineLookup::Undecidable`].
//!   Package selection only applies the exact checks below and picks a unique
//!   highest `version_key`.
//! * CUDA device narrowing from `cfg["gpu"]` and HIP main-architecture choice
//!   are left to the caller; pass the already narrowed CUDA arch list in the
//!   context. HIP iGPU filtering in `hip_counted` is applied.
//! * transient-hash retry (Upstream sleeps 0.5 s and retries once) and OS access
//!   checks beyond Unix execute bits are not reproduced.
//! * ordinary (non-`component:`) path resolution, tokenizer/argument/vision
//!   checks, and engine execution stay in [`crate::inspect`].

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::inspect::{Component, ComponentState, Issue};

/// Prefix of an engine component reference (`engine_component.REFERENCE_PREFIX`).
pub const COMPONENT_REFERENCE_PREFIX: &str = "component:";
/// Id of the main Upstream engine package (`engine_component.COMPONENT_ID`).
pub const BITINF_ENGINE_COMPONENT_ID: &str = crate::legacy_compat::ENGINE_ID;
/// Name of a package manifest (`engine_component.MANIFEST`).
pub const COMPONENT_MANIFEST_FILE: &str = "engine-component.json";
/// Doctor's path marker when no reference can be expanded.
pub const NO_ENGINE_FOR_THIS_PC_MARKER: &str = "(no engine for this PC)";
/// The only integrity verdict `doctor.py::inspect` gives a run config.
pub const RUN_CONFIG_INTEGRITY_UNVERIFIED: &str = "unverified_no_manifest_hashes";

const ENGINE_DIR: &str = "engine";
const SHAPES_DIR: &str = "shapes";
const PROGRAM_SEP: char = '/';
const UPDATE_STATE: &str = ".updates/state.json";
const MAX_PACKAGES: usize = 64;

const BACKENDS: &[&str] = &["metal", "cuda", "hip", "sycl", "cpu"];
const RESERVED_COMPONENT_IDS: &[&str] = &[
    crate::legacy_compat::ENGINE_ID,
    crate::legacy_compat::DSV41_ID,
    crate::legacy_compat::CONTROL_ID,
    crate::legacy_compat::VISION_ID,
    crate::legacy_compat::DEVICE_ID,
    crate::legacy_compat::TERMINAL_ID,
    crate::legacy_compat::APP_ID,
    crate::legacy_compat::DRAFTER_ID,
];
const HIP_IGPU_ARCHS: &[&str] = &[
    "gfx1035", "gfx1036", "gfx1037", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx90c",
];

// ---------------------------------------------------------------------------
// component: references
// ---------------------------------------------------------------------------

/// The three pieces of an engine reference after Upstream's `split_reference`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineReference {
    /// The original config value.
    pub raw: String,
    /// The component id before the first `/`, trimmed.
    pub component: String,
    /// The program after the first `/`, trimmed, with a trailing `.exe` removed.
    pub program: String,
}

/// `engine_component.is_reference`: a string starting with `component:`.
pub fn is_engine_reference(raw: &str) -> bool {
    raw.starts_with(COMPONENT_REFERENCE_PREFIX)
}

/// `engine_component.split_reference` for a string reference.
///
/// The component and program are trimmed. Only the program's trailing `.exe`
/// (case-insensitive) is removed; a program containing further slashes is kept
/// here and rejected later by the program-name check, as Upstream does.
pub fn parse_engine_reference(raw: &str) -> Option<EngineReference> {
    if !is_engine_reference(raw) {
        return None;
    }
    let rest = &raw[COMPONENT_REFERENCE_PREFIX.len()..];
    let (component, program) = match rest.split_once(PROGRAM_SEP) {
        Some((component, program)) => (component.trim(), program.trim()),
        None => (rest.trim(), ""),
    };
    let program = if program.len() >= 4
        && program.as_bytes()[program.len() - 4..].eq_ignore_ascii_case(b".exe")
    {
        &program[..program.len() - 4]
    } else {
        program
    };
    Some(EngineReference {
        raw: raw.to_string(),
        component: component.to_string(),
        program: program.to_string(),
    })
}

/// What a component name means after `shape_engine.shape_of_component`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineComponentTarget {
    /// `upstream-engine`, or the empty component name `component:` (Upstream treats
    /// it as the main engine).
    BitInfEngine,
    /// The engine package of one model shape.
    Shape { shape: String, component_id: String },
    /// A name that is not the main engine and not a valid shape component.
    Unknown { component: String },
}

fn shape_component_id(shape: &str) -> String {
    if shape == "inkling2" {
        crate::legacy_compat::INKLING_ID.to_string()
    } else {
        format!(
            "{}-{}",
            crate::legacy_compat::PREFIX,
            shape.replace('_', "-")
        )
    }
}

/// `shape_engine.valid`: `[a-z][a-z0-9_]{1,21}[a-z0-9]`, no `__`, and not a
/// reserved component id.
fn valid_shape(shape: &str) -> bool {
    let bytes = shape.as_bytes();
    if bytes.len() < 3 || bytes.len() > 23 {
        return false;
    }
    if !bytes[0].is_ascii_lowercase() || !(bytes[bytes.len() - 1].is_ascii_alphanumeric()) {
        return false;
    }
    if !bytes
        .iter()
        .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'_')
    {
        return false;
    }
    if shape.contains("__") {
        return false;
    }
    let component = shape_component_id(shape);
    !RESERVED_COMPONENT_IDS.contains(&component.as_str())
}

fn shape_of_component(component: &str) -> Option<String> {
    if !component.starts_with(crate::legacy_compat::CONFIG_PREFIX) {
        return None;
    }
    if component == crate::legacy_compat::INKLING_ID {
        return Some("inkling2".to_string());
    }
    let shape = component[crate::legacy_compat::CONFIG_PREFIX.len()..].replace('-', "_");
    (valid_shape(&shape) && shape_component_id(&shape) == component).then_some(shape)
}

/// Resolve a component id to the main engine, a shape engine, or unknown.
pub fn engine_component_target(component: &str) -> EngineComponentTarget {
    if component.is_empty() || component == BITINF_ENGINE_COMPONENT_ID {
        return EngineComponentTarget::BitInfEngine;
    }
    match shape_of_component(component) {
        Some(shape) => {
            let component_id = shape_component_id(&shape);
            EngineComponentTarget::Shape {
                shape,
                component_id,
            }
        }
        None => EngineComponentTarget::Unknown {
            component: component.to_string(),
        },
    }
}

fn valid_program_name(program: &str) -> bool {
    let bytes = program.as_bytes();
    if bytes.is_empty() || bytes.len() > 63 {
        return false;
    }
    bytes[0].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(*byte, b'.' | b'_' | b'-'))
}

// ---------------------------------------------------------------------------
// engine-component.json manifests
// ---------------------------------------------------------------------------

/// Why an `engine-component.json` could not be read as the expected package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestProblemKind {
    Missing,
    InvalidJson,
    UnsupportedSchema,
    Identity,
    Shape,
    MissingField,
    Backend,
    Files,
    FilePath,
    Digest,
    Size,
    Entrypoint,
    Archs,
    Driver,
    Signature,
}

/// A typed manifest failure with Upstream's wording in `message`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestProblem {
    pub kind: ManifestProblemKind,
    pub message: String,
}

impl ManifestProblem {
    fn new(kind: ManifestProblemKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for ManifestProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ManifestProblem {}

/// One file entry recorded in a package manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackageFile {
    /// Relative path, with backslashes normalized to `/`.
    pub path: String,
    /// Lowercase 64-character SHA-256.
    pub sha256: String,
    pub bytes: u64,
}

/// A parsed `engine-component.json` and its package folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComponentPackage {
    pub root: PathBuf,
    pub schema_version: u64,
    pub id: String,
    pub version: String,
    pub platform: String,
    pub backend: String,
    pub entrypoint: String,
    pub files: Vec<PackageFile>,
    pub archs: Vec<String>,
    pub min_driver: BTreeMap<String, String>,
    pub min_runtime: Option<String>,
    pub build_id: String,
    pub variant: String,
    pub shape: Option<String>,
    /// `local` is true only for an unsigned local build, as in
    /// `engine_component.read_manifest`.
    pub local: bool,
    /// Whether a signature object is present. Signature verification is not
    /// ported in this offline slice.
    pub has_signature: bool,
    pub notes: String,
}

impl ComponentPackage {
    /// The manifest's entrypoint inside the package.
    pub fn exe(&self) -> PathBuf {
        self.root.join(&self.entrypoint)
    }

    /// Upstream's `program_path`: a sibling program, with `.exe` added on
    /// Windows or beside an `.exe` entrypoint.
    pub fn program_path(&self, program: &str) -> PathBuf {
        let suffix = if cfg!(windows) || self.entrypoint.to_ascii_lowercase().ends_with(".exe") {
            ".exe"
        } else {
            ""
        };
        self.root.join(format!("{program}{suffix}"))
    }

    /// Architecture entries Upstream counts as CUDA code (`sm_` / `compute_`).
    pub fn cuda_archs(&self) -> Vec<String> {
        self.archs
            .iter()
            .filter(|arch| arch.starts_with("sm_") || arch.starts_with("compute_"))
            .cloned()
            .collect()
    }

    /// Architecture entries Upstream counts as HIP code (`gfx...`).
    pub fn hip_archs(&self) -> Vec<String> {
        self.archs
            .iter()
            .filter(|arch| arch.starts_with("gfx"))
            .cloned()
            .collect()
    }
}

fn manifest_problem(kind: ManifestProblemKind, message: impl Into<String>) -> ManifestProblem {
    ManifestProblem::new(kind, message)
}

fn strip_bom(text: &str) -> &str {
    text.strip_prefix('\u{feff}').unwrap_or(text)
}

fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn required_nonempty_string(
    data: &Map<String, Value>,
    key: &str,
    manifest: &str,
) -> Result<String, ManifestProblem> {
    match data.get(key).and_then(Value::as_str) {
        Some(value) if !value.is_empty() => Ok(value.to_string()),
        _ => Err(manifest_problem(
            ManifestProblemKind::MissingField,
            format!("{manifest} has no {key}"),
        )),
    }
}

/// `_plain_relative`: a relative path that stays inside the component folder.
fn plain_relative(raw: &str) -> Result<String, ManifestProblem> {
    let fail = |message: String| manifest_problem(ManifestProblemKind::FilePath, message);
    if raw.is_empty() || raw.contains('\0') {
        return Err(fail("a file path is empty".to_string()));
    }
    let bytes = raw.as_bytes();
    let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    if raw.starts_with('/') || raw.starts_with('\\') || has_drive {
        return Err(fail(format!("file path {raw:?} is absolute")));
    }
    let normalized = raw.replace('\\', "/");
    if normalized.split('/').any(|part| part == "..") {
        return Err(fail(format!(
            "file path {raw:?} leaves the component folder"
        )));
    }
    Ok(normalized)
}

fn parse_file_entry(item: &Value) -> Result<PackageFile, ManifestProblem> {
    let Some(object) = item.as_object() else {
        return Err(manifest_problem(
            ManifestProblemKind::Files,
            "a file entry is not an object",
        ));
    };
    let path_raw = object.get("path").and_then(Value::as_str).unwrap_or("");
    let path = plain_relative(path_raw)?;
    let digest = object
        .get("sha256")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(manifest_problem(
            ManifestProblemKind::Digest,
            format!("{path} has no valid sha256"),
        ));
    }
    let bytes = match object.get("bytes") {
        Some(Value::Number(number)) if number.is_u64() => number.as_u64().unwrap_or(0),
        Some(Value::Number(number)) if number.is_i64() => {
            let value = number.as_i64().unwrap_or(-1);
            if value < 0 {
                return Err(manifest_problem(
                    ManifestProblemKind::Size,
                    format!("{path} has no valid size"),
                ));
            }
            value as u64
        }
        _ => {
            return Err(manifest_problem(
                ManifestProblemKind::Size,
                format!("{path} has no valid size"),
            ))
        }
    };
    Ok(PackageFile {
        path,
        sha256: digest,
        bytes,
    })
}

/// Read and validate one `engine-component.json` as `expected_id`.
///
/// Mirrors `engine_component.read_manifest` for schema 1 and 2: BOM-tolerant
/// JSON, id/name/shape agreement, required manifest fields, backend membership,
/// plain-relative file paths, 64-hex SHA-256 values, exact integer sizes, the
/// entrypoint being listed, no duplicate file paths, the schema-2 `archs`
/// requirement for non-CPU engines, `min_driver`, and `signature` shape.
pub fn read_component_package(
    folder: &Path,
    expected_id: &str,
) -> Result<ComponentPackage, ManifestProblem> {
    let manifest_path = folder.join(COMPONENT_MANIFEST_FILE);
    let raw = match fs::read(&manifest_path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(manifest_problem(
                ManifestProblemKind::Missing,
                format!("{COMPONENT_MANIFEST_FILE} is missing"),
            ))
        }
        Err(_) => {
            return Err(manifest_problem(
                ManifestProblemKind::InvalidJson,
                format!("{COMPONENT_MANIFEST_FILE} is not valid JSON (OSError)"),
            ))
        }
    };
    let text = match std::str::from_utf8(&raw) {
        Ok(text) => strip_bom(text),
        Err(_) => {
            return Err(manifest_problem(
                ManifestProblemKind::InvalidJson,
                format!("{COMPONENT_MANIFEST_FILE} is not valid JSON (UnicodeDecodeError)"),
            ))
        }
    };
    let value: Value = serde_json::from_str(text).map_err(|_| {
        manifest_problem(
            ManifestProblemKind::InvalidJson,
            format!("{COMPONENT_MANIFEST_FILE} is not valid JSON (JSONDecodeError)"),
        )
    })?;
    let Some(data) = value.as_object() else {
        return Err(manifest_problem(
            ManifestProblemKind::UnsupportedSchema,
            format!("{COMPONENT_MANIFEST_FILE} has an unsupported schema_version"),
        ));
    };
    let schema_version = match data.get("schema_version").and_then(Value::as_u64) {
        Some(version @ (1 | 2)) => version,
        _ => {
            return Err(manifest_problem(
                ManifestProblemKind::UnsupportedSchema,
                format!("{COMPONENT_MANIFEST_FILE} has an unsupported schema_version"),
            ))
        }
    };

    let id = data.get("id").and_then(Value::as_str).unwrap_or("");
    let name_ok = match data.get("name") {
        None => true,
        Some(Value::String(name)) => name == expected_id,
        Some(_) => false,
    };
    if id != expected_id || !name_ok {
        let shown = data
            .get("id")
            .map(Value::to_string)
            .unwrap_or_else(|| "None".to_string());
        return Err(manifest_problem(
            ManifestProblemKind::Identity,
            format!("{COMPONENT_MANIFEST_FILE} is not an engine component (id {shown})"),
        ));
    }

    let shape = if expected_id == BITINF_ENGINE_COMPONENT_ID {
        if data.get("shape").is_some_and(python_truthy) {
            return Err(manifest_problem(
                ManifestProblemKind::Shape,
                format!(
                    concat!(
                        "{COMPONENT_MANIFEST_FILE} is the engine of a model shape, not the Str",
                        "ata engine"
                    ),
                    COMPONENT_MANIFEST_FILE = COMPONENT_MANIFEST_FILE
                ),
            ));
        }
        None
    } else {
        let shape = data
            .get("shape")
            .and_then(Value::as_str)
            .filter(|shape| !shape.is_empty());
        let Some(shape) = shape else {
            return Err(manifest_problem(
                ManifestProblemKind::Shape,
                format!(
                    "{COMPONENT_MANIFEST_FILE} names the shape '', which is not the one of {expected_id}"
                ),
            ));
        };
        if shape_component_id(shape) != expected_id {
            return Err(manifest_problem(
                ManifestProblemKind::Shape,
                format!(
                    "{COMPONENT_MANIFEST_FILE} names the shape '{shape}', which is not the one of {expected_id}"
                ),
            ));
        }
        Some(shape.to_string())
    };

    let version = required_nonempty_string(data, "version", COMPONENT_MANIFEST_FILE)?;
    let platform = required_nonempty_string(data, "platform", COMPONENT_MANIFEST_FILE)?;
    let backend = required_nonempty_string(data, "backend", COMPONENT_MANIFEST_FILE)?;
    let entrypoint_raw = required_nonempty_string(data, "entrypoint", COMPONENT_MANIFEST_FILE)?;
    let build_id = if schema_version >= 2 {
        let build_id = required_nonempty_string(data, "build_id", COMPONENT_MANIFEST_FILE)?;
        if build_id.trim().is_empty() {
            return Err(manifest_problem(
                ManifestProblemKind::MissingField,
                format!("{COMPONENT_MANIFEST_FILE} has no build_id"),
            ));
        }
        build_id
    } else {
        data.get("build_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    if !BACKENDS.contains(&backend.as_str()) {
        return Err(manifest_problem(
            ManifestProblemKind::Backend,
            format!("unknown backend '{backend}'"),
        ));
    }

    let Some(files) = data.get("files").and_then(Value::as_array) else {
        return Err(manifest_problem(
            ManifestProblemKind::Files,
            format!("{COMPONENT_MANIFEST_FILE} lists no files"),
        ));
    };
    if files.is_empty() {
        return Err(manifest_problem(
            ManifestProblemKind::Files,
            format!("{COMPONENT_MANIFEST_FILE} lists no files"),
        ));
    }
    let parsed_files = files
        .iter()
        .map(parse_file_entry)
        .collect::<Result<Vec<_>, _>>()?;
    let entrypoint = plain_relative(&entrypoint_raw)?;
    if !parsed_files.iter().any(|file| file.path == entrypoint) {
        return Err(manifest_problem(
            ManifestProblemKind::Entrypoint,
            format!("the entrypoint {entrypoint} is not in the file list"),
        ));
    }
    let unique_paths: HashSet<&str> = parsed_files.iter().map(|file| file.path.as_str()).collect();
    if unique_paths.len() != parsed_files.len() {
        return Err(manifest_problem(
            ManifestProblemKind::Files,
            format!("{COMPONENT_MANIFEST_FILE} lists a file twice"),
        ));
    }

    let arch_value = data
        .get("archs")
        .or_else(|| data.get("cuda_archs"))
        .unwrap_or(&Value::Null);
    let mut archs = Vec::new();
    if python_truthy(arch_value) {
        let Some(items) = arch_value.as_array() else {
            return Err(manifest_problem(
                ManifestProblemKind::Archs,
                "archs must be a list of strings",
            ));
        };
        for item in items {
            match item.as_str() {
                Some(arch) if !arch.is_empty() => archs.push(arch.to_string()),
                _ => {
                    return Err(manifest_problem(
                        ManifestProblemKind::Archs,
                        "archs must be a list of strings",
                    ))
                }
            }
        }
    }
    if schema_version >= 2 && backend != "cpu" && archs.is_empty() {
        return Err(manifest_problem(
            ManifestProblemKind::Archs,
            format!("{COMPONENT_MANIFEST_FILE} lists no archs for a {backend} engine"),
        ));
    }

    let mut min_driver = BTreeMap::new();
    let driver_value = data.get("min_driver").unwrap_or(&Value::Null);
    if python_truthy(driver_value) {
        let Some(driver) = driver_value.as_object() else {
            return Err(manifest_problem(
                ManifestProblemKind::Driver,
                "min_driver must map a vendor to a version string",
            ));
        };
        for (vendor, version) in driver {
            let Some(version) = version.as_str() else {
                return Err(manifest_problem(
                    ManifestProblemKind::Driver,
                    "min_driver must map a vendor to a version string",
                ));
            };
            min_driver.insert(vendor.clone(), version.to_string());
        }
    }

    let has_signature = match data.get("signature") {
        None | Some(Value::Null) => false,
        Some(Value::Object(signature))
            if signature.get("alg").is_some_and(Value::is_string)
                && signature.get("value").is_some_and(Value::is_string) =>
        {
            true
        }
        Some(_) => {
            return Err(manifest_problem(
                ManifestProblemKind::Signature,
                "signature must be null or {alg, key_id, value}",
            ))
        }
    };
    let local = !has_signature && data.get("local") == Some(&Value::Bool(true));
    let min_runtime = data
        .get("min_runtime")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let variant = data
        .get("variant")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let notes = data
        .get("notes")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    Ok(ComponentPackage {
        root: folder.to_path_buf(),
        schema_version,
        id: expected_id.to_string(),
        version,
        platform,
        backend,
        entrypoint,
        files: parsed_files,
        archs,
        min_driver,
        min_runtime,
        build_id,
        variant,
        shape,
        local,
        has_signature,
        notes,
    })
}

/// One package folder whose manifest could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageScanProblem {
    pub folder: PathBuf,
    pub problem: ManifestProblem,
}

/// Result of scanning one package directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageScan {
    pub packages: Vec<ComponentPackage>,
    pub problems: Vec<PackageScanProblem>,
}

/// `engine_component.scan`: non-hidden subdirectories, sorted, at most 64.
///
/// `package_dir` is the folder that directly contains package folders:
/// `<components>/engine` for the main engine and
/// `<components>/shapes/<shape>/engine` for a shape engine.
pub fn scan_component_packages(package_dir: &Path, expected_id: &str) -> PackageScan {
    let mut folders = Vec::new();
    let Ok(entries) = fs::read_dir(package_dir) else {
        return PackageScan {
            packages: Vec::new(),
            problems: Vec::new(),
        };
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let is_dir = fs::metadata(&path)
            .map(|meta| meta.is_dir())
            .unwrap_or(false);
        if is_dir {
            folders.push(path);
        }
    }
    folders.sort();
    folders.truncate(MAX_PACKAGES);

    let mut packages = Vec::new();
    let mut problems = Vec::new();
    for folder in folders {
        match read_component_package(&folder, expected_id) {
            Ok(package) => packages.push(package),
            Err(problem) => problems.push(PackageScanProblem { folder, problem }),
        }
    }
    PackageScan { packages, problems }
}

// ---------------------------------------------------------------------------
// package integrity
// ---------------------------------------------------------------------------

/// `engine_component.verify(full=...)`: quick hashes the entrypoint only,
/// full hashes every listed file. Both check every file's existence, type,
/// size, and that it stays inside the package folder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PackageVerifyMode {
    /// `verify(full=False)`: sizes of all files, SHA-256 of the entrypoint.
    #[default]
    Quick,
    /// `verify(full=True)`: SHA-256 of every file (what a start uses).
    Full,
}

/// Typed integrity failure with Upstream's wording in `Display`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntegrityProblem {
    Missing {
        path: String,
    },
    NotRegular {
        path: String,
    },
    OutsidePackage {
        path: String,
    },
    SizeMismatch {
        path: String,
        expected: u64,
        actual: u64,
    },
    HashMismatch {
        path: String,
        expected: String,
        actual: Option<String>,
    },
    EntrypointNotExecutable {
        path: String,
    },
    RootUnavailable {
        path: String,
    },
}

impl fmt::Display for IntegrityProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { path } => write!(f, "{path} is missing"),
            Self::NotRegular { path } => write!(f, "{path} is not a regular file"),
            Self::OutsidePackage { path } => {
                write!(f, "{path} resolves outside the component folder")
            }
            Self::SizeMismatch {
                path,
                expected,
                actual,
            } => write!(f, "{path} is {actual} bytes, the manifest says {expected}"),
            Self::HashMismatch {
                path,
                expected,
                actual,
            } => {
                let expected = &expected[..expected.len().min(12)];
                let found = actual
                    .as_deref()
                    .map(|digest| &digest[..digest.len().min(12)])
                    .unwrap_or("unreadable");
                write!(
                    f,
                    "{path} does not match its recorded SHA-256 (expected {expected}, found {found})"
                )
            }
            Self::EntrypointNotExecutable { path } => write!(f, "{path} is not executable"),
            Self::RootUnavailable { path } => write!(f, "{path} is not a readable package folder"),
        }
    }
}

impl std::error::Error for IntegrityProblem {}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut text, "{byte:02x}");
    }
    text
}

#[cfg(test)]
fn hex_digest(bytes: &[u8]) -> String {
    hex_bytes(&Sha256::digest(bytes))
}

fn sha256_file(path: &Path) -> Option<String> {
    let file = fs::File::open(path).ok()?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = reader.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    let digest = hasher.finalize();
    Some(hex_bytes(&digest))
}

/// Verify a parsed package's files against its manifest metadata.
pub fn verify_component_package(
    package: &ComponentPackage,
    mode: PackageVerifyMode,
) -> Result<(), IntegrityProblem> {
    let root = fs::canonicalize(&package.root).map_err(|_| IntegrityProblem::RootUnavailable {
        path: package.root.to_string_lossy().into_owned(),
    })?;

    for file in &package.files {
        let target = package.root.join(&file.path);
        let metadata = fs::symlink_metadata(&target).map_err(|_| IntegrityProblem::Missing {
            path: file.path.clone(),
        })?;
        if metadata.file_type().is_symlink() || !metadata.file_type().is_file() {
            return Err(IntegrityProblem::NotRegular {
                path: file.path.clone(),
            });
        }
        let resolved = fs::canonicalize(&target).map_err(|_| IntegrityProblem::NotRegular {
            path: file.path.clone(),
        })?;
        if !resolved.starts_with(&root) {
            return Err(IntegrityProblem::OutsidePackage {
                path: file.path.clone(),
            });
        }
        if metadata.len() != file.bytes {
            return Err(IntegrityProblem::SizeMismatch {
                path: file.path.clone(),
                expected: file.bytes,
                actual: metadata.len(),
            });
        }
        let hash_needed = mode == PackageVerifyMode::Full || file.path == package.entrypoint;
        if hash_needed {
            let actual = sha256_file(&target);
            if actual.as_deref() != Some(file.sha256.as_str()) {
                return Err(IntegrityProblem::HashMismatch {
                    path: file.path.clone(),
                    expected: file.sha256.clone(),
                    actual,
                });
            }
        }
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let executable = fs::metadata(package.exe())
            .map(|metadata| metadata.is_file() && metadata.permissions().mode() & 0o111 != 0)
            .unwrap_or(false);
        if !executable {
            return Err(IntegrityProblem::EntrypointNotExecutable {
                path: package.entrypoint.clone(),
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// reference resolution
// ---------------------------------------------------------------------------

/// Hardware/platform facts a caller injects for offline reference resolution.
///
/// These are deliberately explicit: this module does not call `nvidia-smi`,
/// read sysfs, or probe the OS. `components_dir` is the `components` folder
/// (the parent of `engine/` and `shapes/`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineResolutionContext {
    pub components_dir: PathBuf,
    /// Host platform key such as `linux-x86_64` or `macos-arm64`.
    pub platform: Option<String>,
    /// Fallback backend when `cfg["backend"]` is absent or not a known backend.
    pub backend: Option<String>,
    /// Runtime/control version used for `min_runtime`.
    pub runtime_version: Option<String>,
    /// CUDA architectures of the cards the model will run on.
    pub cuda_archs: Vec<String>,
    /// HIP architectures of the cards the model will run on.
    pub hip_archs: Vec<String>,
    /// NVIDIA driver version.
    pub nvidia_driver: Option<String>,
    pub verification: PackageVerifyMode,
}

impl EngineResolutionContext {
    /// A context with only the components folder decided.
    pub fn new(components_dir: impl Into<PathBuf>) -> Self {
        Self {
            components_dir: components_dir.into(),
            platform: None,
            backend: None,
            runtime_version: None,
            cuda_archs: Vec::new(),
            hip_archs: Vec::new(),
            nvidia_driver: None,
            verification: PackageVerifyMode::Quick,
        }
    }
}

/// A reference resolved to a package program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEngine {
    pub exe: PathBuf,
    pub package: PathBuf,
    pub version: String,
    pub pinned: bool,
}

/// Why Upstream would report no engine for this reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineMissingReason {
    UnknownComponent { component: String },
    InvalidProgram { component: String, program: String },
    MainEngineHasNoProgram { program: String },
    NoPackages,
    NoUsablePackage { reasons: Vec<String> },
    ProgramMissing { version: String, program: String },
    LocalBuildNotChosen,
}

impl fmt::Display for EngineMissingReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownComponent { component } => {
                write!(f, "the run config names an unknown component '{component}'")
            }
            Self::InvalidProgram { component, program } => write!(
                f,
                "the run config names an unknown program '{program}' of the component '{component}'"
            ),
            Self::MainEngineHasNoProgram { program } => write!(
                f,
                "the run config names a program '{program}' of the component '{BITINF_ENGINE_COMPONENT_ID}', which has only its own"
            ),
            Self::NoPackages => f.write_str("the component folder holds no engine package"),
            Self::NoUsablePackage { reasons } => {
                if reasons.is_empty() {
                    f.write_str("nothing matched")
                } else {
                    f.write_str(&reasons.join("; "))
                }
            }
            Self::ProgramMissing { version, program } => {
                write!(f, "the installed engine {version} has no {program}")
            }
            Self::LocalBuildNotChosen => {
                f.write_str("the only engine for this PC is a local build you haven't chosen")
            }
        }
    }
}

/// A decision this offline helper refuses to make without hardware/signature
/// facts Upstream's start path would consult.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineUndecidableReason {
    MissingPlatform,
    MissingBackend,
    SignedPackage { package: PathBuf },
    AmbiguousSameVersion { packages: Vec<PathBuf> },
}

impl fmt::Display for EngineUndecidableReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingPlatform => f.write_str(
                "the host platform is unknown; supply EngineResolutionContext::platform",
            ),
            Self::MissingBackend => f.write_str(
                "the engine backend is unknown; set cfg.backend or EngineResolutionContext::backend",
            ),
            Self::SignedPackage { package } => write!(
                f,
                concat!("the signed component package {} needs Str", "ata's trust-key verifier, which is not ported"),
                package.display()
            ),
            Self::AmbiguousSameVersion { packages } => write!(
                f,
                "several packages share the newest version; their live-hardware tie-break is not ported: {}",
                packages
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

/// The result of resolving an engine value for inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineLookup {
    /// Not a `component:` reference; the path is returned unchanged for the
    /// ordinary path resolver in [`crate::inspect`].
    DirectPath(PathBuf),
    /// A package program that passed the offline checks.
    Resolved(ResolvedEngine),
    /// No engine for this PC; `marker` is Upstream's doctor marker path.
    Missing {
        marker: PathBuf,
        reason: EngineMissingReason,
    },
    /// A compatible package failed its integrity check. `path` is the package
    /// folder when one can be named, otherwise Upstream's marker.
    IntegrityFailure {
        path: PathBuf,
        folder: Option<PathBuf>,
        message: String,
    },
    /// The supplied context cannot decide the outcome; `marker` is not an
    /// executable path.
    Undecidable {
        marker: PathBuf,
        reason: EngineUndecidableReason,
    },
}

impl EngineLookup {
    /// The path an inspection row should carry.
    pub fn path(&self) -> &Path {
        match self {
            Self::DirectPath(path) => path,
            Self::Resolved(resolved) => &resolved.exe,
            Self::Missing { marker, .. } | Self::Undecidable { marker, .. } => marker,
            Self::IntegrityFailure { path, .. } => path,
        }
    }

    /// The `COMPONENT_MISSING` error issue the doctor would add for an
    /// unavailable engine, when the outcome is decidable.
    pub fn issue(&self) -> Option<Issue> {
        let message = match self {
            Self::Missing { reason, .. } => reason.to_string(),
            Self::IntegrityFailure { message, .. } => message.clone(),
            _ => return None,
        };
        Some(Issue {
            code: "COMPONENT_MISSING".to_string(),
            severity: "error".to_string(),
            component: "engine".to_string(),
            message,
        })
    }
}

fn marker_path(components_dir: &Path) -> PathBuf {
    components_dir
        .join(ENGINE_DIR)
        .join(NO_ENGINE_FOR_THIS_PC_MARKER)
}

fn backend_supported_on(backend: &str, platform: &str) -> bool {
    match backend {
        "metal" => platform == "macos-arm64",
        "cuda" => matches!(
            platform,
            "windows-x86_64" | "linux-x86_64" | "linux-aarch64"
        ),
        "hip" => matches!(platform, "windows-x86_64" | "linux-x86_64"),
        // ling32_family.SYCL_ENGINE_SHIPPED is True at the baseline.
        "sycl" => matches!(platform, "linux-x86_64" | "windows-x86_64"),
        "cpu" => matches!(
            platform,
            "macos-arm64" | "macos-x86_64" | "windows-x86_64" | "linux-x86_64" | "linux-aarch64"
        ),
        _ => false,
    }
}

fn version_key(value: &str) -> Vec<u64> {
    value
        .split(['.', '-', '+'])
        .map(|part| {
            if !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit()) {
                part.parse::<u64>().unwrap_or(u64::MAX)
            } else {
                0
            }
        })
        .collect()
}

fn capability(number: &str) -> Option<(u64, u64)> {
    if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let (major, minor) = number.split_at(number.len().saturating_sub(1));
    let major = if major.is_empty() {
        0
    } else {
        major.parse::<u64>().ok()?
    };
    let minor = minor.parse::<u64>().ok()?;
    Some((major, minor))
}

/// `engine_component.arch_covers`, with the same CUDA cubin/PTX fallback rules.
fn arch_covers(archs: &[String], present: &[String]) -> bool {
    let cards: HashSet<&str> = present
        .iter()
        .filter_map(|arch| arch.strip_prefix("sm_"))
        .filter(|number| !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit()))
        .collect();
    if cards.is_empty() {
        return true;
    }
    for arch in archs {
        if let Some(number) = arch.strip_prefix("sm_") {
            if !number.bytes().all(|byte| byte.is_ascii_digit()) {
                continue;
            }
            if cards.contains(number) {
                return true;
            }
            let Some((build_major, build_minor)) = capability(number) else {
                continue;
            };
            if cards.iter().any(|card| {
                capability(card).is_some_and(|(card_major, card_minor)| {
                    number.len() > 1
                        && card.len() > 1
                        && card_major == build_major
                        && card_minor >= build_minor
                })
            }) {
                return true;
            }
        } else if let Some(number) = arch.strip_prefix("compute_") {
            let Ok(build) = number.parse::<u64>() else {
                continue;
            };
            if cards.iter().any(|card| {
                card.parse::<u64>()
                    .is_ok_and(|card_number| card_number >= build)
            }) {
                return true;
            }
        }
    }
    false
}

fn hip_base(arch: &str) -> String {
    arch.split(':')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

/// `engine_component.hip_counted`: discrete cards win over integrated ones.
fn hip_counted(present: &[String]) -> HashSet<String> {
    let base: Vec<String> = present
        .iter()
        .map(|arch| hip_base(arch))
        .filter(|arch| !arch.is_empty())
        .collect();
    let discrete: Vec<String> = base
        .iter()
        .filter(|arch| !HIP_IGPU_ARCHS.contains(&arch.as_str()))
        .cloned()
        .collect();
    if discrete.is_empty() {
        base.into_iter().collect()
    } else {
        discrete.into_iter().collect()
    }
}

fn pinned_folder(component_root: &Path) -> Option<String> {
    let text = fs::read_to_string(component_root.join(UPDATE_STATE)).ok()?;
    let value: Value = serde_json::from_str(strip_bom(&text)).ok()?;
    let pinned = value.get("engine")?.get("pinned")?.as_str()?;
    (!pinned.is_empty() && !pinned.contains('/') && !pinned.contains('\\'))
        .then(|| pinned.to_string())
}

fn folder_name(package: &ComponentPackage) -> Option<&str> {
    package.root.file_name().and_then(|name| name.to_str())
}

fn highest_version_folder(packages: &[ComponentPackage]) -> Option<PathBuf> {
    let mut best: Option<(&ComponentPackage, Vec<u64>)> = None;
    for package in packages {
        let key = version_key(&package.version);
        let replace = match &best {
            None => true,
            Some((_, best_key)) => key > *best_key,
        };
        if replace {
            best = Some((package, key));
        }
    }
    best.map(|(package, _)| package.root.clone())
}

fn resolved_from(
    package: &ComponentPackage,
    program: &str,
    pinned: bool,
    marker: &Path,
) -> EngineLookup {
    let exe = if program.is_empty() {
        package.exe()
    } else {
        package.program_path(program)
    };
    if !program.is_empty() && !exe.is_file() {
        return EngineLookup::Missing {
            marker: marker.to_path_buf(),
            reason: EngineMissingReason::ProgramMissing {
                version: package.version.clone(),
                program: program.to_string(),
            },
        };
    }
    EngineLookup::Resolved(ResolvedEngine {
        exe,
        package: package.root.clone(),
        version: package.version.clone(),
        pinned,
    })
}

/// Resolve a run config's `exe` value for offline component inspection.
///
/// Non-references are returned unchanged. References are resolved against the
/// packages under `context.components_dir`, using the same component/shape
/// names, platform/backend/arch/driver/runtime filters, local-build and pin
/// rules as Upstream where the context supplies the facts. Every unresolved
/// reference returns a marker path; nothing is started, fetched, or written.
pub fn resolve_engine_reference(
    raw: &str,
    cfg: &Map<String, Value>,
    context: &EngineResolutionContext,
) -> EngineLookup {
    let Some(reference) = parse_engine_reference(raw) else {
        return EngineLookup::DirectPath(PathBuf::from(raw));
    };
    let marker = marker_path(&context.components_dir);

    // engine_component.expand checks the program name before the component id.
    if !reference.program.is_empty() && !valid_program_name(&reference.program) {
        return EngineLookup::Missing {
            marker,
            reason: EngineMissingReason::InvalidProgram {
                component: reference.component.clone(),
                program: reference.program.clone(),
            },
        };
    }
    let target = engine_component_target(&reference.component);
    let (expected_id, package_dir, component_root, main_engine) = match target {
        EngineComponentTarget::BitInfEngine => (
            BITINF_ENGINE_COMPONENT_ID.to_string(),
            context.components_dir.join(ENGINE_DIR),
            context.components_dir.clone(),
            true,
        ),
        EngineComponentTarget::Shape {
            shape,
            component_id,
        } => {
            let shape_root = context.components_dir.join(SHAPES_DIR).join(&shape);
            (component_id, shape_root.join(ENGINE_DIR), shape_root, false)
        }
        EngineComponentTarget::Unknown { component } => {
            return EngineLookup::Missing {
                marker,
                reason: EngineMissingReason::UnknownComponent { component },
            }
        }
    };
    if main_engine && !reference.program.is_empty() {
        return EngineLookup::Missing {
            marker,
            reason: EngineMissingReason::MainEngineHasNoProgram {
                program: reference.program.clone(),
            },
        };
    }

    let scan = scan_component_packages(&package_dir, &expected_id);
    if scan.packages.is_empty() {
        let reason = if scan.problems.is_empty() {
            EngineMissingReason::NoPackages
        } else {
            EngineMissingReason::NoUsablePackage {
                reasons: scan
                    .problems
                    .iter()
                    .map(|problem| format!("{}: {}", problem.folder.display(), problem.problem))
                    .collect(),
            }
        };
        return EngineLookup::Missing { marker, reason };
    }

    let Some(platform) = context
        .platform
        .as_deref()
        .filter(|platform| !platform.is_empty())
    else {
        return EngineLookup::Undecidable {
            marker,
            reason: EngineUndecidableReason::MissingPlatform,
        };
    };
    let wanted_backend = cfg
        .get("backend")
        .and_then(Value::as_str)
        .filter(|backend| BACKENDS.contains(backend))
        .map(str::to_owned)
        .or_else(|| {
            context
                .backend
                .as_deref()
                .filter(|backend| BACKENDS.contains(backend))
                .map(str::to_owned)
        });
    let Some(wanted_backend) = wanted_backend else {
        return EngineLookup::Undecidable {
            marker,
            reason: EngineUndecidableReason::MissingBackend,
        };
    };

    let mut usable = Vec::new();
    let mut signed = Vec::new();
    let mut rejected: Vec<String> = Vec::new();
    let mut broken: Vec<(PathBuf, String)> = Vec::new();

    for package in &scan.packages {
        let label = format!(
            "{} {}-{}",
            package.version, package.platform, package.backend
        );
        if package.platform != platform {
            rejected.push(format!(
                "{label} is for {}, this PC is {platform}",
                package.platform
            ));
            continue;
        }
        if !backend_supported_on(&package.backend, platform) {
            rejected.push(format!(
                "{label}: {} is not a supported combination on {platform}",
                package.backend
            ));
            continue;
        }
        if package.backend != wanted_backend {
            rejected.push(format!(
                "{label} is a {} engine, this PC needs {wanted_backend}",
                package.backend
            ));
            continue;
        }
        if let (Some(min_runtime), Some(have_runtime)) = (
            package.min_runtime.as_deref(),
            context.runtime_version.as_deref(),
        ) {
            if !min_runtime.is_empty()
                && !have_runtime.is_empty()
                && version_key(have_runtime) < version_key(min_runtime)
            {
                rejected.push(format!(
                    "{label} needs control {min_runtime} or newer, this is {have_runtime}"
                ));
                continue;
            }
        }
        let cuda_archs = package.cuda_archs();
        if !cuda_archs.is_empty()
            && !context.cuda_archs.is_empty()
            && !arch_covers(&cuda_archs, &context.cuda_archs)
        {
            rejected.push(format!(
                "{label} has code for {}, this PC's GPU is {}",
                cuda_archs.join(", "),
                context.cuda_archs.join(", ")
            ));
            continue;
        }
        let package_hip: HashSet<String> = package
            .hip_archs()
            .iter()
            .map(|arch| hip_base(arch))
            .filter(|arch| !arch.is_empty())
            .collect();
        let here_hip = hip_counted(&context.hip_archs);
        if !package_hip.is_empty() && !here_hip.is_empty() && package_hip.is_disjoint(&here_hip) {
            rejected.push(format!(
                "{label} has code for {}, this PC's GPU is {}",
                package.hip_archs().join(", "),
                context.hip_archs.join(", ")
            ));
            continue;
        }
        if let (Some(need), Some(have)) = (
            package.min_driver.get("nvidia").map(String::as_str),
            context.nvidia_driver.as_deref(),
        ) {
            if !need.is_empty() && !have.is_empty() && version_key(have) < version_key(need) {
                rejected.push(format!(
                    "{label} needs NVIDIA driver {need} or newer, this PC has {have}"
                ));
                continue;
            }
        }
        if package.has_signature {
            signed.push(package.clone());
            continue;
        }
        match verify_component_package(package, context.verification) {
            Ok(()) => usable.push(package.clone()),
            Err(problem) => broken.push((package.root.clone(), format!("{label}: {problem}"))),
        }
    }

    if let Some(pin) = pinned_folder(&component_root) {
        if let Some(package) = usable
            .iter()
            .find(|package| folder_name(package) == Some(pin.as_str()))
        {
            return resolved_from(package, &reference.program, true, &marker);
        }
        if let Some(package) = signed
            .iter()
            .find(|package| folder_name(package) == Some(pin.as_str()))
        {
            return EngineLookup::Undecidable {
                marker,
                reason: EngineUndecidableReason::SignedPackage {
                    package: package.root.clone(),
                },
            };
        }
    }

    // A signed compatible package could be usable (or could be selected on a
    // newer/equal version); without the trust-key verifier neither outcome is
    // decidable. A pin that named an unsigned usable package already returned.
    if let Some(package) = signed.first() {
        return EngineLookup::Undecidable {
            marker,
            reason: EngineUndecidableReason::SignedPackage {
                package: package.root.clone(),
            },
        };
    }

    if usable.is_empty() {
        if !broken.is_empty() && rejected.is_empty() {
            let folder = if main_engine {
                highest_version_folder(&scan.packages)
            } else {
                // doctor.py::_engine_integrity_failure calls scan(exc.root) with
                // the default upstream-engine id. A shape root holds shape engine
                // manifests, so that scan finds no folder to name.
                None
            };
            let reason = broken
                .iter()
                .map(|(_, message)| message.as_str())
                .collect::<Vec<_>>()
                .join("; ");
            let message = format!(
                concat!("The engine package failed its integrity check, so it was not started: {reason}. Repair or reinstall the engine component with Update engine in the app's Settings or `str", "ata update` in the Terminal (`str", "ata install` also works); the app never downloads one while it runs.")
            , reason = reason);
            return EngineLookup::IntegrityFailure {
                path: folder.clone().unwrap_or_else(|| marker.clone()),
                folder,
                message,
            };
        }
        let mut reasons = rejected;
        reasons.extend(broken.into_iter().map(|(_, message)| message));
        reasons.extend(
            scan.problems
                .iter()
                .map(|problem| format!("{}: {}", problem.folder.display(), problem.problem)),
        );
        return EngineLookup::Missing {
            marker,
            reason: EngineMissingReason::NoUsablePackage { reasons },
        };
    }

    let auto: Vec<&ComponentPackage> = usable.iter().filter(|package| !package.local).collect();
    if auto.is_empty() {
        return EngineLookup::Missing {
            marker,
            reason: EngineMissingReason::LocalBuildNotChosen,
        };
    }
    let Some(max_key) = auto
        .iter()
        .map(|package| version_key(&package.version))
        .max()
    else {
        return EngineLookup::Missing {
            marker,
            reason: EngineMissingReason::NoUsablePackage {
                reasons: Vec::new(),
            },
        };
    };
    let newest: Vec<&ComponentPackage> = auto
        .into_iter()
        .filter(|package| version_key(&package.version) == max_key)
        .collect();
    if newest.len() > 1 {
        return EngineLookup::Undecidable {
            marker,
            reason: EngineUndecidableReason::AmbiguousSameVersion {
                packages: newest.iter().map(|package| package.root.clone()).collect(),
            },
        };
    }
    resolved_from(newest[0], &reference.program, false, &marker)
}

// ---------------------------------------------------------------------------
// hardware-dependent --mtp optionality
// ---------------------------------------------------------------------------

/// Injectable stand-in for `doctor.py::_drafter_is_dflash2(config)`.
///
/// The real implementation asks `drafting.hardware_for`, the engine's
/// DFlash2 support and the model's family/pack. A caller without hardware
/// should return `false`; Upstream's fallback then keeps `--mtp` required.
pub trait Dflash2Predicate {
    fn is_dflash2(&self, config: &Map<String, Value>) -> bool;
}

impl<F> Dflash2Predicate for F
where
    F: Fn(&Map<String, Value>) -> bool,
{
    fn is_dflash2(&self, config: &Map<String, Value>) -> bool {
        self(config)
    }
}

/// Why `--mtp` is optional.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpOptionalReason {
    /// `drafting.normalize(cfg["drafting"]) == "off"`.
    DraftingOff,
    /// The injected predicate says this config's drafter is DFlash2.
    Dflash2,
}

/// Upstream's `_drafter_needs_mtp` result, with the reason made explicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpDecision {
    Required,
    Optional { reason: MtpOptionalReason },
}

impl MtpDecision {
    /// Whether the `--mtp` folder is required, as `doctor.py` computes it.
    pub const fn is_required(self) -> bool {
        matches!(self, Self::Required)
    }
}

fn normalized_drafting(config: &Map<String, Value>) -> String {
    let text = config
        .get("drafting")
        .and_then(Value::as_str)
        .unwrap_or("auto")
        .trim()
        .to_ascii_lowercase();
    match text.as_str() {
        "auto" | "mtp" | "dflash2" | "off" | "manual" => text,
        _ => "auto".to_string(),
    }
}

/// Decide `--mtp` optionality using the injected DFlash2 predicate.
///
/// Order matches `doctor.py::_drafter_needs_mtp` / `_drafter_is_dflash2`:
/// explicit `off` wins first; a hand-written `"mtp": false` keeps the MTP
/// required (the predicate is not consulted); otherwise only a predicate that
/// says DFlash2 makes the folder optional. Unknown/false keeps it required.
pub fn mtp_decision<P: Dflash2Predicate + ?Sized>(
    config: &Map<String, Value>,
    hardware: &P,
) -> MtpDecision {
    if normalized_drafting(config) == "off" {
        return MtpDecision::Optional {
            reason: MtpOptionalReason::DraftingOff,
        };
    }
    if matches!(config.get("mtp"), Some(Value::Bool(false))) {
        return MtpDecision::Required;
    }
    if hardware.is_dflash2(config) {
        MtpDecision::Optional {
            reason: MtpOptionalReason::Dflash2,
        }
    } else {
        MtpDecision::Required
    }
}

/// Shorthand for [`mtp_decision`]'s boolean result.
pub fn mtp_required<P: Dflash2Predicate + ?Sized>(
    config: &Map<String, Value>,
    hardware: &P,
) -> bool {
    mtp_decision(config, hardware).is_required()
}

/// The result of inspecting the `--mtp` folder with the injected predicate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpInspection {
    pub decision: MtpDecision,
    pub component: Component,
    pub issues: Vec<Issue>,
}

/// Build the `mtp` component row (`doctor.py::_item` for a directory) using
/// Upstream's optionality rule and the supplied DFlash2 predicate.
pub fn inspect_mtp<P: Dflash2Predicate + ?Sized>(
    path: &Path,
    config: &Map<String, Value>,
    hardware: &P,
) -> MtpInspection {
    let decision = mtp_decision(config, hardware);
    let required = decision.is_required();
    let valid = fs::metadata(path)
        .map(|metadata| metadata.is_dir())
        .unwrap_or(false);
    let status = if valid {
        ComponentState::Ok
    } else if required {
        ComponentState::Missing
    } else {
        ComponentState::OptionalMissing
    };
    let component = Component {
        name: "mtp".to_string(),
        status,
        path: Some(path.to_string_lossy().into_owned()),
        kind: "directory".to_string(),
        required,
        reason: None,
    };
    let issues = if required && status == ComponentState::Missing {
        vec![Issue {
            code: "COMPONENT_MISSING".to_string(),
            severity: "error".to_string(),
            component: "mtp".to_string(),
            message: "required component unavailable".to_string(),
        }]
    } else {
        Vec::new()
    };
    MtpInspection {
        decision,
        component,
        issues,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::cell::Cell;
    use tempfile::TempDir;

    fn write_file(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, bytes).unwrap();
    }

    #[cfg(unix)]
    fn make_executable(path: &Path) {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(not(unix))]
    fn make_executable(_path: &Path) {}

    fn file_entry(path: &str, bytes: &[u8]) -> Value {
        json!({
            "path": path,
            "sha256": hex_digest(bytes),
            "bytes": bytes.len() as u64,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn write_package(
        folder: &Path,
        id: &str,
        shape: Option<&str>,
        version: &str,
        platform: &str,
        backend: &str,
        entrypoint: &str,
        files: &[(&str, &[u8])],
    ) -> PathBuf {
        fs::create_dir_all(folder).unwrap();
        for (path, bytes) in files {
            write_file(&folder.join(path), bytes);
        }
        make_executable(&folder.join(entrypoint));
        let archs: Vec<&str> = match backend {
            "cuda" => vec!["sm_86"],
            "hip" => vec!["gfx1100"],
            "metal" => vec!["apple-gpu"],
            "sycl" => vec!["test-arch"],
            _ => Vec::new(),
        };
        let entries: Vec<Value> = files
            .iter()
            .map(|(path, bytes)| file_entry(path, bytes))
            .collect();
        let mut manifest = json!({
            "schema_version": 2,
            "id": id,
            "name": id,
            "version": version,
            "platform": platform,
            "backend": backend,
            "build_id": "test-build",
            "entrypoint": entrypoint,
            "files": entries,
            "archs": archs,
            "min_driver": {},
            "signature": null,
        });
        if let Some(shape) = shape {
            manifest["shape"] = json!(shape);
        }
        write_file(
            &folder.join(COMPONENT_MANIFEST_FILE),
            serde_json::to_string_pretty(&manifest).unwrap().as_bytes(),
        );
        folder.to_path_buf()
    }

    fn read_manifest_value(folder: &Path) -> Value {
        serde_json::from_slice(&fs::read(folder.join(COMPONENT_MANIFEST_FILE)).unwrap()).unwrap()
    }

    fn write_manifest_value(folder: &Path, value: &Value) {
        write_file(
            &folder.join(COMPONENT_MANIFEST_FILE),
            serde_json::to_string_pretty(value).unwrap().as_bytes(),
        );
    }

    fn cuda_context(components: &Path) -> EngineResolutionContext {
        let mut context = EngineResolutionContext::new(components);
        context.platform = Some("linux-x86_64".to_string());
        context.backend = Some("cuda".to_string());
        context.runtime_version = Some("0.2.33".to_string());
        context.cuda_archs = vec!["sm_86".to_string()];
        context
    }

    #[test]
    fn component_references_parse_like_bitinf() {
        assert!(!is_engine_reference("component"));
        assert!(parse_engine_reference(concat!("/path/str", "ata")).is_none());

        let plain = parse_engine_reference(concat!("component:str", "ata-engine")).unwrap();
        assert_eq!(plain.component, crate::legacy_compat::ENGINE_ID);
        assert_eq!(plain.program, "");

        let program = parse_engine_reference(concat!(
            "component: str",
            "ata-q4-lite / str",
            "ata-q4-lite.EXE "
        ))
        .unwrap();
        assert_eq!(program.component, concat!("str", "ata-q4-lite"));
        assert_eq!(program.program, concat!("str", "ata-q4-lite"));

        let extra_slashes =
            parse_engine_reference(concat!("component:str", "ata-q4-lite/a/b")).unwrap();
        assert_eq!(extra_slashes.program, "a/b");
    }

    #[test]
    fn component_names_map_to_shapes_like_shape_engine() {
        assert_eq!(
            engine_component_target(crate::legacy_compat::ENGINE_ID),
            EngineComponentTarget::BitInfEngine
        );
        assert_eq!(
            engine_component_target(""),
            EngineComponentTarget::BitInfEngine
        );
        assert_eq!(
            engine_component_target(concat!("str", "ata-q4-lite")),
            EngineComponentTarget::Shape {
                shape: "q4_lite".to_string(),
                component_id: concat!("str", "ata-q4-lite").to_string(),
            }
        );
        assert_eq!(
            engine_component_target(crate::legacy_compat::INKLING_ID),
            EngineComponentTarget::Shape {
                shape: "inkling2".to_string(),
                component_id: crate::legacy_compat::INKLING_ID.to_string(),
            }
        );
        assert_eq!(
            engine_component_target(concat!("str", "ata-nonsense")),
            EngineComponentTarget::Shape {
                shape: "nonsense".to_string(),
                component_id: concat!("str", "ata-nonsense").to_string(),
            }
        );
        for reserved in [
            crate::legacy_compat::CONTROL_ID,
            crate::legacy_compat::VISION_ID,
            crate::legacy_compat::DSV41_ID,
            concat!("str", "ata-x"),
            concat!("str", "ata-123"),
        ] {
            assert_eq!(
                engine_component_target(reserved),
                EngineComponentTarget::Unknown {
                    component: reserved.to_string(),
                }
            );
        }
    }

    #[test]
    fn direct_engine_paths_are_returned_unchanged() {
        let temp = TempDir::new().unwrap();
        let context = cuda_context(temp.path());
        let config = json!({});
        let lookup = resolve_engine_reference(
            concat!("/some/str", "ata"),
            config.as_object().unwrap(),
            &context,
        );
        assert_eq!(
            lookup,
            EngineLookup::DirectPath(PathBuf::from(concat!("/some/str", "ata")))
        );
        assert!(lookup.issue().is_none());
    }

    #[test]
    fn resolves_main_engine_reference_to_package_entrypoint() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let folder = write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[
                (concat!("str", "ata"), b"#!/bin/sh\n"),
                ("libcudart.so", b"lib"),
            ],
        );
        let config = json!({"backend": "cuda"});
        let context = cuda_context(&components);
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &context,
        );
        match lookup {
            EngineLookup::Resolved(resolved) => {
                assert_eq!(resolved.exe, folder.join(concat!("str", "ata")));
                assert_eq!(resolved.package, folder);
                assert_eq!(resolved.version, "0.1.45");
                assert!(!resolved.pinned);
            }
            other => panic!("expected resolved engine, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[test]
    fn resolves_shape_program_siblings_and_reports_missing_programs() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let folder = write_package(
            &components
                .join("shapes")
                .join("q4_lite")
                .join("engine")
                .join("0.1.59-linux-x86_64-cuda"),
            concat!("str", "ata-q4-lite"),
            Some("q4_lite"),
            "0.1.59",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[
                (concat!("str", "ata"), concat!("str", "ata").as_bytes()),
                (concat!("str", "ata-q4-lite"), b"host"),
            ],
        );
        make_executable(&folder.join(concat!("str", "ata-q4-lite")));
        let config = json!({"backend": "cuda"});
        let cfg = config.as_object().unwrap();
        let context = cuda_context(&components);

        let plain =
            resolve_engine_reference(concat!("component:str", "ata-q4-lite"), cfg, &context);
        match plain {
            EngineLookup::Resolved(resolved) => {
                assert_eq!(resolved.exe, folder.join(concat!("str", "ata")));
            }
            other => panic!("expected plain shape engine, got {other:?}"),
        }

        let host = resolve_engine_reference(
            concat!("component:str", "ata-q4-lite/str", "ata-q4-lite.EXE"),
            cfg,
            &context,
        );
        match host {
            EngineLookup::Resolved(resolved) => {
                assert_eq!(resolved.exe, folder.join(concat!("str", "ata-q4-lite")));
            }
            other => panic!("expected named shape program, got {other:?}"),
        }

        let missing_program = resolve_engine_reference(
            concat!("component:str", "ata-q4-lite/no-such-program"),
            cfg,
            &context,
        );
        match missing_program {
            EngineLookup::Missing { reason, .. } => match reason {
                EngineMissingReason::ProgramMissing { version, program } => {
                    assert_eq!(version, "0.1.59");
                    assert_eq!(program, "no-such-program");
                }
                other => panic!("expected ProgramMissing, got {other:?}"),
            },
            other => panic!("expected missing program, got {other:?}"),
        }
    }

    #[test]
    fn unknown_components_invalid_programs_and_main_programs_are_typed() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let context = cuda_context(&components);
        let config = json!({"backend": "cuda"});
        let cfg = config.as_object().unwrap();
        let marker = marker_path(&components);

        let unknown =
            resolve_engine_reference(concat!("component:str", "ata-control"), cfg, &context);
        match unknown {
            EngineLookup::Missing {
                marker: path,
                reason: EngineMissingReason::UnknownComponent { component },
            } => {
                assert_eq!(component, crate::legacy_compat::CONTROL_ID);
                assert_eq!(path, marker);
            }
            other => panic!("expected unknown component, got {other:?}"),
        }

        let bad_program =
            resolve_engine_reference(concat!("component:str", "ata-q4-lite/a/b"), cfg, &context);
        match bad_program {
            EngineLookup::Missing {
                reason: EngineMissingReason::InvalidProgram { component, program },
                ..
            } => {
                assert_eq!(component, concat!("str", "ata-q4-lite"));
                assert_eq!(program, "a/b");
            }
            other => panic!("expected invalid program, got {other:?}"),
        }

        let main_program = resolve_engine_reference(
            concat!("component:str", "ata-engine/str", "ata-q4-lite"),
            cfg,
            &context,
        );
        match main_program {
            EngineLookup::Missing {
                reason: EngineMissingReason::MainEngineHasNoProgram { program },
                ..
            } => assert_eq!(program, concat!("str", "ata-q4-lite")),
            other => panic!("expected main-engine program refusal, got {other:?}"),
        }
    }

    #[test]
    fn no_package_returns_doctor_marker_and_component_issue() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        fs::create_dir_all(components.join("engine")).unwrap();
        let context = cuda_context(&components);
        let config = json!({"backend": "cuda"});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &context,
        );
        let marker = components.join("engine").join(NO_ENGINE_FOR_THIS_PC_MARKER);
        assert_eq!(
            lookup,
            EngineLookup::Missing {
                marker: marker.clone(),
                reason: EngineMissingReason::NoPackages,
            }
        );
        assert_eq!(lookup.path(), marker);
        let issue = lookup.issue().unwrap();
        assert_eq!(issue.code, "COMPONENT_MISSING");
        assert_eq!(issue.severity, "error");
        assert_eq!(issue.component, "engine");
        assert_eq!(
            issue.message,
            "the component folder holds no engine package"
        );
    }

    #[test]
    fn missing_platform_or_backend_is_undecidable_until_context_supplies_it() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), concat!("str", "ata").as_bytes())],
        );

        let mut context = cuda_context(&components);
        context.platform = None;
        let empty = json!({});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            empty.as_object().unwrap(),
            &context,
        );
        assert!(matches!(
            lookup,
            EngineLookup::Undecidable {
                reason: EngineUndecidableReason::MissingPlatform,
                ..
            }
        ));

        let mut context = cuda_context(&components);
        context.backend = None;
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            empty.as_object().unwrap(),
            &context,
        );
        assert!(matches!(
            lookup,
            EngineLookup::Undecidable {
                reason: EngineUndecidableReason::MissingBackend,
                ..
            }
        ));

        let config = json!({"backend": "cuda"});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &context,
        );
        assert!(matches!(lookup, EngineLookup::Resolved(_)));
    }

    #[test]
    fn backend_and_cuda_arch_filters_reject_the_package() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), concat!("str", "ata").as_bytes())],
        );

        let mut context = cuda_context(&components);
        context.backend = Some("hip".to_string());
        context.hip_archs = vec!["gfx1100".to_string()];
        let config = json!({});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &context,
        );
        match lookup {
            EngineLookup::Missing {
                reason: EngineMissingReason::NoUsablePackage { reasons },
                ..
            } => assert!(reasons
                .iter()
                .any(|reason| reason.contains("is a cuda engine, this PC needs hip"))),
            other => panic!("expected backend rejection, got {other:?}"),
        }

        let mut context = cuda_context(&components);
        context.cuda_archs = vec!["sm_80".to_string()];
        let config = json!({"backend": "cuda"});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &context,
        );
        match lookup {
            EngineLookup::Missing {
                reason: EngineMissingReason::NoUsablePackage { reasons },
                ..
            } => assert!(reasons
                .iter()
                .any(|reason| reason.contains("has code for sm_86"))),
            other => panic!("expected arch rejection, got {other:?}"),
        }
    }

    #[test]
    fn cuda_arch_cover_rules_match_bitinf() {
        let archs = |values: &[&str]| -> Vec<String> {
            values.iter().map(|value| value.to_string()).collect()
        };
        assert!(arch_covers(&archs(&["sm_86"]), &archs(&["sm_86"])));
        assert!(arch_covers(&archs(&["sm_86"]), &archs(&["sm_89"])));
        assert!(!arch_covers(&archs(&["sm_86"]), &archs(&["sm_80"])));
        assert!(!arch_covers(&archs(&["sm_86"]), &archs(&["sm_90"])));
        assert!(arch_covers(&archs(&["compute_89"]), &archs(&["sm_90"])));
        assert!(!arch_covers(&archs(&["compute_89"]), &archs(&["sm_86"])));
        assert!(arch_covers(&archs(&["sm_80"]), &[]));
    }

    #[test]
    fn quick_and_full_verification_check_different_files() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let folder = write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[
                (concat!("str", "ata"), b"#!/bin/sh\n"),
                ("lib.bin", b"0123456789"),
            ],
        );
        let package = read_component_package(&folder, BITINF_ENGINE_COMPONENT_ID).unwrap();

        fs::write(folder.join("lib.bin"), b"XXXXXXXXXX").unwrap();
        assert_eq!(
            verify_component_package(&package, PackageVerifyMode::Quick),
            Ok(())
        );
        let quick_resolution = cuda_context(&components);
        let config = json!({"backend": "cuda"});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &quick_resolution,
        );
        assert!(matches!(lookup, EngineLookup::Resolved(_)));

        let full_problem = verify_component_package(&package, PackageVerifyMode::Full).unwrap_err();
        match full_problem {
            IntegrityProblem::HashMismatch { path, .. } => assert_eq!(path, "lib.bin"),
            other => panic!("expected full hash mismatch, got {other:?}"),
        }
        let mut full_resolution = quick_resolution.clone();
        full_resolution.verification = PackageVerifyMode::Full;
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &full_resolution,
        );
        match lookup {
            EngineLookup::IntegrityFailure { message, .. } => {
                assert!(message.contains("lib.bin does not match its recorded SHA-256"));
            }
            other => panic!("expected full integrity failure, got {other:?}"),
        }

        fs::write(folder.join("lib.bin"), b"0123456789").unwrap();
        let entry_len = fs::read(folder.join(concat!("str", "ata"))).unwrap().len();
        fs::write(folder.join(concat!("str", "ata")), vec![b'X'; entry_len]).unwrap();
        let entry_problem =
            verify_component_package(&package, PackageVerifyMode::Quick).unwrap_err();
        match entry_problem {
            IntegrityProblem::HashMismatch { path, .. } => assert_eq!(path, concat!("str", "ata")),
            other => panic!("expected entrypoint hash mismatch, got {other:?}"),
        }
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &quick_resolution,
        );
        match lookup {
            EngineLookup::IntegrityFailure {
                path,
                folder: named,
                message,
            } => {
                assert_eq!(path, folder);
                assert_eq!(named, Some(folder.clone()));
                assert!(message.starts_with(
                    "The engine package failed its integrity check, so it was not started:"
                ));
                assert!(message.contains(concat!("str", "ata does not match its recorded SHA-256")));
            }
            other => panic!("expected entrypoint integrity failure, got {other:?}"),
        }
    }

    #[test]
    fn verification_rejects_missing_wrong_size_wrong_type_and_symlinks() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let folder = write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[
                (concat!("str", "ata"), concat!("str", "ata").as_bytes()),
                ("lib.bin", b"lib"),
            ],
        );
        let package = read_component_package(&folder, BITINF_ENGINE_COMPONENT_ID).unwrap();

        fs::remove_file(folder.join("lib.bin")).unwrap();
        assert_eq!(
            verify_component_package(&package, PackageVerifyMode::Quick),
            Err(IntegrityProblem::Missing {
                path: "lib.bin".to_string()
            })
        );

        fs::write(folder.join("lib.bin"), b"lib!").unwrap();
        assert_eq!(
            verify_component_package(&package, PackageVerifyMode::Quick),
            Err(IntegrityProblem::SizeMismatch {
                path: "lib.bin".to_string(),
                expected: 3,
                actual: 4,
            })
        );

        fs::remove_file(folder.join("lib.bin")).unwrap();
        fs::create_dir(folder.join("lib.bin")).unwrap();
        assert_eq!(
            verify_component_package(&package, PackageVerifyMode::Quick),
            Err(IntegrityProblem::NotRegular {
                path: "lib.bin".to_string()
            })
        );

        #[cfg(unix)]
        {
            fs::remove_dir(folder.join("lib.bin")).unwrap();
            let outside = temp.path().join("outside.bin");
            fs::write(&outside, b"lib").unwrap();
            std::os::unix::fs::symlink(&outside, folder.join("lib.bin")).unwrap();
            assert_eq!(
                verify_component_package(&package, PackageVerifyMode::Quick),
                Err(IntegrityProblem::NotRegular {
                    path: "lib.bin".to_string()
                })
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_executable_entrypoint_is_an_integrity_failure() {
        use std::os::unix::fs::PermissionsExt;
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let folder = write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), concat!("str", "ata").as_bytes())],
        );
        fs::set_permissions(
            folder.join(concat!("str", "ata")),
            fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        let package = read_component_package(&folder, BITINF_ENGINE_COMPONENT_ID).unwrap();
        assert_eq!(
            verify_component_package(&package, PackageVerifyMode::Quick),
            Err(IntegrityProblem::EntrypointNotExecutable {
                path: concat!("str", "ata").to_string()
            })
        );
        let context = cuda_context(&components);
        let config = json!({"backend": "cuda"});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &context,
        );
        match lookup {
            EngineLookup::IntegrityFailure {
                path,
                folder: named,
                message,
            } => {
                assert_eq!(path, folder);
                assert_eq!(named, Some(folder));
                assert!(message.contains(concat!("str", "ata is not executable")));
            }
            other => panic!("expected executable-bit integrity failure, got {other:?}"),
        }
    }

    #[test]
    fn manifest_parser_rejects_inconsistent_or_unsafe_metadata() {
        let temp = TempDir::new().unwrap();
        let folder = write_package(
            &temp.path().join("0.1.45-linux-x86_64-cuda"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), concat!("str", "ata").as_bytes())],
        );
        let base = read_manifest_value(&folder);
        assert!(read_component_package(&folder, BITINF_ENGINE_COMPONENT_ID).is_ok());

        let mut schema = base.clone();
        schema["schema_version"] = json!(3);
        check_manifest_problem(
            &folder,
            &schema,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::UnsupportedSchema,
        );

        let mut identity = base.clone();
        identity["id"] = json!(concat!("str", "ata-other"));
        check_manifest_problem(
            &folder,
            &identity,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Identity,
        );

        let mut shape = base.clone();
        shape["shape"] = json!("q4_lite");
        check_manifest_problem(
            &folder,
            &shape,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Shape,
        );

        let mut backend = base.clone();
        backend["backend"] = json!("vulkan");
        check_manifest_problem(
            &folder,
            &backend,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Backend,
        );

        let mut escaping = base.clone();
        escaping["files"].as_array_mut().unwrap().push(json!({
            "path": "../outside.bin",
            "sha256": "0".repeat(64),
            "bytes": 1,
        }));
        check_manifest_problem(
            &folder,
            &escaping,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::FilePath,
        );

        let mut absolute = base.clone();
        absolute["files"][0]["path"] = json!("/etc/passwd");
        check_manifest_problem(
            &folder,
            &absolute,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::FilePath,
        );

        let mut duplicate = base.clone();
        duplicate["files"]
            .as_array_mut()
            .unwrap()
            .push(base["files"][0].clone());
        check_manifest_problem(
            &folder,
            &duplicate,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Files,
        );

        let mut entrypoint = base.clone();
        entrypoint["entrypoint"] = json!("other");
        check_manifest_problem(
            &folder,
            &entrypoint,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Entrypoint,
        );

        let mut digest = base.clone();
        digest["files"][0]["sha256"] = json!("not-a-digest");
        check_manifest_problem(
            &folder,
            &digest,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Digest,
        );

        let mut size = base.clone();
        size["files"][0]["bytes"] = json!(true);
        check_manifest_problem(
            &folder,
            &size,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Size,
        );

        let mut archs = base.clone();
        archs["archs"] = json!([]);
        check_manifest_problem(
            &folder,
            &archs,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Archs,
        );

        let mut driver = base.clone();
        driver["min_driver"] = json!({"nvidia": 580});
        check_manifest_problem(
            &folder,
            &driver,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Driver,
        );

        let mut signature = base.clone();
        signature["signature"] = json!({"alg": "ed25519"});
        check_manifest_problem(
            &folder,
            &signature,
            BITINF_ENGINE_COMPONENT_ID,
            ManifestProblemKind::Signature,
        );
    }

    fn check_manifest_problem(
        folder: &Path,
        value: &Value,
        expected_id: &str,
        kind: ManifestProblemKind,
    ) {
        write_manifest_value(folder, value);
        let problem = read_component_package(folder, expected_id).unwrap_err();
        assert_eq!(problem.kind, kind, "unexpected problem: {problem}");
    }

    #[test]
    fn schema_one_manifest_accepts_bom_and_cuda_archs_alias() {
        let temp = TempDir::new().unwrap();
        let folder = temp.path().join("0.1.45-linux-x86_64-cuda");
        fs::create_dir_all(&folder).unwrap();
        write_file(
            &folder.join(concat!("str", "ata")),
            concat!("str", "ata").as_bytes(),
        );
        let manifest = json!({
            "schema_version": 1,
            "id": crate::legacy_compat::ENGINE_ID,
            "version": "0.1.45",
            "platform": "linux-x86_64",
            "backend": "cuda",
            "entrypoint": concat!("str", "ata"),
            "files": [file_entry(concat!("str", "ata"), concat!("str", "ata").as_bytes())],
            "cuda_archs": ["sm_86"],
        });
        let mut bytes = vec![0xef, 0xbb, 0xbf];
        bytes.extend_from_slice(serde_json::to_string(&manifest).unwrap().as_bytes());
        write_file(&folder.join(COMPONENT_MANIFEST_FILE), &bytes);

        let package = read_component_package(&folder, BITINF_ENGINE_COMPONENT_ID).unwrap();
        assert_eq!(package.schema_version, 1);
        assert_eq!(package.archs, vec!["sm_86".to_string()]);
        assert_eq!(package.build_id, "");
        assert!(!package.has_signature);
    }

    #[test]
    fn signed_compatible_packages_are_undecidable_offline() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let folder = write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), concat!("str", "ata").as_bytes())],
        );
        let mut manifest = read_manifest_value(&folder);
        manifest["signature"] = json!({
            "alg": "ed25519",
            "key_id": "test-key",
            "value": "AAAA",
        });
        write_manifest_value(&folder, &manifest);

        let context = cuda_context(&components);
        let config = json!({"backend": "cuda"});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &context,
        );
        match lookup {
            EngineLookup::Undecidable {
                reason: EngineUndecidableReason::SignedPackage { package },
                ..
            } => assert_eq!(package, folder),
            other => panic!("expected signed-package undecidable, got {other:?}"),
        }
    }

    #[test]
    fn pin_selects_older_package_and_local_build_needs_a_pin() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let old_name = "0.1.45-linux-x86_64-cuda";
        let new_name = "0.1.46-linux-x86_64-cuda";
        let old = write_package(
            &components.join("engine").join(old_name),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), b"old")],
        );
        let new = write_package(
            &components.join("engine").join(new_name),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.46",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), b"new")],
        );
        write_file(
            &components.join(".updates/state.json"),
            format!("{{\"engine\":{{\"pinned\":\"{old_name}\"}}}}").as_bytes(),
        );
        let context = cuda_context(&components);
        let config = json!({"backend": "cuda"});
        let cfg = config.as_object().unwrap();

        let pinned =
            resolve_engine_reference(concat!("component:str", "ata-engine"), cfg, &context);
        match pinned {
            EngineLookup::Resolved(resolved) => {
                assert_eq!(resolved.exe, old.join(concat!("str", "ata")));
                assert_eq!(resolved.version, "0.1.45");
                assert!(resolved.pinned);
            }
            other => panic!("expected pinned old engine, got {other:?}"),
        }

        write_file(
            &components.join(".updates/state.json"),
            b"{\"engine\":{\"pinned\":\"gone\"}}",
        );
        let newest =
            resolve_engine_reference(concat!("component:str", "ata-engine"), cfg, &context);
        match newest {
            EngineLookup::Resolved(resolved) => {
                assert_eq!(resolved.exe, new.join(concat!("str", "ata")));
                assert_eq!(resolved.version, "0.1.46");
                assert!(!resolved.pinned);
            }
            other => panic!("expected newest engine, got {other:?}"),
        }

        let local_components = temp.path().join("local-components");
        let local_name = "0.1.47-linux-x86_64-cuda";
        let local = write_package(
            &local_components.join("engine").join(local_name),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.47",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), b"local")],
        );
        let mut manifest = read_manifest_value(&local);
        manifest["local"] = json!(true);
        write_manifest_value(&local, &manifest);
        let local_context = cuda_context(&local_components);
        let lookup =
            resolve_engine_reference(concat!("component:str", "ata-engine"), cfg, &local_context);
        assert!(matches!(
            lookup,
            EngineLookup::Missing {
                reason: EngineMissingReason::LocalBuildNotChosen,
                ..
            }
        ));
        write_file(
            &local_components.join(".updates/state.json"),
            format!("{{\"engine\":{{\"pinned\":\"{local_name}\"}}}}").as_bytes(),
        );
        let pinned_local =
            resolve_engine_reference(concat!("component:str", "ata-engine"), cfg, &local_context);
        match pinned_local {
            EngineLookup::Resolved(resolved) => {
                assert_eq!(resolved.exe, local.join(concat!("str", "ata")));
                assert!(resolved.pinned);
            }
            other => panic!("expected pinned local engine, got {other:?}"),
        }
    }

    #[test]
    fn equal_newest_versions_remain_undecidable() {
        let temp = TempDir::new().unwrap();
        let components = temp.path().join("components");
        let first = write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda-a"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), b"one")],
        );
        let second = write_package(
            &components.join("engine").join("0.1.45-linux-x86_64-cuda-b"),
            BITINF_ENGINE_COMPONENT_ID,
            None,
            "0.1.45",
            "linux-x86_64",
            "cuda",
            concat!("str", "ata"),
            &[(concat!("str", "ata"), b"two")],
        );
        let context = cuda_context(&components);
        let config = json!({"backend": "cuda"});
        let lookup = resolve_engine_reference(
            concat!("component:str", "ata-engine"),
            config.as_object().unwrap(),
            &context,
        );
        match lookup {
            EngineLookup::Undecidable {
                reason: EngineUndecidableReason::AmbiguousSameVersion { packages },
                ..
            } => {
                assert_eq!(packages.len(), 2);
                assert!(packages.contains(&first));
                assert!(packages.contains(&second));
            }
            other => panic!("expected same-version undecidable, got {other:?}"),
        }
    }

    #[test]
    fn mtp_optionality_uses_injected_dflash2_predicate() {
        let off = json!({"drafting": " OFF "});
        let off_cfg = off.as_object().unwrap();
        let called = Cell::new(false);
        let probe = |config: &Map<String, Value>| {
            called.set(true);
            config.get("drafting").and_then(Value::as_str) == Some("dflash2")
        };
        assert_eq!(
            mtp_decision(off_cfg, &probe),
            MtpDecision::Optional {
                reason: MtpOptionalReason::DraftingOff
            }
        );
        assert!(!called.get(), "explicit off must not need hardware");
        assert!(!mtp_required(off_cfg, &probe));

        let dflash = json!({"drafting": "dflash2"});
        let dflash_cfg = dflash.as_object().unwrap();
        assert_eq!(
            mtp_decision(dflash_cfg, &probe),
            MtpDecision::Optional {
                reason: MtpOptionalReason::Dflash2
            }
        );
        assert!(!mtp_required(dflash_cfg, &probe));

        let auto = json!({});
        let auto_cfg = auto.as_object().unwrap();
        assert_eq!(mtp_decision(auto_cfg, &probe), MtpDecision::Required);
        assert!(mtp_required(auto_cfg, &probe));

        let hand_disabled = json!({"mtp": false, "drafting": "dflash2"});
        let hand_cfg = hand_disabled.as_object().unwrap();
        let called = Cell::new(false);
        let always = |_: &Map<String, Value>| {
            called.set(true);
            true
        };
        assert_eq!(mtp_decision(hand_cfg, &always), MtpDecision::Required);
        assert!(
            !called.get(),
            "mtp: false must keep the MTP required without consulting the predicate"
        );
    }

    #[test]
    fn mtp_inspection_reports_optional_missing_and_required_missing() {
        let temp = TempDir::new().unwrap();
        let missing = temp.path().join("missing-mtp");
        let never = |_: &Map<String, Value>| false;
        let always = |_: &Map<String, Value>| true;

        let off = json!({"drafting": "off"});
        let inspection = inspect_mtp(&missing, off.as_object().unwrap(), &never);
        assert_eq!(
            inspection.decision,
            MtpDecision::Optional {
                reason: MtpOptionalReason::DraftingOff
            }
        );
        assert_eq!(inspection.component.status, ComponentState::OptionalMissing);
        assert!(!inspection.component.required);
        assert!(inspection.issues.is_empty());

        let auto = json!({});
        let dflash = inspect_mtp(&missing, auto.as_object().unwrap(), &always);
        assert_eq!(
            dflash.decision,
            MtpDecision::Optional {
                reason: MtpOptionalReason::Dflash2
            }
        );
        assert_eq!(dflash.component.status, ComponentState::OptionalMissing);
        assert!(dflash.issues.is_empty());

        let required = inspect_mtp(&missing, auto.as_object().unwrap(), &never);
        assert_eq!(required.decision, MtpDecision::Required);
        assert_eq!(required.component.status, ComponentState::Missing);
        assert!(required.component.required);
        assert_eq!(required.issues.len(), 1);
        assert_eq!(required.issues[0].code, "COMPONENT_MISSING");
        assert_eq!(required.issues[0].component, "mtp");
        assert_eq!(required.issues[0].message, "required component unavailable");

        let present = temp.path().join("mtp");
        fs::create_dir_all(&present).unwrap();
        let ok = inspect_mtp(&present, auto.as_object().unwrap(), &never);
        assert_eq!(ok.component.status, ComponentState::Ok);
        assert!(ok.component.required);
        assert!(ok.issues.is_empty());
    }

    #[test]
    fn integrity_verdict_constant_matches_doctor() {
        assert_eq!(
            RUN_CONFIG_INTEGRITY_UNVERIFIED,
            "unverified_no_manifest_hashes"
        );
    }
}
