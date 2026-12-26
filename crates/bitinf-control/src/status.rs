//! Pure status/hardware parsing and formatting.
//!
//! This slice ports the data-bearing parts of Upstream's `terminal/control/doctor.py`
//! (`doctor --output json`, `doctor` human rows, the `nvidia-smi --query-gpu=... --format=csv`
//! card rows) and `terminal/serve/telemetry.py` / `server.py` shapes (`/v1/status`, `/metrics`,
//! and the normalized telemetry snapshot consumed by `upstream status`).
//!
//! Nothing here probes the host: every parser takes fixture text or a response body and returns
//! normalized, serializable structs. Missing values stay `None`; they are never invented.
//!
//! GPU memory is normalized to MiB (integer, rounded from bytes) and RAM is normalized to bytes.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Schema version emitted by this module and accepted by its document parsers.
pub const STATUS_SCHEMA_VERSION: u32 = 1;
/// Reference limit for card lists (`doctor.py` refuses more than 64 cards).
pub const MAX_CARDS: usize = 64;
const MAX_COMPONENTS: usize = 256;
const MAX_ISSUES: usize = 256;
const MAX_NAME_CHARS: usize = 128;
const MAX_DETAIL_CHARS: usize = 512;
const MIB: f64 = 1_048_576.0;
const GIB: f64 = 1_073_741_824.0;
const U64_LIMIT_F64: f64 = 18_446_744_073_709_551_616.0;

/// Error returned when fixture text is not a recognizable status/hardware document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatusParseError {
    /// The input was not valid JSON.
    Json(String),
    /// A recognized field (or the document itself) had an invalid shape.
    Invalid(&'static str),
}

impl fmt::Display for StatusParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StatusParseError::Json(message) => write!(f, "invalid status JSON: {message}"),
            StatusParseError::Invalid(field) => write!(f, "invalid or unsupported {field}"),
        }
    }
}

impl std::error::Error for StatusParseError {}

fn default_schema_version() -> u32 {
    STATUS_SCHEMA_VERSION
}

fn unknown_backend() -> String {
    "unknown".to_string()
}

/// Normalize a backend name to Upstream's identifiers: `cuda`, `cuda_or_cpu_unverified`, `cpu`,
/// `hip`, `sycl`, `metal`. Common vendor spellings map to their backend; anything else is
/// trimmed, lowercased and bounded to 32 characters. Empty/unknown input becomes `unknown`.
pub fn normalize_backend(raw: &str) -> String {
    let lowered = raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' ', '/'], "_");
    let mapped: &str = match lowered.as_str() {
        "" | "unknown" | "?" | "n/a" | "none" => return unknown_backend(),
        "nvidia" | "cuda" | "cuda_gpu" => "cuda",
        "rocm" | "hip" | "amd" => "hip",
        "intel" | "oneapi" | "sycl" | "xpu" => "sycl",
        "apple" | "metal" | "mps" | "macos" | "darwin" => "metal",
        "cuda_or_cpu_unverified" => "cuda_or_cpu_unverified",
        "cpu" => "cpu",
        other => return clean_string(other, 32).unwrap_or_else(unknown_backend),
    };
    mapped.to_string()
}

/// Replace control characters with spaces, trim, cap the length, and reject the empty result.
fn clean_string(value: &str, limit: usize) -> Option<String> {
    if limit == 0 {
        return None;
    }
    let cleaned: String = value
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(limit)
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn is_printable(value: &str) -> bool {
    value.chars().all(|c| !c.is_control())
}

fn value_string(value: &Value, limit: usize) -> Option<String> {
    value.as_str().and_then(|s| clean_string(s, limit))
}

fn value_f64(value: &Value) -> Option<f64> {
    let number = value.as_f64()?;
    number.is_finite().then_some(number)
}

fn value_u64(value: &Value) -> Option<u64> {
    if let Some(number) = value.as_u64() {
        return Some(number);
    }
    let number = value_f64(value)?;
    if !(0.0..U64_LIMIT_F64).contains(&number) {
        return None;
    }
    Some(number.round() as u64)
}

fn value_u32(value: &Value) -> Option<u32> {
    u32::try_from(value_u64(value)?).ok()
}

fn parse_json_object(text: &str) -> Result<Map<String, Value>, StatusParseError> {
    let value: Value =
        serde_json::from_str(text).map_err(|e| StatusParseError::Json(e.to_string()))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err(StatusParseError::Invalid("JSON object")),
    }
}

fn check_schema(value: Option<&Value>) -> Result<u32, StatusParseError> {
    match value {
        None | Some(Value::Null) => Ok(STATUS_SCHEMA_VERSION),
        Some(value) => match value_u64(value) {
            Some(1) => Ok(STATUS_SCHEMA_VERSION),
            _ => Err(StatusParseError::Invalid("schema_version")),
        },
    }
}

fn bytes_to_mib(bytes: u64) -> u64 {
    (bytes as f64 / MIB).round() as u64
}

fn gib_to_bytes(gib: f64) -> Option<u64> {
    if !gib.is_finite() || gib < 0.0 {
        return None;
    }
    let bytes = (gib * GIB).round();
    if !(0.0..U64_LIMIT_F64).contains(&bytes) {
        return None;
    }
    Some(bytes as u64)
}

/// One normalized GPU entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuEntry {
    /// Device index as reported by the source (0..=1023).
    pub index: u32,
    /// Card name, sanitized to at most 128 characters.
    pub name: String,
    /// Total VRAM in MiB; `None` for unified memory or when the source omitted it.
    pub vram_mib: Option<u64>,
    /// Normalized backend (`cuda`, `hip`, `sycl`, `metal`, `cpu`, or `unknown`).
    #[serde(default = "unknown_backend")]
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub util_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub power_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uuid: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
}

impl Default for GpuEntry {
    fn default() -> Self {
        Self {
            index: 0,
            name: String::new(),
            vram_mib: None,
            backend: unknown_backend(),
            used_mib: None,
            util_pct: None,
            temp_c: None,
            power_w: None,
            uuid: None,
            driver_version: None,
        }
    }
}

/// CPU facts carried by `hardware_static` / `telemetry.py`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CpuInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cores: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sockets: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numa_nodes: Option<u32>,
}

/// RAM usage, canonicalized to bytes.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemoryInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<u64>,
}

/// Normalized hardware facts shared by every status source.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Hardware {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default)]
    pub gpus: Vec<GpuEntry>,
    #[serde(default)]
    pub cpu: CpuInfo,
    #[serde(default)]
    pub ram: MemoryInfo,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_note: Option<String>,
}

impl Hardware {
    /// Fill missing fields from another source, keeping already-known values. GPUs are merged by
    /// device index (backend/VRAM/UUID/driver and then live readings are filled when missing) and
    /// sorted by index so the result is deterministic.
    pub fn merge_from(&mut self, other: &Hardware) {
        if self.backend.is_none() {
            self.backend = other.backend.clone();
        }
        if self.gpu_note.is_none() {
            self.gpu_note = other.gpu_note.clone();
        }
        for incoming in &other.gpus {
            if let Some(existing) = self.gpus.iter_mut().find(|gpu| gpu.index == incoming.index) {
                if existing.backend == "unknown" && incoming.backend != "unknown" {
                    existing.backend = incoming.backend.clone();
                }
                if existing.vram_mib.is_none() {
                    existing.vram_mib = incoming.vram_mib;
                }
                if existing.used_mib.is_none() {
                    existing.used_mib = incoming.used_mib;
                }
                if existing.util_pct.is_none() {
                    existing.util_pct = incoming.util_pct;
                }
                if existing.temp_c.is_none() {
                    existing.temp_c = incoming.temp_c;
                }
                if existing.power_w.is_none() {
                    existing.power_w = incoming.power_w;
                }
                if existing.uuid.is_none() {
                    existing.uuid = incoming.uuid.clone();
                }
                if existing.driver_version.is_none() {
                    existing.driver_version = incoming.driver_version.clone();
                }
            } else {
                self.gpus.push(incoming.clone());
            }
        }
        self.gpus.sort_by_key(|gpu| gpu.index);

        if self.cpu.name.is_none() {
            self.cpu.name = other.cpu.name.clone();
        }
        if self.cpu.cores.is_none() {
            self.cpu.cores = other.cpu.cores;
        }
        if self.cpu.threads.is_none() {
            self.cpu.threads = other.cpu.threads;
        }
        if self.cpu.sockets.is_none() {
            self.cpu.sockets = other.cpu.sockets;
        }
        if self.cpu.numa_nodes.is_none() {
            self.cpu.numa_nodes = other.cpu.numa_nodes;
        }
        if self.ram.used_bytes.is_none() {
            self.ram.used_bytes = other.ram.used_bytes;
        }
        if self.ram.total_bytes.is_none() {
            self.ram.total_bytes = other.ram.total_bytes;
        }
    }
}

/// Readiness booleans. `None` means the source did not answer that question.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Readiness {
    /// Overall `ok` from a doctor report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ok: Option<bool>,
    /// Model loaded according to `/v1/status` or a telemetry snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_loaded: Option<bool>,
    /// Engine component is `ok` according to a doctor report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_ready: Option<bool>,
    /// Live GPU probe passed (or no GPU was required and the probe reported `not_applicable`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_ready: Option<bool>,
    /// Vision reader is available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_ready: Option<bool>,
}

impl Readiness {
    /// Fill missing booleans from another source; known answers are never overwritten.
    pub fn fill_from(&mut self, other: &Readiness) {
        if self.ok.is_none() {
            self.ok = other.ok;
        }
        if self.model_loaded.is_none() {
            self.model_loaded = other.model_loaded;
        }
        if self.engine_ready.is_none() {
            self.engine_ready = other.engine_ready;
        }
        if self.gpu_ready.is_none() {
            self.gpu_ready = other.gpu_ready;
        }
        if self.vision_ready.is_none() {
            self.vision_ready = other.vision_ready;
        }
    }
}

/// Machine-readable normalized status: identity, readiness, and hardware.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MachineStatus {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uptime_s: Option<u64>,
    #[serde(default)]
    pub hardware: Hardware,
    #[serde(default)]
    pub readiness: Readiness,
}

impl Default for MachineStatus {
    fn default() -> Self {
        Self {
            schema_version: STATUS_SCHEMA_VERSION,
            service: None,
            model: None,
            engine: None,
            uptime_s: None,
            hardware: Hardware::default(),
            readiness: Readiness::default(),
        }
    }
}

impl MachineStatus {
    /// Fill missing identity, hardware and readiness fields from another source.
    pub fn merge_from(&mut self, other: &MachineStatus) {
        if self.service.is_none() {
            self.service = other.service.clone();
        }
        if self.model.is_none() {
            self.model = other.model.clone();
        }
        if self.engine.is_none() {
            self.engine = other.engine.clone();
        }
        if self.uptime_s.is_none() {
            self.uptime_s = other.uptime_s;
        }
        self.hardware.merge_from(&other.hardware);
        self.readiness.fill_from(&other.readiness);
    }

    pub fn to_json(&self) -> Result<String, StatusParseError> {
        serde_json::to_string(self).map_err(|e| StatusParseError::Json(e.to_string()))
    }

    pub fn to_json_pretty(&self) -> Result<String, StatusParseError> {
        serde_json::to_string_pretty(self).map_err(|e| StatusParseError::Json(e.to_string()))
    }
}

/// A component row from `doctor.py`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DoctorComponent {
    pub name: String,
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// An issue row from `doctor.py`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DoctorIssue {
    pub code: String,
    pub severity: String,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<String>,
}

/// The `live_gpu_probe` object of a doctor report.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LiveGpuProbe {
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_indices: Option<Vec<u32>>,
    #[serde(default)]
    pub cards: Vec<GpuEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// Parsed `upstream doctor` report (JSON or human rendering).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoctorReport {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default)]
    pub components: Vec<DoctorComponent>,
    #[serde(default)]
    pub issues: Vec<DoctorIssue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_gpu_probe: Option<LiveGpuProbe>,
}

impl Default for DoctorReport {
    fn default() -> Self {
        Self {
            schema_version: STATUS_SCHEMA_VERSION,
            ok: false,
            profile: None,
            backend: None,
            components: Vec::new(),
            issues: Vec::new(),
            live_gpu_probe: None,
        }
    }
}

impl DoctorReport {
    /// Derive readiness booleans from doctor facts, mirroring the doctor rules:
    /// `ok` is the report verdict, the engine component is ready when its status is `ok`, and a
    /// live GPU probe is ready only for `ok`/`selection_unverified` (`not_applicable` leaves it
    /// unanswered; missing/unavailable/unverified/invalid selection are failures).
    pub fn readiness(&self) -> Readiness {
        let engine_ready = self
            .components
            .iter()
            .find(|component| component.name == "engine")
            .map(|component| component.status == "ok");
        let gpu_ready =
            self.live_gpu_probe
                .as_ref()
                .and_then(|probe| match probe.status.as_str() {
                    "ok" | "selection_unverified" => Some(true),
                    "not_applicable" => None,
                    "missing_selected" | "unavailable" | "unverified" | "invalid_selection" => {
                        Some(false)
                    }
                    _ => None,
                });
        Readiness {
            ok: Some(self.ok),
            model_loaded: None,
            engine_ready,
            gpu_ready,
            vision_ready: None,
        }
    }

    /// Hardware known to doctor: the backend and the live probe's card inventory.
    pub fn hardware(&self) -> Hardware {
        Hardware {
            backend: self.backend.clone(),
            gpus: self
                .live_gpu_probe
                .as_ref()
                .map(|probe| probe.cards.clone())
                .unwrap_or_default(),
            ..Hardware::default()
        }
    }

    pub fn to_json(&self) -> Result<String, StatusParseError> {
        serde_json::to_string(self).map_err(|e| StatusParseError::Json(e.to_string()))
    }

    pub fn to_json_pretty(&self) -> Result<String, StatusParseError> {
        serde_json::to_string_pretty(self).map_err(|e| StatusParseError::Json(e.to_string()))
    }
}

impl From<DoctorReport> for MachineStatus {
    fn from(report: DoctorReport) -> Self {
        MachineStatus {
            hardware: report.hardware(),
            readiness: report.readiness(),
            ..MachineStatus::default()
        }
    }
}

/// A recognized status document, tagged by source shape.
#[derive(Debug, Clone, PartialEq)]
pub enum StatusDocument {
    Doctor(DoctorReport),
    V1Status(MachineStatus),
    Metrics(MachineStatus),
    Snapshot(MachineStatus),
}

impl StatusDocument {
    /// Lossy-but-useful conversion to the common normalized status shape.
    pub fn machine_status(self) -> MachineStatus {
        match self {
            StatusDocument::Doctor(report) => report.into(),
            StatusDocument::V1Status(status)
            | StatusDocument::Metrics(status)
            | StatusDocument::Snapshot(status) => status,
        }
    }
}

fn parse_doctor_component(value: &Value) -> Option<DoctorComponent> {
    let map = value.as_object()?;
    Some(DoctorComponent {
        name: map
            .get("name")
            .and_then(|v| value_string(v, MAX_NAME_CHARS))?,
        status: map.get("status").and_then(|v| value_string(v, 64))?,
        kind: map.get("kind").and_then(|v| value_string(v, 64)),
        path: map
            .get("path")
            .and_then(|v| value_string(v, MAX_DETAIL_CHARS)),
        required: map.get("required").and_then(Value::as_bool),
        version: map.get("version").and_then(|v| value_string(v, 64)),
        reason: map
            .get("reason")
            .and_then(|v| value_string(v, MAX_DETAIL_CHARS)),
    })
}

fn parse_doctor_issue(value: &Value) -> Option<DoctorIssue> {
    let map = value.as_object()?;
    Some(DoctorIssue {
        code: map.get("code").and_then(|v| value_string(v, 128))?,
        severity: map.get("severity").and_then(|v| value_string(v, 32))?,
        message: map
            .get("message")
            .and_then(|v| value_string(v, MAX_DETAIL_CHARS))?,
        component: map
            .get("component")
            .and_then(|v| value_string(v, MAX_NAME_CHARS)),
    })
}

fn parse_doctor_card(value: &Value, backend: &str) -> Option<GpuEntry> {
    let map = value.as_object()?;
    let name = map
        .get("name")
        .and_then(|v| value_string(v, MAX_NAME_CHARS))?;
    let index = map.get("index").and_then(value_u32).unwrap_or(0);
    if index > 1023 {
        return None;
    }
    let vram_mib = map
        .get("memory_mib")
        .and_then(value_u64)
        .filter(|mib| *mib > 0);
    Some(GpuEntry {
        index,
        name,
        vram_mib,
        backend: normalize_backend(backend),
        uuid: map.get("uuid").and_then(|v| value_string(v, 128)),
        driver_version: map.get("driver_version").and_then(|v| value_string(v, 64)),
        ..GpuEntry::default()
    })
}

fn parse_live_gpu_probe(value: &Value, backend: &str) -> Option<LiveGpuProbe> {
    let map = value.as_object()?;
    let status = map.get("status").and_then(|v| value_string(v, 64))?;
    let selected_indices = map
        .get("selected_indices")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .take(MAX_CARDS)
                .filter_map(value_u32)
                .filter(|index| *index <= 1023)
                .collect::<Vec<u32>>()
        });
    let cards = map
        .get("cards")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .take(MAX_CARDS)
                .filter_map(|card| parse_doctor_card(card, backend))
                .collect::<Vec<GpuEntry>>()
        })
        .unwrap_or_default();
    Some(LiveGpuProbe {
        status,
        selected_indices,
        cards,
        reason: map
            .get("reason")
            .and_then(|v| value_string(v, MAX_DETAIL_CHARS)),
        scope: map
            .get("scope")
            .and_then(|v| value_string(v, MAX_DETAIL_CHARS)),
    })
}

/// Parse `upstream doctor --output json` (the `{"schema_version", "ok", "report"}` envelope) or a
/// raw report object. Unknown fields are ignored; malformed rows are skipped.
pub fn parse_doctor_json(text: &str) -> Result<DoctorReport, StatusParseError> {
    let root = parse_json_object(text)?;
    let report_map = match root.get("report") {
        Some(Value::Object(map)) => map,
        Some(Value::Null) | None => &root,
        Some(_) => return Err(StatusParseError::Invalid("report")),
    };
    let schema = check_schema(
        report_map
            .get("schema_version")
            .or_else(|| root.get("schema_version")),
    )?;
    let mut report = DoctorReport {
        schema_version: schema,
        ok: report_map
            .get("ok")
            .and_then(Value::as_bool)
            .or_else(|| root.get("ok").and_then(Value::as_bool))
            .unwrap_or(false),
        profile: report_map
            .get("profile")
            .and_then(|v| value_string(v, MAX_NAME_CHARS)),
        backend: report_map
            .get("backend")
            .and_then(|v| value_string(v, 32))
            .map(|backend| normalize_backend(&backend)),
        ..DoctorReport::default()
    };
    let card_backend = report.backend.clone().unwrap_or_else(unknown_backend);
    report.components = report_map
        .get("components")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .take(MAX_COMPONENTS)
                .filter_map(parse_doctor_component)
                .collect()
        })
        .unwrap_or_default();
    report.issues = report_map
        .get("issues")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .take(MAX_ISSUES)
                .filter_map(parse_doctor_issue)
                .collect()
        })
        .unwrap_or_default();
    report.live_gpu_probe = report_map
        .get("live_gpu_probe")
        .and_then(|probe| parse_live_gpu_probe(probe, &card_backend));
    Ok(report)
}

fn looks_like_path(detail: &str) -> bool {
    if detail.starts_with('/') || detail.starts_with("~/") || detail.starts_with("\\\\") {
        return true;
    }
    let bytes = detail.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'/' | b'\\')
}

fn parse_component_line(line: &str) -> Option<DoctorComponent> {
    const STATUSES: [&str; 6] = [
        "ok",
        "missing",
        "optional_missing",
        "invalid",
        "unverified",
        "unknown",
    ];
    let (status, rest) = line.split_once("  ")?;
    let status = status.trim();
    if !STATUSES.contains(&status) {
        return None;
    }
    let rest = rest.trim_start();
    let (name, detail) = match rest.split_once("  ") {
        Some((name, detail)) => (name.trim(), detail.trim()),
        None => (rest.trim(), ""),
    };
    if name.is_empty() || name.chars().any(char::is_whitespace) {
        return None;
    }
    let mut component = DoctorComponent {
        name: clean_string(name, MAX_NAME_CHARS)?,
        status: status.to_string(),
        ..DoctorComponent::default()
    };
    if let Some(version) = detail.strip_prefix("version ") {
        component.version = clean_string(version, 64);
    } else if !detail.is_empty() && looks_like_path(detail) {
        component.path = clean_string(detail, MAX_DETAIL_CHARS);
    } else if !detail.is_empty() {
        component.reason = clean_string(detail, MAX_DETAIL_CHARS);
    }
    Some(component)
}

fn parse_doctor_issue_line(line: &str) -> Option<DoctorIssue> {
    let (severity, rest) = ["error", "warning", "info"].iter().find_map(|severity| {
        line.strip_prefix(severity)
            .and_then(|rest| rest.strip_prefix(": "))
            .map(|rest| (*severity, rest))
    })?;
    let (code, message) = rest.split_once(": ")?;
    Some(DoctorIssue {
        code: clean_string(code, 128)?,
        severity: severity.to_string(),
        message: clean_string(message, MAX_DETAIL_CHARS)?,
        component: None,
    })
}

fn parse_doctor_card_line(rest: &str) -> Option<GpuEntry> {
    let (index_raw, rest) = rest.split_once(':')?;
    let index: u32 = index_raw.trim().parse().ok()?;
    if index > 1023 {
        return None;
    }
    let parts: Vec<&str> = rest.split(" | ").collect();
    if parts.len() != 4 {
        return None;
    }
    let name = clean_string(parts[0].trim(), MAX_NAME_CHARS)?;
    let memory = parts[1].trim();
    let vram_mib = if memory == "unified memory" {
        None
    } else {
        let value = memory
            .strip_suffix(" MiB")
            .or_else(|| memory.strip_suffix(" MB"))?
            .trim()
            .parse::<u64>()
            .ok()?;
        Some(value)
    };
    let driver = parts[2].trim().strip_prefix("driver ")?;
    let uuid = match parts[3].trim() {
        "" | "unknown" | "(none)" => None,
        uuid => clean_string(uuid, 128),
    };
    Some(GpuEntry {
        index,
        name,
        vram_mib,
        backend: unknown_backend(),
        uuid,
        driver_version: clean_string(driver, 64),
        ..GpuEntry::default()
    })
}

/// Parse the human `upstream doctor` rendering:
///
/// ```text
///             ok  engine  /path/to/engine
/// error: COMPONENT_MISSING: required component unavailable
/// Live GPU probe: ok
///   GPU 0: NVIDIA RTX 6000 | 49140 MiB | driver 580.95 | GPU-test-0
///   GPU 1: NVIDIA GB10 | unified memory | driver 580.173.02 | GPU-gb10
/// ```
///
/// The human view does not carry the backend, profile, kind or required flags, so those remain
/// `None`; card backends are `unknown`. `ok` is derived as "no error-severity issue", matching the
/// doctor CLI's exit code rule. Unrecognized lines are ignored.
pub fn parse_doctor_human(text: &str) -> DoctorReport {
    let mut report = DoctorReport::default();
    let mut probe: Option<LiveGpuProbe> = None;
    for raw_line in text.lines() {
        let line = raw_line.trim_end();
        if let Some(rest) = line.strip_prefix("Live GPU probe:") {
            let status = clean_string(rest.trim(), 64).unwrap_or_else(unknown_backend);
            probe = Some(LiveGpuProbe {
                status,
                ..LiveGpuProbe::default()
            });
            continue;
        }
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("GPU ") {
            if let Some(current) = probe.as_mut() {
                if let Some(card) = parse_doctor_card_line(rest) {
                    if current.cards.len() < MAX_CARDS {
                        current.cards.push(card);
                    }
                }
            }
            continue;
        }
        if let Some(issue) = parse_doctor_issue_line(trimmed) {
            if report.issues.len() < MAX_ISSUES {
                report.issues.push(issue);
            }
            continue;
        }
        if let Some(component) = parse_component_line(trimmed) {
            if report.components.len() < MAX_COMPONENTS {
                report.components.push(component);
            }
        }
    }
    report.ok = !report.issues.iter().any(|issue| issue.severity == "error");
    report.live_gpu_probe = probe;
    report
}

/// Parse the rows of
/// `nvidia-smi --query-gpu=index,name,uuid,memory.total,driver_version --format=csv,noheader,nounits`
/// with the same validation as `doctor._nvidia_cards`: 5 columns, numeric index 0..=1023, positive
/// memory in MiB, printable name/UUID/driver (1..=128/128/64 chars), unique indices, at most 64
/// cards. `[N/A]` memory is accepted only on `aarch64`/`arm64` (unified memory, e.g. GB10) and is
/// represented as `vram_mib = None`.
pub fn parse_nvidia_smi_csv(
    text: &str,
    backend: &str,
    machine: &str,
) -> Result<Vec<GpuEntry>, StatusParseError> {
    const INVALID: StatusParseError = StatusParseError::Invalid("nvidia-smi card list");
    let backend = normalize_backend(backend);
    let unified_allowed = matches!(
        machine.trim().to_ascii_lowercase().as_str(),
        "aarch64" | "arm64"
    );
    let mut cards = Vec::new();
    for line in text.lines() {
        if cards.len() >= MAX_CARDS {
            return Err(INVALID);
        }
        let fields: Vec<&str> = line.split(',').map(str::trim).collect();
        if fields.len() != 5 {
            return Err(INVALID);
        }
        let (index_raw, name, uuid, memory_raw, driver) =
            (fields[0], fields[1], fields[2], fields[3], fields[4]);
        if !(1..=4).contains(&index_raw.len()) || !index_raw.bytes().all(|b| b.is_ascii_digit()) {
            return Err(INVALID);
        }
        let index: u32 = index_raw.parse().map_err(|_| INVALID)?;
        if index > 1023 {
            return Err(INVALID);
        }
        let unified = memory_raw == "[N/A]";
        if unified && !unified_allowed {
            return Err(INVALID);
        }
        let vram_mib = if unified {
            None
        } else {
            if !(1..=9).contains(&memory_raw.len())
                || !memory_raw.bytes().all(|b| b.is_ascii_digit())
            {
                return Err(INVALID);
            }
            let mib: u64 = memory_raw.parse().map_err(|_| INVALID)?;
            if mib == 0 {
                return Err(INVALID);
            }
            Some(mib)
        };
        if name.is_empty()
            || name.chars().count() > MAX_NAME_CHARS
            || !is_printable(name)
            || uuid.is_empty()
            || uuid.chars().count() > 128
            || !is_printable(uuid)
            || driver.is_empty()
            || driver.chars().count() > 64
            || !is_printable(driver)
        {
            return Err(INVALID);
        }
        if cards.iter().any(|card: &GpuEntry| card.index == index) {
            return Err(INVALID);
        }
        cards.push(GpuEntry {
            index,
            name: name.to_string(),
            vram_mib,
            backend: backend.clone(),
            uuid: Some(uuid.to_string()),
            driver_version: Some(driver.to_string()),
            ..GpuEntry::default()
        });
    }
    if cards.is_empty() {
        return Err(INVALID);
    }
    Ok(cards)
}

fn pick_backend(map: &Map<String, Value>, nested: Option<&Map<String, Value>>) -> Option<String> {
    map.get("backend")
        .and_then(|v| value_string(v, 32))
        .or_else(|| {
            nested
                .and_then(|inner| inner.get("backend"))
                .and_then(|v| value_string(v, 32))
        })
        .map(|backend| normalize_backend(&backend))
}

/// Parse `GET /v1/status` (Upstream server). Uses `machine.gpu` (name, used_mib, total_mib,
/// util_pct, temp_c, power_w), `machine.ram` (used_gib, total_gib), `loaded`, `vision`, and an
/// optional `backend` when a fixture adds one. The single aggregate GPU row is index 0.
pub fn parse_v1_status_json(text: &str) -> Result<MachineStatus, StatusParseError> {
    let root = parse_json_object(text)?;
    let mut status = MachineStatus {
        service: root.get("service").and_then(|v| value_string(v, 64)),
        model: root
            .get("model")
            .and_then(|v| value_string(v, MAX_NAME_CHARS)),
        engine: root.get("engine").and_then(|v| value_string(v, 64)),
        uptime_s: root.get("uptime_s").and_then(value_u64),
        ..MachineStatus::default()
    };
    status.readiness.model_loaded = root.get("loaded").and_then(Value::as_bool);
    if let Some(vision) = root.get("vision").and_then(Value::as_object) {
        status.readiness.vision_ready = vision
            .get("available")
            .and_then(Value::as_bool)
            .or_else(|| vision.get("enabled").and_then(Value::as_bool));
    }
    let machine = root.get("machine").and_then(Value::as_object);
    status.hardware.backend = pick_backend(&root, machine);
    let card_backend = status
        .hardware
        .backend
        .clone()
        .unwrap_or_else(unknown_backend);
    if let Some(machine) = machine {
        if let Some(gpu) = machine.get("gpu").and_then(Value::as_object) {
            if let Some(name) = gpu
                .get("name")
                .and_then(|v| value_string(v, MAX_NAME_CHARS))
            {
                status.hardware.gpus.push(GpuEntry {
                    index: 0,
                    name,
                    vram_mib: gpu.get("total_mib").and_then(value_u64),
                    backend: card_backend,
                    used_mib: gpu.get("used_mib").and_then(value_f64),
                    util_pct: gpu.get("util_pct").and_then(value_f64),
                    temp_c: gpu.get("temp_c").and_then(value_f64),
                    power_w: gpu.get("power_w").and_then(value_f64),
                    ..GpuEntry::default()
                });
            }
        }
        if let Some(ram) = machine.get("ram").and_then(Value::as_object) {
            let used = ram
                .get("used_gib")
                .and_then(value_f64)
                .and_then(gib_to_bytes);
            let total = ram
                .get("total_gib")
                .and_then(value_f64)
                .and_then(gib_to_bytes);
            if used.is_some() || total.is_some() {
                status.hardware.ram = MemoryInfo {
                    used_bytes: used,
                    total_bytes: total,
                };
            }
        }
    }
    Ok(status)
}

fn parse_metrics_gpu(value: &Value, position: usize, backend: &str) -> Option<GpuEntry> {
    let map = value.as_object()?;
    let name = map
        .get("name")
        .and_then(|v| value_string(v, MAX_NAME_CHARS))?;
    let index = map
        .get("index")
        .and_then(value_u32)
        .unwrap_or(position as u32);
    if index > 1023 {
        return None;
    }
    Some(GpuEntry {
        index,
        name,
        vram_mib: map.get("mem_total").and_then(value_u64).map(bytes_to_mib),
        backend: normalize_backend(backend),
        used_mib: map
            .get("mem_used")
            .and_then(value_u64)
            .map(|bytes| bytes as f64 / MIB),
        util_pct: map.get("util").and_then(value_f64),
        temp_c: map.get("temp").and_then(value_f64),
        power_w: map.get("power").and_then(value_f64),
        ..GpuEntry::default()
    })
}

/// Parse `GET /metrics` telemetry facts: `hardware` (live readings, optional `gpus` array, RAM
/// bytes), `hardware_static` (GPU name/VRAM/count/note and CPU topology), and `engine` facts.
/// When `hardware.gpus` is present it is authoritative; otherwise one card is synthesized from
/// `hardware_static.gpu_name` only when `gpu_count` is 1 or omitted (never from a multi-GPU
/// aggregate). Backend is taken from an optional `backend` field (root, engine or hardware).
pub fn parse_metrics_json(text: &str) -> Result<MachineStatus, StatusParseError> {
    let root = parse_json_object(text)?;
    let engine = root.get("engine").and_then(Value::as_object);
    let live = root.get("hardware").and_then(Value::as_object);
    let static_map = root.get("hardware_static").and_then(Value::as_object);
    let mut status = MachineStatus {
        model: engine
            .and_then(|engine| engine.get("model"))
            .and_then(|v| value_string(v, MAX_NAME_CHARS)),
        engine: engine
            .and_then(|engine| engine.get("version"))
            .and_then(|v| value_string(v, 64)),
        ..MachineStatus::default()
    };
    status.hardware.backend = pick_backend(&root, engine).or_else(|| {
        live.and_then(|live| live.get("backend"))
            .and_then(|v| value_string(v, 32))
            .map(|backend| normalize_backend(&backend))
    });
    let card_backend = status
        .hardware
        .backend
        .clone()
        .unwrap_or_else(unknown_backend);

    if let Some(live) = live {
        if let Some(items) = live.get("gpus").and_then(Value::as_array) {
            let mut cards: Vec<GpuEntry> = items
                .iter()
                .take(MAX_CARDS)
                .enumerate()
                .filter_map(|(position, item)| parse_metrics_gpu(item, position, &card_backend))
                .collect();
            cards.sort_by_key(|gpu| gpu.index);
            cards.dedup_by_key(|gpu| gpu.index);
            status.hardware.gpus = cards;
        }
        let used = live.get("ram_used").and_then(value_u64);
        let total = live.get("ram_total").and_then(value_u64);
        if used.is_some() || total.is_some() {
            status.hardware.ram = MemoryInfo {
                used_bytes: used,
                total_bytes: total,
            };
        }
    }

    if let Some(static_map) = static_map {
        status.hardware.gpu_note = static_map
            .get("gpu_note")
            .and_then(|v| value_string(v, MAX_DETAIL_CHARS));
        status.hardware.cpu = CpuInfo {
            name: static_map
                .get("cpu_name")
                .and_then(|v| value_string(v, MAX_NAME_CHARS)),
            cores: static_map.get("cores").and_then(value_u32),
            threads: static_map.get("threads").and_then(value_u32),
            sockets: static_map.get("sockets").and_then(value_u32),
            numa_nodes: static_map.get("numa_nodes").and_then(value_u32),
        };
        if status.hardware.gpus.is_empty() {
            let gpu_count = static_map.get("gpu_count").and_then(value_u32);
            let single = gpu_count.map(|count| count == 1).unwrap_or(true);
            if single {
                if let Some(name) = static_map
                    .get("gpu_name")
                    .and_then(|v| value_string(v, MAX_NAME_CHARS))
                {
                    let vram_mib = static_map
                        .get("gpu_vram_total_mib")
                        .and_then(value_u64)
                        .or_else(|| {
                            live.and_then(|live| live.get("gpu_mem_total"))
                                .and_then(value_u64)
                                .map(bytes_to_mib)
                        });
                    status.hardware.gpus.push(GpuEntry {
                        index: 0,
                        name,
                        vram_mib,
                        backend: card_backend,
                        used_mib: live
                            .and_then(|live| live.get("gpu_mem_used"))
                            .and_then(value_u64)
                            .map(|bytes| bytes as f64 / MIB),
                        util_pct: live
                            .and_then(|live| live.get("gpu_util"))
                            .and_then(value_f64),
                        temp_c: live
                            .and_then(|live| live.get("gpu_temp"))
                            .and_then(value_f64),
                        power_w: live
                            .and_then(|live| live.get("gpu_power"))
                            .and_then(value_f64),
                        ..GpuEntry::default()
                    });
                }
            }
        }
    }
    Ok(status)
}

fn parse_snapshot_gpu(value: &Value, position: usize, backend: &str) -> Option<GpuEntry> {
    let map = value.as_object()?;
    let name = map
        .get("name")
        .and_then(|v| value_string(v, MAX_NAME_CHARS))?;
    let index = map
        .get("index")
        .and_then(value_u32)
        .unwrap_or(position as u32);
    if index > 1023 {
        return None;
    }
    Some(GpuEntry {
        index,
        name,
        vram_mib: map.get("mem_total").and_then(value_u64).map(bytes_to_mib),
        backend: normalize_backend(backend),
        used_mib: map
            .get("mem_used")
            .and_then(value_u64)
            .map(|bytes| bytes as f64 / MIB),
        util_pct: map.get("util").and_then(value_f64),
        temp_c: map.get("temp").and_then(value_f64),
        power_w: map.get("power").and_then(value_f64),
        ..GpuEntry::default()
    })
}

/// Parse the normalized telemetry snapshot (`{"schema_version": 1, "ok": true, "snapshot": {...}}`
/// or the inner snapshot object). Reads `instance.server`, `model.{id,loaded,vision}`,
/// `devices[].{index,name,mem_total,mem_used,util,temp,power}` (memory in bytes) and
/// `ram.{used,total}` (bytes). A present `schema_version` other than 1 is rejected.
pub fn parse_snapshot_json(text: &str) -> Result<MachineStatus, StatusParseError> {
    let root = parse_json_object(text)?;
    let snapshot = match root.get("snapshot") {
        Some(Value::Object(map)) => {
            check_schema(
                root.get("schema_version")
                    .or_else(|| map.get("schema_version")),
            )?;
            map
        }
        Some(_) => return Err(StatusParseError::Invalid("snapshot")),
        None => {
            check_schema(root.get("schema_version"))?;
            &root
        }
    };
    let mut status = MachineStatus {
        service: snapshot
            .get("instance")
            .and_then(Value::as_object)
            .and_then(|instance| instance.get("server"))
            .and_then(|v| value_string(v, 64)),
        model: snapshot
            .get("model")
            .and_then(Value::as_object)
            .and_then(|model| model.get("id"))
            .and_then(|v| value_string(v, MAX_NAME_CHARS)),
        ..MachineStatus::default()
    };
    status.hardware.backend = snapshot
        .get("backend")
        .and_then(|v| value_string(v, 32))
        .map(|backend| normalize_backend(&backend));
    let card_backend = status
        .hardware
        .backend
        .clone()
        .unwrap_or_else(unknown_backend);
    if let Some(model) = snapshot.get("model").and_then(Value::as_object) {
        status.readiness.model_loaded = model.get("loaded").and_then(Value::as_bool);
        status.readiness.vision_ready = model.get("vision").and_then(Value::as_bool);
    }
    if let Some(devices) = snapshot.get("devices").and_then(Value::as_array) {
        status.hardware.gpus = devices
            .iter()
            .take(MAX_CARDS)
            .enumerate()
            .filter_map(|(position, device)| parse_snapshot_gpu(device, position, &card_backend))
            .collect();
        status.hardware.gpus.sort_by_key(|gpu| gpu.index);
    }
    if let Some(ram) = snapshot.get("ram").and_then(Value::as_object) {
        status.hardware.ram = MemoryInfo {
            used_bytes: ram.get("used").and_then(value_u64),
            total_bytes: ram.get("total").and_then(value_u64),
        };
    }
    Ok(status)
}

/// Parse the module's own normalized machine-readable JSON (round-trip of `MachineStatus::to_json`).
pub fn parse_machine_status_json(text: &str) -> Result<MachineStatus, StatusParseError> {
    let root = parse_json_object(text)?;
    check_schema(root.get("schema_version"))?;
    let status: MachineStatus = serde_json::from_value(Value::Object(root))
        .map_err(|e| StatusParseError::Json(e.to_string()))?;
    check_schema(Some(&Value::from(status.schema_version)))?;
    Ok(status)
}

/// Dispatch a machine-readable status document by its shape: doctor report, `/v1/status`,
/// `/metrics` telemetry facts, or the normalized telemetry snapshot.
pub fn parse_status_json(text: &str) -> Result<StatusDocument, StatusParseError> {
    let root = parse_json_object(text)?;
    if root.contains_key("report") {
        return parse_doctor_json(text).map(StatusDocument::Doctor);
    }
    if root.contains_key("snapshot") {
        return parse_snapshot_json(text).map(StatusDocument::Snapshot);
    }
    if root.contains_key("machine")
        && (root.contains_key("service")
            || root.contains_key("loaded")
            || root.contains_key("model"))
    {
        return parse_v1_status_json(text).map(StatusDocument::V1Status);
    }
    if root.contains_key("hardware") || root.contains_key("hardware_static") {
        return parse_metrics_json(text).map(StatusDocument::Metrics);
    }
    if root.contains_key("devices") || (root.contains_key("model") && root.contains_key("ram")) {
        return parse_snapshot_json(text).map(StatusDocument::Snapshot);
    }
    Err(StatusParseError::Invalid("status document"))
}

/// Human label for GPU memory, matching the doctor CLI (`unified memory` when unknown).
pub fn format_vram(vram_mib: Option<u64>) -> String {
    match vram_mib {
        Some(mib) => format!("{mib} MiB"),
        None => "unified memory".to_string(),
    }
}

/// One GPU in the compact human status format, e.g.
/// `GPU 0: NVIDIA RTX 6000 | 49140 MiB | backend cuda | used 1024 MiB | util 37.5% | ...`.
pub fn format_gpu_entry(gpu: &GpuEntry) -> String {
    let mut parts = vec![
        format!("GPU {}: {}", gpu.index, gpu.name),
        format_vram(gpu.vram_mib),
        format!("backend {}", gpu.backend),
    ];
    if let Some(used) = gpu.used_mib {
        parts.push(format!("used {} MiB", used));
    }
    if let Some(util) = gpu.util_pct {
        parts.push(format!("util {util}%"));
    }
    if let Some(temp) = gpu.temp_c {
        parts.push(format!("temp {temp} C"));
    }
    if let Some(power) = gpu.power_w {
        parts.push(format!("power {power} W"));
    }
    if let Some(driver) = &gpu.driver_version {
        parts.push(format!("driver {driver}"));
    }
    if let Some(uuid) = &gpu.uuid {
        parts.push(format!("uuid {uuid}"));
    }
    parts.join(" | ")
}

/// One GPU in the doctor CLI's live-probe line (without the leading two spaces).
pub fn format_doctor_card(gpu: &GpuEntry) -> String {
    format!(
        "GPU {}: {} | {} | driver {} | {}",
        gpu.index,
        gpu.name,
        format_vram(gpu.vram_mib),
        gpu.driver_version.as_deref().unwrap_or("unknown"),
        gpu.uuid.as_deref().unwrap_or("unknown"),
    )
}

/// CPU line body: `<name> | cores N | threads N | sockets N | numa_nodes N` with absent fields
/// omitted; an empty string when nothing is known.
pub fn format_cpu(cpu: &CpuInfo) -> String {
    let mut parts = Vec::new();
    if let Some(name) = &cpu.name {
        parts.push(name.clone());
    }
    if let Some(cores) = cpu.cores {
        parts.push(format!("cores {cores}"));
    }
    if let Some(threads) = cpu.threads {
        parts.push(format!("threads {threads}"));
    }
    if let Some(sockets) = cpu.sockets {
        parts.push(format!("sockets {sockets}"));
    }
    if let Some(numa_nodes) = cpu.numa_nodes {
        parts.push(format!("numa_nodes {numa_nodes}"));
    }
    parts.join(" | ")
}

/// RAM as displayed: `used / total GiB` with one decimal place, `?` for an unknown side.
pub fn format_ram(ram: &MemoryInfo) -> String {
    let used = ram
        .used_bytes
        .map(|bytes| format!("{:.1}", bytes as f64 / GIB))
        .unwrap_or_else(|| "?".to_string());
    let total = ram
        .total_bytes
        .map(|bytes| format!("{:.1}", bytes as f64 / GIB))
        .unwrap_or_else(|| "?".to_string());
    format!("{used} / {total} GiB")
}

fn format_bool(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    }
}

/// Render the canonical human status block. The grammar is stable and is accepted back by
/// `parse_status_human`:
///
/// ```text
/// Service: upstream
/// Model: qwen
/// Engine: 8.0.0
/// Backend: cuda
/// Uptime: 42s
/// Loaded: yes
/// Ready: yes
/// Engine ready: yes
/// GPU ready: no
/// Vision ready: yes
/// GPU 0: NVIDIA RTX 6000 | 49140 MiB | backend cuda | used 1024 MiB | ...
/// CPU: AMD Ryzen 9 7950X | cores 16 | threads 32 | sockets 1 | numa_nodes 1
/// RAM: 8.0 / 32.0 GiB
/// ```
///
/// Absent identity fields are omitted; absent readiness booleans print `unknown`.
pub fn format_status_human(status: &MachineStatus) -> String {
    let mut lines = Vec::new();
    if let Some(service) = &status.service {
        lines.push(format!("Service: {service}"));
    }
    if let Some(model) = &status.model {
        lines.push(format!("Model: {model}"));
    }
    if let Some(engine) = &status.engine {
        lines.push(format!("Engine: {engine}"));
    }
    if let Some(backend) = &status.hardware.backend {
        lines.push(format!("Backend: {backend}"));
    }
    if let Some(uptime) = status.uptime_s {
        lines.push(format!("Uptime: {uptime}s"));
    }
    lines.push(format!(
        "Loaded: {}",
        format_bool(status.readiness.model_loaded)
    ));
    lines.push(format!("Ready: {}", format_bool(status.readiness.ok)));
    lines.push(format!(
        "Engine ready: {}",
        format_bool(status.readiness.engine_ready)
    ));
    lines.push(format!(
        "GPU ready: {}",
        format_bool(status.readiness.gpu_ready)
    ));
    lines.push(format!(
        "Vision ready: {}",
        format_bool(status.readiness.vision_ready)
    ));
    for gpu in &status.hardware.gpus {
        lines.push(format_gpu_entry(gpu));
    }
    let cpu = format_cpu(&status.hardware.cpu);
    if !cpu.is_empty() {
        lines.push(format!("CPU: {cpu}"));
    }
    if status.hardware.ram.used_bytes.is_some() || status.hardware.ram.total_bytes.is_some() {
        lines.push(format!("RAM: {}", format_ram(&status.hardware.ram)));
    }
    lines.join("\n")
}

fn parse_yes_no(value: &str) -> Result<Option<bool>, StatusParseError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "yes" | "true" | "1" => Ok(Some(true)),
        "no" | "false" | "0" => Ok(Some(false)),
        "unknown" | "?" | "-" => Ok(None),
        _ => Err(StatusParseError::Invalid("boolean")),
    }
}

fn parse_gib_token(token: &str) -> Result<Option<u64>, StatusParseError> {
    let token = token.trim();
    if token == "?" || token.is_empty() {
        return Ok(None);
    }
    // `format_ram` writes the unit once (`8.0 / 32.0 GiB`); also accept it on each side.
    let number = token
        .strip_suffix(" GiB")
        .or_else(|| token.strip_suffix(" GB"))
        .unwrap_or(token)
        .trim();
    let value: f64 = number
        .parse()
        .map_err(|_| StatusParseError::Invalid("RAM"))?;
    gib_to_bytes(value)
        .map(Some)
        .ok_or(StatusParseError::Invalid("RAM"))
}

fn parse_human_gpu(rest: &str) -> Result<GpuEntry, StatusParseError> {
    let (index_raw, rest) = rest
        .split_once(':')
        .ok_or(StatusParseError::Invalid("GPU line"))?;
    let index: u32 = index_raw
        .trim()
        .parse()
        .map_err(|_| StatusParseError::Invalid("GPU index"))?;
    if index > 1023 {
        return Err(StatusParseError::Invalid("GPU index"));
    }
    let mut parts = rest.split(" | ");
    let name = parts
        .next()
        .and_then(|name| clean_string(name.trim(), MAX_NAME_CHARS))
        .ok_or(StatusParseError::Invalid("GPU name"))?;
    let mut gpu = GpuEntry {
        index,
        name,
        backend: unknown_backend(),
        ..GpuEntry::default()
    };
    let Some(vram) = parts.next() else {
        return Ok(gpu);
    };
    let vram = vram.trim();
    gpu.vram_mib = if vram == "unified memory" || vram == "?" {
        None
    } else {
        let mib = vram
            .strip_suffix(" MiB")
            .ok_or(StatusParseError::Invalid("GPU memory"))?
            .trim()
            .parse::<u64>()
            .map_err(|_| StatusParseError::Invalid("GPU memory"))?;
        Some(mib)
    };
    for part in parts {
        let part = part.trim();
        if let Some(backend) = part.strip_prefix("backend ") {
            gpu.backend = normalize_backend(backend);
        } else if let Some(used) = part
            .strip_prefix("used ")
            .and_then(|v| v.strip_suffix(" MiB"))
        {
            gpu.used_mib = Some(
                used.trim()
                    .parse::<f64>()
                    .map_err(|_| StatusParseError::Invalid("GPU used"))?,
            );
        } else if let Some(util) = part.strip_prefix("util ").and_then(|v| v.strip_suffix('%')) {
            gpu.util_pct = Some(
                util.trim()
                    .parse::<f64>()
                    .map_err(|_| StatusParseError::Invalid("GPU util"))?,
            );
        } else if let Some(temp) = part
            .strip_prefix("temp ")
            .and_then(|v| v.strip_suffix(" C"))
        {
            gpu.temp_c = Some(
                temp.trim()
                    .parse::<f64>()
                    .map_err(|_| StatusParseError::Invalid("GPU temp"))?,
            );
        } else if let Some(power) = part
            .strip_prefix("power ")
            .and_then(|v| v.strip_suffix(" W"))
        {
            gpu.power_w = Some(
                power
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| StatusParseError::Invalid("GPU power"))?,
            );
        } else if let Some(driver) = part.strip_prefix("driver ") {
            gpu.driver_version = clean_string(driver, 64);
        } else if let Some(uuid) = part.strip_prefix("uuid ") {
            gpu.uuid = clean_string(uuid, 128);
        } else {
            return Err(StatusParseError::Invalid("GPU field"));
        }
    }
    Ok(gpu)
}

fn parse_human_cpu(text: &str) -> Result<CpuInfo, StatusParseError> {
    let mut cpu = CpuInfo::default();
    for part in text.split(" | ") {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some(value) = part.strip_prefix("cores ") {
            cpu.cores = Some(
                value
                    .trim()
                    .parse()
                    .map_err(|_| StatusParseError::Invalid("CPU cores"))?,
            );
        } else if let Some(value) = part.strip_prefix("threads ") {
            cpu.threads = Some(
                value
                    .trim()
                    .parse()
                    .map_err(|_| StatusParseError::Invalid("CPU threads"))?,
            );
        } else if let Some(value) = part.strip_prefix("sockets ") {
            cpu.sockets = Some(
                value
                    .trim()
                    .parse()
                    .map_err(|_| StatusParseError::Invalid("CPU sockets"))?,
            );
        } else if let Some(value) = part.strip_prefix("numa_nodes ") {
            cpu.numa_nodes = Some(
                value
                    .trim()
                    .parse()
                    .map_err(|_| StatusParseError::Invalid("CPU numa_nodes"))?,
            );
        } else if cpu.name.is_none() {
            cpu.name = clean_string(part, MAX_NAME_CHARS);
        } else {
            return Err(StatusParseError::Invalid("CPU line"));
        }
    }
    Ok(cpu)
}

fn parse_human_ram(text: &str) -> Result<MemoryInfo, StatusParseError> {
    let (used, total) = text
        .split_once(" / ")
        .ok_or(StatusParseError::Invalid("RAM"))?;
    Ok(MemoryInfo {
        used_bytes: parse_gib_token(used)?,
        total_bytes: parse_gib_token(total)?,
    })
}

/// Parse the canonical human status block produced by `format_status_human`. Unknown lines are
/// ignored; at least one recognized line is required. Values the block does not carry stay
/// `None` (and `schema_version` is 1).
pub fn parse_status_human(text: &str) -> Result<MachineStatus, StatusParseError> {
    let mut status = MachineStatus::default();
    let mut recognized = 0usize;
    for raw_line in text.lines() {
        let line = raw_line.trim_end();
        if line.trim().is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("GPU ") {
            // "GPU ready: yes" is a key/value line, not a card row.
            let is_card_row = rest
                .split_once(':')
                .map(|(index, _)| index.trim().parse::<u32>().is_ok())
                .unwrap_or(false);
            if is_card_row {
                if status.hardware.gpus.len() >= MAX_CARDS {
                    return Err(StatusParseError::Invalid("GPU list"));
                }
                status.hardware.gpus.push(parse_human_gpu(rest)?);
                recognized += 1;
                continue;
            }
        }
        if let Some(rest) = line.strip_prefix("CPU:") {
            status.hardware.cpu = parse_human_cpu(rest.trim())?;
            recognized += 1;
            continue;
        }
        if let Some(rest) = line.strip_prefix("RAM:") {
            status.hardware.ram = parse_human_ram(rest.trim())?;
            recognized += 1;
            continue;
        }
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        match key.trim() {
            "Service" => {
                status.service = clean_string(value, 64);
                recognized += 1;
            }
            "Model" => {
                status.model = clean_string(value, MAX_NAME_CHARS);
                recognized += 1;
            }
            "Engine" => {
                status.engine = clean_string(value, 64);
                recognized += 1;
            }
            "Backend" => {
                status.hardware.backend = if value == "-" || value.is_empty() {
                    None
                } else {
                    Some(normalize_backend(value))
                };
                recognized += 1;
            }
            "Uptime" => {
                let seconds = value.strip_suffix('s').unwrap_or(value).trim();
                status.uptime_s = Some(
                    seconds
                        .parse::<u64>()
                        .map_err(|_| StatusParseError::Invalid("uptime"))?,
                );
                recognized += 1;
            }
            "Loaded" => {
                status.readiness.model_loaded = parse_yes_no(value)?;
                recognized += 1;
            }
            "Ready" => {
                status.readiness.ok = parse_yes_no(value)?;
                recognized += 1;
            }
            "Engine ready" => {
                status.readiness.engine_ready = parse_yes_no(value)?;
                recognized += 1;
            }
            "GPU ready" => {
                status.readiness.gpu_ready = parse_yes_no(value)?;
                recognized += 1;
            }
            "Vision ready" => {
                status.readiness.vision_ready = parse_yes_no(value)?;
                recognized += 1;
            }
            _ => {}
        }
    }
    if recognized == 0 {
        return Err(StatusParseError::Invalid("status text"));
    }
    status.hardware.gpus.sort_by_key(|gpu| gpu.index);
    Ok(status)
}

/// Render a doctor report exactly like the CLI's human branch: right-aligned status, name and
/// the first available detail (path, reason, `version X`), issue lines, and the live GPU probe.
pub fn format_doctor_human(report: &DoctorReport) -> String {
    let mut lines = Vec::new();
    for component in &report.components {
        let version = component
            .version
            .as_ref()
            .map(|version| format!("version {version}"));
        let detail = component
            .path
            .clone()
            .or_else(|| component.reason.clone())
            .or(version)
            .unwrap_or_default();
        lines.push(format!(
            "{:>16}  {}  {}",
            component.status, component.name, detail
        ));
    }
    for issue in &report.issues {
        lines.push(format!(
            "{}: {}: {}",
            issue.severity, issue.code, issue.message
        ));
    }
    if let Some(probe) = &report.live_gpu_probe {
        lines.push(format!("Live GPU probe: {}", probe.status));
        for card in &probe.cards {
            lines.push(format!("  {}", format_doctor_card(card)));
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    const FOUR_CARDS: &str = "0, RTX 6000 test 0, GPU-test-0, 49140, 580.95\n\
1, RTX 6000 test 1, GPU-test-1, 49140, 580.95\n\
2, RTX 6000 test 2, GPU-test-2, 49140, 580.95\n\
3, RTX 6000 test 3, GPU-test-3, 49140, 580.95\n";

    const GB10_CARD: &str =
        "0, NVIDIA GB10, GPU-0a1b2c3d-0000-1111-2222-333344445555, [N/A], 580.173.02\n";

    const DOCTOR_JSON: &str = concat!("{
      \"schema_version\": 1,
      \"ok\": true,
      \"report\": {
        \"schema_version\": 1,
        \"profile\": \"four-gpu\",
        \"source_config\": \"/tmp/run.json\",
        \"components\": [
          {\"name\": \"engine\", \"status\": \"ok\", \"path\": \"/opt/str", "ata/engine/engine\", \"kind\": \"file\", \"required\": true, \"version\": \"8.0.0\"},
          {\"name\": \"monitor_tui\", \"status\": \"unverified\", \"kind\": \"python_module\", \"required\": false, \"version\": \"9.0.0\", \"reason\": \"interactive monitor was qualified with Textual 8.2.8\"}
        ],
        \"issues\": [{\"code\": \"LOCAL_ENGINE_BUILD\", \"severity\": \"info\", \"message\": \"the engine is a local build\"}],
        \"backend\": \"CUDA\",
        \"devices_selected\": [0, 1],
        \"live_gpu_probe\": {
          \"status\": \"ok\",
          \"selected_indices\": [0, 1],
          \"cards\": [
            {\"index\": 0, \"name\": \"RTX 6000 test 0\", \"uuid\": \"GPU-test-0\", \"memory_mib\": 49140, \"driver_version\": \"580.95\"},
            {\"index\": 1, \"name\": \"RTX 6000 test 1\", \"uuid\": \"GPU-test-1\", \"memory_mib\": 49140, \"driver_version\": \"580.95\"}
          ],
          \"scope\": \"host card inventory only; engine execution, CUDA compatibility and topology unverified\"
        },
        \"ok\": true,
        \"integrity\": \"unverified_no_manifest_hashes\"
      }
    }");

    const V1_STATUS_JSON: &str = concat!("{
      \"service\": \"str", "ata\", \"model\": \"qwen3-30b\", \"loaded\": true, \"auto_load\": false,
      \"engine\": \"8.0.0\", \"started\": 1700000000, \"uptime_s\": 42, \"cache_max_tokens\": 131072,
      \"vision\": {\"enabled\": true, \"available\": true, \"error\": null},
      \"activity\": {\"requests\": 3, \"in_flight\": 0, \"last_request_at\": null},
      \"machine\": {
        \"at\": 1700000042,
        \"gpu\": {\"name\": \"NVIDIA RTX 6000\", \"used_mib\": 1024, \"total_mib\": 49140, \"util_pct\": 37.5, \"temp_c\": 61, \"power_w\": 250.5},
        \"ram\": {\"used_gib\": 8.5, \"total_gib\": 32.0}
      }
    }");

    const METRICS_JSON: &str = r#"{
      "backend": "cuda",
      "engine": {"model": "qwen3-30b", "version": "8.0.0", "max_context": 131072},
      "live": {"state": "idle"},
      "hardware": {
        "gpu_util": 37.5, "gpu_mem_used": 1073741824, "gpu_mem_total": 51527024640,
        "gpu_temp": 61, "gpu_power": 250.5, "cpu": 20.0,
        "ram_used": 9126805504, "ram_total": 34359738368,
        "gpus": [
          {"index": 1, "name": "RTX 6000 test 1", "util": 10.0, "mem_used": 536870912, "mem_total": 51527024640, "temp": 50, "power": 100.0},
          {"index": 0, "name": "RTX 6000 test 0", "util": 37.5, "mem_used": 1073741824, "mem_total": 51527024640, "temp": 61, "power": 250.5}
        ]
      },
      "hardware_static": {
        "gpu_name": "RTX 6000 test 0 + RTX 6000 test 1",
        "gpu_vram_total_mib": 98280, "gpu_count": 2, "gpu_note": null,
        "cpu_name": "AMD Ryzen 9 7950X", "cores": 16, "threads": 32, "sockets": 1, "numa_nodes": 1, "psutil": false
      }
    }"#;

    const SNAPSHOT_JSON: &str = concat!("{
      \"schema_version\": 1, \"ok\": true,
      \"snapshot\": {
        \"schema_version\": 1, \"source\": \"legacy-adapter\", \"sampled_at\": 1700000042,
        \"instance\": {\"boot_time\": 1700000000, \"server\": \"str", "ata\"},
        \"model\": {\"id\": \"qwen3-30b\", \"loaded\": true, \"context\": 131072, \"vision\": true},
        \"devices\": [
          {\"index\": 0, \"name\": \"NVIDIA RTX 6000\", \"mem_used\": 1073741824, \"mem_total\": 51527024640, \"util\": 37.5, \"temp\": 61, \"power\": 250.5}
        ],
        \"ram\": {\"used\": 9126805504, \"total\": 34359738368}
      }
    }");

    fn sample_status() -> MachineStatus {
        MachineStatus {
            schema_version: STATUS_SCHEMA_VERSION,
            service: Some(concat!("str", "ata").to_string()),
            model: Some("qwen3-30b".to_string()),
            engine: Some("8.0.0".to_string()),
            uptime_s: Some(42),
            hardware: Hardware {
                backend: Some("cuda".to_string()),
                gpus: vec![
                    GpuEntry {
                        index: 0,
                        name: "NVIDIA RTX 6000".to_string(),
                        vram_mib: Some(49140),
                        backend: "cuda".to_string(),
                        used_mib: Some(1024.0),
                        util_pct: Some(37.5),
                        temp_c: Some(61.0),
                        power_w: Some(250.5),
                        uuid: Some("GPU-0".to_string()),
                        driver_version: Some("580.95".to_string()),
                    },
                    GpuEntry {
                        index: 1,
                        name: "NVIDIA GB10".to_string(),
                        vram_mib: None,
                        backend: "cuda".to_string(),
                        ..GpuEntry::default()
                    },
                ],
                cpu: CpuInfo {
                    name: Some("AMD Ryzen 9 7950X".to_string()),
                    cores: Some(16),
                    threads: Some(32),
                    sockets: Some(1),
                    numa_nodes: Some(1),
                },
                ram: MemoryInfo {
                    used_bytes: Some(8 * (1u64 << 30)),
                    total_bytes: Some(32 * (1u64 << 30)),
                },
                gpu_note: None,
            },
            readiness: Readiness {
                ok: Some(true),
                model_loaded: Some(true),
                engine_ready: Some(true),
                gpu_ready: Some(true),
                vision_ready: Some(false),
            },
        }
    }

    #[test]
    fn normalizes_backend_aliases() {
        assert_eq!(normalize_backend("CUDA"), "cuda");
        assert_eq!(normalize_backend(" nvidia "), "cuda");
        assert_eq!(normalize_backend("rocm"), "hip");
        assert_eq!(normalize_backend("oneAPI"), "sycl");
        assert_eq!(normalize_backend("mps"), "metal");
        assert_eq!(
            normalize_backend("cuda-or-cpu-unverified"),
            "cuda_or_cpu_unverified"
        );
        assert_eq!(normalize_backend(""), "unknown");
        assert_eq!(normalize_backend("  "), "unknown");
        assert_eq!(normalize_backend("Custom Backend"), "custom_backend");
    }

    #[test]
    fn parses_nvidia_smi_csv_like_doctor() {
        let cards = parse_nvidia_smi_csv(FOUR_CARDS, "cuda", "x86_64").unwrap();
        assert_eq!(cards.len(), 4);
        assert_eq!(cards[0].index, 0);
        assert_eq!(cards[0].name, "RTX 6000 test 0");
        assert_eq!(cards[0].vram_mib, Some(49140));
        assert_eq!(cards[0].backend, "cuda");
        assert_eq!(cards[0].uuid.as_deref(), Some("GPU-test-0"));
        assert_eq!(cards[0].driver_version.as_deref(), Some("580.95"));
        assert_eq!(cards[3].index, 3);
        assert_eq!(cards[3].name, "RTX 6000 test 3");

        let hip = parse_nvidia_smi_csv(
            "0, Radeon RX 9070 XT, GPU-1, 16384, 7.0.2",
            "rocm",
            "x86_64",
        )
        .unwrap();
        assert_eq!(hip[0].backend, "hip");
    }

    #[test]
    fn nvidia_smi_unified_memory_only_on_arm() {
        let arm = parse_nvidia_smi_csv(GB10_CARD, "cuda", "aarch64").unwrap();
        assert_eq!(arm[0].name, "NVIDIA GB10");
        assert_eq!(arm[0].vram_mib, None);
        assert_eq!(arm[0].driver_version.as_deref(), Some("580.173.02"));

        let arm64 = parse_nvidia_smi_csv(GB10_CARD, "cuda", "ARM64").unwrap();
        assert_eq!(arm64[0].vram_mib, None);

        assert_eq!(
            parse_nvidia_smi_csv(GB10_CARD, "cuda", "x86_64"),
            Err(StatusParseError::Invalid("nvidia-smi card list"))
        );
    }

    #[test]
    fn nvidia_smi_rejects_bad_input() {
        let invalid = Err(StatusParseError::Invalid("nvidia-smi card list"));
        assert_eq!(parse_nvidia_smi_csv("", "cuda", "x86_64"), invalid);
        assert_eq!(
            parse_nvidia_smi_csv("0, GPU, GPU-0, 1000", "cuda", "x86_64"),
            invalid
        );
        assert_eq!(
            parse_nvidia_smi_csv("0, GPU, GPU-0, 0, 580.95", "cuda", "x86_64"),
            invalid
        );
        assert_eq!(
            parse_nvidia_smi_csv("0, GPU, GPU-0, not-a-number, 580.95", "cuda", "x86_64"),
            invalid
        );
        assert_eq!(
            parse_nvidia_smi_csv(
                "0, GPU, GPU-0, 1000, 580.95\n0, GPU, GPU-0, 1000, 580.95",
                "cuda",
                "x86_64"
            ),
            invalid
        );
        assert_eq!(
            parse_nvidia_smi_csv("0, GPU\u{1b}[31m, GPU-0, 1000, 580.95", "cuda", "x86_64"),
            invalid
        );
        assert_eq!(
            parse_nvidia_smi_csv("1024, GPU, GPU-0, 1000, 580.95", "cuda", "x86_64"),
            invalid
        );
        let many: String = (0..65)
            .map(|i| format!("{i}, GPU, GPU-{i}, 1000, 580.95\n"))
            .collect();
        assert_eq!(parse_nvidia_smi_csv(&many, "cuda", "x86_64"), invalid);
    }

    #[test]
    fn parses_doctor_json_envelope() {
        let report = parse_doctor_json(DOCTOR_JSON).unwrap();
        assert_eq!(report.schema_version, 1);
        assert!(report.ok);
        assert_eq!(report.profile.as_deref(), Some("four-gpu"));
        assert_eq!(report.backend.as_deref(), Some("cuda"));
        assert_eq!(report.components.len(), 2);
        assert_eq!(report.components[0].name, "engine");
        assert_eq!(report.components[0].status, "ok");
        assert_eq!(
            report.components[0].path.as_deref(),
            Some(concat!("/opt/str", "ata/engine/engine"))
        );
        assert_eq!(report.components[1].version.as_deref(), Some("9.0.0"));
        assert_eq!(report.issues.len(), 1);
        assert_eq!(report.issues[0].code, "LOCAL_ENGINE_BUILD");
        let probe = report.live_gpu_probe.as_ref().unwrap();
        assert_eq!(probe.status, "ok");
        assert_eq!(probe.selected_indices, Some(vec![0, 1]));
        assert_eq!(probe.cards.len(), 2);
        assert_eq!(probe.cards[0].vram_mib, Some(49140));
        assert_eq!(probe.cards[0].backend, "cuda");
        assert_eq!(probe.cards[1].uuid.as_deref(), Some("GPU-test-1"));

        let readiness = report.readiness();
        assert_eq!(readiness.ok, Some(true));
        assert_eq!(readiness.engine_ready, Some(true));
        assert_eq!(readiness.gpu_ready, Some(true));
        assert_eq!(readiness.model_loaded, None);
        assert_eq!(readiness.vision_ready, None);

        let unified = MachineStatus::from(report);
        assert_eq!(unified.hardware.backend.as_deref(), Some("cuda"));
        assert_eq!(unified.hardware.gpus.len(), 2);
        assert_eq!(unified.hardware.gpus[0].name, "RTX 6000 test 0");
        assert_eq!(unified.hardware.cpu, CpuInfo::default());
    }

    #[test]
    fn doctor_json_handles_failures_and_raw_reports() {
        let failing = r#"{
          "schema_version": 1, "ok": false,
          "report": {
            "components": [{"name": "engine", "status": "missing", "required": true, "reason": "not installed"}],
            "issues": [{"code": "COMPONENT_MISSING", "severity": "error", "component": "engine", "message": "required component unavailable"}],
            "backend": "hip",
            "live_gpu_probe": {"status": "unverified", "selected_indices": [0, 1], "cards": [], "reason": "hip device numbering needs a qualified live probe"},
            "ok": false
          }
        }"#;
        let report = parse_doctor_json(failing).unwrap();
        assert!(!report.ok);
        assert_eq!(report.backend.as_deref(), Some("hip"));
        let readiness = report.readiness();
        assert_eq!(readiness.ok, Some(false));
        assert_eq!(readiness.engine_ready, Some(false));
        assert_eq!(readiness.gpu_ready, Some(false));
        assert_eq!(
            report.live_gpu_probe.as_ref().unwrap().selected_indices,
            Some(vec![0, 1])
        );

        let raw = r#"{"profile": null, "components": [], "issues": [], "backend": null, "live_gpu_probe": null, "ok": true}"#;
        let report = parse_doctor_json(raw).unwrap();
        assert!(report.ok);
        assert_eq!(report.readiness().gpu_ready, None);
        assert_eq!(report.readiness().engine_ready, None);

        let not_applicable = parse_doctor_json(
            r#"{"ok": true, "report": {"backend": "cpu", "components": [], "issues": [], "live_gpu_probe": {"status": "not_applicable", "selected_indices": null, "cards": []}}}"#,
        )
        .unwrap();
        assert_eq!(not_applicable.readiness().gpu_ready, None);

        assert!(matches!(
            parse_doctor_json("{"),
            Err(StatusParseError::Json(_))
        ));
        assert_eq!(
            parse_doctor_json(r#"{"report": "nope"}"#),
            Err(StatusParseError::Invalid("report"))
        );
        assert_eq!(
            parse_doctor_json(r#"{"schema_version": 2, "report": {"ok": true}}"#),
            Err(StatusParseError::Invalid("schema_version"))
        );
    }

    #[test]
    fn doctor_human_round_trip() {
        let report = DoctorReport {
            profile: Some("four-gpu".to_string()),
            backend: Some("cuda".to_string()),
            ok: false,
            components: vec![
                DoctorComponent {
                    name: "engine".to_string(),
                    status: "ok".to_string(),
                    path: Some(concat!("/opt/str", "ata/engine/engine").to_string()),
                    required: Some(true),
                    ..DoctorComponent::default()
                },
                DoctorComponent {
                    name: "tokenizer/vocab.json".to_string(),
                    status: "ok".to_string(),
                    path: Some("/models/vocab.json".to_string()),
                    ..DoctorComponent::default()
                },
                DoctorComponent {
                    name: "monitor_tui".to_string(),
                    status: "optional_missing".to_string(),
                    required: Some(false),
                    reason: Some(
                        "install the optional monitor dependency from requirements-monitor.txt"
                            .to_string(),
                    ),
                    ..DoctorComponent::default()
                },
                DoctorComponent {
                    name: "monitor_tui_other".to_string(),
                    status: "unverified".to_string(),
                    version: Some("9.0.0".to_string()),
                    ..DoctorComponent::default()
                },
            ],
            issues: vec![DoctorIssue {
                code: "CPU_PACK_NEEDS_AVX512".to_string(),
                severity: "warning".to_string(),
                message: "this pack needs AVX-512".to_string(),
                component: None,
            }],
            live_gpu_probe: Some(LiveGpuProbe {
                status: "ok".to_string(),
                selected_indices: Some(vec![0, 1]),
                cards: vec![
                    GpuEntry {
                        index: 0,
                        name: "NVIDIA RTX 6000".to_string(),
                        vram_mib: Some(49140),
                        backend: "cuda".to_string(),
                        uuid: Some("GPU-test-0".to_string()),
                        driver_version: Some("580.95".to_string()),
                        ..GpuEntry::default()
                    },
                    GpuEntry {
                        index: 1,
                        name: "NVIDIA GB10".to_string(),
                        vram_mib: None,
                        backend: "cuda".to_string(),
                        uuid: Some("GPU-gb10".to_string()),
                        driver_version: Some("580.173.02".to_string()),
                        ..GpuEntry::default()
                    },
                ],
                ..LiveGpuProbe::default()
            }),
            ..DoctorReport::default()
        };
        let expected = concat!(
            concat!("              ok  engine  /opt/str", "ata/engine/engine\n"),
            "              ok  tokenizer/vocab.json  /models/vocab.json\n",
            "optional_missing  monitor_tui  install the optional monitor dependency from requirements-monitor.txt\n",
            "      unverified  monitor_tui_other  version 9.0.0\n",
            "warning: CPU_PACK_NEEDS_AVX512: this pack needs AVX-512\n",
            "Live GPU probe: ok\n",
            "  GPU 0: NVIDIA RTX 6000 | 49140 MiB | driver 580.95 | GPU-test-0\n",
            "  GPU 1: NVIDIA GB10 | unified memory | driver 580.173.02 | GPU-gb10",
        );
        let text = format_doctor_human(&report);
        assert_eq!(text, expected);

        let parsed = parse_doctor_human(&text);
        assert!(parsed.ok);
        assert_eq!(parsed.components.len(), 4);
        assert_eq!(parsed.components[0].status, "ok");
        assert_eq!(
            parsed.components[0].path.as_deref(),
            Some(concat!("/opt/str", "ata/engine/engine"))
        );
        assert_eq!(parsed.components[1].name, "tokenizer/vocab.json");
        assert_eq!(parsed.components[2].status, "optional_missing");
        assert_eq!(parsed.components[3].version.as_deref(), Some("9.0.0"));
        assert_eq!(parsed.issues.len(), 1);
        assert_eq!(parsed.issues[0].severity, "warning");
        assert_eq!(parsed.issues[0].code, "CPU_PACK_NEEDS_AVX512");
        assert_eq!(parsed.issues[0].message, "this pack needs AVX-512");
        let probe = parsed.live_gpu_probe.unwrap();
        assert_eq!(probe.status, "ok");
        assert_eq!(probe.cards.len(), 2);
        assert_eq!(probe.cards[0].name, "NVIDIA RTX 6000");
        assert_eq!(probe.cards[0].vram_mib, Some(49140));
        assert_eq!(probe.cards[0].uuid.as_deref(), Some("GPU-test-0"));
        assert_eq!(probe.cards[0].driver_version.as_deref(), Some("580.95"));
        assert_eq!(probe.cards[0].backend, "unknown");
        assert_eq!(probe.cards[1].vram_mib, None);
        assert_eq!(probe.cards[1].uuid.as_deref(), Some("GPU-gb10"));

        let error_report = parse_doctor_human(concat!(
            "            ok  engine  /opt/engine\n",
            "error: COMPONENT_MISSING: required component unavailable\n",
            "unrecognized noise line",
        ));
        assert!(!error_report.ok);
        assert_eq!(error_report.issues.len(), 1);
        assert_eq!(error_report.issues[0].component, None);
        assert_eq!(error_report.components.len(), 1);
    }

    #[test]
    fn parses_v1_status_json() {
        let status = parse_v1_status_json(V1_STATUS_JSON).unwrap();
        assert_eq!(status.service.as_deref(), Some(concat!("str", "ata")));
        assert_eq!(status.model.as_deref(), Some("qwen3-30b"));
        assert_eq!(status.engine.as_deref(), Some("8.0.0"));
        assert_eq!(status.uptime_s, Some(42));
        assert_eq!(status.readiness.model_loaded, Some(true));
        assert_eq!(status.readiness.vision_ready, Some(true));
        assert_eq!(status.readiness.ok, None);
        assert_eq!(status.readiness.engine_ready, None);
        assert_eq!(status.readiness.gpu_ready, None);

        assert_eq!(status.hardware.backend, None);
        assert_eq!(status.hardware.gpus.len(), 1);
        let gpu = &status.hardware.gpus[0];
        assert_eq!(gpu.index, 0);
        assert_eq!(gpu.name, "NVIDIA RTX 6000");
        assert_eq!(gpu.vram_mib, Some(49140));
        assert_eq!(gpu.backend, "unknown");
        assert_eq!(gpu.used_mib, Some(1024.0));
        assert_eq!(gpu.util_pct, Some(37.5));
        assert_eq!(gpu.temp_c, Some(61.0));
        assert_eq!(gpu.power_w, Some(250.5));
        assert_eq!(status.hardware.ram.used_bytes, Some(9_126_805_504));
        assert_eq!(status.hardware.ram.total_bytes, Some(34_359_738_368));

        let empty = parse_v1_status_json(
            concat!("{\"service\": \"str", "ata\", \"model\": \"m\", \"loaded\": false, \"engine\": null, \"vision\": {\"enabled\": false, \"available\": false, \"error\": null}, \"machine\": {\"gpu\": null, \"ram\": null, \"backend\": \"hip\"}}"),
        )
        .unwrap();
        assert_eq!(empty.readiness.model_loaded, Some(false));
        assert_eq!(empty.readiness.vision_ready, Some(false));
        assert!(empty.hardware.gpus.is_empty());
        assert_eq!(empty.hardware.backend.as_deref(), Some("hip"));
        assert_eq!(empty.hardware.ram, MemoryInfo::default());

        assert!(matches!(
            parse_v1_status_json("[]"),
            Err(StatusParseError::Invalid("JSON object"))
        ));
        assert!(matches!(
            parse_v1_status_json("{"),
            Err(StatusParseError::Json(_))
        ));
    }

    #[test]
    fn parses_metrics_json() {
        let status = parse_metrics_json(METRICS_JSON).unwrap();
        assert_eq!(status.model.as_deref(), Some("qwen3-30b"));
        assert_eq!(status.engine.as_deref(), Some("8.0.0"));
        assert_eq!(status.hardware.backend.as_deref(), Some("cuda"));
        assert_eq!(status.hardware.gpus.len(), 2);
        assert_eq!(status.hardware.gpus[0].index, 0);
        assert_eq!(status.hardware.gpus[1].index, 1);
        assert_eq!(status.hardware.gpus[0].name, "RTX 6000 test 0");
        assert_eq!(status.hardware.gpus[0].backend, "cuda");
        assert_eq!(status.hardware.gpus[0].vram_mib, Some(49140));
        assert_eq!(status.hardware.gpus[0].used_mib, Some(1024.0));
        assert_eq!(status.hardware.gpus[0].util_pct, Some(37.5));
        assert_eq!(status.hardware.gpus[1].vram_mib, Some(49140));
        assert_eq!(
            status.hardware.cpu.name.as_deref(),
            Some("AMD Ryzen 9 7950X")
        );
        assert_eq!(status.hardware.cpu.cores, Some(16));
        assert_eq!(status.hardware.cpu.threads, Some(32));
        assert_eq!(status.hardware.cpu.sockets, Some(1));
        assert_eq!(status.hardware.cpu.numa_nodes, Some(1));
        assert_eq!(status.hardware.ram.used_bytes, Some(9_126_805_504));
        assert_eq!(status.hardware.ram.total_bytes, Some(34_359_738_368));

        let single = r#"{
          "engine": {"model": "m", "version": "8.0.0"},
          "hardware": {"gpu_util": 12.5, "gpu_mem_used": 1073741824, "gpu_mem_total": 25769803776, "gpu_temp": 55, "gpu_power": 180.0, "ram_used": 1073741824, "ram_total": 34359738368},
          "hardware_static": {"gpu_name": "NVIDIA RTX 4090", "gpu_vram_total_mib": 24564, "gpu_count": 1, "gpu_note": "note", "cpu_name": "Fake CPU", "cores": 8, "threads": 16}
        }"#;
        let status = parse_metrics_json(single).unwrap();
        assert_eq!(status.hardware.gpus.len(), 1);
        let gpu = &status.hardware.gpus[0];
        assert_eq!(gpu.name, "NVIDIA RTX 4090");
        assert_eq!(gpu.vram_mib, Some(24564));
        assert_eq!(gpu.backend, "unknown");
        assert_eq!(gpu.used_mib, Some(1024.0));
        assert_eq!(gpu.util_pct, Some(12.5));
        assert_eq!(gpu.temp_c, Some(55.0));
        assert_eq!(gpu.power_w, Some(180.0));
        assert_eq!(status.hardware.gpu_note.as_deref(), Some("note"));
        assert_eq!(status.hardware.cpu.sockets, None);

        let multi_without_list = r#"{
          "hardware": {"gpu_mem_total": 51527024640, "ram_total": 34359738368},
          "hardware_static": {"gpu_name": "GPU A + GPU B", "gpu_count": 2}
        }"#;
        let status = parse_metrics_json(multi_without_list).unwrap();
        assert!(status.hardware.gpus.is_empty());
        assert_eq!(status.hardware.ram.total_bytes, Some(34_359_738_368));

        let only_static = r#"{"hardware_static": {"gpu_name": "NVIDIA RTX 4090", "gpu_count": 1}}"#;
        let status = parse_metrics_json(only_static).unwrap();
        assert_eq!(status.hardware.gpus.len(), 1);
        assert_eq!(status.hardware.gpus[0].vram_mib, None);
    }

    #[test]
    fn parses_snapshot_envelope_and_raw_snapshot() {
        let status = parse_snapshot_json(SNAPSHOT_JSON).unwrap();
        assert_eq!(status.service.as_deref(), Some(concat!("str", "ata")));
        assert_eq!(status.model.as_deref(), Some("qwen3-30b"));
        assert_eq!(status.engine, None);
        assert_eq!(status.readiness.model_loaded, Some(true));
        assert_eq!(status.readiness.vision_ready, Some(true));
        assert_eq!(status.readiness.ok, None);
        assert_eq!(status.hardware.gpus.len(), 1);
        let gpu = &status.hardware.gpus[0];
        assert_eq!(gpu.name, "NVIDIA RTX 6000");
        assert_eq!(gpu.vram_mib, Some(49140));
        assert_eq!(gpu.used_mib, Some(1024.0));
        assert_eq!(gpu.backend, "unknown");
        assert_eq!(status.hardware.ram.used_bytes, Some(9_126_805_504));
        assert_eq!(status.hardware.ram.total_bytes, Some(34_359_738_368));

        let raw = r#"{"schema_version": 1, "model": {"id": "m", "loaded": false, "vision": false}, "devices": [], "ram": {"used": 0, "total": 1073741824}}"#;
        let status = parse_snapshot_json(raw).unwrap();
        assert_eq!(status.model.as_deref(), Some("m"));
        assert_eq!(status.readiness.model_loaded, Some(false));
        assert!(status.hardware.gpus.is_empty());
        assert_eq!(status.hardware.ram.used_bytes, Some(0));
        assert_eq!(status.hardware.ram.total_bytes, Some(1_073_741_824));

        assert_eq!(
            parse_snapshot_json(r#"{"schema_version": 2, "snapshot": {}}"#),
            Err(StatusParseError::Invalid("schema_version"))
        );
        assert_eq!(
            parse_snapshot_json(r#"{"snapshot": []}"#),
            Err(StatusParseError::Invalid("snapshot"))
        );
    }

    #[test]
    fn dispatches_status_documents() {
        let doctor = parse_status_json(DOCTOR_JSON).unwrap();
        assert!(matches!(doctor, StatusDocument::Doctor(_)));
        let doctor_status = doctor.machine_status();
        assert_eq!(doctor_status.hardware.gpus.len(), 2);
        assert_eq!(doctor_status.readiness.engine_ready, Some(true));

        let v1 = parse_status_json(V1_STATUS_JSON).unwrap();
        assert!(matches!(v1, StatusDocument::V1Status(_)));
        assert_eq!(v1.machine_status().readiness.model_loaded, Some(true));

        let metrics = parse_status_json(METRICS_JSON).unwrap();
        assert!(matches!(metrics, StatusDocument::Metrics(_)));
        assert_eq!(metrics.machine_status().hardware.cpu.threads, Some(32));

        let snapshot = parse_status_json(SNAPSHOT_JSON).unwrap();
        assert!(matches!(snapshot, StatusDocument::Snapshot(_)));
        assert_eq!(
            snapshot.machine_status().service.as_deref(),
            Some(concat!("str", "ata"))
        );

        assert_eq!(
            parse_status_json(r#"{"hello": "world"}"#),
            Err(StatusParseError::Invalid("status document"))
        );
    }

    #[test]
    fn status_human_round_trip() {
        let status = sample_status();
        let expected = concat!("Service: str", "ata\n\
Model: qwen3-30b\n\
Engine: 8.0.0\n\
Backend: cuda\n\
Uptime: 42s\n\
Loaded: yes\n\
Ready: yes\n\
Engine ready: yes\n\
GPU ready: yes\n\
Vision ready: no\n\
GPU 0: NVIDIA RTX 6000 | 49140 MiB | backend cuda | used 1024 MiB | util 37.5% | temp 61 C | power 250.5 W | driver 580.95 | uuid GPU-0\n\
GPU 1: NVIDIA GB10 | unified memory | backend cuda\n\
CPU: AMD Ryzen 9 7950X | cores 16 | threads 32 | sockets 1 | numa_nodes 1\n\
RAM: 8.0 / 32.0 GiB");
        let text = format_status_human(&status);
        assert_eq!(text, expected);
        let parsed = parse_status_human(&text).unwrap();
        assert_eq!(parsed, status);
    }

    #[test]
    fn human_status_parser_is_tolerant_and_strict_where_needed() {
        let text = concat!(
            "\nnoise line\n\
Service: str",
            "ata\n\
Loaded: false\n\
Ready: unknown\n\
GPU ready: ?\n\
Vision ready: 1\n\
Backend: AMD\n\
GPU 0 : dummy\n\
GPU 2: Test Card | 8192 MiB | backend rocm\n\
CPU: cores 4 | threads 8\n\
RAM: ? / 16.0 GiB\n"
        );
        let status = parse_status_human(text).unwrap();
        assert_eq!(status.service.as_deref(), Some(concat!("str", "ata")));
        assert_eq!(status.readiness.model_loaded, Some(false));
        assert_eq!(status.readiness.ok, None);
        assert_eq!(status.readiness.gpu_ready, None);
        assert_eq!(status.readiness.vision_ready, Some(true));
        assert_eq!(status.hardware.backend.as_deref(), Some("hip"));
        assert_eq!(status.hardware.gpus.len(), 2);
        assert_eq!(status.hardware.gpus[0].index, 0);
        assert_eq!(status.hardware.gpus[0].name, "dummy");
        assert_eq!(status.hardware.gpus[0].vram_mib, None);
        assert_eq!(status.hardware.gpus[1].index, 2);
        assert_eq!(status.hardware.gpus[1].backend, "hip");
        assert_eq!(status.hardware.gpus[1].vram_mib, Some(8192));
        assert_eq!(status.hardware.cpu.cores, Some(4));
        assert_eq!(status.hardware.cpu.threads, Some(8));
        assert_eq!(status.hardware.cpu.name, None);
        assert_eq!(status.hardware.ram.used_bytes, None);
        assert_eq!(status.hardware.ram.total_bytes, Some(16 * (1u64 << 30)));

        assert_eq!(
            parse_status_human("hello world\nunknown: value"),
            Err(StatusParseError::Invalid("status text"))
        );
        assert_eq!(
            parse_status_human("Loaded: maybe"),
            Err(StatusParseError::Invalid("boolean"))
        );
        assert_eq!(
            parse_status_human("RAM: lots"),
            Err(StatusParseError::Invalid("RAM"))
        );
        assert_eq!(
            parse_status_human("GPU 0: card | 1 GiB | backend cuda"),
            Err(StatusParseError::Invalid("GPU memory"))
        );
        assert_eq!(
            parse_status_human("GPU 1024: card | 1 MiB | backend cuda"),
            Err(StatusParseError::Invalid("GPU index"))
        );
    }

    #[test]
    fn merges_doctor_metrics_and_snapshot() {
        let doctor = parse_doctor_json(DOCTOR_JSON).unwrap();
        let mut merged = MachineStatus::from(doctor);
        assert_eq!(merged.hardware.gpus.len(), 2);
        assert!(merged.hardware.gpus[0].used_mib.is_none());

        let metrics = parse_metrics_json(METRICS_JSON).unwrap();
        merged.merge_from(&metrics);
        assert_eq!(merged.model.as_deref(), Some("qwen3-30b"));
        assert_eq!(merged.engine.as_deref(), Some("8.0.0"));
        assert_eq!(merged.hardware.backend.as_deref(), Some("cuda"));
        assert_eq!(merged.hardware.gpus.len(), 2);
        assert_eq!(merged.hardware.gpus[0].backend, "cuda");
        assert_eq!(merged.hardware.gpus[0].vram_mib, Some(49140));
        assert_eq!(merged.hardware.gpus[0].used_mib, Some(1024.0));
        assert_eq!(merged.hardware.gpus[0].util_pct, Some(37.5));
        assert_eq!(merged.hardware.gpus[1].used_mib, Some(512.0));
        assert_eq!(
            merged.hardware.cpu.name.as_deref(),
            Some("AMD Ryzen 9 7950X")
        );
        assert_eq!(merged.hardware.ram.total_bytes, Some(34_359_738_368));
        assert_eq!(merged.readiness.ok, Some(true));
        assert_eq!(merged.readiness.engine_ready, Some(true));
        assert_eq!(merged.readiness.gpu_ready, Some(true));

        let snapshot = parse_snapshot_json(SNAPSHOT_JSON).unwrap();
        merged.merge_from(&snapshot);
        assert_eq!(merged.readiness.model_loaded, Some(true));
        assert_eq!(merged.readiness.vision_ready, Some(true));
        assert_eq!(merged.service.as_deref(), Some(concat!("str", "ata")));
        assert_eq!(merged.hardware.gpus[0].vram_mib, Some(49140));

        // Missing doctor fields are filled from a later source, and a GPU only in the later source
        // is appended and sorted.
        let mut base = MachineStatus::default();
        let mut other = MachineStatus::default();
        other.hardware.backend = Some("metal".to_string());
        other.hardware.gpus.push(GpuEntry {
            index: 3,
            name: "GPU 3".to_string(),
            vram_mib: Some(1024),
            backend: "metal".to_string(),
            ..GpuEntry::default()
        });
        other.readiness.model_loaded = Some(true);
        base.merge_from(&other);
        assert_eq!(base.hardware.backend.as_deref(), Some("metal"));
        assert_eq!(base.hardware.gpus.len(), 1);
        assert_eq!(base.readiness.model_loaded, Some(true));
    }

    #[test]
    fn sanitizes_untrusted_strings() {
        let status = parse_v1_status_json(
            r#"{"service": "bad\u001bname", "model": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "loaded": true, "machine": {"gpu": {"name": " \u0007 "}}}"#,
        )
        .unwrap();
        assert_eq!(status.service.as_deref(), Some("bad name"));
        assert_eq!(status.model.map(|model| model.chars().count()), Some(128));
        assert!(status.hardware.gpus.is_empty());

        let report = parse_doctor_json(
            r#"{"ok": true, "report": {"components": [{"name": "x", "status": "ok", "path": "/tmp/\u001b[31m"}], "issues": []}}"#,
        )
        .unwrap();
        assert_eq!(report.components[0].path.as_deref(), Some("/tmp/ [31m"));
    }

    #[test]
    fn machine_status_json_round_trip() {
        let status = sample_status();
        let json = status.to_json().unwrap();
        let parsed = parse_machine_status_json(&json).unwrap();
        assert_eq!(parsed, status);
        let pretty = status.to_json_pretty().unwrap();
        assert!(pretty.contains("\"vram_mib\": null"));
        assert!(pretty.contains("\"backend\": \"cuda\""));
        assert!(parse_machine_status_json(&pretty).is_ok());
        assert_eq!(
            parse_machine_status_json(r#"{"schema_version": 2}"#),
            Err(StatusParseError::Invalid("schema_version"))
        );

        let report = parse_doctor_json(DOCTOR_JSON).unwrap();
        let json = report.to_json().unwrap();
        let parsed: DoctorReport = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, report);
    }
}
