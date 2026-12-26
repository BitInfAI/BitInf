//! Pure monitor telemetry aggregation for reference's Monitor data model.
//!
//! The input shapes follow reference's `GET /metrics` JSON payload (and the monitor-relevant subset of
//! `/v1/status`). This module has no I/O, clocks, or background sampling: callers pass a parsed
//! `serde_json::Value` or JSON string and receive a serializable snapshot. Missing readings remain
//! `None`; they are never turned into zeroes. The main reference functions are
//! `terminal/reference_cli/overview.py::build` and `terminal/reference_cli/overview.py::_cards`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Number of history samples kept by reference's monitor.
pub const HISTORY_LIMIT: usize = 60;
/// Bytes in one GiB (binary gigabyte), matching reference's overview model.
pub const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Overall monitor state derived from the live state, queue depth, and engine error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "PascalCase")]
pub enum MonitorState {
    #[default]
    Idle,
    Reading,
    Generating,
    Queued,
    Error,
}

impl MonitorState {
    /// Whether a request is actively reading or generating tokens.
    pub fn is_active(self) -> bool {
        matches!(self, Self::Reading | Self::Generating)
    }
}

/// One graphics card's readings when the server reports at least two cards.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct GpuCardSnapshot {
    pub index: Option<u64>,
    pub name: Option<String>,
    pub util_pct: Option<f64>,
    pub mem_used_gib: Option<f64>,
    pub mem_total_gib: Option<f64>,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub pcie_gen: Option<f64>,
    pub pcie_gen_max: Option<f64>,
    pub pcie_width: Option<f64>,
    pub pcie_width_max: Option<f64>,
}

/// GPU readings and the last [`HISTORY_LIMIT`] samples of each series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct GpuSnapshot {
    pub name: Option<String>,
    pub count: Option<f64>,
    pub util_pct: Option<f64>,
    pub util_history_pct: Vec<Option<f64>>,
    pub vram_used_gib: Option<f64>,
    pub vram_total_gib: Option<f64>,
    pub vram_history_gib: Vec<Option<f64>>,
    pub temp_c: Option<f64>,
    pub temp_history_c: Vec<Option<f64>>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub power_history_w: Vec<Option<f64>>,
    pub pcie_rx_mb_s: Option<f64>,
    pub pcie_rx_history_mb_s: Vec<Option<f64>>,
    pub pcie_gen: Option<f64>,
    pub pcie_gen_max: Option<f64>,
    pub pcie_width: Option<f64>,
    pub pcie_width_max: Option<f64>,
    pub cards: Vec<GpuCardSnapshot>,
}

/// CPU load, topology facts, and load history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct CpuSnapshot {
    pub load_pct: Option<f64>,
    pub load_history_pct: Vec<Option<f64>>,
    pub cores: Option<f64>,
    pub threads: Option<f64>,
    pub sockets: Option<f64>,
    pub numa_nodes: Option<f64>,
}

/// System memory in GiB.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RamSnapshot {
    pub used_gib: Option<f64>,
    pub total_gib: Option<f64>,
}

/// Disk throughput and read history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DiskSnapshot {
    pub read_mb_s: Option<f64>,
    pub write_mb_s: Option<f64>,
    pub read_history_mb_s: Vec<Option<f64>>,
}

/// The complete hardware slice of the monitor snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct HardwareSnapshot {
    pub gpu: GpuSnapshot,
    pub cpu: CpuSnapshot,
    pub ram: RamSnapshot,
    pub disk: DiskSnapshot,
}

/// Expert residency computed from `expert_slots / experts`.
///
/// `fraction` and `percent` are clamped to the progress-bar range `[0, 1]` / `[0, 100]`; this is
/// the same range used by the console `bar()` helper and the browser progress bars. A missing,
/// non-numeric, non-finite, or non-positive expert total yields `None`, rendered as `--`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ExpertResidency {
    pub slots: Option<f64>,
    pub experts: Option<f64>,
    pub fraction: Option<f64>,
    pub percent: Option<f64>,
}

impl ExpertResidency {
    /// Compute residency from the engine's `expert_slots` and `experts` readings.
    pub fn from_counts(slots: Option<f64>, experts: Option<f64>) -> Self {
        let fraction = expert_residency_fraction(slots, experts);
        Self {
            slots,
            experts,
            fraction,
            percent: fraction.map(|value| value * 100.0),
        }
    }

    /// Number of filled cells in a bar of `width` cells, using ties-to-even rounding like
    /// Python's `round()` in reference's console `bar()` helper.
    pub fn bar_cells(&self, width: usize) -> Option<usize> {
        self.fraction.map(|fraction| bar_cells(fraction, width))
    }

    /// Human-readable integer percentage, or `--` when there is no valid reading.
    pub fn percent_text(&self) -> String {
        format_percent(self.percent)
    }
}

/// Engine/model facts carried by the monitor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct EngineSnapshot {
    pub model: Option<String>,
    pub version: Option<String>,
    pub max_context: Option<f64>,
    pub expert_slots: Option<f64>,
    pub experts: Option<f64>,
    pub expert_cache_mib: Option<f64>,
    pub expert_cache_gib: Option<f64>,
    pub error: Option<String>,
    pub expert_residency: ExpertResidency,
}

/// One recent request row (newest first, as in reference's `/metrics` payload).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct RecentRequest {
    pub time: Option<f64>,
    /// `Done`, `Stopped`, or `Error`.
    pub state: String,
    pub prompt_tokens: Option<f64>,
    pub reused_tokens: Option<f64>,
    pub output_tokens: Option<f64>,
    pub tps: Option<f64>,
    pub duration_s: Option<f64>,
}

/// Aggregated monitor snapshot built from a single `/metrics` or status-like JSON value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct MonitorSnapshot {
    pub sampled_at: Option<f64>,
    pub state: MonitorState,
    pub state_raw: String,
    pub queued: u64,
    pub progress_done: Option<f64>,
    pub progress_total: Option<f64>,
    pub context_used: Option<f64>,
    pub context_max: Option<f64>,
    pub speed_tok_s: Option<f64>,
    pub speed_note: Option<String>,
    pub speed_history: Vec<Option<f64>>,
    pub hardware: HardwareSnapshot,
    pub engine: EngineSnapshot,
    pub recent: Vec<RecentRequest>,
}

/// Clamp a `slots / experts` ratio into the progress-bar range `[0, 1]`.
///
/// Invalid counts (missing slots, missing/non-positive/non-finite experts, non-finite slots) return
/// `None`. Negative slots clamp to zero and over-capacity residency clamps to one, matching the
/// bar's clamping semantics.
pub fn expert_residency_fraction(slots: Option<f64>, experts: Option<f64>) -> Option<f64> {
    let slots = slots.filter(|value| value.is_finite())?;
    let experts = experts.filter(|value| value.is_finite() && *value > 0.0)?;
    Some((slots / experts).clamp(0.0, 1.0))
}

/// Expert residency as a clamped percentage in `[0, 100]`, or `None` for an invalid reading.
pub fn expert_residency_percent(slots: Option<f64>, experts: Option<f64>) -> Option<f64> {
    expert_residency_fraction(slots, experts).map(|fraction| fraction * 100.0)
}

/// Filled-cell count for set expert residency in a bar of `width` cells.
pub fn expert_residency_bar_cells(
    slots: Option<f64>,
    experts: Option<f64>,
    width: usize,
) -> Option<usize> {
    expert_residency_fraction(slots, experts).map(|fraction| bar_cells(fraction, width))
}

/// Format an already-percentage value (`32.1` -> `"32%"`). Missing or non-finite values render as
/// `"--"`, matching reference's console monitor convention for unreported readings.
pub fn format_percent(percent: Option<f64>) -> String {
    match percent {
        Some(value) if value.is_finite() => {
            let rounded = value.round_ties_even();
            let rounded = if rounded == 0.0 { 0.0 } else { rounded };
            format!("{rounded:.0}%")
        }
        _ => "--".to_owned(),
    }
}

/// Format expert residency directly from slot and expert counts.
pub fn format_expert_residency_percent(slots: Option<f64>, experts: Option<f64>) -> String {
    format_percent(expert_residency_percent(slots, experts))
}

/// Aggregate a parsed `/metrics` JSON value, or a status-like object, into a monitor snapshot.
///
/// The `/metrics` shape is preferred when `live` is an object, or when engine/hardware objects are
/// present. reference's `/v1/status` shape (`machine`, `vram`, `cache_max_tokens`, `activity`, ...)
/// and the minimal BitInf status shape are mapped through the status path. Values that do not
/// resemble either shape return `None`.
pub fn aggregate_monitor_metrics(value: &Value) -> Option<MonitorSnapshot> {
    let root = value.as_object()?;
    if root.is_empty() {
        return None;
    }

    let live = root.get("live").and_then(Value::as_object);
    if live.is_some() {
        return Some(aggregate_metrics(root));
    }
    let has_metrics_shape = live.is_some()
        || root.get("engine").is_some_and(Value::is_object)
        || root.get("hardware").is_some_and(Value::is_object)
        || root.contains_key("hardware_static")
        || root.contains_key("history");
    let has_status_shape = root.contains_key("machine")
        || root.contains_key("vram")
        || root.contains_key("activity")
        || root.contains_key("cache_max_tokens")
        || root.get("engine").is_some_and(Value::is_string);

    if has_metrics_shape && !has_status_shape {
        Some(aggregate_metrics(root))
    } else if has_status_shape || looks_like_status(root) {
        Some(aggregate_status(root))
    } else if has_metrics_shape {
        Some(aggregate_metrics(root))
    } else {
        None
    }
}

/// Parse a JSON string and aggregate it as a monitor snapshot.
///
/// Returns `Ok(None)` when the JSON is valid but does not look like a metrics/status payload.
pub fn aggregate_monitor_json(json: &str) -> Result<Option<MonitorSnapshot>, serde_json::Error> {
    let value: Value = serde_json::from_str(json)?;
    Ok(aggregate_monitor_metrics(&value))
}

fn looks_like_status(root: &Map<String, Value>) -> bool {
    const KEYS: &[&str] = &[
        "service",
        "model",
        "status",
        "state",
        "loaded",
        "live",
        "engine",
        "hardware",
        "hardware_static",
        "machine",
        "vram",
        "activity",
        "cache_max_tokens",
        "history",
        "requests",
        "gpu_util",
        "cpu",
        "expert_slots",
    ];
    KEYS.iter().any(|key| root.contains_key(*key))
}

fn aggregate_metrics(root: &Map<String, Value>) -> MonitorSnapshot {
    let live = map_at(root, "live");
    let engine_map = map_at(root, "engine");
    let hardware = map_at(root, "hardware");
    let hardware_static = map_at(root, "hardware_static");
    let history = map_at(root, "history");
    let totals = map_at(root, "totals");
    let recent_map = root.get("requests").and_then(Value::as_array);

    let engine = engine_from_map(engine_map);
    let state_raw = live
        .and_then(|map| map.get("state"))
        .and_then(value_text)
        .unwrap_or_else(|| "idle".to_owned());
    let queued = live
        .and_then(|map| num_at(map, "queued"))
        .unwrap_or(0.0)
        .max(0.0) as u64;
    let error = engine.error.is_some() || state_raw == "error";
    let state = classify_state(&state_raw, queued, error);

    let prompt_read = live.and_then(|map| num_at(map, "prompt_read"));
    let prompt_total = live.and_then(|map| num_at(map, "prompt_total"));
    let generated = live.and_then(|map| num_at(map, "generated"));
    let max_tokens = live.and_then(|map| num_at(map, "max_tokens"));
    let (progress_done, progress_total) = if state == MonitorState::Reading
        && prompt_total.is_some_and(|total| total != 0.0)
    {
        (Some(prompt_read.unwrap_or(0.0)), prompt_total)
    } else if state == MonitorState::Generating && max_tokens.is_some_and(|total| total != 0.0) {
        (Some(generated.unwrap_or(0.0)), max_tokens)
    } else {
        (None, None)
    };

    let recent = recent_from(recent_map);
    let live_prompt = live.and_then(|map| num_at(map, "prompt_tokens"));
    let live_generated = live.and_then(|map| num_at(map, "generated"));
    let context_used = if state.is_active() && live_prompt.is_some() && live_generated.is_some() {
        Some(live_prompt.unwrap_or(0.0) + live_generated.unwrap_or(0.0))
    } else {
        context_from_last(recent_map)
    };
    let context_max = engine.max_context;

    let tok_s_history = series(history, "tok_s", 1.0);
    let (speed_tok_s, speed_note) = match state {
        MonitorState::Generating if num_at_opt(live, "tok_s").is_some() => {
            (num_at_opt(live, "tok_s"), Some("now".to_owned()))
        }
        MonitorState::Reading if num_at_opt(live, "prefill_tok_s_mean").is_some() => (
            num_at_opt(live, "prefill_tok_s_mean"),
            Some("reading the prompt".to_owned()),
        ),
        _ => {
            if let Some(speed) = run_average_speed(totals) {
                (Some(speed), Some("average of the run".to_owned()))
            } else if let Some(speed) = first_request(recent_map).and_then(request_speed) {
                (Some(speed), Some("last request".to_owned()))
            } else {
                (None, None)
            }
        }
    };

    let hardware = hardware_from_maps(hardware, hardware_static, history);

    MonitorSnapshot {
        sampled_at: num_at(root, "time"),
        state,
        state_raw,
        queued,
        progress_done,
        progress_total,
        context_used,
        context_max,
        speed_tok_s,
        speed_note,
        speed_history: tok_s_history,
        hardware,
        engine,
        recent,
    }
}

fn aggregate_status(root: &Map<String, Value>) -> MonitorSnapshot {
    let live = map_at(root, "live");
    let engine_object = root.get("engine").and_then(Value::as_object);
    let mut engine = engine_from_map_or_empty(engine_object);

    if engine.model.is_none() {
        engine.model = root.get("model").and_then(value_text);
    }
    if engine.max_context.is_none() {
        engine.max_context = num_at(root, "cache_max_tokens").or_else(|| {
            root.get("context")
                .and_then(Value::as_object)
                .and_then(|context| {
                    num_at(context, "max_positions").or_else(|| num_at(context, "size"))
                })
        });
    }
    if let Some(vram) = map_at(root, "vram") {
        if engine.expert_slots.is_none() {
            engine.expert_slots = num_at(vram, "expert_slots");
        }
        if engine.experts.is_none() {
            engine.experts = num_at(vram, "experts");
        }
        if engine.expert_cache_mib.is_none() {
            engine.expert_cache_mib = num_at(vram, "expert_cache_mib");
        }
    }
    if engine.expert_slots.is_none() {
        engine.expert_slots = num_at(root, "expert_slots");
    }
    if engine.experts.is_none() {
        engine.experts = num_at(root, "experts");
    }
    if engine.expert_cache_mib.is_none() {
        engine.expert_cache_mib = num_at(root, "expert_cache_mib");
    }
    if engine.version.is_none() {
        engine.version = root
            .get("engine")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .or_else(|| root.get("version").and_then(value_text));
    }
    finalize_engine(&mut engine);

    let activity_in_flight = root
        .get("activity")
        .and_then(Value::as_object)
        .and_then(|activity| num_at(activity, "in_flight"))
        .unwrap_or(0.0);
    let state_raw = live
        .and_then(|map| map.get("state"))
        .and_then(value_text)
        .or_else(|| root.get("state").and_then(value_text))
        .or_else(|| {
            root.get("status")
                .and_then(value_text)
                .filter(|status| status != "ok" && status != "healthy")
        })
        .unwrap_or_else(|| {
            if activity_in_flight > 0.0 {
                "generating".to_owned()
            } else {
                "idle".to_owned()
            }
        });
    let queued = live
        .and_then(|map| num_at(map, "queued"))
        .or_else(|| num_at(root, "queued"))
        .unwrap_or(0.0)
        .max(0.0) as u64;
    let error = engine.error.is_some() || state_raw == "error";
    let state = classify_state(&state_raw, queued, error);

    let recent_map = root.get("requests").and_then(Value::as_array);
    let recent = recent_from(recent_map);
    let progress_done = live.and_then(|map| num_at(map, "prompt_read"));
    let progress_total = live.and_then(|map| num_at(map, "prompt_total"));
    let context_used = if let (Some(_), Some(prompt), Some(generated)) = (
        live,
        live.and_then(|map| num_at(map, "prompt_tokens")),
        live.and_then(|map| num_at(map, "generated")),
    ) {
        if state.is_active() {
            Some(prompt + generated)
        } else {
            context_from_last(recent_map)
        }
    } else {
        context_from_last(recent_map)
    };
    let context_max = engine.max_context;
    let speed_tok_s = live
        .and_then(|map| num_at(map, "tok_s"))
        .or_else(|| {
            live.and_then(|map| num_at(map, "prefill_tok_s_mean"))
                .filter(|_| state == MonitorState::Reading)
        })
        .or_else(|| run_average_speed(map_at(root, "totals")))
        .or_else(|| first_request(recent_map).and_then(request_speed));
    let speed_note = if live.and_then(|map| num_at(map, "tok_s")).is_some() {
        Some("now".to_owned())
    } else if state == MonitorState::Reading
        && live
            .and_then(|map| num_at(map, "prefill_tok_s_mean"))
            .is_some()
    {
        Some("reading the prompt".to_owned())
    } else if run_average_speed(map_at(root, "totals")).is_some() {
        Some("average of the run".to_owned())
    } else if first_request(recent_map).and_then(request_speed).is_some() {
        Some("last request".to_owned())
    } else {
        None
    };
    let history = map_at(root, "history");

    let mut hardware = if let Some(hardware) = map_at(root, "hardware") {
        hardware_from_maps(Some(hardware), map_at(root, "hardware_static"), history)
    } else {
        let mut synthesized_hardware = Map::new();
        let mut synthesized_static = Map::new();
        if let Some(gpu) = root
            .get("machine")
            .and_then(Value::as_object)
            .and_then(|machine| map_at(machine, "gpu"))
        {
            copy_value(gpu, "name", &mut synthesized_static, "gpu_name");
            copy_num(gpu, "util_pct", &mut synthesized_hardware, "gpu_util");
            copy_scaled(
                gpu,
                "used_mib",
                &mut synthesized_hardware,
                "gpu_mem_used",
                1024.0 * 1024.0,
            );
            copy_scaled(
                gpu,
                "total_mib",
                &mut synthesized_hardware,
                "gpu_mem_total",
                1024.0 * 1024.0,
            );
            copy_num(gpu, "temp_c", &mut synthesized_hardware, "gpu_temp");
            copy_num(gpu, "power_w", &mut synthesized_hardware, "gpu_power");
            copy_num(
                gpu,
                "power_limit_w",
                &mut synthesized_hardware,
                "gpu_power_limit",
            );
            copy_num(gpu, "pcie_gen", &mut synthesized_hardware, "gpu_pcie_gen");
            copy_num(
                gpu,
                "pcie_gen_max",
                &mut synthesized_hardware,
                "gpu_pcie_gen_max",
            );
            copy_num(
                gpu,
                "pcie_width",
                &mut synthesized_hardware,
                "gpu_pcie_width",
            );
            copy_num(
                gpu,
                "pcie_width_max",
                &mut synthesized_hardware,
                "gpu_pcie_width_max",
            );
            copy_num(
                gpu,
                "pcie_rx_mb",
                &mut synthesized_hardware,
                "gpu_pcie_rx_mb",
            );
        }
        if let Some(ram) = root
            .get("machine")
            .and_then(Value::as_object)
            .and_then(|machine| map_at(machine, "ram"))
        {
            copy_scaled(ram, "used_gib", &mut synthesized_hardware, "ram_used", GIB);
            copy_scaled(
                ram,
                "total_gib",
                &mut synthesized_hardware,
                "ram_total",
                GIB,
            );
        }
        for key in [
            "gpu_util",
            "gpu_mem_used",
            "gpu_mem_total",
            "gpu_temp",
            "gpu_power",
            "gpu_power_limit",
            "gpu_pcie_rx_mb",
            "gpu_pcie_gen",
            "gpu_pcie_gen_max",
            "gpu_pcie_width",
            "gpu_pcie_width_max",
            "cpu",
            "cpu_pct",
            "ram_used",
            "ram_total",
            "disk_read_mb",
            "disk_write_mb",
        ] {
            if !synthesized_hardware.contains_key(key) {
                if let Some(value) = root.get(key) {
                    synthesized_hardware.insert(key.to_owned(), value.clone());
                }
            }
        }
        if let Some(static_map) = map_at(root, "hardware_static") {
            synthesized_static.extend(static_map.clone());
        }
        hardware_from_maps(
            Some(&synthesized_hardware),
            Some(&synthesized_static),
            history,
        )
    };
    hardware.disk.write_mb_s = hardware
        .disk
        .write_mb_s
        .or_else(|| num_at(root, "disk_write_mb"));

    let speed_history = series(history, "tok_s", 1.0);
    MonitorSnapshot {
        sampled_at: num_at(root, "time").or_else(|| {
            root.get("machine")
                .and_then(Value::as_object)
                .and_then(|machine| num_at(machine, "at"))
        }),
        state,
        state_raw,
        queued,
        progress_done,
        progress_total,
        context_used,
        context_max,
        speed_tok_s,
        speed_note,
        speed_history,
        hardware,
        engine,
        recent,
    }
}

fn classify_state(state_raw: &str, queued: u64, error: bool) -> MonitorState {
    if error {
        MonitorState::Error
    } else if state_raw == "reading" {
        MonitorState::Reading
    } else if state_raw == "generating" {
        MonitorState::Generating
    } else if queued > 0 {
        MonitorState::Queued
    } else {
        MonitorState::Idle
    }
}

fn engine_from_map(engine: Option<&Map<String, Value>>) -> EngineSnapshot {
    engine_from_map_or_empty(engine)
}

fn engine_from_map_or_empty(engine: Option<&Map<String, Value>>) -> EngineSnapshot {
    let mut snapshot = EngineSnapshot {
        model: engine.and_then(|map| map.get("model")).and_then(value_text),
        version: engine
            .and_then(|map| map.get("version"))
            .and_then(value_text),
        max_context: engine.and_then(|map| num_at(map, "max_context")),
        expert_slots: engine.and_then(|map| num_at(map, "expert_slots")),
        experts: engine.and_then(|map| num_at(map, "experts")),
        expert_cache_mib: engine.and_then(|map| num_at(map, "expert_cache_mib")),
        ..EngineSnapshot::default()
    };
    snapshot.error = engine
        .and_then(|map| map.get("error"))
        .filter(|value| is_truthy(value))
        .map(|value| match value {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        });
    finalize_engine(&mut snapshot);
    snapshot
}

fn finalize_engine(engine: &mut EngineSnapshot) {
    engine.expert_cache_gib = engine.expert_cache_mib.map(|mib| mib / 1024.0);
    engine.expert_residency = ExpertResidency::from_counts(engine.expert_slots, engine.experts);
}

fn hardware_from_maps(
    hw: Option<&Map<String, Value>>,
    hardware_static: Option<&Map<String, Value>>,
    history: Option<&Map<String, Value>>,
) -> HardwareSnapshot {
    let hw = hw.cloned().unwrap_or_default();
    let hardware_static = hardware_static.cloned().unwrap_or_default();
    let history = history.cloned().unwrap_or_default();

    let vram_total = {
        let from_hw = num_at(&hw, "gpu_mem_total").map(|value| value / GIB);
        if from_hw == Some(0.0) {
            num_at(&hardware_static, "gpu_vram_total_mib")
                .filter(|value| *value != 0.0)
                .map(|mib| mib / 1024.0)
        } else {
            from_hw
        }
    };
    let pcie_gen = num_at(&hw, "gpu_pcie_gen").or_else(|| num_at(&hw, "gpu_pcie_gen_max"));

    let gpu = GpuSnapshot {
        name: hardware_static.get("gpu_name").and_then(value_text),
        count: num_at(&hardware_static, "gpu_count"),
        util_pct: num_at(&hw, "gpu_util"),
        util_history_pct: series(Some(&history), "gpu_util", 1.0),
        vram_used_gib: num_at(&hw, "gpu_mem_used").map(|value| value / GIB),
        vram_total_gib: vram_total,
        vram_history_gib: series(Some(&history), "gpu_mem_used", GIB),
        temp_c: num_at(&hw, "gpu_temp"),
        temp_history_c: series(Some(&history), "gpu_temp", 1.0),
        power_w: num_at(&hw, "gpu_power"),
        power_limit_w: num_at(&hw, "gpu_power_limit"),
        power_history_w: series(Some(&history), "gpu_power", 1.0),
        pcie_rx_mb_s: num_at(&hw, "gpu_pcie_rx_mb"),
        pcie_rx_history_mb_s: series(Some(&history), "gpu_pcie_rx_mb", 1.0),
        pcie_gen,
        pcie_gen_max: num_at(&hw, "gpu_pcie_gen_max"),
        pcie_width: num_at(&hw, "gpu_pcie_width"),
        pcie_width_max: num_at(&hw, "gpu_pcie_width_max"),
        cards: cards_from(&hw),
    };

    let cpu_load = {
        let cpu_pct = num_at(&hw, "cpu_pct");
        if cpu_pct.is_some() {
            cpu_pct
        } else {
            num_at(&hw, "cpu")
        }
    };
    let cpu = CpuSnapshot {
        load_pct: cpu_load,
        load_history_pct: series(Some(&history), "cpu", 1.0),
        cores: num_at(&hardware_static, "cores"),
        threads: num_at(&hardware_static, "threads"),
        sockets: num_at(&hardware_static, "sockets"),
        numa_nodes: num_at(&hardware_static, "numa_nodes"),
    };

    let ram = RamSnapshot {
        used_gib: num_at(&hw, "ram_used").map(|value| value / GIB),
        total_gib: num_at(&hw, "ram_total").map(|value| value / GIB),
    };
    let disk = DiskSnapshot {
        read_mb_s: num_at(&hw, "disk_read_mb"),
        write_mb_s: num_at(&hw, "disk_write_mb"),
        read_history_mb_s: series(Some(&history), "disk_read_mb", 1.0),
    };

    HardwareSnapshot {
        gpu,
        cpu,
        ram,
        disk,
    }
}

fn cards_from(hw: &Map<String, Value>) -> Vec<GpuCardSnapshot> {
    let Some(raw) = hw.get("gpus").and_then(Value::as_array) else {
        return Vec::new();
    };
    let cards: Vec<GpuCardSnapshot> = raw
        .iter()
        .take(16)
        .filter_map(Value::as_object)
        .map(|card| GpuCardSnapshot {
            index: card.get("index").and_then(Value::as_u64),
            name: card.get("name").and_then(value_text),
            util_pct: num_at(card, "util"),
            mem_used_gib: num_at(card, "mem_used").map(|value| value / GIB),
            mem_total_gib: num_at(card, "mem_total").map(|value| value / GIB),
            temp_c: num_at(card, "temp"),
            power_w: num_at(card, "power"),
            power_limit_w: num_at(card, "power_limit"),
            pcie_gen: num_at(card, "pcie_gen"),
            pcie_gen_max: num_at(card, "pcie_gen_max"),
            pcie_width: num_at(card, "pcie_width"),
            pcie_width_max: num_at(card, "pcie_width_max"),
        })
        .collect();
    if cards.len() >= 2 {
        cards
    } else {
        Vec::new()
    }
}

fn recent_from(requests: Option<&Vec<Value>>) -> Vec<RecentRequest> {
    requests
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .take(6)
        .map(|request| {
            let finish = request
                .get("finish_reason")
                .filter(|value| is_truthy(value))
                .or_else(|| request.get("finish"))
                .and_then(Value::as_str);
            let state = if request.get("error").is_some_and(is_truthy) {
                "Error"
            } else if matches!(finish, Some("cancelled" | "error" | "abort")) {
                "Stopped"
            } else {
                "Done"
            };
            RecentRequest {
                time: num_at(request, "time"),
                state: state.to_owned(),
                prompt_tokens: num_at(request, "prompt_tokens"),
                reused_tokens: num_at(request, "reused"),
                output_tokens: num_at(request, "output_tokens"),
                tps: request_speed(request),
                duration_s: num_at(request, "duration_s"),
            }
        })
        .collect()
}

fn request_speed(request: &Map<String, Value>) -> Option<f64> {
    if let Some(speed) = num_at(request, "decode_tok_s") {
        return Some(speed);
    }
    let output = num_at(request, "output_tokens")?;
    let decode_ms = num_at(request, "decode_ms")?;
    if output >= 2.0 && decode_ms > 0.0 {
        Some(round_one_decimal(output / (decode_ms / 1000.0)))
    } else {
        None
    }
}

fn run_average_speed(totals: Option<&Map<String, Value>>) -> Option<f64> {
    let totals = totals?;
    let output = num_at(totals, "output_tokens")?;
    let decode_ms = num_at(totals, "decode_ms")?;
    if output >= 2.0 && decode_ms > 0.0 {
        Some(round_one_decimal(output / (decode_ms / 1000.0)))
    } else {
        None
    }
}

fn round_one_decimal(value: f64) -> f64 {
    (value * 10.0).round_ties_even() / 10.0
}

fn context_from_last(requests: Option<&Vec<Value>>) -> Option<f64> {
    let last = first_request(requests)?;
    Some(num_at(last, "prompt_tokens")? + num_at(last, "output_tokens")?)
}

fn first_request(requests: Option<&Vec<Value>>) -> Option<&Map<String, Value>> {
    requests?.iter().find_map(Value::as_object)
}

fn bar_cells(fraction: f64, width: usize) -> usize {
    let cells = (fraction.clamp(0.0, 1.0) * width as f64).round_ties_even();
    (cells.max(0.0) as usize).min(width)
}

fn series(history: Option<&Map<String, Value>>, key: &str, scale: f64) -> Vec<Option<f64>> {
    let Some(raw) = history
        .and_then(|history| history.get(key))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let start = raw.len().saturating_sub(HISTORY_LIMIT);
    raw[start..]
        .iter()
        .map(|value| as_number(value).map(|number| number / scale))
        .collect()
}

fn map_at<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a Map<String, Value>> {
    map.get(key).and_then(Value::as_object)
}

fn num_at(map: &Map<String, Value>, key: &str) -> Option<f64> {
    as_number(map.get(key)?)
}

fn num_at_opt(map: Option<&Map<String, Value>>, key: &str) -> Option<f64> {
    map.and_then(|map| num_at(map, key))
}

fn as_number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64().filter(|number| number.is_finite()),
        _ => None,
    }
}

fn value_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        Value::Bool(flag) => Some(flag.to_string()),
        _ => None,
    }
}

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(values) => !values.is_empty(),
        Value::Object(values) => !values.is_empty(),
    }
}

fn copy_value(
    source: &Map<String, Value>,
    source_key: &str,
    target: &mut Map<String, Value>,
    target_key: &str,
) {
    if let Some(value) = source.get(source_key) {
        target.insert(target_key.to_owned(), value.clone());
    }
}

fn copy_num(
    source: &Map<String, Value>,
    source_key: &str,
    target: &mut Map<String, Value>,
    target_key: &str,
) {
    if let Some(value) = num_at(source, source_key) {
        target.insert(target_key.to_owned(), Value::from(value));
    }
}

fn copy_scaled(
    source: &Map<String, Value>,
    source_key: &str,
    target: &mut Map<String, Value>,
    target_key: &str,
    scale: f64,
) {
    if let Some(value) = num_at(source, source_key) {
        target.insert(target_key.to_owned(), Value::from(value * scale));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const GIB_U64: u64 = 1 << 30;

    fn history(base: f64, amplitude: f64) -> Vec<f64> {
        (0..60)
            .map(|index| base + amplitude * ((index * 7) % 5) as f64 / 4.0)
            .collect()
    }

    fn metrics(state: &str) -> Value {
        json!({
            "time": 1_700_000_000.5,
            "engine": {
                "model": "IQ3_S",
                "max_context": 131072,
                "expert_slots": 1644,
                "experts": 5120,
                "expert_cache_mib": 3280
            },
            "live": {
                "state": state,
                "queued": 0,
                "prompt_read": if state == "reading" { Some(35610) } else { None },
                "prompt_total": if state == "reading" { Some(36742) } else { None },
                "prompt_tokens": 36742,
                "generated": if state == "generating" { 120 } else { 0 },
                "max_tokens": 4096,
                "tok_s": if state == "generating" { Some(50.4) } else { None },
                "prefill_tok_s_mean": 820.0
            },
            "hardware": {
                "gpu_util": 88,
                "gpu_mem_used": 11.2 * GIB,
                "gpu_mem_total": 12.0 * GIB,
                "gpu_temp": 54,
                "gpu_power": 114,
                "gpu_power_limit": 250,
                "gpu_pcie_rx_mb": 18237,
                "gpu_pcie_gen": 4,
                "gpu_pcie_width": 16,
                "cpu": 14,
                "ram_used": 58.5 * GIB,
                "ram_total": 63.0 * GIB,
                "disk_read_mb": 0.1,
                "disk_write_mb": 0.0
            },
            "hardware_static": {
                "gpu_name": "RTX 5070",
                "gpu_count": 1,
                "cores": 6,
                "threads": 12
            },
            "history": {
                "tok_s": history(40.0, 10.0),
                "gpu_util": history(80.0, 10.0),
                "gpu_mem_used": vec![11.2 * GIB; 60],
                "gpu_temp": vec![54.0; 60],
                "gpu_power": history(110.0, 10.0),
                "gpu_pcie_rx_mb": history(10000.0, 9000.0),
                "cpu": history(10.0, 8.0),
                "disk_read_mb": history(0.0, 3.0)
            },
            "requests": [
                {
                    "id": "a",
                    "time": 1_699_999_995.0,
                    "duration_s": 429.8,
                    "finish_reason": "stop",
                    "prompt_tokens": 17183,
                    "reused": 0,
                    "output_tokens": 19511,
                    "decode_ms": 386000
                },
                {
                    "id": "b",
                    "time": 1_699_999_991.0,
                    "duration_s": 4.0,
                    "finish_reason": "stop",
                    "prompt_tokens": 626,
                    "reused": 0,
                    "output_tokens": 11,
                    "decode_ms": 410
                }
            ],
            "totals": {
                "requests": 12,
                "prompt_tokens": 90000,
                "reused": 5000,
                "output_tokens": 40000,
                "prompt_ms": 120000.0,
                "decode_ms": 1000000.0
            }
        })
    }

    #[test]
    fn expert_residency_matches_slots_over_experts() {
        let residency = ExpertResidency::from_counts(Some(1644.0), Some(5120.0));
        assert_eq!(residency.fraction, Some(1644.0 / 5120.0));
        assert_eq!(residency.percent, Some(1644.0 / 5120.0 * 100.0));
        assert_eq!(residency.bar_cells(10), Some(3));
        assert_eq!(residency.percent_text(), "32%");
        assert_eq!(
            expert_residency_bar_cells(Some(1644.0), Some(5120.0), 10),
            Some(3)
        );
    }

    #[test]
    fn expert_residency_clamps_and_rejects_invalid_readings() {
        assert_eq!(expert_residency_fraction(Some(15.0), Some(10.0)), Some(1.0));
        assert_eq!(
            expert_residency_percent(Some(15.0), Some(10.0)),
            Some(100.0)
        );
        assert_eq!(
            expert_residency_bar_cells(Some(15.0), Some(10.0), 10),
            Some(10)
        );
        assert_eq!(expert_residency_fraction(Some(-1.0), Some(10.0)), Some(0.0));
        assert_eq!(expert_residency_fraction(None, Some(10.0)), None);
        assert_eq!(expert_residency_fraction(Some(1.0), None), None);
        assert_eq!(expert_residency_fraction(Some(1.0), Some(0.0)), None);
        assert_eq!(expert_residency_fraction(Some(1.0), Some(-2.0)), None);
        assert_eq!(expert_residency_fraction(Some(f64::NAN), Some(10.0)), None);
        assert_eq!(
            expert_residency_fraction(Some(1.0), Some(f64::INFINITY)),
            None
        );
        assert_eq!(expert_residency_bar_cells(Some(1.0), Some(2.0), 0), Some(0));
    }

    #[test]
    fn expert_bar_uses_ties_to_even_rounding() {
        // Same behavior as Python's round() in reference's console bar(): 2.5 -> 2, 1.5 -> 2, 7.5 -> 8.
        assert_eq!(
            expert_residency_bar_cells(Some(1.0), Some(4.0), 10),
            Some(2)
        );
        assert_eq!(expert_residency_bar_cells(Some(1.0), Some(2.0), 5), Some(2));
        assert_eq!(
            expert_residency_bar_cells(Some(3.0), Some(10.0), 5),
            Some(2)
        );
        assert_eq!(
            expert_residency_bar_cells(Some(3.0), Some(4.0), 10),
            Some(8)
        );
    }

    #[test]
    fn percent_formatting_is_human_readable_and_keeps_missing_values() {
        assert_eq!(format_percent(Some(32.109375)), "32%");
        assert_eq!(format_percent(Some(100.0)), "100%");
        assert_eq!(format_percent(Some(0.0)), "0%");
        assert_eq!(format_percent(Some(-0.0)), "0%");
        assert_eq!(format_percent(None), "--");
        assert_eq!(format_percent(Some(f64::NAN)), "--");
        assert_eq!(format_percent(Some(f64::INFINITY)), "--");
        assert_eq!(
            format_expert_residency_percent(Some(1644.0), Some(5120.0)),
            "32%"
        );
        assert_eq!(format_expert_residency_percent(Some(1644.0), None), "--");
    }

    #[test]
    fn reading_state_progress_context_and_speed_match_overview_build() {
        let snapshot = aggregate_monitor_metrics(&metrics("reading")).unwrap();
        assert_eq!(snapshot.state, MonitorState::Reading);
        assert_eq!(snapshot.state_raw, "reading");
        assert_eq!(snapshot.progress_done, Some(35610.0));
        assert_eq!(snapshot.progress_total, Some(36742.0));
        assert_eq!(snapshot.context_used, Some(36742.0));
        assert_eq!(snapshot.context_max, Some(131072.0));
        assert_eq!(snapshot.speed_tok_s, Some(820.0));
        assert_eq!(snapshot.speed_note.as_deref(), Some("reading the prompt"));
        assert_eq!(snapshot.sampled_at, Some(1_700_000_000.5));
        assert_eq!(snapshot.engine.model.as_deref(), Some("IQ3_S"));
        assert_eq!(snapshot.engine.expert_cache_gib, Some(3280.0 / 1024.0));
        assert_eq!(snapshot.speed_history.len(), 60);
    }

    #[test]
    fn generating_state_uses_live_rate_and_prompt_plus_generated_context() {
        let snapshot = aggregate_monitor_metrics(&metrics("generating")).unwrap();
        assert_eq!(snapshot.state, MonitorState::Generating);
        assert_eq!(snapshot.progress_done, Some(120.0));
        assert_eq!(snapshot.progress_total, Some(4096.0));
        assert_eq!(snapshot.speed_tok_s, Some(50.4));
        assert_eq!(snapshot.speed_note.as_deref(), Some("now"));
        assert_eq!(snapshot.context_used, Some(36742.0 + 120.0));
    }

    #[test]
    fn idle_state_uses_run_average_and_last_requests_context() {
        let snapshot = aggregate_monitor_metrics(&metrics("idle")).unwrap();
        assert_eq!(snapshot.state, MonitorState::Idle);
        assert_eq!(snapshot.speed_tok_s, Some(40.0));
        assert_eq!(snapshot.speed_note.as_deref(), Some("average of the run"));
        assert_eq!(snapshot.context_used, Some(17183.0 + 19511.0));
        assert_eq!(snapshot.progress_done, None);
        assert_eq!(snapshot.progress_total, None);
    }

    #[test]
    fn without_totals_idle_falls_back_to_the_last_request() {
        let mut value = metrics("idle");
        value.as_object_mut().unwrap().remove("totals");
        let snapshot = aggregate_monitor_metrics(&value).unwrap();
        assert_eq!(snapshot.speed_tok_s, Some(50.5));
        assert_eq!(snapshot.speed_note.as_deref(), Some("last request"));

        let value = json!({
            "live": {"state": "idle"},
            "engine": {},
            "hardware": {},
            "requests": [],
            "totals": {"output_tokens": 0, "decode_ms": 0.0}
        });
        let snapshot = aggregate_monitor_metrics(&value).unwrap();
        assert_eq!(snapshot.speed_tok_s, None);
        assert_eq!(snapshot.speed_note, None);
    }

    #[test]
    fn queued_and_engine_error_states_match_overview_build() {
        let queued = json!({"live": {"state": "idle", "queued": 3}});
        let snapshot = aggregate_monitor_metrics(&queued).unwrap();
        assert_eq!(snapshot.state, MonitorState::Queued);
        assert_eq!(snapshot.queued, 3);

        let errored = json!({
            "live": {"state": "idle"},
            "engine": {"error": "boom"}
        });
        let snapshot = aggregate_monitor_metrics(&errored).unwrap();
        assert_eq!(snapshot.state, MonitorState::Error);
        assert_eq!(snapshot.engine.error.as_deref(), Some("boom"));
    }

    #[test]
    fn hardware_is_normalized_to_gib_and_readings_stay_missing() {
        let snapshot = aggregate_monitor_metrics(&metrics("reading")).unwrap();
        let gpu = &snapshot.hardware.gpu;
        assert_eq!(gpu.name.as_deref(), Some("RTX 5070"));
        assert_eq!(gpu.util_pct, Some(88.0));
        assert!((gpu.vram_used_gib.unwrap() - 11.2).abs() < 1e-9);
        assert_eq!(gpu.vram_total_gib, Some(12.0));
        assert_eq!(gpu.temp_c, Some(54.0));
        assert_eq!(gpu.power_w, Some(114.0));
        assert_eq!(gpu.power_limit_w, Some(250.0));
        assert_eq!(gpu.pcie_gen, Some(4.0));
        assert_eq!(gpu.pcie_gen_max, None);
        assert_eq!(gpu.pcie_width, Some(16.0));
        assert_eq!(gpu.pcie_width_max, None);
        assert_eq!(gpu.vram_history_gib.len(), 60);
        assert_eq!(gpu.vram_history_gib[0], Some(11.2));
        assert_eq!(snapshot.hardware.cpu.load_pct, Some(14.0));
        assert_eq!(snapshot.hardware.cpu.cores, Some(6.0));
        assert_eq!(snapshot.hardware.cpu.threads, Some(12.0));
        assert!((snapshot.hardware.ram.used_gib.unwrap() - 58.5).abs() < 1e-9);
        assert_eq!(snapshot.hardware.ram.total_gib, Some(63.0));
        assert_eq!(snapshot.hardware.disk.read_mb_s, Some(0.1));
        assert_eq!(snapshot.hardware.disk.write_mb_s, Some(0.0));

        let missing = json!({
            "live": {"state": "idle"},
            "engine": {},
            "hardware": {},
            "requests": []
        });
        let snapshot = aggregate_monitor_metrics(&missing).unwrap();
        assert_eq!(snapshot.hardware.gpu.vram_used_gib, None);
        assert_eq!(snapshot.hardware.gpu.util_pct, None);
        assert_eq!(snapshot.hardware.cpu.load_pct, None);
        assert_eq!(snapshot.hardware.ram.used_gib, None);
        assert_eq!(snapshot.hardware.disk.read_mb_s, None);
        assert_eq!(snapshot.engine.expert_residency.percent, None);
        assert!(snapshot.recent.is_empty());
    }

    #[test]
    fn gpu_cards_need_two_readings_and_are_converted_from_bytes_to_gib() {
        let value = json!({
            "live": {"state": "idle"},
            "hardware": {
                "gpus": [
                    {
                        "index": 0,
                        "name": "GPU A",
                        "util": 44,
                        "mem_used": 2 * GIB_U64,
                        "mem_total": 8 * GIB_U64,
                        "temp": 55,
                        "power": 100,
                        "power_limit": 250,
                        "pcie_gen": 4,
                        "pcie_gen_max": 4,
                        "pcie_width": 8,
                        "pcie_width_max": 16
                    },
                    {
                        "index": 1,
                        "name": "GPU B",
                        "util": 12,
                        "mem_used": GIB_U64,
                        "mem_total": 8 * GIB_U64
                    }
                ]
            }
        });
        let snapshot = aggregate_monitor_metrics(&value).unwrap();
        let cards = &snapshot.hardware.gpu.cards;
        assert_eq!(cards.len(), 2);
        assert_eq!(cards[0].index, Some(0));
        assert_eq!(cards[0].name.as_deref(), Some("GPU A"));
        assert_eq!(cards[0].mem_used_gib, Some(2.0));
        assert_eq!(cards[0].mem_total_gib, Some(8.0));
        assert_eq!(cards[0].pcie_width, Some(8.0));
        assert_eq!(cards[0].pcie_width_max, Some(16.0));
        assert_eq!(cards[1].index, Some(1));
        assert_eq!(cards[1].mem_used_gib, Some(1.0));

        let one = json!({
            "live": {"state": "idle"},
            "hardware": {"gpus": [{"index": 0, "util": 10}]}
        });
        assert!(aggregate_monitor_metrics(&one)
            .unwrap()
            .hardware
            .gpu
            .cards
            .is_empty());
    }

    #[test]
    fn status_like_payload_maps_machine_vram_and_context() {
        let value = json!({
            "service": "bitinf",
            "model": "qwen-test",
            "engine": "v1.2.3",
            "cache_max_tokens": 32768,
            "vram": {"expert_slots": 1000, "experts": 4000, "expert_cache_mib": 512},
            "machine": {
                "at": 1_700_000_010,
                "gpu": {
                    "name": "RTX Test",
                    "used_mib": 4096,
                    "total_mib": 16384,
                    "util_pct": 42,
                    "temp_c": 61,
                    "power_w": 180
                },
                "ram": {"used_gib": 12.5, "total_gib": 32.0}
            },
            "activity": {"in_flight": 1}
        });
        let snapshot = aggregate_monitor_metrics(&value).unwrap();
        assert_eq!(snapshot.state, MonitorState::Generating);
        assert_eq!(snapshot.state_raw, "generating");
        assert_eq!(snapshot.engine.model.as_deref(), Some("qwen-test"));
        assert_eq!(snapshot.engine.version.as_deref(), Some("v1.2.3"));
        assert_eq!(snapshot.engine.max_context, Some(32768.0));
        assert_eq!(snapshot.engine.expert_cache_gib, Some(0.5));
        assert_eq!(snapshot.engine.expert_residency.percent, Some(25.0));
        // 0.25 * 10 = 2.5, ties-to-even rounds to 2 like reference's Python bar helper.
        assert_eq!(snapshot.engine.expert_residency.bar_cells(10), Some(2));
        assert_eq!(snapshot.sampled_at, Some(1_700_000_010.0));
        assert_eq!(snapshot.hardware.gpu.name.as_deref(), Some("RTX Test"));
        assert_eq!(snapshot.hardware.gpu.util_pct, Some(42.0));
        assert_eq!(snapshot.hardware.gpu.vram_used_gib, Some(4.0));
        assert_eq!(snapshot.hardware.gpu.vram_total_gib, Some(16.0));
        assert_eq!(snapshot.hardware.gpu.temp_c, Some(61.0));
        assert_eq!(snapshot.hardware.gpu.power_w, Some(180.0));
        assert_eq!(snapshot.hardware.ram.used_gib, Some(12.5));
        assert_eq!(snapshot.hardware.ram.total_gib, Some(32.0));
        assert_eq!(snapshot.context_max, Some(32768.0));
        assert_eq!(snapshot.context_used, None);
    }

    #[test]
    fn minimal_status_payload_maps_to_idle_snapshot() {
        let status = json!({
            "service": "bitinf",
            "model": "qwen-test",
            "version": "0.1.0",
            "started": 1_700_000_000_u64,
            "uptime_s": 42
        });
        let snapshot = aggregate_monitor_metrics(&status).unwrap();
        assert_eq!(snapshot.state, MonitorState::Idle);
        assert_eq!(snapshot.state_raw, "idle");
        assert_eq!(snapshot.engine.model.as_deref(), Some("qwen-test"));
        assert_eq!(snapshot.engine.version.as_deref(), Some("0.1.0"));
        assert_eq!(snapshot.queued, 0);
        assert_eq!(snapshot.context_used, None);
        assert_eq!(snapshot.speed_tok_s, None);
    }

    #[test]
    fn recent_requests_map_states_speed_and_limit_to_six() {
        let snapshot = aggregate_monitor_metrics(&metrics("reading")).unwrap();
        assert_eq!(snapshot.recent.len(), 2);
        assert_eq!(snapshot.recent[0].state, "Done");
        assert_eq!(snapshot.recent[0].prompt_tokens, Some(17183.0));
        assert_eq!(snapshot.recent[0].output_tokens, Some(19511.0));
        assert_eq!(snapshot.recent[0].tps, Some(50.5));
        assert_eq!(snapshot.recent[0].duration_s, Some(429.8));
        assert_eq!(snapshot.recent[1].tps, Some(26.8));

        let requests: Vec<Value> = (0..8)
            .map(|index| json!({"id": index, "finish_reason": "stop"}))
            .collect();
        let value = json!({
            "live": {"state": "idle"},
            "requests": requests
        });
        assert_eq!(aggregate_monitor_metrics(&value).unwrap().recent.len(), 6);

        let statuses = json!({
            "live": {"state": "idle"},
            "requests": [
                {"error": "failed"},
                {"finish_reason": "cancelled"},
                {"finish_reason": "length"},
                {"finish": "abort"},
                {"finish_reason": "stop", "decode_tok_s": 12.5},
                {"finish_reason": "stop", "output_tokens": 1, "decode_ms": 100}
            ]
        });
        let snap = aggregate_monitor_metrics(&statuses).unwrap();
        assert_eq!(snap.recent[0].state, "Error");
        assert_eq!(snap.recent[1].state, "Stopped");
        assert_eq!(snap.recent[2].state, "Done");
        assert_eq!(snap.recent[3].state, "Stopped");
        assert_eq!(snap.recent[4].tps, Some(12.5));
        assert_eq!(snap.recent[5].tps, None);
    }

    #[test]
    fn history_keeps_last_sixty_samples_and_nulls_bad_values() {
        let mut values: Vec<Value> = (0..70).map(|index| json!(index as f64)).collect();
        values[69] = json!("not-a-number");
        values[68] = json!(true);
        values[9] = Value::Null;
        let value = json!({
            "live": {"state": "idle"},
            "history": {"tok_s": values}
        });
        let snapshot = aggregate_monitor_metrics(&value).unwrap();
        assert_eq!(snapshot.speed_history.len(), 60);
        assert_eq!(snapshot.speed_history[0], Some(10.0));
        assert_eq!(snapshot.speed_history[58], None);
        assert_eq!(snapshot.speed_history[59], None);
    }

    #[test]
    fn snapshot_serializes_and_deserializes_as_serde_json() {
        let snapshot = aggregate_monitor_metrics(&metrics("generating")).unwrap();
        let encoded = serde_json::to_string(&snapshot).unwrap();
        let decoded: MonitorSnapshot = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, snapshot);
        let value = serde_json::to_value(&snapshot).unwrap();
        assert_eq!(value["state"], "Generating");
        assert_eq!(
            value["engine"]["expert_residency"]["percent"],
            json!(1644.0 / 5120.0 * 100.0)
        );
        assert_eq!(value["hardware"]["gpu"]["cards"], json!([]));
    }

    #[test]
    fn json_entry_point_reports_parse_errors_and_non_payloads() {
        assert!(aggregate_monitor_json("{").is_err());
        assert_eq!(aggregate_monitor_json("{}").unwrap(), None);
        assert_eq!(aggregate_monitor_metrics(&json!([1, 2, 3])), None);
        assert_eq!(aggregate_monitor_metrics(&json!({"unrelated": true})), None);

        let snapshot = aggregate_monitor_json(
            r#"{"live":{"state":"idle"},"engine":{"expert_slots":1,"experts":4}}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(snapshot.engine.expert_residency.percent_text(), "25%");
    }
}
