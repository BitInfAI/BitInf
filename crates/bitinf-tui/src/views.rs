//! Full view data binding for the BitInf monitor TUI.
//!
//! This module sits between a saved/HTTP `/metrics` payload (or a serialized
//! telemetry snapshot, or an existing [`monitor::MonitorSnapshot`]) and the
//! seven tabs of the monitor: Overview, Serving, Requests, Engine, Hardware,
//! Logs and Connect. Everything here is pure and deterministic: the same
//! input and render options always produce the same [`ViewModel`] and lines.
//!
//! # What is reused
//!
//! * [`overview::OverviewModel::from_metrics`] builds the Overview model from
//!   the legacy `/metrics` shape; [`overview::OverviewModel::text_lines`]
//!   renders it with an injected `now`.
//! * [`monitor`] supplies the shared number/tokens/GiB/time/meter formatters
//!   and the aggregate [`monitor::MonitorSnapshot`] kept on the view model for
//!   the existing `monitor_lines` renderer.
//! * [`connect::ConnectInfo`] plus [`connect::connect_lines_for_size`] render
//!   the Connect tab (URLs, masked key, model, context).
//! * [`shell::View`] defines the tab order and titles.
//!
//! # Integration gaps (kept local on purpose)
//!
//! * [`monitor::MonitorSnapshot`] has no `/metrics` parser and no fields for
//!   Serving work counters, Engine topology/stages/batch windows or Logs
//!   activity. The parser and those payloads live here; the derived
//!   `monitor` snapshot only carries what the existing renderer understands.
//! * The v1 snapshot has no live engine phase, so the Overview built from a
//!   snapshot without a `live`/`state` field shows `Idle` and no progress.
//!   Legacy `/metrics` payloads go through [`overview::OverviewModel::from_metrics`].
//! * `/metrics` does not carry launch URLs or the API key. Connect reads an
//!   optional top-level `connect`/`launch` object (useful for saved fixtures)
//!   and otherwise falls back to the local default URL plus the metrics model
//!   and context; a live launcher must merge its real launch info.
//! * Legacy `/metrics` has no activity ring; Logs reports activity as
//!   unavailable until the payload carries `activity` (or a v1 snapshot is
//!   used). Engine stages and batch windows similarly come from v1 snapshot
//!   fields or an extended `work`/`topology` object.
//! * The reference implementation's bounded telemetry sanitizer and complete-slot validation are
//!   not available in this crate; parsers here cap row counts and only trust a
//!   slot map for occupancy when it is contiguous and matches `slots_effective`.
//! * The reference's sparklines, row selection/detail panes, filtering and
//!   paging are presentation state outside this binding layer and are not
//!   rendered by the plain-text helpers here.
//! * `monitor::recent_requests_table` renders Overview-style columns; the
//!   Requests tab needs ID/FINISH/FIRST columns, so a local table formatter
//!   (using the `monitor::format_*` helpers) is used instead.

use std::collections::{BTreeMap, VecDeque};

use serde_json::{Map, Value};

use crate::connect::{self, ConnectInfo};
use crate::monitor::{
    self, ExpertsSnapshot, GpuSnapshot, MonitorSnapshot, RateSnapshot, RecentRequestSnapshot,
};
use crate::overview::{self, ConnectionState, OverviewModel, OverviewOptions, OverviewState};
use crate::shell::{View, BRAND};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MAX_SLOTS: usize = 64;
const MAX_ACTIVE_REQUESTS: usize = 50;
const MAX_RECENT: usize = 50;
const MAX_DEVICES: usize = 16;
const MAX_ACTIVITY_EVENTS: usize = 32;

// ---------------------------------------------------------------------------
// Errors and render options

/// Failure to turn input into a [`ViewModel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ViewError {
    /// The JSON body could not be parsed.
    InvalidJson(String),
    /// The JSON value is not a `/metrics` payload or telemetry snapshot.
    NotTelemetry,
}

impl std::fmt::Display for ViewError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ViewError::InvalidJson(message) => write!(f, "invalid JSON: {message}"),
            ViewError::NotTelemetry => {
                write!(f, "payload is not a /metrics or telemetry snapshot")
            }
        }
    }
}

impl std::error::Error for ViewError {}

/// Options for turning a [`ViewModel`] into deterministic plain-text lines.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewRenderOptions {
    pub width: usize,
    pub height: usize,
    /// Clock used by the Overview staleness marker. `None` falls back to the
    /// sample timestamp (or `0` when the sample has no timestamp), never to
    /// the wall clock, so rendering stays deterministic.
    pub now: Option<f64>,
    pub glyphs: monitor::Glyphs,
    /// Reveal the Connect API key instead of masking it.
    pub show_key: bool,
    /// Keep the last displayed sample while live collection continues.
    pub frozen: bool,
}

impl Default for ViewRenderOptions {
    fn default() -> Self {
        Self {
            width: 100,
            height: 30,
            now: None,
            glyphs: monitor::Glyphs::Ascii,
            show_key: false,
            frozen: false,
        }
    }
}

/// Whether the model holds bound telemetry or a top-level error state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewModelState {
    #[default]
    Ready,
    Error,
}

// ---------------------------------------------------------------------------
// Row types

/// One slot row from `work.slots` or the legacy `live.slots` array.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SlotRow {
    pub slot: Option<u32>,
    pub group: Option<u32>,
    pub replica: Option<u32>,
    pub request_id: Option<String>,
    pub state: Option<String>,
    pub held_tokens: Option<f64>,
    pub prompt_tokens: Option<f64>,
    pub prompt_read: Option<f64>,
    pub generated: Option<f64>,
    pub elapsed_s: Option<f64>,
    pub tok_s: Option<f64>,
}

/// One in-flight request from `work.requests` (or legacy `live.requests`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ActiveRequestRow {
    pub id: Option<String>,
    pub state: Option<String>,
    pub replica: Option<u32>,
    pub slot: Option<u32>,
    pub group: Option<u32>,
    pub prompt_tokens: Option<f64>,
    pub prompt_read: Option<f64>,
    pub generated: Option<f64>,
    pub queued_at: Option<f64>,
    pub admitted_at: Option<f64>,
    pub first_engine_token_s: Option<f64>,
    pub tok_s: Option<f64>,
}

/// One finished request from the `requests`/`recent` array.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RecentRequestRow {
    pub id: Option<String>,
    pub time: Option<f64>,
    pub finish: Option<String>,
    pub state: Option<String>,
    pub error: bool,
    pub prompt_tokens: Option<f64>,
    pub reused: Option<f64>,
    pub output_tokens: Option<f64>,
    pub duration_s: Option<f64>,
    pub decode_ms: Option<f64>,
    pub tps: Option<f64>,
    pub first_engine_token_s: Option<f64>,
}

impl RecentRequestRow {
    /// The monitor module's row type for the same reading.
    pub fn monitor_row(&self) -> RecentRequestSnapshot {
        fn count(value: Option<f64>) -> Option<u64> {
            value
                .filter(|v| v.is_finite() && *v >= 0.0)
                .map(|v| v as u64)
        }
        RecentRequestSnapshot {
            time: self.time,
            state: self.state.clone(),
            finish: self.finish.clone(),
            error: self.error,
            prompt: count(self.prompt_tokens),
            reused: count(self.reused),
            output: count(self.output_tokens),
            tps: self.tps,
            decode_ms: self.decode_ms,
            duration: self.duration_s,
        }
    }
}

/// One GPU card's reading. Memory is kept in bytes, like `/metrics`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeviceRow {
    pub index: Option<u32>,
    pub name: Option<String>,
    pub util: Option<f64>,
    pub mem_used_bytes: Option<f64>,
    pub mem_total_bytes: Option<f64>,
    pub temp: Option<f64>,
    pub power: Option<f64>,
    pub power_limit: Option<f64>,
    pub pcie_gen: Option<f64>,
    pub pcie_gen_max: Option<f64>,
    pub pcie_width: Option<f64>,
    pub pcie_width_max: Option<f64>,
}

impl DeviceRow {
    /// The monitor module's card type for the same reading.
    pub fn gpu_snapshot(&self) -> GpuSnapshot {
        GpuSnapshot {
            index: self.index,
            name: self.name.clone(),
            util: self.util,
            mem_used_bytes: self.mem_used_bytes,
            mem_total_bytes: self.mem_total_bytes,
            temp: self.temp,
            power: self.power,
            power_limit: self.power_limit,
        }
    }
}

/// One topology stage row.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageRow {
    pub stage: Option<f64>,
    pub device_index: Option<f64>,
    pub layer_start: Option<f64>,
    pub layer_end: Option<f64>,
}

/// One replica's stage plan.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReplicaStageRow {
    pub replica: Option<u32>,
    pub stages: Vec<StageRow>,
}

/// A measured host-span in-flight percentage for one stage.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StageInFlightRow {
    pub stage: Option<u32>,
    pub percent: Option<f64>,
}

/// One replica's batch-window sample.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReplicaBatchRow {
    pub replica: Option<u32>,
    pub effective_rows_window: Option<f64>,
    pub active_rows_window: Option<f64>,
    pub sample_windows: Option<f64>,
    pub sample_span_s: Option<f64>,
    pub sample_age_s: Option<f64>,
}

/// One redacted request-activity event (Logs tab).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ActivityEventRow {
    pub seq: Option<u32>,
    pub at: Option<f64>,
    pub request_id: Option<String>,
    pub event: Option<String>,
    pub outcome: Option<String>,
}

/// Top-level topology facts used by Hardware and Engine.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TopologyData {
    pub mode: Option<String>,
    pub selected_devices: Vec<f64>,
    pub resolved: bool,
    pub stages: Vec<StageRow>,
    pub replica_stages: Vec<ReplicaStageRow>,
}

/// Batch-window readings from `work`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BatchData {
    pub effective_rows_window: Option<f64>,
    pub active_rows_window: Option<f64>,
    pub sample_windows: Option<f64>,
    pub sample_span_s: Option<f64>,
    pub sample_age_s: Option<f64>,
    pub replica_batches: Vec<ReplicaBatchRow>,
}

#[derive(Debug, Clone, Default, PartialEq)]
struct ActivityData {
    available: bool,
    last_seq: Option<u32>,
    events: Vec<ActivityEventRow>,
}

// ---------------------------------------------------------------------------
// Payloads

/// Overview tab payload: the model consumed by `overview::OverviewModel`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OverviewPayload {
    pub model: OverviewModel,
}

/// Serving tab payload: work counters, rates, slot map and devices.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ServingPayload {
    pub model: Option<String>,
    pub context: Option<f64>,
    pub state: Option<String>,
    pub active: Option<f64>,
    pub occupied_slots: Option<f64>,
    pub slots_effective: Option<f64>,
    pub waiting: Option<f64>,
    pub queued: Option<f64>,
    pub outside_slots: Option<f64>,
    pub groups: Option<f64>,
    pub oldest_queue_s: Option<f64>,
    pub aggregate_output_tok_s: Option<f64>,
    pub answer_tok_s: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub slots: Vec<SlotRow>,
    pub devices: Vec<DeviceRow>,
}

/// Requests tab payload: in-flight and finished requests.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RequestsPayload {
    pub active: Vec<ActiveRequestRow>,
    pub recent: Vec<RecentRequestRow>,
    pub queued: Option<f64>,
    pub waiting: Option<f64>,
    pub aggregate_output_tok_s: Option<f64>,
    pub answer_tok_s: Option<f64>,
    pub sampled_at: Option<f64>,
}

/// Engine tab payload: topology, rates, batch windows and slot contexts.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EnginePayload {
    pub model: Option<String>,
    pub context: Option<f64>,
    pub topology_mode: Option<String>,
    pub selected_devices: Vec<f64>,
    pub occupied_slots: Option<f64>,
    pub slots_effective: Option<f64>,
    pub groups: Option<f64>,
    pub queued: Option<f64>,
    pub waiting: Option<f64>,
    pub answer_tok_s: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub batch: BatchData,
    pub stages: Vec<StageRow>,
    pub replica_stages: Vec<ReplicaStageRow>,
    pub stage_in_flight: Vec<StageInFlightRow>,
    pub stage_sample_span_s: Option<f64>,
    pub stage_sample_age_s: Option<f64>,
    pub slots: Vec<SlotRow>,
    pub experts: ExpertsSnapshot,
}

/// Hardware tab payload: per-card sensors, host RAM/CPU and topology.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HardwarePayload {
    pub devices: Vec<DeviceRow>,
    pub ram_used_bytes: Option<f64>,
    pub ram_total_bytes: Option<f64>,
    pub topology_mode: Option<String>,
    pub selected_devices: Vec<f64>,
    pub gpu_count: Option<f64>,
    pub gpu_name: Option<String>,
    pub cpu_load_pct: Option<f64>,
    pub cpu_cores: Option<f64>,
    pub cpu_threads: Option<f64>,
    pub cpu_sockets: Option<f64>,
    pub numa_nodes: Option<f64>,
    pub experts: ExpertsSnapshot,
}

/// Logs tab payload: bounded request-activity ring and continuity notice.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LogsPayload {
    pub available: bool,
    pub source: Option<String>,
    pub last_seq: Option<u32>,
    pub events: Vec<ActivityEventRow>,
    /// Monitor-local continuity notice (gap/regression/restart), when known.
    pub continuity: Option<String>,
}

impl RequestsPayload {
    /// Live rows matching the interactive filter, preserving payload order.
    ///
    /// The haystack matches the reference `request_rows`: request id, state and the
    /// literal word `live`. An empty filter keeps every row.
    pub fn matching_active(&self, filter: &str) -> Vec<&ActiveRequestRow> {
        let needle = filter.trim().to_lowercase();
        self.active
            .iter()
            .filter(|row| {
                if needle.is_empty() {
                    return true;
                }
                let haystack = format!(
                    "{} {} live",
                    row.id.as_deref().unwrap_or(""),
                    row.state.as_deref().unwrap_or("")
                )
                .to_lowercase();
                haystack.contains(&needle)
            })
            .collect()
    }

    /// Finished rows matching the interactive filter, preserving payload order.
    ///
    /// The haystack matches the reference `request_rows`: id, finish/state and the
    /// literal word `done`. An empty filter keeps every row.
    pub fn matching_recent(&self, filter: &str) -> Vec<&RecentRequestRow> {
        let needle = filter.trim().to_lowercase();
        self.recent
            .iter()
            .filter(|row| {
                if needle.is_empty() {
                    return true;
                }
                let haystack = format!(
                    "{} {} {} done",
                    row.id.as_deref().unwrap_or(""),
                    row.finish.as_deref().unwrap_or(""),
                    row.state.as_deref().unwrap_or("")
                )
                .to_lowercase();
                haystack.contains(&needle)
            })
            .collect()
    }
}

impl LogsPayload {
    /// Activity events matching the interactive filter, preserving order.
    ///
    /// Matches the reference `activity_rows`: request id, event and outcome.
    pub fn matching_events(&self, filter: &str) -> Vec<&ActivityEventRow> {
        let needle = filter.trim().to_lowercase();
        self.events
            .iter()
            .filter(|row| {
                if needle.is_empty() {
                    return true;
                }
                let haystack = format!(
                    "{} {} {}",
                    row.request_id.as_deref().unwrap_or(""),
                    row.event.as_deref().unwrap_or(""),
                    row.outcome.as_deref().unwrap_or("")
                )
                .to_lowercase();
                haystack.contains(&needle)
            })
            .collect()
    }
}

/// Connect tab payload: launch/connection information.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConnectPayload {
    pub info: ConnectInfo,
    /// Optional paragraph from the launch record about the previous run.
    pub last_run: Option<String>,
}

/// Error tab payload used by [`ViewModel::error`] for every tab.
#[derive(Debug, Clone, PartialEq)]
pub struct ErrorPayload {
    pub view: View,
    pub message: String,
    pub connection: String,
    pub connection_state: ConnectionState,
}

/// One tab's bound payload.
#[derive(Debug, Clone, PartialEq)]
pub enum ViewPayload {
    Overview(OverviewPayload),
    Serving(ServingPayload),
    Requests(RequestsPayload),
    Engine(EnginePayload),
    Hardware(HardwarePayload),
    Logs(LogsPayload),
    Connect(ConnectPayload),
    Error(ErrorPayload),
}

impl ViewPayload {
    /// Which tab this payload belongs to.
    pub fn view(&self) -> View {
        match self {
            ViewPayload::Overview(_) => View::Overview,
            ViewPayload::Serving(_) => View::Serving,
            ViewPayload::Requests(_) => View::Requests,
            ViewPayload::Engine(_) => View::Engine,
            ViewPayload::Hardware(_) => View::Hardware,
            ViewPayload::Logs(_) => View::Logs,
            ViewPayload::Connect(_) => View::Connect,
            ViewPayload::Error(payload) => payload.view,
        }
    }

    /// Plain-text lines for this tab. `connection`, `connection_state` and
    /// `now` come from the owning [`ViewModel`].
    pub fn lines(
        &self,
        opts: &ViewRenderOptions,
        connection: &str,
        connection_state: ConnectionState,
        now: f64,
    ) -> Vec<String> {
        match self {
            ViewPayload::Overview(payload) => {
                payload.lines(opts, connection, connection_state, now)
            }
            ViewPayload::Serving(payload) => {
                payload.lines(opts, connection, marker_for(connection_state))
            }
            ViewPayload::Requests(payload) => {
                payload.lines(opts, connection, marker_for(connection_state))
            }
            ViewPayload::Engine(payload) => {
                payload.lines(opts, connection, marker_for(connection_state))
            }
            ViewPayload::Hardware(payload) => {
                payload.lines(opts, connection, marker_for(connection_state))
            }
            ViewPayload::Logs(payload) => {
                payload.lines(opts, connection, marker_for(connection_state))
            }
            ViewPayload::Connect(payload) => payload.lines(opts, marker_for(connection_state)),
            ViewPayload::Error(payload) => payload.lines(opts),
        }
    }
}

/// A complete, view-ready binding of one telemetry input.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewModel {
    pub connection: String,
    pub connection_state: ConnectionState,
    pub sampled_at: Option<f64>,
    pub source: Option<String>,
    /// Server instance identity (`id` or boot time), used by display history.
    pub instance: Option<String>,
    pub state: ViewModelState,
    /// The subset existing `monitor::monitor_lines` understands.
    pub monitor: MonitorSnapshot,
    /// Payloads in tab order (`View::ALL`), or one error payload per tab.
    pub views: Vec<ViewPayload>,
}

impl Default for ViewModel {
    fn default() -> Self {
        Self::error(connect::DEFAULT_LOCAL_URL, "no telemetry bound")
    }
}

impl ViewModel {
    /// Parse a JSON string as a `/metrics` payload or telemetry snapshot.
    pub fn from_json_str(json: &str) -> Result<Self, ViewError> {
        let value: Value = serde_json::from_str(json)
            .map_err(|error| ViewError::InvalidJson(error.to_string()))?;
        Self::from_value(&value)
    }

    /// Total JSON entry point used by HTTP/saved-file callers: any failure
    /// becomes a [`ViewModelState::Error`] model instead of an `Err`.
    pub fn from_json(connection: &str, json: &str) -> Self {
        match Self::from_json_str(json) {
            Ok(mut model) => {
                model.connection = connection.to_string();
                model
            }
            Err(error) => Self::error(connection, error.to_string()),
        }
    }

    /// Bind a parsed `/metrics` payload (legacy `live` shape) or a v1
    /// telemetry snapshot (possibly a serialized `MonitorSnapshot`).
    pub fn from_value(value: &Value) -> Result<Self, ViewError> {
        let root = value.as_object().ok_or(ViewError::NotTelemetry)?;
        let has_live = root.get("live").is_some_and(Value::is_object);
        let snapshot_like = root.contains_key("work")
            || root.contains_key("topology")
            || root.contains_key("devices")
            || root.contains_key("rates")
            || root.contains_key("activity")
            || root.contains_key("sampled_at")
            || root.get("model").is_some_and(Value::is_object);
        if has_live {
            let mut data = parse_legacy(root);
            data.legacy_overview = OverviewModel::from_metrics(value);
            Ok(build_view_model(
                finalize(data),
                connect::DEFAULT_LOCAL_URL.to_string(),
            ))
        } else if snapshot_like {
            Ok(build_view_model(
                finalize(parse_snapshot_value(root)),
                connect::DEFAULT_LOCAL_URL.to_string(),
            ))
        } else {
            Err(ViewError::NotTelemetry)
        }
    }

    /// Bind an existing monitor snapshot. Fields the snapshot type does not
    /// carry (work counters, topology, activity, live phase) stay missing.
    pub fn from_snapshot(snapshot: &MonitorSnapshot) -> Self {
        let data = finalize(parse_monitor_snapshot(snapshot));
        let mut model = build_view_model(data, connect::DEFAULT_LOCAL_URL.to_string());
        model.monitor = snapshot.clone();
        model
    }

    /// An error-state model: every tab renders the same message with the
    /// `INCOMPATIBLE` marker and no telemetry values.
    pub fn error(connection: &str, message: impl Into<String>) -> Self {
        let message = message.into();
        let connection_state = ConnectionState::Incompatible;
        let views = View::ALL
            .iter()
            .map(|view| {
                ViewPayload::Error(ErrorPayload {
                    view: *view,
                    message: message.clone(),
                    connection: connection.to_string(),
                    connection_state,
                })
            })
            .collect();
        Self {
            connection: connection.to_string(),
            connection_state,
            sampled_at: None,
            source: None,
            instance: None,
            state: ViewModelState::Error,
            monitor: MonitorSnapshot {
                connection_state: Some("incompatible".to_string()),
                ..MonitorSnapshot::default()
            },
            views,
        }
    }

    /// The bound payload for one tab.
    pub fn payload(&self, view: View) -> Option<&ViewPayload> {
        self.views.iter().find(|payload| payload.view() == view)
    }

    /// The Overview payload, when present.
    pub fn overview(&self) -> Option<&OverviewPayload> {
        self.views.iter().find_map(|payload| match payload {
            ViewPayload::Overview(payload) => Some(payload),
            _ => None,
        })
    }

    /// The effective clock for deterministic rendering.
    pub fn effective_now(&self, opts: &ViewRenderOptions) -> f64 {
        opts.now.or(self.sampled_at).unwrap_or(0.0)
    }

    /// Plain-text lines for one tab.
    pub fn lines(&self, view: View, opts: &ViewRenderOptions) -> Vec<String> {
        let now = self.effective_now(opts);
        match self.payload(view) {
            Some(payload) => payload.lines(opts, &self.connection, self.connection_state, now),
            None => vec![clip(
                format!("{}  {}   [NO DATA]", BRAND, view.title()),
                opts.width,
            )],
        }
    }

    /// Plain-text lines for every bound tab, in tab order.
    pub fn all_lines(&self, opts: &ViewRenderOptions) -> Vec<(View, Vec<String>)> {
        let now = self.effective_now(opts);
        self.views
            .iter()
            .map(|payload| {
                (
                    payload.view(),
                    payload.lines(opts, &self.connection, self.connection_state, now),
                )
            })
            .collect()
    }
}

/// Bounded display history for sparklines and request history.
///
/// Mirrors the reference `MonitorHistory`: series reset when the server instance
/// changes, values are finite and bounded, and a poll failure records a gap
/// (`None`) so charts show the outage without inventing zeroes.
#[derive(Debug, Clone)]
pub struct MonitorHistory {
    pub limit: usize,
    pub instance: Option<String>,
    pub device_util: BTreeMap<u32, VecDeque<Option<f64>>>,
    pub device_vram: BTreeMap<u32, VecDeque<Option<f64>>>,
    pub output_rate: VecDeque<Option<f64>>,
    pub prefill_rate: VecDeque<Option<f64>>,
    pub answer_rate: VecDeque<Option<f64>>,
    pub batch_rows: VecDeque<Option<f64>>,
    pub pre_admit: VecDeque<Option<f64>>,
    pub replica_batch_rows: BTreeMap<u32, VecDeque<Option<f64>>>,
    /// Completed requests observed across polls, newest first.
    pub request_history: VecDeque<RecentRequestRow>,
}

impl Default for MonitorHistory {
    fn default() -> Self {
        Self::new(32)
    }
}

fn history_sample(value: Option<f64>) -> Option<f64> {
    value.filter(|value| value.is_finite() && (0.0..=1_000_000_000.0).contains(value))
}

fn push_history(series: &mut VecDeque<Option<f64>>, value: Option<f64>, limit: usize) {
    if series.len() >= limit {
        series.pop_front();
    }
    series.push_back(history_sample(value));
}

impl MonitorHistory {
    pub fn new(limit: usize) -> Self {
        let limit = limit.max(1);
        Self {
            limit,
            instance: None,
            device_util: BTreeMap::new(),
            device_vram: BTreeMap::new(),
            output_rate: VecDeque::new(),
            prefill_rate: VecDeque::new(),
            answer_rate: VecDeque::new(),
            batch_rows: VecDeque::new(),
            pre_admit: VecDeque::new(),
            replica_batch_rows: BTreeMap::new(),
            request_history: VecDeque::new(),
        }
    }

    /// Record a gap for a failed poll while keeping the same server instance.
    pub fn gap(&mut self) {
        push_history(&mut self.output_rate, None, self.limit);
        push_history(&mut self.prefill_rate, None, self.limit);
        push_history(&mut self.answer_rate, None, self.limit);
        push_history(&mut self.batch_rows, None, self.limit);
        push_history(&mut self.pre_admit, None, self.limit);
        for series in self
            .device_util
            .values_mut()
            .chain(self.device_vram.values_mut())
            .chain(self.replica_batch_rows.values_mut())
        {
            push_history(series, None, self.limit);
        }
    }

    fn reset(&mut self, instance: Option<String>) {
        self.instance = instance;
        self.device_util.clear();
        self.device_vram.clear();
        self.output_rate.clear();
        self.prefill_rate.clear();
        self.answer_rate.clear();
        self.batch_rows.clear();
        self.pre_admit.clear();
        self.replica_batch_rows.clear();
        self.request_history.clear();
    }

    /// Append one displayed snapshot.
    pub fn add(&mut self, model: &ViewModel) {
        if model.instance != self.instance {
            self.reset(model.instance.clone());
        }
        let serving = match model.payload(View::Serving) {
            Some(ViewPayload::Serving(payload)) => Some(payload),
            _ => None,
        };
        let requests = match model.payload(View::Requests) {
            Some(ViewPayload::Requests(payload)) => Some(payload),
            _ => None,
        };
        let engine = match model.payload(View::Engine) {
            Some(ViewPayload::Engine(payload)) => Some(payload),
            _ => None,
        };
        let hardware = match model.payload(View::Hardware) {
            Some(ViewPayload::Hardware(payload)) => Some(payload),
            _ => None,
        };

        let aggregate = serving
            .and_then(|payload| payload.aggregate_output_tok_s)
            .or_else(|| requests.and_then(|payload| payload.aggregate_output_tok_s));
        let prefill = serving
            .and_then(|payload| payload.prefill_tok_s)
            .or_else(|| engine.and_then(|payload| payload.prefill_tok_s));
        let answer = serving
            .and_then(|payload| payload.answer_tok_s)
            .or_else(|| requests.and_then(|payload| payload.answer_tok_s));
        push_history(&mut self.output_rate, aggregate, self.limit);
        push_history(&mut self.prefill_rate, prefill, self.limit);
        push_history(&mut self.answer_rate, answer, self.limit);

        let batch = engine.map(|payload| &payload.batch);
        push_history(
            &mut self.batch_rows,
            batch.and_then(|batch| batch.effective_rows_window),
            self.limit,
        );
        push_history(
            &mut self.pre_admit,
            serving
                .and_then(|payload| payload.queued)
                .or_else(|| requests.and_then(|payload| payload.queued)),
            self.limit,
        );

        // Replica batch windows are independent. Keep the current replica set
        // and append a value (or gap) for each replica on every snapshot.
        let mut replicas: BTreeMap<u32, Option<f64>> = BTreeMap::new();
        if let Some(payload) = serving {
            for slot in &payload.slots {
                if let Some(replica) = slot.replica {
                    replicas.entry(replica).or_insert(None);
                }
            }
        }
        if let Some(batch) = batch {
            for row in &batch.replica_batches {
                if let Some(replica) = row.replica {
                    replicas.insert(replica, row.effective_rows_window);
                }
            }
        }
        self.replica_batch_rows
            .retain(|replica, _| replicas.contains_key(replica));
        for (replica, value) in replicas {
            let series = self.replica_batch_rows.entry(replica).or_default();
            push_history(series, value, self.limit);
        }

        // Per-device utilization and VRAM percentage, selected devices first.
        let mut indices: Vec<u32> = Vec::new();
        if let Some(payload) = hardware {
            for index in &payload.selected_devices {
                if let Some(index) = index
                    .is_finite()
                    .then_some(*index)
                    .filter(|index| *index >= 0.0 && *index <= u32::MAX as f64)
                    .map(|index| index as u32)
                {
                    if !indices.contains(&index) {
                        indices.push(index);
                    }
                }
            }
            if indices.is_empty() {
                for device in &payload.devices {
                    if let Some(index) = device.index {
                        if !indices.contains(&index) {
                            indices.push(index);
                        }
                    }
                }
            }
        } else if let Some(payload) = serving {
            for device in &payload.devices {
                if let Some(index) = device.index {
                    if !indices.contains(&index) {
                        indices.push(index);
                    }
                }
            }
        }
        let devices = hardware
            .map(|payload| payload.devices.as_slice())
            .or_else(|| serving.map(|payload| payload.devices.as_slice()))
            .unwrap_or(&[]);
        self.device_util.retain(|index, _| indices.contains(index));
        self.device_vram.retain(|index, _| indices.contains(index));
        for index in indices {
            let device = devices.iter().find(|device| device.index == Some(index));
            let util = device.and_then(|device| device.util);
            let vram =
                device.and_then(
                    |device| match (device.mem_used_bytes, device.mem_total_bytes) {
                        (Some(used), Some(total))
                            if total > 0.0 && used >= 0.0 && used <= total =>
                        {
                            Some(used / total * 100.0)
                        }
                        _ => None,
                    },
                );
            let util_series = self.device_util.entry(index).or_default();
            push_history(util_series, util, self.limit);
            let vram_series = self.device_vram.entry(index).or_default();
            push_history(vram_series, vram, self.limit);
        }

        // Merge newly completed request identities into bounded history.
        if let Some(payload) = requests {
            for row in payload.recent.iter().rev() {
                let Some(id) = row.id.as_deref().filter(|id| !id.is_empty()) else {
                    continue;
                };
                if self
                    .request_history
                    .iter()
                    .any(|existing| existing.id.as_deref() == Some(id))
                {
                    continue;
                }
                if self.request_history.len() >= 64 {
                    self.request_history.pop_back();
                }
                self.request_history.push_front(row.clone());
            }
        }
    }

    pub fn spark(&self, series: &[Option<f64>], glyphs: monitor::Glyphs, width: usize) -> String {
        sparkline(series, glyphs, width)
    }
}

/// Sparkline glyph sets, including the reference's two-column braille cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparkGlyphs {
    Ascii,
    Unicode,
    Braille,
}

impl From<monitor::Glyphs> for SparkGlyphs {
    fn from(glyphs: monitor::Glyphs) -> Self {
        match glyphs {
            monitor::Glyphs::Ascii => Self::Ascii,
            monitor::Glyphs::Unicode => Self::Unicode,
        }
    }
}

fn braille_sparkline(values: &[Option<f64>], width: usize) -> String {
    let mut samples: Vec<Option<f64>> = values[values.len().saturating_sub(width * 2)..].to_vec();
    if samples.is_empty() || samples.iter().all(Option::is_none) {
        return "--".to_string();
    }
    if samples.len() % 2 == 1 {
        samples.insert(0, None);
    }
    const LEFT: [u32; 4] = [0x40, 0x04, 0x02, 0x01];
    const RIGHT: [u32; 4] = [0x80, 0x20, 0x10, 0x08];
    let mut graph = String::new();
    for pair in samples.chunks(2) {
        let mut bits = 0u32;
        for (value, dots) in [(pair[0], LEFT), (pair[1], RIGHT)] {
            if let Some(value) = value {
                let level = ((value.clamp(0.0, 100.0) / 100.0 * 4.0).round() as usize).clamp(1, 4);
                bits |= dots[..level].iter().sum::<u32>();
            }
        }
        graph.push(if bits == 0 {
            ' '
        } else {
            char::from_u32(0x2800 + bits).unwrap_or(' ')
        });
    }
    graph
}

/// Normalized sparkline for a 0..100 series (`None` keeps a blank column).
pub fn sparkline(values: &[Option<f64>], glyphs: monitor::Glyphs, width: usize) -> String {
    sparkline_with(values, glyphs.into(), width)
}

/// Sparkline with explicit ASCII, Unicode or braille cells.
pub fn sparkline_with(values: &[Option<f64>], glyphs: SparkGlyphs, width: usize) -> String {
    if glyphs == SparkGlyphs::Braille {
        return braille_sparkline(values, width);
    }
    let skip = values.len().saturating_sub(width);
    let samples = &values[skip..];
    if samples.is_empty() || samples.iter().all(Option::is_none) {
        return "--".to_string();
    }
    let ramp: &[char] = match glyphs {
        SparkGlyphs::Ascii => &['.', ':', '-', '=', '+', '*', '#', '@'],
        SparkGlyphs::Unicode | SparkGlyphs::Braille => &['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'],
    };
    samples
        .iter()
        .map(|value| match value {
            None => ' ',
            Some(value) => {
                let level = ((value.clamp(0.0, 100.0) / 100.0 * 7.0).floor() as usize).min(7);
                ramp[level]
            }
        })
        .collect()
}

/// Normalize a series to 0..100 before drawing a sparkline.
pub fn normalized_sparkline(
    values: &[Option<f64>],
    glyphs: monitor::Glyphs,
    width: usize,
) -> String {
    normalized_sparkline_with(values, glyphs.into(), width)
}

/// Normalized sparkline with explicit ASCII, Unicode or braille cells.
pub fn normalized_sparkline_with(
    values: &[Option<f64>],
    glyphs: SparkGlyphs,
    width: usize,
) -> String {
    let sample_width = if glyphs == SparkGlyphs::Braille {
        width * 2
    } else {
        width
    };
    let skip = values.len().saturating_sub(sample_width);
    let samples = &values[skip..];
    let valid: Vec<f64> = samples.iter().filter_map(|value| *value).collect();
    if valid.len() < 2 || samples.last().is_none_or(Option::is_none) {
        return "--".to_string();
    }
    let low = valid.iter().copied().fold(f64::INFINITY, f64::min);
    let high = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scaled: Vec<Option<f64>> = samples
        .iter()
        .map(|value| {
            value.map(|value| {
                if high <= 0.0 {
                    0.0
                } else if (high - low).abs() < f64::EPSILON {
                    50.0
                } else {
                    100.0 * (value - low) / (high - low)
                }
            })
        })
        .collect();
    sparkline_with(&scaled, glyphs, width)
}

/// A rate trend line with a normalized sparkline and its displayed range.
pub fn rate_trend_line(
    label: &str,
    values: &[Option<f64>],
    glyphs: monitor::Glyphs,
    width: usize,
) -> String {
    rate_trend_line_with(label, values, glyphs.into(), width)
}

/// Rate trend with explicit ASCII, Unicode or braille sparkline cells.
pub fn rate_trend_line_with(
    label: &str,
    values: &[Option<f64>],
    glyphs: SparkGlyphs,
    width: usize,
) -> String {
    let sample_width = if glyphs == SparkGlyphs::Braille {
        width * 2
    } else {
        width
    };
    let samples = &values[values.len().saturating_sub(sample_width)..];
    let valid: Vec<f64> = samples.iter().filter_map(|value| *value).collect();
    if valid.len() < 2 || samples.last().is_none_or(Option::is_none) {
        return format!("{label}  --");
    }
    let low = valid.iter().copied().fold(f64::INFINITY, f64::min);
    let high = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = if (high - low).abs() < 0.0005 {
        format!("{low:.3}")
    } else {
        format!("{low:.3}-{high:.3}")
    };
    format!(
        "{label}  {}  {span} tok/s",
        normalized_sparkline_with(samples, glyphs, width)
    )
}

/// A work trend line (rows/window, pre-admit queue) with a displayed range.
pub fn work_trend_line(
    label: &str,
    values: &[Option<f64>],
    glyphs: monitor::Glyphs,
    unit: &str,
    digits: usize,
) -> Option<String> {
    work_trend_line_with(label, values, glyphs.into(), unit, digits)
}

/// Work trend with explicit ASCII, Unicode or braille sparkline cells.
pub fn work_trend_line_with(
    label: &str,
    values: &[Option<f64>],
    glyphs: SparkGlyphs,
    unit: &str,
    digits: usize,
) -> Option<String> {
    let sample_width = if glyphs == SparkGlyphs::Braille {
        16
    } else {
        8
    };
    let samples = &values[values.len().saturating_sub(sample_width)..];
    let valid: Vec<f64> = samples.iter().filter_map(|value| *value).collect();
    if valid.len() < 2 || samples.last().is_none_or(Option::is_none) {
        return None;
    }
    let low = valid.iter().copied().fold(f64::INFINITY, f64::min);
    let high = valid.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut span = format!("{low:.digits$}");
    if (high - low).abs() > f64::EPSILON {
        span.push('-');
        span.push_str(&format!("{high:.digits$}"));
    }
    Some(format!(
        "{label}  {}  {span}{unit}",
        normalized_sparkline_with(samples, glyphs, 8)
    ))
}

// ---------------------------------------------------------------------------
// Rendering helpers

fn clip(text: String, width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    if text.chars().count() <= width {
        return text;
    }
    if width == 1 {
        return text.chars().take(1).collect();
    }
    connect::fit_line(&text, width)
}

fn marker_for(state: ConnectionState) -> &'static str {
    match state {
        ConnectionState::Connected | ConnectionState::TelemetryUnavailable => "LIVE",
        ConnectionState::Stale => "STALE",
        ConnectionState::Connecting => "CONNECTING",
        ConnectionState::Disconnected => "DISCONNECTED",
        ConnectionState::AuthRequired => "AUTH REQUIRED",
        ConnectionState::Incompatible => "INCOMPATIBLE",
    }
}

fn header_line(view: View, connection: &str, marker: &str, width: usize) -> String {
    clip(
        format!(
            "{}  {}   {}   [{}]",
            BRAND,
            view.title(),
            connection,
            marker
        ),
        width,
    )
}

fn cell(value: Option<&str>) -> &str {
    value.filter(|text| !text.is_empty()).unwrap_or("--")
}

fn num_or_none(value: Option<f64>, unit: &str, digits: usize) -> String {
    monitor::format_number(value, unit, digits)
}

fn tokens_or_none(value: Option<f64>) -> String {
    monitor::format_tokens(value)
}

fn metric_row_text(row: &monitor::MetricRow, glyphs: monitor::Glyphs) -> String {
    monitor::metric_row_line(row, glyphs)
        .spans
        .iter()
        .map(|span| span.content.as_ref())
        .collect()
}

fn sum_present(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let present: Vec<f64> = values.flatten().filter(|value| value.is_finite()).collect();
    if present.is_empty() {
        None
    } else {
        Some(present.iter().sum())
    }
}

fn queue_wait(row: &ActiveRequestRow, sampled_at: Option<f64>) -> Option<f64> {
    let queued = row.queued_at.filter(|value| value.is_finite())?;
    let end = row
        .admitted_at
        .filter(|value| value.is_finite())
        .or(sampled_at)?;
    Some((end - queued).max(0.0))
}

fn route_label(row: &ActiveRequestRow) -> String {
    let replica = row
        .replica
        .map(|replica| format!("R{replica}/"))
        .unwrap_or_default();
    let slot = row
        .slot
        .map(|slot| format!("S{slot}"))
        .unwrap_or_else(|| "--".to_string());
    format!("{replica}{slot}")
}

fn pcie_link(device: &DeviceRow) -> Option<String> {
    let generation = device.pcie_gen.or(device.pcie_gen_max)?;
    let width = device.pcie_width?;
    Some(format!(
        "Gen{} x{}",
        num_or_none(Some(generation), "", 0),
        num_or_none(Some(width), "", 0)
    ))
}

impl OverviewPayload {
    fn lines(
        &self,
        opts: &ViewRenderOptions,
        connection: &str,
        connection_state: ConnectionState,
        now: f64,
    ) -> Vec<String> {
        let glyphs = match opts.glyphs {
            monitor::Glyphs::Ascii => overview::Glyphs::Ascii,
            monitor::Glyphs::Unicode => overview::Glyphs::Unicode,
        };
        let overview_opts = OverviewOptions {
            connection: connection.to_string(),
            connection_state,
            frozen: opts.frozen,
            glyphs,
            color: false,
            now: Some(now),
        };
        self.model.text_lines(opts.width, &overview_opts)
    }
}

impl ServingPayload {
    fn lines(&self, opts: &ViewRenderOptions, connection: &str, marker: &str) -> Vec<String> {
        let width = opts.width;
        let glyphs = opts.glyphs;
        let mut lines = vec![
            header_line(View::Serving, connection, marker, width),
            clip(
                format!(
                    "{} ACTIVE   {}/{} SLOTS   {} WAITING   {} QUEUED",
                    num_or_none(self.active, "", 0),
                    num_or_none(self.occupied_slots, "", 0),
                    num_or_none(self.slots_effective, "", 0),
                    num_or_none(self.waiting, "", 0),
                    num_or_none(self.queued, "", 0),
                ),
                width,
            ),
            clip(
                format!(
                    "ALL OUTPUT {}   ANSWER {}   PROMPT {}",
                    num_or_none(self.aggregate_output_tok_s, " tok/s", 1),
                    num_or_none(self.answer_tok_s, " tok/s", 1),
                    num_or_none(self.prefill_tok_s, " tok/s", 1),
                ),
                width,
            ),
            clip(
                format!(
                    "Model {}   Context {}   State {}   Groups {}   Outside slots {}",
                    cell(self.model.as_deref()),
                    tokens_or_none(self.context),
                    cell(self.state.as_deref()),
                    num_or_none(self.groups, "", 0),
                    num_or_none(self.outside_slots, "", 0),
                ),
                width,
            ),
        ];
        for device in &self.devices {
            let vram = monitor::meter(device.mem_used_bytes, device.mem_total_bytes, 10, glyphs);
            lines.push(clip(
                format!(
                    "GPU {}  {}  {}  VRAM {} {}/{}G  temp {}  power {}",
                    device
                        .index
                        .map(|index| index.to_string())
                        .unwrap_or_else(|| "--".to_string()),
                    cell(device.name.as_deref()),
                    num_or_none(device.util, "%", 0),
                    vram,
                    monitor::format_gib(device.mem_used_bytes),
                    monitor::format_gib(device.mem_total_bytes),
                    num_or_none(device.temp, "C", 0),
                    num_or_none(device.power, "W", 0),
                ),
                width,
            ));
        }
        lines.push(clip(
            "SLOT  STATE       REQUEST            HELD / CAPACITY    PROMPT    OUT   TOK/S"
                .to_string(),
            width,
        ));
        if self.slots.is_empty() {
            lines.push(clip("No slot rows reported".to_string(), width));
        } else {
            for slot in &self.slots {
                let slot_label = slot
                    .slot
                    .map(|slot| slot.to_string())
                    .unwrap_or_else(|| "-".to_string());
                lines.push(clip(
                    format!(
                        "S{:<3} {:<10}  {:<14} {:>6}/{:<7} {:>7} {:>6} {:>7}",
                        slot_label,
                        cell(slot.state.as_deref()),
                        cell(slot.request_id.as_deref()),
                        tokens_or_none(slot.held_tokens),
                        tokens_or_none(self.context),
                        tokens_or_none(slot.prompt_tokens),
                        tokens_or_none(slot.generated),
                        num_or_none(slot.tok_s, "", 1),
                    ),
                    width,
                ));
            }
        }
        lines
    }
}

impl RequestsPayload {
    fn lines(&self, opts: &ViewRenderOptions, connection: &str, marker: &str) -> Vec<String> {
        let width = opts.width;
        let mut lines = vec![
            header_line(View::Requests, connection, marker, width),
            clip(
                format!(
                    "{} LIVE   {} RECENT   {} PRE-ADMIT   {} ENGINE WAIT",
                    self.active.len(),
                    self.recent.len(),
                    num_or_none(self.queued, "", 0),
                    num_or_none(self.waiting, "", 0),
                ),
                width,
            ),
            clip(
                format!(
                    "ALL OUTPUT {}   ANSWER {}",
                    num_or_none(self.aggregate_output_tok_s, " tok/s", 1),
                    num_or_none(self.answer_tok_s, " tok/s", 1),
                ),
                width,
            ),
            clip(
                "IDs and counts only; no prompt or tool text".to_string(),
                width,
            ),
            clip("IN FLIGHT".to_string(), width),
            clip(
                "ID            STATE       ROUTE    PROMPT        OUT   TOK/S   WAIT   FIRST"
                    .to_string(),
                width,
            ),
        ];
        if self.active.is_empty() {
            lines.push(clip("No live request summaries".to_string(), width));
        } else {
            for row in &self.active {
                let prompt = if row.state.as_deref() == Some("reading") {
                    format!(
                        "{}/{}",
                        tokens_or_none(row.prompt_read),
                        tokens_or_none(row.prompt_tokens)
                    )
                } else {
                    tokens_or_none(row.prompt_tokens)
                };
                lines.push(clip(
                    format!(
                        "{:<12}  {:<10}  {:<7}  {:<12} {:>5} {:>7} {:>6} {:>7}",
                        cell(row.id.as_deref()),
                        cell(row.state.as_deref()),
                        route_label(row),
                        prompt,
                        tokens_or_none(row.generated),
                        num_or_none(row.tok_s, "", 1),
                        num_or_none(queue_wait(row, self.sampled_at), "s", 1),
                        num_or_none(row.first_engine_token_s, "s", 2),
                    ),
                    width,
                ));
            }
        }
        lines.push(clip("RECENTLY FINISHED".to_string(), width));
        lines.push(clip(
            "ID            FINISH      IN     CACHE    OUT    TOOK   FIRST".to_string(),
            width,
        ));
        if self.recent.is_empty() {
            lines.push(clip(
                "No completed request summaries retained".to_string(),
                width,
            ));
        } else {
            for row in &self.recent {
                lines.push(clip(
                    format!(
                        "{:<12}  {:<10} {:>5} {:>7} {:>6} {:>7} {:>7}",
                        cell(row.id.as_deref()),
                        cell(row.finish.as_deref().or(row.state.as_deref())),
                        tokens_or_none(row.prompt_tokens),
                        tokens_or_none(row.reused),
                        tokens_or_none(row.output_tokens),
                        num_or_none(row.duration_s, "s", 1),
                        num_or_none(row.first_engine_token_s, "s", 2),
                    ),
                    width,
                ));
            }
        }
        lines
    }
}

impl EnginePayload {
    fn lines(&self, opts: &ViewRenderOptions, connection: &str, marker: &str) -> Vec<String> {
        let width = opts.width;
        let glyphs = opts.glyphs;
        let mut lines = vec![
            header_line(View::Engine, connection, marker, width),
            clip(
                format!(
                    "{}   {} SELECTED GPUS",
                    cell(self.topology_mode.as_deref()),
                    num_or_none(Some(self.selected_devices.len() as f64), "", 0),
                ),
                width,
            ),
            clip(
                format!(
                    "{} / {} SLOTS   {} BATCH GROUPS   {} CONTEXT",
                    num_or_none(self.occupied_slots, "", 0),
                    num_or_none(self.slots_effective, "", 0),
                    num_or_none(self.groups, "", 0),
                    tokens_or_none(self.context),
                ),
                width,
            ),
            clip(
                format!(
                    "ANSWER {}   PROMPT {}",
                    num_or_none(self.answer_tok_s, " tok/s", 1),
                    num_or_none(self.prefill_tok_s, " tok/s", 1),
                ),
                width,
            ),
            clip("STAGES / HOST SPAN".to_string(), width),
        ];
        if !self.stages.is_empty() {
            for stage in &self.stages {
                let percent = self
                    .stage_in_flight
                    .iter()
                    .find(|row| row.stage == stage.stage.map(|value| value as u32))
                    .and_then(|row| row.percent);
                lines.push(clip(
                    format!(
                        "S{}  GPU {}  L{}-{}  {} {}",
                        num_or_none(stage.stage, "", 0),
                        num_or_none(stage.device_index, "", 0),
                        num_or_none(stage.layer_start, "", 0),
                        num_or_none(stage.layer_end, "", 0),
                        monitor::meter(percent, Some(100.0), 16, glyphs),
                        num_or_none(percent, "%", 0),
                    ),
                    width,
                ));
            }
        } else {
            for replica in &self.replica_stages {
                lines.push(clip(
                    format!(
                        "R{}  stage host span ({} stages)",
                        num_or_none(replica.replica.map(|value| value as f64), "", 0),
                        replica.stages.len(),
                    ),
                    width,
                ));
                for stage in &replica.stages {
                    let percent = self.replica_stage_percent(replica, stage);
                    lines.push(clip(
                        format!(
                            "  S{}  GPU {}  L{}-{}  {} {}",
                            num_or_none(stage.stage, "", 0),
                            num_or_none(stage.device_index, "", 0),
                            num_or_none(stage.layer_start, "", 0),
                            num_or_none(stage.layer_end, "", 0),
                            monitor::meter(percent, Some(100.0), 16, glyphs),
                            num_or_none(percent, "%", 0),
                        ),
                        width,
                    ));
                }
            }
            if self.replica_stages.is_empty() {
                lines.push(clip("Stage/layer mapping unavailable".to_string(), width));
            }
        }
        lines.push(clip(
            format!(
                "Stage sample span {}  age {}",
                num_or_none(self.stage_sample_span_s, "s", 1),
                num_or_none(self.stage_sample_age_s, "s", 1),
            ),
            width,
        ));
        lines.push(clip("BATCH WINDOW".to_string(), width));
        lines.push(clip(
            format!(
                "Engine rows/window  {} processed  {} active",
                num_or_none(self.batch.effective_rows_window, "", 1),
                num_or_none(self.batch.active_rows_window, "", 1),
            ),
            width,
        ));
        lines.push(clip(
            format!(
                "Sample {} windows / {}  age {}",
                num_or_none(self.batch.sample_windows, "", 0),
                num_or_none(self.batch.sample_span_s, "s", 1),
                num_or_none(self.batch.sample_age_s, "s", 1),
            ),
            width,
        ));
        for replica in &self.batch.replica_batches {
            lines.push(clip(
                format!(
                    "R{}  {} processed / {} active    age {}",
                    num_or_none(replica.replica.map(|value| value as f64), "", 0),
                    num_or_none(replica.effective_rows_window, "", 1),
                    num_or_none(replica.active_rows_window, "", 1),
                    num_or_none(replica.sample_age_s, "s", 1),
                ),
                width,
            ));
        }
        lines.push(clip(
            format!(
                "{} engine waiting  -  {} before admission",
                num_or_none(self.waiting, "", 0),
                num_or_none(self.queued, "", 0),
            ),
            width,
        ));
        lines.push(clip("SLOT CONTEXTS".to_string(), width));
        lines.push(clip(
            "SLOT  STATE       REQUEST           HELD / CAPACITY".to_string(),
            width,
        ));
        if self.slots.is_empty() {
            lines.push(clip("Complete slot map unavailable".to_string(), width));
        } else {
            for slot in &self.slots {
                let held = slot.held_tokens;
                lines.push(clip(
                    format!(
                        "S{:<3} {:<10}  {:<14} {} {:>6}/{}",
                        slot.slot
                            .map(|slot| slot.to_string())
                            .unwrap_or_else(|| "-".to_string()),
                        cell(slot.state.as_deref()),
                        cell(slot.request_id.as_deref()),
                        monitor::meter(held, self.context, 12, glyphs),
                        tokens_or_none(held),
                        tokens_or_none(self.context),
                    ),
                    width,
                ));
            }
        }
        lines
    }

    fn replica_stage_percent(&self, replica: &ReplicaStageRow, stage: &StageRow) -> Option<f64> {
        // Replica stage samples are not part of the shared snapshot; when the
        // payload carries a replica `stage_in_flight` it is matched by stage
        // number only. Missing samples stay missing rather than reused across
        // replicas.
        let _ = replica;
        self.stage_in_flight
            .iter()
            .find(|row| row.stage == stage.stage.map(|value| value as u32))
            .and_then(|row| row.percent)
    }
}

impl HardwarePayload {
    fn lines(&self, opts: &ViewRenderOptions, connection: &str, marker: &str) -> Vec<String> {
        let width = opts.width;
        let mut lines = vec![
            header_line(View::Hardware, connection, marker, width),
            clip(
                format!(
                    "{} GPU DEVICES     {} TOTAL BOARD POWER",
                    self.devices.len(),
                    num_or_none(
                        sum_present(self.devices.iter().map(|device| device.power)),
                        " W",
                        0,
                    ),
                ),
                width,
            ),
            clip(
                format!(
                    "{}   selected {}",
                    cell(self.topology_mode.as_deref()),
                    match self.selected_devices.len() {
                        0 => "--".to_string(),
                        count => count.to_string(),
                    },
                ),
                width,
            ),
        ];
        if self.devices.is_empty() {
            lines.push(clip(
                "Per-device sensor readings unavailable".to_string(),
                width,
            ));
        }
        for device in &self.devices {
            let power = match device.power_limit {
                Some(limit) => format!(
                    "{} of {}",
                    num_or_none(device.power, "W", 0),
                    num_or_none(Some(limit), "W", 0)
                ),
                None => num_or_none(device.power, "W", 0),
            };
            let link = pcie_link(device)
                .map(|link| format!("  Link {link}"))
                .unwrap_or_default();
            lines.push(clip(
                format!(
                    "GPU {}  {}  {}  {}  {}{}",
                    device
                        .index
                        .map(|index| index.to_string())
                        .unwrap_or_else(|| "--".to_string()),
                    cell(device.name.as_deref()),
                    num_or_none(device.util, "%", 0),
                    num_or_none(device.temp, "C", 0),
                    power,
                    link,
                ),
                width,
            ));
            lines.push(clip(
                format!(
                    "  LOAD {}  VRAM {} {}/{}G",
                    monitor::bar_fraction(
                        device
                            .util
                            .filter(|util| (0.0..=100.0).contains(util))
                            .map(|util| util / 100.0),
                        16,
                        opts.glyphs,
                    ),
                    monitor::meter(
                        device.mem_used_bytes,
                        device.mem_total_bytes,
                        12,
                        opts.glyphs
                    ),
                    monitor::format_gib(device.mem_used_bytes),
                    monitor::format_gib(device.mem_total_bytes),
                ),
                width,
            ));
        }
        let host_ram = format!(
            "HOST RAM {}/{} GiB  {}",
            monitor::format_gib(self.ram_used_bytes),
            monitor::format_gib(self.ram_total_bytes),
            monitor::meter(self.ram_used_bytes, self.ram_total_bytes, 20, opts.glyphs),
        );
        lines.push(clip(host_ram, width));
        lines.push(clip(
            format!(
                "CPU {}  cores {}  threads {}  sockets {}  NUMA {}",
                num_or_none(self.cpu_load_pct, "%", 0),
                num_or_none(self.cpu_cores, "", 0),
                num_or_none(self.cpu_threads, "", 0),
                num_or_none(self.cpu_sockets, "", 0),
                num_or_none(self.numa_nodes, "", 0),
            ),
            width,
        ));
        let monitor_snapshot = MonitorSnapshot {
            devices: self.devices.iter().map(DeviceRow::gpu_snapshot).collect(),
            experts: self.experts.clone(),
            ..MonitorSnapshot::default()
        };
        lines.push(clip(
            metric_row_text(&monitor::vram_row(&monitor_snapshot), opts.glyphs),
            width,
        ));
        lines.push(clip(
            metric_row_text(
                &monitor::experts_row(&monitor_snapshot, opts.glyphs),
                opts.glyphs,
            ),
            width,
        ));
        if let Some(name) = self.gpu_name.as_deref() {
            lines.push(clip(format!("GPU model {name}"), width));
        }
        if let Some(count) = self.gpu_count {
            lines.push(clip(
                format!("GPU count {}", num_or_none(Some(count), "", 0)),
                width,
            ));
        }
        lines
    }
}

impl LogsPayload {
    fn lines(&self, opts: &ViewRenderOptions, connection: &str, marker: &str) -> Vec<String> {
        let width = opts.width;
        let mut lines = vec![
            header_line(View::Logs, connection, marker, width),
            clip(
                format!(
                    "{} VISIBLE EVENTS    LAST SEQ {}",
                    self.events.len(),
                    match self.last_seq {
                        Some(seq) => seq.to_string(),
                        None => "--".to_string(),
                    },
                ),
                width,
            ),
            clip(
                format!("Server source {}", cell(self.source.as_deref())),
                width,
            ),
            clip(
                format!(
                    "CONTINUITY  {}",
                    self.continuity.as_deref().unwrap_or("No gap reported")
                ),
                width,
            ),
            clip(
                "SEQ     TIME      REQUEST ID    EVENT / OUTCOME".to_string(),
                width,
            ),
        ];
        if !self.available {
            lines.push(clip(
                "Request activity unavailable on this server".to_string(),
                width,
            ));
        } else if self.events.is_empty() {
            lines.push(clip("No transitions retained".to_string(), width));
        } else {
            let capacity = opts.height.saturating_sub(13).max(1);
            let start = self.events.len().saturating_sub(capacity);
            for event in &self.events[start..] {
                let seq = event
                    .seq
                    .map(|seq| seq.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let outcome = event
                    .outcome
                    .as_deref()
                    .filter(|outcome| !outcome.is_empty())
                    .map(|outcome| format!(" ({outcome})"))
                    .unwrap_or_default();
                lines.push(clip(
                    format!(
                        "#{:<6} {}  {:<12}  {}{}",
                        seq,
                        monitor::format_time_hms(event.at),
                        cell(event.request_id.as_deref()),
                        cell(event.event.as_deref()),
                        outcome,
                    ),
                    width,
                ));
            }
        }
        lines.push(clip("REQUEST LIFECYCLES".to_string(), width));
        let mut flows: Vec<(String, Vec<String>)> = Vec::new();
        for event in &self.events {
            let id = cell(event.request_id.as_deref()).to_string();
            let event_name = cell(event.event.as_deref()).to_string();
            match flows.iter_mut().find(|(existing, _)| *existing == id) {
                Some((_, events)) => events.push(event_name),
                None => flows.push((id, vec![event_name])),
            }
        }
        if flows.is_empty() {
            lines.push(clip("No request lifecycle available".to_string(), width));
        } else {
            let skip = flows.len().saturating_sub(6);
            for (id, events) in flows.iter().skip(skip) {
                let tail = &events[events.len().saturating_sub(5)..];
                lines.push(clip(
                    format!("{:<14} {}", id, tail.join(" \u{2192} ")),
                    width,
                ));
            }
        }
        lines
    }
}

impl ConnectPayload {
    fn lines(&self, opts: &ViewRenderOptions, marker: &str) -> Vec<String> {
        let width = opts.width;
        let mut lines = vec![clip(
            self.info.header_line(&format!("[{marker}]"), width),
            width,
        )];
        for line in connect::connect_lines_for_size(&self.info, width, opts.height, opts.show_key) {
            lines.push(clip(line, width));
        }
        lines
    }
}

impl ErrorPayload {
    fn lines(&self, opts: &ViewRenderOptions) -> Vec<String> {
        let width = opts.width;
        vec![
            header_line(
                self.view,
                &self.connection,
                marker_for(self.connection_state),
                width,
            ),
            clip(format!("Error: {}", self.message), width),
            clip("No telemetry data bound for this view.".to_string(), width),
        ]
    }
}

// ---------------------------------------------------------------------------
// Value parsing helpers

fn obj(value: Option<&Value>) -> Option<&Map<String, Value>> {
    value.and_then(Value::as_object)
}

fn arr(value: Option<&Value>) -> &[Value] {
    value
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

fn num(value: Option<&Value>) -> Option<f64> {
    value.and_then(Value::as_f64).filter(|n| n.is_finite())
}

fn num_at(map: &Map<String, Value>, key: &str) -> Option<f64> {
    num(map.get(key))
}

fn uint_at(map: &Map<String, Value>, key: &str) -> Option<u32> {
    map.get(key)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
}

fn text(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

fn text_at(map: &Map<String, Value>, key: &str) -> Option<String> {
    text(map.get(key))
}

fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().map(|n| n != 0.0).unwrap_or(true),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(values)) => !values.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

fn connection_from_str(value: Option<&str>) -> Option<ConnectionState> {
    match value? {
        "connected" => Some(ConnectionState::Connected),
        "stale" => Some(ConnectionState::Stale),
        "connecting" => Some(ConnectionState::Connecting),
        "disconnected" => Some(ConnectionState::Disconnected),
        "auth_required" => Some(ConnectionState::AuthRequired),
        "incompatible" => Some(ConnectionState::Incompatible),
        "telemetry_unavailable" => Some(ConnectionState::TelemetryUnavailable),
        _ => None,
    }
}

fn parse_slots(values: &[Value]) -> Vec<SlotRow> {
    values
        .iter()
        .filter_map(Value::as_object)
        .take(MAX_SLOTS)
        .map(|map| SlotRow {
            slot: uint_at(map, "slot"),
            group: uint_at(map, "group"),
            replica: uint_at(map, "replica"),
            request_id: text_at(map, "request_id"),
            state: text_at(map, "state"),
            held_tokens: num_at(map, "held_tokens"),
            prompt_tokens: num_at(map, "prompt_tokens"),
            prompt_read: num_at(map, "prompt_read"),
            generated: num_at(map, "generated"),
            elapsed_s: num_at(map, "elapsed_s"),
            tok_s: num_at(map, "tok_s"),
        })
        .collect()
}

fn parse_active_requests(values: &[Value]) -> Vec<ActiveRequestRow> {
    values
        .iter()
        .filter_map(Value::as_object)
        .take(MAX_ACTIVE_REQUESTS)
        .map(|map| ActiveRequestRow {
            id: text_at(map, "id"),
            state: text_at(map, "state"),
            replica: uint_at(map, "replica"),
            slot: uint_at(map, "slot"),
            group: uint_at(map, "group"),
            prompt_tokens: num_at(map, "prompt_tokens"),
            prompt_read: num_at(map, "prompt_read"),
            generated: num_at(map, "generated"),
            queued_at: num_at(map, "queued_at"),
            admitted_at: num_at(map, "admitted_at"),
            first_engine_token_s: num_at(map, "first_engine_token_s"),
            tok_s: num_at(map, "tok_s"),
        })
        .collect()
}

fn parse_recent_rows(values: &[Value]) -> Vec<RecentRequestRow> {
    values
        .iter()
        .filter_map(Value::as_object)
        .take(MAX_RECENT)
        .map(|map| RecentRequestRow {
            id: text_at(map, "id"),
            time: num_at(map, "time"),
            finish: text_at(map, "finish").or_else(|| text_at(map, "finish_reason")),
            state: text_at(map, "state"),
            error: truthy(map.get("error")),
            prompt_tokens: num_at(map, "prompt_tokens").or_else(|| num_at(map, "prompt")),
            reused: num_at(map, "reused"),
            output_tokens: num_at(map, "output_tokens").or_else(|| num_at(map, "output")),
            duration_s: num_at(map, "duration_s").or_else(|| num_at(map, "duration")),
            decode_ms: num_at(map, "decode_ms"),
            tps: num_at(map, "tps").or_else(|| num_at(map, "decode_tok_s")),
            first_engine_token_s: num_at(map, "first_engine_token_s"),
        })
        .collect()
}

fn parse_devices(values: &[Value]) -> Vec<DeviceRow> {
    values
        .iter()
        .filter_map(Value::as_object)
        .take(MAX_DEVICES)
        .map(|map| DeviceRow {
            index: uint_at(map, "index"),
            name: text_at(map, "name"),
            util: num_at(map, "util"),
            mem_used_bytes: num_at(map, "mem_used").or_else(|| num_at(map, "mem_used_bytes")),
            mem_total_bytes: num_at(map, "mem_total").or_else(|| num_at(map, "mem_total_bytes")),
            temp: num_at(map, "temp"),
            power: num_at(map, "power"),
            power_limit: num_at(map, "power_limit"),
            pcie_gen: num_at(map, "pcie_gen"),
            pcie_gen_max: num_at(map, "pcie_gen_max"),
            pcie_width: num_at(map, "pcie_width"),
            pcie_width_max: num_at(map, "pcie_width_max"),
        })
        .collect()
}

fn parse_stage_rows(values: &[Value]) -> Vec<StageRow> {
    values
        .iter()
        .filter_map(Value::as_object)
        .map(|map| StageRow {
            stage: num_at(map, "stage"),
            device_index: num_at(map, "device_index"),
            layer_start: num_at(map, "layer_start"),
            layer_end: num_at(map, "layer_end"),
        })
        .collect()
}

fn parse_topology(value: Option<&Value>) -> TopologyData {
    let Some(map) = obj(value) else {
        return TopologyData::default();
    };
    let selected_devices = arr(map.get("selected_devices"))
        .iter()
        .filter_map(|value| {
            num(Some(value)).or_else(|| obj(Some(value)).and_then(|entry| num_at(entry, "index")))
        })
        .collect();
    let replica_stages = arr(map.get("replica_stages"))
        .iter()
        .filter_map(Value::as_object)
        .map(|entry| ReplicaStageRow {
            replica: uint_at(entry, "replica"),
            stages: parse_stage_rows(arr(entry.get("stages"))),
        })
        .collect();
    TopologyData {
        mode: text_at(map, "mode"),
        selected_devices,
        resolved: map
            .get("resolved")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        stages: parse_stage_rows(arr(map.get("stages"))),
        replica_stages,
    }
}

fn parse_stage_in_flight(values: &[Value]) -> Vec<StageInFlightRow> {
    values
        .iter()
        .filter_map(Value::as_object)
        .map(|map| StageInFlightRow {
            stage: uint_at(map, "stage"),
            percent: num_at(map, "percent"),
        })
        .collect()
}

fn parse_replica_batches(values: &[Value]) -> Vec<ReplicaBatchRow> {
    values
        .iter()
        .filter_map(Value::as_object)
        .map(|map| ReplicaBatchRow {
            replica: uint_at(map, "replica"),
            effective_rows_window: num_at(map, "effective_rows_window"),
            active_rows_window: num_at(map, "batch_active_rows_window"),
            sample_windows: num_at(map, "batch_sample_windows"),
            sample_span_s: num_at(map, "batch_sample_span_s"),
            sample_age_s: num_at(map, "batch_sample_age_s"),
        })
        .collect()
}

fn parse_batch(work: &Map<String, Value>) -> BatchData {
    BatchData {
        effective_rows_window: num_at(work, "effective_rows_window"),
        active_rows_window: num_at(work, "batch_active_rows_window"),
        sample_windows: num_at(work, "batch_sample_windows"),
        sample_span_s: num_at(work, "batch_sample_span_s"),
        sample_age_s: num_at(work, "batch_sample_age_s"),
        replica_batches: parse_replica_batches(arr(work.get("replica_batches"))),
    }
}

fn parse_activity(value: Option<&Value>) -> ActivityData {
    let Some(map) = obj(value) else {
        return ActivityData::default();
    };
    let Some(last_seq) = map
        .get("last_seq")
        .and_then(Value::as_u64)
        .and_then(|seq| u32::try_from(seq).ok())
    else {
        return ActivityData::default();
    };
    let Some(events) = map.get("events").and_then(Value::as_array) else {
        return ActivityData::default();
    };
    let mut parsed = Vec::new();
    for event in events {
        let Some(event) = event.as_object() else {
            continue;
        };
        let seq = uint_at(event, "seq");
        let event_name = text_at(event, "event");
        if seq.is_none() || event_name.is_none() {
            continue;
        }
        parsed.push(ActivityEventRow {
            seq,
            at: num_at(event, "at").or_else(|| num_at(event, "time")),
            request_id: text_at(event, "request_id"),
            event: event_name,
            outcome: text_at(event, "outcome"),
        });
    }
    if parsed.len() > MAX_ACTIVITY_EVENTS {
        parsed = parsed.split_off(parsed.len() - MAX_ACTIVITY_EVENTS);
    }
    ActivityData {
        available: true,
        last_seq: Some(last_seq),
        events: parsed,
    }
}

fn parse_continuity(value: Option<&Value>) -> Option<String> {
    let map = obj(value)?;
    if map.get("regressed").and_then(Value::as_bool) == Some(true) {
        return Some("Activity sequence reset without an instance change".to_string());
    }
    if let Some(gap) = obj(map.get("gap")) {
        let from = gap.get("from_seq").and_then(Value::as_u64);
        let to = gap.get("to_seq").and_then(Value::as_u64);
        if let (Some(from), Some(to)) = (from, to) {
            if from > 0 && from <= to {
                return Some(format!("Missed activity #{from}-#{to} (retention gap)"));
            }
        }
    }
    if map.get("restarted").and_then(Value::as_bool) == Some(true) {
        return Some("Serving restarted; activity sequence reset".to_string());
    }
    None
}

fn parse_last_run(root: &Map<String, Value>) -> Option<String> {
    let map = obj(root.get("connect")).or_else(|| obj(root.get("launch")))?;
    text_at(map, "last_run").filter(|text| !text.is_empty())
}

fn parse_connect_field(root: &Map<String, Value>) -> Option<ConnectInfo> {
    let map = obj(root.get("connect")).or_else(|| obj(root.get("launch")))?;
    Some(ConnectInfo {
        url: text_at(map, "url").unwrap_or_default(),
        urls: arr(map.get("urls"))
            .iter()
            .filter_map(Value::as_str)
            .filter(|url| !url.is_empty())
            .map(str::to_string)
            .collect(),
        lan_url: text_at(map, "lan_url"),
        key: text_at(map, "key"),
        model: text_at(map, "model"),
        context: num_at(map, "context")
            .filter(|context| *context > 0.0 && *context <= u32::MAX as f64)
            .map(|context| context as u32),
    })
}

fn parse_instance(root: &Map<String, Value>) -> Option<String> {
    let instance = obj(root.get("instance"))?;
    if let Some(id) = text_at(instance, "id").filter(|id| !id.is_empty()) {
        return Some(format!("id:{id}"));
    }
    num_at(instance, "boot_time").map(|boot| format!("boot:{boot}"))
}

fn parse_telemetry(root: &Map<String, Value>) -> Option<String> {
    root.get("quality")
        .and_then(Value::as_object)
        .and_then(|quality| text_at(quality, "telemetry"))
        .or_else(|| text_at(root, "telemetry"))
}

// ---------------------------------------------------------------------------
// Intermediate normalized data

#[derive(Debug, Clone, Default)]
struct ParsedData {
    model: Option<String>,
    max_context: Option<f64>,
    experts: ExpertsSnapshot,
    state_raw: Option<String>,
    engine_error: Option<String>,
    sampled_at: Option<f64>,
    source: Option<String>,
    instance: Option<String>,
    telemetry: Option<String>,
    monitor_connection_state: Option<String>,
    connection_state: ConnectionState,
    live_prompt_read: Option<f64>,
    live_prompt_total: Option<f64>,
    live_generated: Option<f64>,
    live_max_tokens: Option<f64>,
    live_prompt_tokens: Option<f64>,
    active: Option<f64>,
    occupied_slots: Option<f64>,
    slots_effective: Option<f64>,
    waiting: Option<f64>,
    queued: Option<f64>,
    outside_slots: Option<f64>,
    groups: Option<f64>,
    oldest_queue_s: Option<f64>,
    answer_tok_s: Option<f64>,
    prefill_tok_s: Option<f64>,
    aggregate_tok_s: Option<f64>,
    totals_output_tokens: Option<f64>,
    totals_decode_ms: Option<f64>,
    slots: Vec<SlotRow>,
    active_requests: Vec<ActiveRequestRow>,
    recent: Vec<RecentRequestRow>,
    devices: Vec<DeviceRow>,
    ram_used_bytes: Option<f64>,
    ram_total_bytes: Option<f64>,
    topology: TopologyData,
    batch: BatchData,
    stage_in_flight: Vec<StageInFlightRow>,
    stage_sample_span_s: Option<f64>,
    stage_sample_age_s: Option<f64>,
    activity: ActivityData,
    continuity: Option<String>,
    gpu_name: Option<String>,
    gpu_count: Option<f64>,
    cpu_load_pct: Option<f64>,
    cpu_cores: Option<f64>,
    cpu_threads: Option<f64>,
    cpu_sockets: Option<f64>,
    numa_nodes: Option<f64>,
    connect: Option<ConnectInfo>,
    last_run: Option<String>,
    legacy_overview: Option<OverviewModel>,
}

fn apply_batch_and_stage(work: &Map<String, Value>, data: &mut ParsedData) {
    data.batch = parse_batch(work);
    data.stage_in_flight = parse_stage_in_flight(arr(work.get("stage_in_flight")));
    data.stage_sample_span_s = num_at(work, "stage_sample_span_s");
    data.stage_sample_age_s = num_at(work, "stage_sample_age_s");
}

fn apply_work(work: &Map<String, Value>, data: &mut ParsedData) {
    data.active = num_at(work, "active");
    data.occupied_slots = num_at(work, "occupied_slots");
    data.slots_effective = num_at(work, "slots_effective");
    data.waiting = num_at(work, "waiting");
    data.queued = num_at(work, "queued");
    data.outside_slots = num_at(work, "outside_slots");
    data.groups = num_at(work, "groups");
    data.oldest_queue_s = num_at(work, "oldest_queue_s");
    data.slots = parse_slots(arr(work.get("slots")));
    data.active_requests = parse_active_requests(arr(work.get("requests")));
    apply_batch_and_stage(work, data);
}

fn parse_legacy(root: &Map<String, Value>) -> ParsedData {
    let mut data = ParsedData::default();
    let engine = obj(root.get("engine"));
    let live = obj(root.get("live"));
    let hardware = obj(root.get("hardware"));
    let static_hw = obj(root.get("hardware_static"));
    let work = obj(root.get("work"));

    data.sampled_at = num_at(root, "time").or_else(|| num_at(root, "sampled_at"));
    data.source = text_at(root, "source").or_else(|| Some("legacy-metrics".to_string()));
    data.instance = parse_instance(root);
    data.state_raw = live
        .and_then(|map| text_at(map, "state"))
        .or_else(|| text_at(root, "state"));
    data.model = engine.and_then(|map| text_at(map, "model"));
    data.max_context = engine.and_then(|map| num_at(map, "max_context"));
    data.experts = ExpertsSnapshot {
        slots: engine.and_then(|map| num_at(map, "expert_slots")),
        total: engine.and_then(|map| num_at(map, "experts")),
        cache_gb: engine
            .and_then(|map| num_at(map, "expert_cache_mib"))
            .map(|mib| mib / 1024.0),
    };
    data.engine_error = engine
        .and_then(|map| map.get("error"))
        .filter(|value| truthy(Some(value)))
        .map(|value| {
            value
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| "engine error".to_string())
        });
    if data.engine_error.is_none() && data.state_raw.as_deref() == Some("error") {
        data.engine_error = Some("engine error".to_string());
    }
    data.telemetry = parse_telemetry(root);
    data.monitor_connection_state =
        Some(text_at(root, "connection_state").unwrap_or_else(|| "connected".to_string()));

    data.live_prompt_read = live.and_then(|map| num_at(map, "prompt_read"));
    data.live_prompt_total = live.and_then(|map| num_at(map, "prompt_total"));
    data.live_generated = live.and_then(|map| num_at(map, "generated"));
    data.live_max_tokens = live.and_then(|map| num_at(map, "max_tokens"));
    data.live_prompt_tokens = live.and_then(|map| num_at(map, "prompt_tokens"));

    let active_state = matches!(
        data.state_raw.as_deref(),
        Some("reading") | Some("generating")
    );
    data.active = match live {
        Some(map) if map.contains_key("running") => num_at(map, "running"),
        Some(_) => Some(if active_state { 1.0 } else { 0.0 }),
        None => None,
    };
    data.slots_effective = live
        .and_then(|map| num_at(map, "slots_effective").or_else(|| num_at(map, "parallel")))
        .or_else(|| work.and_then(|map| num_at(map, "slots_effective")));
    data.queued = live
        .and_then(|map| num_at(map, "queued"))
        .or_else(|| work.and_then(|map| num_at(map, "queued")));
    data.waiting = live
        .and_then(|map| num_at(map, "waiting"))
        .or_else(|| work.and_then(|map| num_at(map, "waiting")));
    data.outside_slots = live
        .and_then(|map| num_at(map, "outside_slots"))
        .or_else(|| work.and_then(|map| num_at(map, "outside_slots")));
    data.oldest_queue_s = live
        .and_then(|map| num_at(map, "oldest_queue_s"))
        .or_else(|| work.and_then(|map| num_at(map, "oldest_queue_s")));
    data.occupied_slots = work.and_then(|map| num_at(map, "occupied_slots"));
    data.groups = engine
        .and_then(|map| num_at(map, "batch_groups"))
        .or_else(|| work.and_then(|map| num_at(map, "groups")));

    let slots_value = live
        .and_then(|map| map.get("slots"))
        .or_else(|| work.and_then(|map| map.get("slots")));
    data.slots = parse_slots(arr(slots_value));
    let requests_value = work
        .and_then(|map| map.get("requests"))
        .or_else(|| live.and_then(|map| map.get("requests")));
    data.active_requests = parse_active_requests(arr(requests_value));
    if let Some(work) = work {
        apply_batch_and_stage(work, &mut data);
    }

    let rates = obj(root.get("rates"));
    data.answer_tok_s = rates
        .and_then(|map| num_at(map, "answer_tok_s"))
        .or_else(|| live.and_then(|map| num_at(map, "tok_s")));
    data.prefill_tok_s = rates
        .and_then(|map| num_at(map, "prefill_tok_s"))
        .or_else(|| live.and_then(|map| num_at(map, "prefill_tok_s_mean")));
    data.aggregate_tok_s = rates
        .and_then(|map| num_at(map, "aggregate_output_tok_s"))
        .or_else(|| live.and_then(|map| num_at(map, "tok_s")));

    let totals = obj(root.get("totals"));
    data.totals_output_tokens = totals.and_then(|map| num_at(map, "output_tokens"));
    data.totals_decode_ms = totals.and_then(|map| num_at(map, "decode_ms"));
    data.recent = parse_recent_rows(arr(root.get("requests")));

    data.devices = parse_devices(arr(hardware.and_then(|map| map.get("gpus"))));
    data.gpu_name = static_hw.and_then(|map| text_at(map, "gpu_name"));
    data.gpu_count = static_hw.and_then(|map| num_at(map, "gpu_count"));
    if data.devices.is_empty() && data.gpu_count == Some(1.0) {
        if let Some(name) = data.gpu_name.clone() {
            data.devices.push(DeviceRow {
                index: Some(0),
                name: Some(name),
                util: hardware.and_then(|map| num_at(map, "gpu_util")),
                mem_used_bytes: hardware.and_then(|map| num_at(map, "gpu_mem_used")),
                mem_total_bytes: hardware.and_then(|map| num_at(map, "gpu_mem_total")),
                temp: hardware.and_then(|map| num_at(map, "gpu_temp")),
                power: hardware.and_then(|map| num_at(map, "gpu_power")),
                power_limit: hardware.and_then(|map| num_at(map, "gpu_power_limit")),
                pcie_gen: hardware.and_then(|map| num_at(map, "gpu_pcie_gen")),
                pcie_gen_max: hardware.and_then(|map| num_at(map, "gpu_pcie_gen_max")),
                pcie_width: hardware.and_then(|map| num_at(map, "gpu_pcie_width")),
                pcie_width_max: hardware.and_then(|map| num_at(map, "gpu_pcie_width_max")),
            });
        }
    }
    data.ram_used_bytes = hardware.and_then(|map| num_at(map, "ram_used"));
    data.ram_total_bytes = hardware.and_then(|map| num_at(map, "ram_total"));
    data.cpu_load_pct =
        hardware.and_then(|map| num_at(map, "cpu_pct").or_else(|| num_at(map, "cpu")));
    data.cpu_cores = static_hw.and_then(|map| num_at(map, "cores"));
    data.cpu_threads = static_hw.and_then(|map| num_at(map, "threads"));
    data.cpu_sockets = static_hw.and_then(|map| num_at(map, "sockets"));
    data.numa_nodes = static_hw.and_then(|map| num_at(map, "numa_nodes"));
    data.topology = parse_topology(
        root.get("topology")
            .or_else(|| engine.and_then(|map| map.get("topology"))),
    );
    data.activity = parse_activity(root.get("activity"));
    data.continuity = parse_continuity(root.get("activity_continuity"));
    data.connect = parse_connect_field(root);
    data.last_run = parse_last_run(root);
    data
}

fn parse_snapshot_value(root: &Map<String, Value>) -> ParsedData {
    let mut data = ParsedData::default();
    let model_obj = obj(root.get("model"));
    let engine = obj(root.get("engine"));
    let experts = obj(root.get("experts"));
    let work = obj(root.get("work"));

    data.sampled_at = num_at(root, "sampled_at").or_else(|| num_at(root, "time"));
    data.source = text_at(root, "source");
    data.instance = parse_instance(root);
    data.model = model_obj
        .and_then(|map| text_at(map, "id"))
        .or_else(|| text_at(root, "model"));
    data.max_context = model_obj
        .and_then(|map| num_at(map, "context"))
        .or_else(|| num_at(root, "max_context"));
    data.state_raw = root
        .get("live")
        .and_then(Value::as_object)
        .and_then(|map| text_at(map, "state"))
        .or_else(|| text_at(root, "state"));
    data.experts = ExpertsSnapshot {
        slots: experts
            .and_then(|map| num_at(map, "slots"))
            .or_else(|| engine.and_then(|map| num_at(map, "expert_slots"))),
        total: experts
            .and_then(|map| num_at(map, "total"))
            .or_else(|| engine.and_then(|map| num_at(map, "experts"))),
        cache_gb: experts
            .and_then(|map| num_at(map, "cache_gb").or_else(|| num_at(map, "gb")))
            .or_else(|| {
                engine
                    .and_then(|map| num_at(map, "expert_cache_mib"))
                    .map(|mib| mib / 1024.0)
            }),
    };
    data.engine_error = engine
        .and_then(|map| map.get("error"))
        .filter(|value| truthy(Some(value)))
        .map(|value| {
            value
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| "engine error".to_string())
        });
    if data.engine_error.is_none() && data.state_raw.as_deref() == Some("error") {
        data.engine_error = Some("engine error".to_string());
    }
    data.telemetry = parse_telemetry(root);
    data.monitor_connection_state = text_at(root, "connection_state");

    if let Some(live) = obj(root.get("live")) {
        data.live_prompt_read = num_at(live, "prompt_read");
        data.live_prompt_total = num_at(live, "prompt_total");
        data.live_generated = num_at(live, "generated");
        data.live_max_tokens = num_at(live, "max_tokens");
        data.live_prompt_tokens = num_at(live, "prompt_tokens");
    }
    if let Some(work) = work {
        apply_work(work, &mut data);
    }

    let rates = obj(root.get("rates"));
    data.answer_tok_s = rates.and_then(|map| num_at(map, "answer_tok_s"));
    data.prefill_tok_s = rates.and_then(|map| num_at(map, "prefill_tok_s"));
    data.aggregate_tok_s = rates.and_then(|map| num_at(map, "aggregate_output_tok_s"));
    let totals = obj(root.get("totals"));
    data.totals_output_tokens = totals.and_then(|map| num_at(map, "output_tokens"));
    data.totals_decode_ms = totals.and_then(|map| num_at(map, "decode_ms"));
    data.recent = parse_recent_rows(arr(root.get("recent")));

    data.devices = parse_devices(arr(root.get("devices")));
    let ram = obj(root.get("ram"));
    data.ram_used_bytes = ram.and_then(|map| num_at(map, "used"));
    data.ram_total_bytes = ram.and_then(|map| num_at(map, "total"));
    let static_hw = obj(root.get("hardware_static"));
    data.gpu_name = static_hw.and_then(|map| text_at(map, "gpu_name"));
    data.gpu_count = static_hw.and_then(|map| num_at(map, "gpu_count"));
    data.cpu_cores = static_hw.and_then(|map| num_at(map, "cores"));
    data.cpu_threads = static_hw.and_then(|map| num_at(map, "threads"));
    data.cpu_sockets = static_hw.and_then(|map| num_at(map, "sockets"));
    data.numa_nodes = static_hw.and_then(|map| num_at(map, "numa_nodes"));
    if let Some(cpu) = obj(root.get("cpu")) {
        data.cpu_load_pct = num_at(cpu, "load_pct").or_else(|| num_at(cpu, "load"));
        data.cpu_cores = data.cpu_cores.or_else(|| num_at(cpu, "cores"));
        data.cpu_threads = data.cpu_threads.or_else(|| num_at(cpu, "threads"));
        data.cpu_sockets = data.cpu_sockets.or_else(|| num_at(cpu, "sockets"));
        data.numa_nodes = data.numa_nodes.or_else(|| num_at(cpu, "numa_nodes"));
    }

    data.topology = parse_topology(root.get("topology"));
    data.activity = parse_activity(root.get("activity"));
    data.continuity = parse_continuity(root.get("activity_continuity"));
    data.connect = parse_connect_field(root);
    data.last_run = parse_last_run(root);
    data
}

fn parse_monitor_snapshot(snapshot: &MonitorSnapshot) -> ParsedData {
    let devices: Vec<DeviceRow> = snapshot
        .devices
        .iter()
        .map(|device| DeviceRow {
            index: device.index,
            name: device.name.clone(),
            util: device.util,
            mem_used_bytes: device.mem_used_bytes,
            mem_total_bytes: device.mem_total_bytes,
            temp: device.temp,
            power: device.power,
            power_limit: device.power_limit,
            pcie_gen: None,
            pcie_gen_max: None,
            pcie_width: None,
            pcie_width_max: None,
        })
        .collect();
    let recent: Vec<RecentRequestRow> = snapshot
        .recent
        .iter()
        .map(|row| RecentRequestRow {
            id: None,
            time: row.time,
            finish: row.finish.clone(),
            state: row.state.clone(),
            error: row.error,
            prompt_tokens: row.prompt.map(|value| value as f64),
            reused: row.reused.map(|value| value as f64),
            output_tokens: row.output.map(|value| value as f64),
            duration_s: row.duration,
            decode_ms: row.decode_ms,
            tps: row.tps,
            first_engine_token_s: None,
        })
        .collect();
    ParsedData {
        model: snapshot.model.clone(),
        experts: snapshot.experts.clone(),
        sampled_at: snapshot.sampled_at,
        telemetry: snapshot.telemetry.clone(),
        monitor_connection_state: snapshot.connection_state.clone(),
        answer_tok_s: snapshot.rates.answer_tok_s,
        prefill_tok_s: snapshot.rates.prefill_tok_s,
        aggregate_tok_s: snapshot.rates.aggregate_output_tok_s,
        recent,
        gpu_name: devices.iter().find_map(|device| device.name.clone()),
        devices,
        ..ParsedData::default()
    }
}

fn slot_map_complete(slots: &[SlotRow], effective: Option<f64>) -> bool {
    let Some(effective) = effective.filter(|value| {
        value.is_finite() && *value >= 0.0 && value.fract() == 0.0 && *value <= MAX_SLOTS as f64
    }) else {
        return false;
    };
    let effective = effective as usize;
    slots.len() == effective
        && slots
            .iter()
            .enumerate()
            .all(|(index, row)| row.slot == Some(index as u32))
}

fn run_average_speed(output_tokens: Option<f64>, decode_ms: Option<f64>) -> Option<f64> {
    let output = output_tokens?;
    let ms = decode_ms?;
    if output >= 2.0 && ms > 0.0 {
        Some(((output / (ms / 1000.0)) * 10.0).round() / 10.0)
    } else {
        None
    }
}

fn finalize(mut data: ParsedData) -> ParsedData {
    if data.occupied_slots.is_none() && slot_map_complete(&data.slots, data.slots_effective) {
        let occupied = data
            .slots
            .iter()
            .filter(|slot| slot.state.as_deref() != Some("idle"))
            .count();
        data.occupied_slots = Some(occupied as f64);
    }
    if data.aggregate_tok_s.is_none() {
        data.aggregate_tok_s = run_average_speed(data.totals_output_tokens, data.totals_decode_ms)
            .or_else(|| {
                data.recent
                    .first()
                    .and_then(|row| monitor::recent_request_speed(&row.monitor_row()))
            });
    }
    let mut info = data.connect.clone().unwrap_or_default();
    if info.model.is_none() {
        info.model = data.model.clone();
    }
    if info.context.is_none() {
        info.context = data
            .max_context
            .filter(|context| *context > 0.0 && *context <= u32::MAX as f64)
            .map(|context| context as u32);
    }
    data.connect = Some(info);
    if data.monitor_connection_state.is_none() {
        data.monitor_connection_state = Some("connected".to_string());
    }
    data.connection_state = connection_from_str(data.monitor_connection_state.as_deref())
        .unwrap_or(ConnectionState::Connected);
    data
}

// ---------------------------------------------------------------------------
// Payload construction from normalized data

fn last_request_context(data: &ParsedData) -> Option<f64> {
    data.recent.first().and_then(|row| {
        row.prompt_tokens
            .zip(row.output_tokens)
            .map(|(prompt, output)| prompt + output)
    })
}

fn overview_from_data(data: &ParsedData) -> OverviewModel {
    let raw_state = data.state_raw.as_deref().unwrap_or("idle");
    let queued_number = data.queued.unwrap_or(0.0);
    let state = if data.engine_error.is_some() || raw_state == "error" {
        OverviewState::Error
    } else if raw_state == "reading" {
        OverviewState::Reading
    } else if raw_state == "generating" {
        OverviewState::Generating
    } else if queued_number > 0.0 {
        OverviewState::Queued
    } else {
        OverviewState::Idle
    };
    let active = matches!(state, OverviewState::Reading | OverviewState::Generating);
    let (progress_done, progress_total) = match state {
        OverviewState::Reading => data
            .live_prompt_total
            .filter(|total| *total != 0.0)
            .map(|total| (Some(data.live_prompt_read.unwrap_or(0.0)), Some(total)))
            .unwrap_or((None, None)),
        OverviewState::Generating => data
            .live_max_tokens
            .filter(|total| *total != 0.0)
            .map(|total| (Some(data.live_generated.unwrap_or(0.0)), Some(total)))
            .unwrap_or((None, None)),
        _ => (None, None),
    };
    let context_used = if active {
        match (data.live_prompt_tokens, data.live_generated) {
            (Some(prompt), Some(generated)) => Some(prompt + generated),
            _ => last_request_context(data),
        }
    } else {
        last_request_context(data)
    };
    let gpu_snapshots: Vec<GpuSnapshot> =
        data.devices.iter().map(DeviceRow::gpu_snapshot).collect();
    let aggregate = monitor::aggregate_devices(&gpu_snapshots);
    let power_limit = sum_present(data.devices.iter().map(|device| device.power_limit));
    OverviewModel {
        model: data.model.clone(),
        state,
        queued: if queued_number > 0.0 {
            queued_number as u32
        } else {
            0
        },
        context_used,
        context_max: data.max_context,
        progress_done,
        progress_total,
        gpu_name: data
            .gpu_name
            .clone()
            .or_else(|| data.devices.first().and_then(|device| device.name.clone())),
        gpu_util_pct: aggregate.and_then(|value| value.util),
        gpu_temp_c: aggregate.and_then(|value| value.temp),
        gpu_power_w: aggregate.and_then(|value| value.power),
        gpu_power_limit_w: power_limit,
        vram_used_gib: aggregate
            .and_then(|value| value.mem_used_bytes)
            .map(|bytes| bytes / GIB),
        vram_total_gib: aggregate
            .and_then(|value| value.mem_total_bytes)
            .map(|bytes| bytes / GIB),
        ram_used_gib: data.ram_used_bytes.map(|bytes| bytes / GIB),
        ram_total_gib: data.ram_total_bytes.map(|bytes| bytes / GIB),
        experts_slots: data.experts.slots,
        experts_total: data.experts.total,
        expert_cache_gib: data.experts.cache_gb,
        sampled_at: data.sampled_at,
    }
}

fn monitor_snapshot_from(data: &ParsedData) -> MonitorSnapshot {
    MonitorSnapshot {
        connection_state: data.monitor_connection_state.clone(),
        telemetry: data.telemetry.clone(),
        model: data.model.clone(),
        sampled_at: data.sampled_at,
        devices: data.devices.iter().map(DeviceRow::gpu_snapshot).collect(),
        experts: data.experts.clone(),
        rates: RateSnapshot {
            aggregate_output_tok_s: data.aggregate_tok_s,
            prefill_tok_s: data.prefill_tok_s,
            answer_tok_s: data.answer_tok_s,
        },
        recent: data
            .recent
            .iter()
            .map(RecentRequestRow::monitor_row)
            .collect(),
    }
}

fn build_view_model(data: ParsedData, connection: String) -> ViewModel {
    let monitor = monitor_snapshot_from(&data);
    let overview = data
        .legacy_overview
        .clone()
        .unwrap_or_else(|| overview_from_data(&data));

    let overview_payload = OverviewPayload { model: overview };
    let serving_payload = ServingPayload {
        model: data.model.clone(),
        context: data.max_context,
        state: data.state_raw.clone(),
        active: data.active,
        occupied_slots: data.occupied_slots,
        slots_effective: data.slots_effective,
        waiting: data.waiting,
        queued: data.queued,
        outside_slots: data.outside_slots,
        groups: data.groups,
        oldest_queue_s: data.oldest_queue_s,
        aggregate_output_tok_s: data.aggregate_tok_s,
        answer_tok_s: data.answer_tok_s,
        prefill_tok_s: data.prefill_tok_s,
        slots: data.slots.clone(),
        devices: data.devices.clone(),
    };
    let requests_payload = RequestsPayload {
        active: data.active_requests.clone(),
        recent: data.recent.clone(),
        queued: data.queued,
        waiting: data.waiting,
        aggregate_output_tok_s: data.aggregate_tok_s,
        answer_tok_s: data.answer_tok_s,
        sampled_at: data.sampled_at,
    };
    let engine_payload = EnginePayload {
        model: data.model.clone(),
        context: data.max_context,
        topology_mode: data.topology.mode.clone(),
        selected_devices: data.topology.selected_devices.clone(),
        occupied_slots: data.occupied_slots,
        slots_effective: data.slots_effective,
        groups: data.groups,
        queued: data.queued,
        waiting: data.waiting,
        answer_tok_s: data.answer_tok_s,
        prefill_tok_s: data.prefill_tok_s,
        batch: data.batch.clone(),
        stages: data.topology.stages.clone(),
        replica_stages: data.topology.replica_stages.clone(),
        stage_in_flight: data.stage_in_flight.clone(),
        stage_sample_span_s: data.stage_sample_span_s,
        stage_sample_age_s: data.stage_sample_age_s,
        slots: data.slots.clone(),
        experts: data.experts.clone(),
    };
    let hardware_payload = HardwarePayload {
        devices: data.devices.clone(),
        ram_used_bytes: data.ram_used_bytes,
        ram_total_bytes: data.ram_total_bytes,
        topology_mode: data.topology.mode.clone(),
        selected_devices: data.topology.selected_devices.clone(),
        gpu_count: data.gpu_count,
        gpu_name: data.gpu_name.clone(),
        cpu_load_pct: data.cpu_load_pct,
        cpu_cores: data.cpu_cores,
        cpu_threads: data.cpu_threads,
        cpu_sockets: data.cpu_sockets,
        numa_nodes: data.numa_nodes,
        experts: data.experts.clone(),
    };
    let logs_payload = LogsPayload {
        available: data.activity.available,
        source: data.source.clone(),
        last_seq: data.activity.last_seq,
        events: data.activity.events.clone(),
        continuity: data.continuity.clone(),
    };
    let connect_payload = ConnectPayload {
        info: data.connect.clone().unwrap_or_default(),
        last_run: data.last_run.clone(),
    };
    ViewModel {
        connection,
        connection_state: data.connection_state,
        sampled_at: data.sampled_at,
        source: data.source.clone(),
        instance: data.instance.clone(),
        state: ViewModelState::Ready,
        monitor,
        views: vec![
            ViewPayload::Overview(overview_payload),
            ViewPayload::Serving(serving_payload),
            ViewPayload::Requests(requests_payload),
            ViewPayload::Engine(engine_payload),
            ViewPayload::Hardware(hardware_payload),
            ViewPayload::Logs(logs_payload),
            ViewPayload::Connect(connect_payload),
        ],
    }
}

// ---------------------------------------------------------------------------
// Tests

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const NOW: f64 = 1_700_000_000.0;
    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;

    fn legacy_fixture() -> Value {
        json!({
            "time": NOW,
            "engine": {
                "model": "qwen3-fixture",
                "max_context": 32768,
                "expert_slots": 96,
                "experts": 128,
                "expert_cache_mib": 2048,
                "batch_groups": 2
            },
            "live": {
                "state": "generating",
                "running": 2,
                "queued": 1,
                "waiting": 1,
                "parallel": 4,
                "prompt_tokens": 512,
                "generated": 64,
                "max_tokens": 1024,
                "tok_s": 30.0,
                "prefill_tok_s_mean": 10.0,
                "tok_s_window_s": 2.0,
                "slots": [
                    {"slot": 0, "group": 0, "state": "decoding", "request_id": "req-live-0001",
                     "prompt_tokens": 512, "prompt_read": 512, "generated": 64,
                     "held_tokens": 576, "elapsed_s": 2.0, "tok_s": 30.0},
                    {"slot": 1, "group": 0, "state": "reading", "request_id": "req-live-0002",
                     "prompt_tokens": 300, "prompt_read": 20, "generated": 0},
                    {"slot": 2, "group": 1, "state": "idle"},
                    {"slot": 3, "group": 1, "state": "idle"}
                ],
                "requests": [
                    {"id": "req-live-0001", "state": "decoding", "slot": 0, "group": 0,
                     "prompt_tokens": 512, "prompt_read": 512, "generated": 64,
                     "first_engine_token_s": 0.42, "tok_s": 30.0}
                ]
            },
            "hardware": {
                "cpu_pct": 14.0,
                "ram_used": 4.0 * GIB_F,
                "ram_total": 16.0 * GIB_F,
                "gpu_util": 60,
                "gpu_mem_used": 6.0 * GIB_F,
                "gpu_mem_total": 16.0 * GIB_F,
                "gpu_temp": 61,
                "gpu_power": 270,
                "gpu_power_limit": 500,
                "gpus": [
                    {"index": 0, "name": "RTX Fixture A",
                     "mem_used": 4.0 * GIB_F, "mem_total": 8.0 * GIB_F, "util": 60.0,
                     "temp": 61.0, "power": 180.0, "power_limit": 250.0,
                     "pcie_gen": 4, "pcie_gen_max": 4, "pcie_width": 16, "pcie_width_max": 16},
                    {"index": 1, "name": "RTX Fixture B",
                     "mem_used": 2.0 * GIB_F, "mem_total": 8.0 * GIB_F, "util": 25.0,
                     "temp": 55.0, "power": 90.0, "power_limit": 250.0,
                     "pcie_gen": 4, "pcie_gen_max": 4, "pcie_width": 8, "pcie_width_max": 16}
                ]
            },
            "hardware_static": {
                "gpu_name": "RTX Fixture",
                "gpu_count": 2,
                "cores": 8,
                "threads": 16,
                "sockets": 1,
                "numa_nodes": 1
            },
            "requests": [
                {"id": "req-done-0001", "time": NOW - 5.0, "duration_s": 4.2,
                 "finish": "stop", "prompt_tokens": 1000, "reused": 200,
                 "output_tokens": 120, "decode_ms": 3800.0,
                 "first_engine_token_s": 0.35},
                {"id": "req-done-0002", "time": NOW - 9.0, "duration_s": 1.0,
                 "finish": "error", "error": true, "prompt_tokens": 10,
                 "reused": 0, "output_tokens": 0}
            ],
            "totals": {"requests": 2, "output_tokens": 40000, "decode_ms": 1000000.0},
            "topology": {
                "mode": "split",
                "selected_devices": [0, 1],
                "resolved": true,
                "stages": [
                    {"stage": 0, "engine_ordinal": 0, "device_index": 0,
                     "layer_start": 0, "layer_end": 15},
                    {"stage": 1, "engine_ordinal": 1, "device_index": 1,
                     "layer_start": 16, "layer_end": 31}
                ]
            },
            "activity": {
                "last_seq": 3,
                "events": [
                    {"seq": 1, "at": NOW - 5.0, "request_id": "abcdef012345", "event": "queued"},
                    {"seq": 2, "at": NOW - 4.5, "request_id": "abcdef012345", "event": "reading"},
                    {"seq": 3, "at": NOW - 4.0, "request_id": "abcdef012345",
                     "event": "finished", "outcome": "stop"}
                ]
            },
            "connect": {
                "url": "http://127.0.0.1:9000",
                "urls": ["http://127.0.0.1:9000", "http://192.168.1.5:9000"],
                "key": "sk-fixture-1234567890",
                "model": "qwen3-fixture",
                "context": 32768
            }
        })
    }

    fn snapshot_fixture() -> Value {
        json!({
            "schema_version": 1,
            "source": "fixture-snapshot",
            "sampled_at": NOW,
            "model": {"id": "qwen3-snapshot", "loaded": true, "context": 32768},
            "work": {
                "active": 1,
                "occupied_slots": 1,
                "slots_effective": 2,
                "waiting": 0,
                "queued": 0,
                "groups": 1,
                "oldest_queue_s": 0.5,
                "effective_rows_window": 128.0,
                "batch_active_rows_window": 64.0,
                "batch_sample_windows": 5.0,
                "batch_sample_span_s": 2.0,
                "batch_sample_age_s": 0.25,
                "stage_in_flight": [{"stage": 0, "percent": 75.0}],
                "stage_sample_span_s": 1.0,
                "stage_sample_age_s": 0.1,
                "slots": [
                    {"slot": 0, "group": 0, "replica": 0, "request_id": "abcdef012345",
                     "state": "decoding", "held_tokens": 640, "prompt_tokens": 512,
                     "generated": 128, "elapsed_s": 4.0, "tok_s": 32.0},
                    {"slot": 1, "group": 0, "state": "idle"}
                ],
                "requests": [
                    {"id": "abcdef012345", "state": "decoding", "slot": 0, "group": 0,
                     "replica": 0, "prompt_tokens": 512, "prompt_read": 512,
                     "generated": 128, "first_engine_token_s": 0.42}
                ]
            },
            "rates": {
                "answer_tok_s": 32.0,
                "prefill_tok_s": 12.0,
                "aggregate_output_tok_s": 44.0,
                "output_tokens_server_counter": 500
            },
            "topology": {
                "mode": "split",
                "configured_split": "2",
                "selected_devices": [0, 1],
                "resolved": true,
                "stages": [
                    {"stage": 0, "engine_ordinal": 0, "device_index": 0,
                     "layer_start": 0, "layer_end": 15},
                    {"stage": 1, "engine_ordinal": 1, "device_index": 1,
                     "layer_start": 16, "layer_end": 31}
                ],
                "replica_devices": [],
                "replica_stages": [],
                "source": "fixture"
            },
            "devices": [
                {"index": 0, "name": "RTX Fixture A", "mem_used": 4.0 * GIB_F,
                 "mem_total": 8.0 * GIB_F, "util": 60.0, "temp": 61.0,
                 "power": 180.0, "power_limit": 250.0, "pcie_gen": 4,
                 "pcie_gen_max": 4, "pcie_width": 16, "pcie_width_max": 16},
                {"index": 1, "name": "RTX Fixture B", "mem_used": 2.0 * GIB_F,
                 "mem_total": 8.0 * GIB_F, "util": 25.0, "temp": 55.0,
                 "power": 90.0, "power_limit": 250.0, "pcie_gen": 4,
                 "pcie_gen_max": 4, "pcie_width": 8, "pcie_width_max": 16}
            ],
            "ram": {"used": 6.0 * GIB_F, "total": 16.0 * GIB_F},
            "recent": [
                {"id": "recent-000001", "time": NOW - 2.0, "duration_s": 3.8,
                 "finish": "stop", "prompt_tokens": 512, "reused": 64,
                 "output_tokens": 128, "decode_ms": 3800.0,
                 "first_engine_token_s": 0.35}
            ],
            "totals": {"requests": 1, "output_tokens": 120, "decode_ms": 3800.0},
            "activity": {
                "last_seq": 2,
                "events": [
                    {"seq": 1, "at": NOW - 3.0, "request_id": "abcdef012345",
                     "event": "queued"},
                    {"seq": 2, "at": NOW - 1.0, "request_id": "abcdef012345",
                     "event": "finished", "outcome": "stop"}
                ]
            },
            "quality": {"telemetry": "available"}
        })
    }

    fn render_opts(width: usize) -> ViewRenderOptions {
        ViewRenderOptions {
            width,
            height: 30,
            now: Some(NOW),
            glyphs: monitor::Glyphs::Ascii,
            show_key: false,
            frozen: false,
        }
    }

    fn text(lines: &[String]) -> String {
        lines.join("\n")
    }

    fn assert_fits(model: &ViewModel, width: usize) {
        let opts = render_opts(width);
        for (view, lines) in model.all_lines(&opts) {
            for line in lines {
                assert!(
                    line.chars().count() <= width,
                    "{view:?} line exceeds width {width}: {line:?}"
                );
            }
        }
    }

    #[test]
    fn legacy_metrics_bind_all_seven_views() {
        let model = ViewModel::from_value(&legacy_fixture()).expect("legacy metrics bind");
        assert_eq!(model.state, ViewModelState::Ready);
        assert_eq!(model.source.as_deref(), Some("legacy-metrics"));
        assert_eq!(model.sampled_at, Some(NOW));
        let views: Vec<View> = model.views.iter().map(ViewPayload::view).collect();
        assert_eq!(views, View::ALL.to_vec());
        assert_eq!(model.monitor.connection_state.as_deref(), Some("connected"));
        assert_eq!(model.monitor.devices.len(), 2);
        assert_eq!(
            model.monitor.recent[0].prompt,
            Some(1000),
            "recent row binds into the monitor snapshot"
        );

        let opts = render_opts(110);
        let all = model.all_lines(&opts);
        assert_eq!(all.len(), 7);
        for (_, lines) in &all {
            assert!(!lines.is_empty());
            assert!(lines[0].starts_with(&format!("{BRAND}  ")));
        }

        // Overview
        let overview = text(&model.lines(View::Overview, &opts));
        assert!(overview.contains(&format!("{BRAND}  Overview")));
        assert!(overview.contains("qwen3-fixture"));
        assert_eq!(
            model.overview().unwrap().model.state,
            OverviewState::Generating
        );
        assert_eq!(model.overview().unwrap().model.context_used, Some(576.0));

        // Serving
        let serving = text(&model.lines(View::Serving, &opts));
        assert!(serving.contains("2 ACTIVE   2/4 SLOTS   1 WAITING   1 QUEUED"));
        assert!(serving.contains("ALL OUTPUT 30.0 tok/s   ANSWER 30.0 tok/s   PROMPT 10.0 tok/s"));
        assert!(serving.contains("req-live-0001"));
        assert!(serving.contains("RTX Fixture A"));
        assert!(serving.contains("S0   decoding"));

        // Requests
        let requests = text(&model.lines(View::Requests, &opts));
        assert!(requests.contains("1 LIVE   2 RECENT   1 PRE-ADMIT   1 ENGINE WAIT"));
        assert!(requests.contains("req-live-0001"));
        assert!(requests.contains("req-done-0001"));
        assert!(requests.contains("RECENTLY FINISHED"));

        // Engine
        let engine = text(&model.lines(View::Engine, &opts));
        assert!(engine.contains("split   2 SELECTED GPUS"));
        assert!(engine.contains("2 / 4 SLOTS   2 BATCH GROUPS   32,768 CONTEXT"));
        assert!(engine.contains("STAGES / HOST SPAN"));
        assert!(engine.contains("S0  GPU 0  L0-15"));
        assert!(engine.contains("SLOT CONTEXTS"));
        assert!(engine.contains("req-live-0001"));

        // Hardware
        let hardware = text(&model.lines(View::Hardware, &opts));
        assert!(hardware.contains("2 GPU DEVICES     270 W TOTAL BOARD POWER"));
        assert!(hardware.contains("GPU 0  RTX Fixture A  60%  61C  180W of 250W  Link Gen4 x16"));
        assert!(hardware.contains("GPU 1  RTX Fixture B"));
        assert!(hardware.contains("HOST RAM 4.0/16.0 GiB"));
        assert!(hardware.contains("CPU 14%  cores 8  threads 16  sockets 1  NUMA 1"));
        assert!(hardware.contains("Experts in VRAM"));
        assert!(hardware.contains("GPU model RTX Fixture"));

        // Logs
        let logs = text(&model.lines(View::Logs, &opts));
        assert!(logs.contains("3 VISIBLE EVENTS    LAST SEQ 3"));
        assert!(logs.contains("Server source legacy-metrics"));
        assert!(logs.contains("#1"));
        assert!(logs.contains("finished (stop)"));
        assert!(logs.contains("abcdef012345   queued \u{2192} reading \u{2192} finished"));

        // Connect
        let connect_text = text(&model.lines(View::Connect, &opts));
        assert!(connect_text.contains(&format!("{BRAND}  Connect   http://127.0.0.1:9000")));
        assert!(connect_text.contains("key sk-fixture••••"));
        assert!(connect_text.contains("model qwen3-fixture"));
        assert!(connect_text.contains("http://192.168.1.5:9000/v1"));

        let mut reveal = render_opts(110);
        reveal.show_key = true;
        let connect_revealed = text(&model.lines(View::Connect, &reveal));
        assert!(connect_revealed.contains("sk-fixture-1234567890"));

        assert_fits(&model, 80);
    }

    #[test]
    fn v1_snapshot_binds_all_seven_views() {
        let model = ViewModel::from_value(&snapshot_fixture()).expect("snapshot binds");
        assert_eq!(model.source.as_deref(), Some("fixture-snapshot"));
        assert_eq!(model.views.len(), 7);
        let opts = render_opts(110);

        let overview = text(&model.lines(View::Overview, &opts));
        assert!(overview.contains("qwen3-snapshot"));
        assert_eq!(model.overview().unwrap().model.state, OverviewState::Idle);

        let serving = text(&model.lines(View::Serving, &opts));
        assert!(serving.contains("1 ACTIVE   1/2 SLOTS   0 WAITING   0 QUEUED"));
        assert!(serving.contains("ALL OUTPUT 44.0 tok/s   ANSWER 32.0 tok/s   PROMPT 12.0 tok/s"));
        assert!(serving.contains("abcdef012345"));

        let requests = text(&model.lines(View::Requests, &opts));
        assert!(requests.contains("1 LIVE   1 RECENT"));
        assert!(requests.contains("abcdef012345"));
        assert!(requests.contains("recent-000001"));
        assert!(requests.contains("0.42s"));

        let engine = text(&model.lines(View::Engine, &opts));
        assert!(engine.contains("split   2 SELECTED GPUS"));
        assert!(engine.contains("1 / 2 SLOTS   1 BATCH GROUPS   32,768 CONTEXT"));
        assert!(engine.contains("S0  GPU 0  L0-15"));
        assert!(engine.contains("75%"));
        assert!(engine.contains("Engine rows/window  128.0 processed  64.0 active"));
        assert!(engine.contains("Sample 5 windows / 2.0s  age 0.2s"));
        assert!(engine.contains("Stage sample span 1.0s  age 0.1s"));
        assert!(engine.contains("S0   decoding"));
        assert!(engine.contains("abcdef012345"));

        let hardware = text(&model.lines(View::Hardware, &opts));
        assert!(hardware.contains("2 GPU DEVICES     270 W TOTAL BOARD POWER"));
        assert!(hardware.contains("GPU 1  RTX Fixture B  25%  55C  90W of 250W  Link Gen4 x8"));
        assert!(hardware.contains("HOST RAM 6.0/16.0 GiB"));
        assert!(hardware.contains("CPU --  cores --"));

        let logs = text(&model.lines(View::Logs, &opts));
        assert!(logs.contains("2 VISIBLE EVENTS    LAST SEQ 2"));
        assert!(logs.contains("finished (stop)"));
        assert!(logs.contains("abcdef012345   queued \u{2192} finished"));

        let connect_text = text(&model.lines(View::Connect, &opts));
        assert!(connect_text.contains("Connect an app"));
        assert!(connect_text.contains("http://127.0.0.1:8080/v1"));
        assert!(connect_text.contains("model qwen3-snapshot"));
        assert!(connect_text.contains("key off"));

        assert_fits(&model, 80);
    }

    #[test]
    fn missing_fields_render_placeholders_not_invented_zeroes() {
        let value = json!({
            "live": {"state": "idle"},
            "engine": {},
            "hardware": {},
            "requests": []
        });
        let model = ViewModel::from_value(&value).expect("minimal metrics bind");
        let opts = render_opts(90);

        let overview = text(&model.lines(View::Overview, &opts));
        assert!(overview.contains(&format!("{BRAND}  Overview")));
        assert!(overview.contains("--"));

        let serving = text(&model.lines(View::Serving, &opts));
        assert!(serving.contains("ALL OUTPUT --   ANSWER --   PROMPT --"));
        assert!(serving.contains("No slot rows reported"));
        assert!(serving.contains("Model --   Context --"));
        assert!(!serving.contains("0 tok/s"));

        let requests = text(&model.lines(View::Requests, &opts));
        assert!(requests.contains("No live request summaries"));
        assert!(requests.contains("No completed request summaries retained"));
        assert!(requests.contains("PRE-ADMIT   -- ENGINE WAIT"));

        let engine = text(&model.lines(View::Engine, &opts));
        assert!(engine.contains("Stage/layer mapping unavailable"));
        assert!(engine.contains("Complete slot map unavailable"));
        assert!(engine.contains("-- / -- SLOTS"));

        let hardware = text(&model.lines(View::Hardware, &opts));
        assert!(hardware.contains("0 GPU DEVICES     -- TOTAL BOARD POWER"));
        assert!(hardware.contains("Per-device sensor readings unavailable"));
        assert!(hardware.contains("HOST RAM --/-- GiB"));
        assert!(hardware.contains("CPU --  cores --  threads --"));

        let logs = text(&model.lines(View::Logs, &opts));
        assert!(logs.contains("Request activity unavailable on this server"));
        assert!(logs.contains("No request lifecycle available"));

        let connect_text = text(&model.lines(View::Connect, &opts));
        assert!(connect_text.contains("Connect an app"));
        assert!(connect_text.contains("http://127.0.0.1:8080/v1"));
        assert!(connect_text.contains("key off"));
        assert_eq!(model.monitor.rates.aggregate_output_tok_s, None);

        assert_fits(&model, 60);
    }

    #[test]
    fn invalid_or_non_telemetry_payloads_produce_error_state() {
        assert!(matches!(
            ViewModel::from_json_str("{not json").unwrap_err(),
            ViewError::InvalidJson(message) if message.starts_with("key must be a string")
        ));
        assert_eq!(
            ViewModel::from_value(&json!({"foo": 1})).unwrap_err(),
            ViewError::NotTelemetry
        );

        let model = ViewModel::from_json("http://127.0.0.1:8080", "{not json");
        assert_eq!(model.state, ViewModelState::Error);
        assert_eq!(model.connection_state, ConnectionState::Incompatible);
        assert_eq!(model.views.len(), 7);
        let opts = render_opts(100);
        for view in View::ALL {
            let payload = model.payload(view).expect("error payload per view");
            assert_eq!(payload.view(), view);
            assert!(matches!(payload, ViewPayload::Error(_)));
            let lines = model.lines(view, &opts);
            assert!(lines[0].contains("INCOMPATIBLE"), "{lines:?}");
            assert!(lines[1].starts_with("Error: invalid JSON:"));
            assert!(lines
                .iter()
                .any(|line| line.contains("No telemetry data bound")));
        }
        let direct = ViewModel::error("http://127.0.0.1:8080", "connection reset");
        let lines = text(&direct.lines(View::Requests, &opts));
        assert!(lines.contains("Error: connection reset"));
        assert_eq!(
            direct.monitor.connection_state.as_deref(),
            Some("incompatible")
        );

        let engine_error = ViewModel::from_value(
            &json!({"live": {"state": "error"}, "engine": {"error": "boom"}}),
        )
        .expect("engine error metrics still bind");
        assert_eq!(engine_error.state, ViewModelState::Ready);
        assert_eq!(
            engine_error.overview().unwrap().model.state,
            OverviewState::Error
        );
        assert!(text(&engine_error.lines(View::Overview, &opts)).contains("Error"));
    }

    #[test]
    fn monitor_snapshot_binds_without_work_or_activity() {
        let snapshot = MonitorSnapshot {
            connection_state: Some("connected".to_string()),
            telemetry: Some("available".to_string()),
            model: Some("monitor-model".to_string()),
            sampled_at: Some(NOW),
            devices: vec![GpuSnapshot {
                index: Some(0),
                name: Some("Monitor GPU".to_string()),
                util: Some(40.0),
                mem_used_bytes: Some(2.0 * GIB_F),
                mem_total_bytes: Some(8.0 * GIB_F),
                temp: Some(50.0),
                power: Some(100.0),
                power_limit: Some(300.0),
            }],
            experts: ExpertsSnapshot {
                slots: Some(8.0),
                total: Some(16.0),
                cache_gb: Some(1.5),
            },
            rates: RateSnapshot {
                aggregate_output_tok_s: Some(20.0),
                prefill_tok_s: Some(5.0),
                answer_tok_s: Some(15.0),
            },
            recent: vec![RecentRequestSnapshot {
                time: Some(NOW - 1.0),
                state: Some("Done".to_string()),
                finish: Some("stop".to_string()),
                error: false,
                prompt: Some(100),
                reused: Some(10),
                output: Some(20),
                tps: Some(12.5),
                decode_ms: Some(1600.0),
                duration: Some(1.8),
            }],
        };
        let model = ViewModel::from_snapshot(&snapshot);
        assert_eq!(model.monitor, snapshot);
        assert_eq!(model.views.len(), 7);
        let opts = render_opts(110);
        let overview = text(&model.lines(View::Overview, &opts));
        assert!(overview.contains("monitor-model"));
        let serving = text(&model.lines(View::Serving, &opts));
        assert!(serving.contains("ALL OUTPUT 20.0 tok/s   ANSWER 15.0 tok/s   PROMPT 5.0 tok/s"));
        assert!(serving.contains("No slot rows reported"));
        let hardware = text(&model.lines(View::Hardware, &opts));
        assert!(hardware.contains("GPU 0  Monitor GPU  40%  50C  100W of 300W"));
        assert!(hardware.contains("Experts in VRAM"));
        let logs = text(&model.lines(View::Logs, &opts));
        assert!(logs.contains("Request activity unavailable on this server"));
        let requests = text(&model.lines(View::Requests, &opts));
        assert!(requests.contains("No live request summaries"));
        assert!(requests.contains("1 RECENT"));
        assert_fits(&model, 70);
    }

    #[test]
    fn serialized_monitor_snapshot_json_binds_through_snapshot_parser() {
        let snapshot: MonitorSnapshot = serde_json::from_value(json!({
            "connection_state": "stale",
            "telemetry": "available",
            "model": "serialized-model",
            "sampled_at": NOW,
            "devices": [{"index": 0, "name": "Serialized GPU", "util": 10.0,
                         "mem_used": 1.0 * GIB_F, "mem_total": 4.0 * GIB_F,
                         "temp": 45.0, "power": 80.0}],
            "experts": {"slots": 4.0, "total": 8.0, "cache_gb": 0.5},
            "rates": {"aggregate_output_tok_s": 3.0, "prefill_tok_s": 2.0, "answer_tok_s": 1.0},
            "recent": [{"time": NOW, "state": "Done", "prompt": 10, "reused": 0,
                        "output": 5, "tps": 2.5, "duration": 2.0}]
        }))
        .expect("snapshot deserializes");
        let model = ViewModel::from_value(&serde_json::to_value(&snapshot).unwrap())
            .expect("serialized snapshot binds");
        assert_eq!(model.connection_state, ConnectionState::Stale);
        assert_eq!(model.source, None);
        assert_eq!(model.monitor.sampled_at, Some(NOW));
        let opts = render_opts(100);
        let serving = text(&model.lines(View::Serving, &opts));
        assert!(serving.contains("STALE"));
        assert!(serving.contains("Serialized GPU"));
        let overview = text(&model.lines(View::Overview, &opts));
        assert!(overview.contains("serialized-model"));
    }

    #[test]
    fn rendering_is_deterministic_and_width_bounded() {
        let value = legacy_fixture();
        let first = ViewModel::from_value(&value).unwrap();
        let second = ViewModel::from_value(&value).unwrap();
        assert_eq!(first, second);
        for width in [1, 20, 40, 80, 140] {
            let opts = render_opts(width);
            let lines_a = first.all_lines(&opts);
            let lines_b = second.all_lines(&opts);
            assert_eq!(lines_a, lines_b);
            for (_, lines) in &lines_a {
                for line in lines {
                    assert!(line.chars().count() <= width, "width {width}: {line:?}");
                }
            }
        }
        let snapshot = ViewModel::from_value(&snapshot_fixture()).unwrap();
        assert_eq!(
            snapshot.lines(View::Engine, &render_opts(90)),
            snapshot.lines(View::Engine, &render_opts(90))
        );
    }

    #[test]
    fn stale_and_missing_activity_states_are_explicit() {
        let value = legacy_fixture();
        let mut model = ViewModel::from_value(&value).unwrap();
        let opts = ViewRenderOptions {
            now: Some(NOW + 60.0),
            ..render_opts(110)
        };
        let overview = text(&model.lines(View::Overview, &opts));
        assert!(overview.contains("[STALE]"), "{overview}");

        model.monitor.recent.clear();
        assert_eq!(model.monitor.recent.len(), 0);

        let unavailable = ViewModel::from_value(&json!({
            "sampled_at": NOW,
            "model": {"id": "m", "context": 1024},
            "work": {"active": 0},
            "recent": []
        }))
        .unwrap();
        let logs = text(&unavailable.lines(View::Logs, &render_opts(100)));
        assert!(logs.contains("Request activity unavailable on this server"));
        let logs_payload = unavailable
            .views
            .iter()
            .find_map(|payload| match payload {
                ViewPayload::Logs(payload) => Some(payload),
                _ => None,
            })
            .unwrap();
        assert!(!logs_payload.available);
        assert_eq!(logs_payload.last_seq, None);
    }

    #[test]
    fn request_and_activity_filters_match_reference_haystacks() {
        let model = ViewModel::from_value(&legacy_fixture()).expect("legacy metrics bind");
        let ViewPayload::Requests(requests) = model.payload(View::Requests).unwrap() else {
            panic!("requests payload");
        };
        assert_eq!(requests.matching_active("").len(), 1);
        assert_eq!(requests.matching_active("LIVE").len(), 1);
        assert_eq!(requests.matching_active("decoding").len(), 1);
        assert_eq!(requests.matching_active("req-live-0001").len(), 1);
        assert!(requests.matching_active("done").is_empty());
        assert_eq!(requests.matching_recent("").len(), 2);
        assert_eq!(requests.matching_recent("DONE").len(), 2);
        assert_eq!(requests.matching_recent("req-done-0002").len(), 1);
        assert!(requests.matching_recent("live").is_empty());

        let ViewPayload::Logs(logs) = model.payload(View::Logs).unwrap() else {
            panic!("logs payload");
        };
        assert_eq!(logs.matching_events("").len(), 3);
        assert_eq!(logs.matching_events("finished").len(), 1);
        assert_eq!(logs.matching_events("abcdef").len(), 3);
        assert_eq!(logs.matching_events("STOP").len(), 1);
        assert!(logs.matching_events("queued-by-nobody").is_empty());
    }

    #[test]
    fn legacy_root_rates_are_bound_into_serving_and_requests() {
        let value = json!({
            "time": NOW,
            "engine": {"model": "rate-model"},
            "live": {"state": "generating", "tok_s": null, "prefill_tok_s_mean": 10.0},
            "rates": {
                "aggregate_output_tok_s": 42.5,
                "answer_tok_s": 50.4,
                "prefill_tok_s": 820.0
            }
        });
        let model = ViewModel::from_value(&value).expect("rates bind");
        let opts = render_opts(100);
        let serving = text(&model.lines(View::Serving, &opts));
        assert!(serving.contains("ALL OUTPUT 42.5 tok/s   ANSWER 50.4 tok/s   PROMPT 820.0 tok/s"));
        let requests = text(&model.lines(View::Requests, &opts));
        assert!(requests.contains("ALL OUTPUT 42.5 tok/s   ANSWER 50.4 tok/s"));
    }

    #[test]
    fn continuity_notice_is_rendered_when_present() {
        let mut value = legacy_fixture();
        value["activity_continuity"] = json!({"gap": {"from_seq": 4, "to_seq": 9}});
        let model = ViewModel::from_value(&value).unwrap();
        let logs = text(&model.lines(View::Logs, &render_opts(110)));
        assert!(logs.contains("CONTINUITY  Missed activity #4-#9 (retention gap)"));
    }
    #[test]
    fn sparklines_follow_ascii_unicode_and_missing_samples() {
        let values = [Some(0.0), Some(50.0), Some(100.0), None];
        assert_eq!(sparkline(&values, monitor::Glyphs::Unicode, 4), "▁▄█ ");
        assert_eq!(sparkline(&values, monitor::Glyphs::Ascii, 4), ".=@ ");
        assert_eq!(sparkline(&[None, None], monitor::Glyphs::Unicode, 4), "--");
        assert_eq!(sparkline(&[], monitor::Glyphs::Ascii, 4), "--");
        assert_eq!(
            normalized_sparkline(
                &[None, Some(1.0), Some(2.0), Some(3.0)],
                monitor::Glyphs::Ascii,
                8
            ),
            " .=@"
        );
        assert_eq!(
            normalized_sparkline(&[None, Some(2.0), Some(2.0)], monitor::Glyphs::Ascii, 8),
            " =="
        );
        assert_eq!(
            rate_trend_line("Output trend", &[None, None], monitor::Glyphs::Ascii, 8),
            "Output trend  --"
        );
        let trend = rate_trend_line(
            "Output trend",
            &[Some(10.0), Some(20.0), Some(15.0)],
            monitor::Glyphs::Unicode,
            8,
        );
        assert!(trend.contains("tok/s"), "{trend}");
        assert!(trend.contains("10.000-20.000"), "{trend}");
        let work = work_trend_line(
            "Rows trend",
            &[Some(2.0), Some(4.0), Some(3.0)],
            monitor::Glyphs::Ascii,
            "/win",
            1,
        )
        .expect("work trend");
        assert!(work.contains("/win"), "{work}");
        assert!(work.contains("2.0-4.0"), "{work}");

        assert_eq!(
            sparkline_with(&[Some(100.0), Some(100.0)], SparkGlyphs::Braille, 1),
            "⣿"
        );
        let half = sparkline_with(&[Some(50.0), None], SparkGlyphs::Braille, 1);
        assert_eq!(half.chars().next().unwrap() as u32, 0x2844);
        assert_eq!(sparkline_with(&[None, None], SparkGlyphs::Braille, 2), "--");
        let normalized = normalized_sparkline_with(
            &[Some(1.0), Some(2.0), Some(3.0), Some(4.0)],
            SparkGlyphs::Braille,
            2,
        );
        assert_eq!(normalized.chars().count(), 2);
        assert!(normalized
            .chars()
            .all(|character| character == ' ' || ('\u{2800}'..='\u{28ff}').contains(&character)));
        assert_ne!(normalized, "--");
    }

    #[test]
    fn monitor_history_accumulates_devices_requests_and_resets_per_instance() {
        let value = legacy_fixture();
        let model = ViewModel::from_value(&value).expect("legacy fixture binds");
        let mut history = MonitorHistory::default();
        history.add(&model);
        history.add(&model);
        assert_eq!(history.output_rate.len(), 2);
        assert_eq!(history.device_util.len(), 2);
        assert_eq!(history.device_vram.len(), 2);
        assert_eq!(
            history.request_history.len(),
            2,
            "same recent ids are not duplicated"
        );
        assert!(history
            .request_history
            .iter()
            .all(|row| row.id.as_deref().is_some()));
        history.gap();
        assert_eq!(history.output_rate.back(), Some(&None));
        assert_eq!(history.batch_rows.back(), Some(&None));
        assert!(history
            .device_util
            .values()
            .all(|series| series.back() == Some(&None)));

        let mut changed = value.clone();
        changed["instance"] = json!({"id": "another-server"});
        let next = ViewModel::from_value(&changed).expect("changed instance binds");
        history.add(&next);
        assert_eq!(history.instance.as_deref(), Some("id:another-server"));
        assert_eq!(
            history.output_rate.len(),
            1,
            "new instance clears rate history"
        );
        assert_eq!(
            history.request_history.len(),
            2,
            "request history repopulates"
        );
        assert_eq!(history.device_util.len(), 2);
    }
}
