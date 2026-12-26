//! Monitor / detail view data formatting and ratatui line builders.
//!
//! Ported from the reference monitor cards, tables and dashboard modules.
//! (baseline commit 4f07a6b18). Everything here is pure: a serializable
//! [`MonitorSnapshot`] goes in, deterministic strings and [`Line`] values come out.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use serde::{Deserialize, Serialize};

use crate::shell::BRAND;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Glyph set for meters and bars.
///
/// `Ascii` is the plain-ASCII fallback (`.`/`#`/`-`); `Unicode` uses the block
/// glyphs and `·` separator the reference terminal renderer uses when the
/// stream encoding allows them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Glyphs {
    #[default]
    Ascii,
    Unicode,
}

/// One graphics card from the monitor telemetry.
///
/// `mem_used` / `mem_total` are accepted as byte-count aliases on input, the
/// shape of the `/metrics` hardware rows. They are serialized with explicit
/// `_bytes` names.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuSnapshot {
    pub index: Option<u32>,
    pub name: Option<String>,
    pub util: Option<f64>,
    #[serde(alias = "mem_used")]
    pub mem_used_bytes: Option<f64>,
    #[serde(alias = "mem_total")]
    pub mem_total_bytes: Option<f64>,
    pub temp: Option<f64>,
    pub power: Option<f64>,
    pub power_limit: Option<f64>,
}

/// Expert cache occupancy. `cache_gb` is the normalized Overview figure (the
/// server's `expert_cache_mib / 1024`), and accepts `gb` as an alias.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExpertsSnapshot {
    pub slots: Option<f64>,
    pub total: Option<f64>,
    #[serde(alias = "gb")]
    pub cache_gb: Option<f64>,
}

/// Server-side throughput rates (`rates` in the monitor snapshot).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RateSnapshot {
    pub aggregate_output_tok_s: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub answer_tok_s: Option<f64>,
}

/// One finished request row.
///
/// The normalized Overview fields are `time`, `state`, `prompt`, `reused`,
/// `output`, `tps`, `duration`. Raw telemetry names (`prompt_tokens`,
/// `output_tokens`, `duration_s`, `finish`, `error`, `decode_tok_s`) are
/// accepted alongside them.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RecentRequestSnapshot {
    /// Unix timestamp in seconds; `0`/missing renders as `--:--:--`.
    pub time: Option<f64>,
    /// Normalized status or raw finish reason.
    pub state: Option<String>,
    #[serde(alias = "finish_reason")]
    pub finish: Option<String>,
    pub error: bool,
    #[serde(alias = "prompt_tokens")]
    pub prompt: Option<u64>,
    pub reused: Option<u64>,
    #[serde(alias = "output_tokens")]
    pub output: Option<u64>,
    /// Explicit decode speed. When absent it is derived from `output` and
    /// `decode_ms` like the reference `request_speed`.
    #[serde(alias = "decode_tok_s")]
    pub tps: Option<f64>,
    pub decode_ms: Option<f64>,
    #[serde(alias = "duration_s")]
    pub duration: Option<f64>,
}

/// Serializable monitor snapshot for the cards and tables this module renders.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MonitorSnapshot {
    /// `connected`, `connecting`, `stale`, `disconnected`, `auth_required`,
    /// `incompatible` or `telemetry_unavailable`.
    pub connection_state: Option<String>,
    /// `quality.telemetry`; `unavailable` with a connected link reads
    /// `NO TELEMETRY`, as in `dashboard._state`.
    pub telemetry: Option<String>,
    pub model: Option<String>,
    pub sampled_at: Option<f64>,
    pub devices: Vec<GpuSnapshot>,
    pub experts: ExpertsSnapshot,
    pub rates: RateSnapshot,
    pub recent: Vec<RecentRequestSnapshot>,
}

/// A formatted metric row: label, value, optional usage ratio for a bar, and
/// optional detail text.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricRow {
    pub label: String,
    pub value: String,
    pub detail: Option<String>,
    /// Usage fraction in `0.0..=1.0`: load for GPU rows, used/total for the
    /// VRAM row, cached/total for the experts row. `None` when unavailable.
    pub fraction: Option<f64>,
}

/// Aggregate of the per-card readings, following `overview.build`'s rules for
/// multi-card machines: busiest load, summed memory and power, hottest card.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceAggregate {
    pub count: usize,
    pub util: Option<f64>,
    pub mem_used_bytes: Option<f64>,
    pub mem_total_bytes: Option<f64>,
    pub temp: Option<f64>,
    pub power: Option<f64>,
}

/// A recent-requests table ready for rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestTable {
    pub headers: Vec<&'static str>,
    pub rows: Vec<Vec<String>>,
}

/// Options for [`monitor_lines`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MonitorLineOptions {
    pub glyphs: Glyphs,
    /// Maximum recent-request rows to show (the Overview caps at 6).
    pub max_recent: usize,
    /// Use the narrow column set: TIME, STATE, IN, OUT, TOK/S, TOOK.
    pub narrow_recent: bool,
}

impl Default for MonitorLineOptions {
    fn default() -> Self {
        Self {
            glyphs: Glyphs::Ascii,
            max_recent: 6,
            narrow_recent: false,
        }
    }
}

fn finite(value: Option<f64>) -> Option<f64> {
    value.filter(|v| v.is_finite())
}

fn group_thousands(digits: &str) -> String {
    let (sign, body) = match digits.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", digits),
    };
    let len = body.chars().count();
    let mut out = String::with_capacity(body.len() + body.len() / 3 + sign.len());
    out.push_str(sign);
    for (i, ch) in body.chars().enumerate() {
        if i > 0 && (len - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Format a number like the reference `render.number`: `--` for missing or
/// non-finite values, thousands separators, fixed decimals, then the unit.
pub fn format_number(value: Option<f64>, unit: &str, digits: usize) -> String {
    let Some(value) = finite(value) else {
        return "--".to_string();
    };
    let raw = format!("{value:.digits$}");
    let grouped = match raw.split_once('.') {
        Some((int, frac)) => format!("{}.{}", group_thousands(int), frac),
        None => group_thousands(&raw),
    };
    format!("{grouped}{unit}")
}

/// Format a token count (`tokens` / `number(v, "", 0)` in the reference).
pub fn format_tokens(value: Option<f64>) -> String {
    format_number(value, "", 0)
}

/// Format a byte count as GiB with one decimal (`_gib` in dashboard/overview).
pub fn format_gib(bytes: Option<f64>) -> String {
    match finite(bytes) {
        Some(bytes) => format_number(Some(bytes / GIB), "", 1),
        None => "--".to_string(),
    }
}

/// Format a unix timestamp as `HH:MM:SS` in UTC.
///
/// The reference uses `time.localtime`; this crate has no date/time
/// dependency, so the slice formats the same clock fields in UTC. A `0` or
/// missing timestamp renders as `--:--:--`, mirroring the reference's falsy
/// `r["time"]` check.
pub fn format_time_hms(time: Option<f64>) -> String {
    let Some(time) = finite(time).filter(|t| *t != 0.0) else {
        return "--:--:--".to_string();
    };
    let secs = time.floor() as i64;
    let day = secs.rem_euclid(24 * 60 * 60);
    format!("{:02}:{:02}:{:02}", day / 3600, (day % 3600) / 60, day % 60)
}

/// Draw a bracketed `[###...]` meter for `value / total`.
///
/// Invalid readings (`value`/`total` missing, non-finite, `total <= 0`, or
/// `value` outside `0..=total`) render the reference placeholder `[???]`.
/// Fill uses round-to-nearest-even, matching Python `round`.
pub fn meter(value: Option<f64>, total: Option<f64>, width: usize, glyphs: Glyphs) -> String {
    let valid = match (finite(value), finite(total)) {
        (Some(value), Some(total)) => total > 0.0 && (0.0..=total).contains(&value),
        _ => false,
    };
    if !valid {
        return format!("[{}]", "?".repeat(width));
    }
    let value = value.unwrap_or(0.0);
    let total = total.unwrap_or(0.0);
    let filled = ((value / total) * width as f64)
        .round_ties_even()
        .clamp(0.0, width as f64) as usize;
    let (full, empty) = match glyphs {
        Glyphs::Ascii => ('#', '.'),
        Glyphs::Unicode => ('█', '░'),
    };
    let mut out = String::with_capacity(width + 2);
    out.push('[');
    out.extend(std::iter::repeat_n(full, filled));
    out.extend(std::iter::repeat_n(empty, width - filled));
    out.push(']');
    out
}

/// Draw an unbracketed fraction bar (the Overview's `bar` helper).
///
/// A missing or non-finite fraction renders the empty track; a fraction outside
/// `0..=1` is clamped, like the reference.
pub fn bar_fraction(fraction: Option<f64>, width: usize, glyphs: Glyphs) -> String {
    let (full, empty) = match glyphs {
        Glyphs::Ascii => ('#', '.'),
        Glyphs::Unicode => ('█', '░'),
    };
    let filled = match finite(fraction) {
        Some(fraction) => (fraction.clamp(0.0, 1.0) * width as f64)
            .round_ties_even()
            .clamp(0.0, width as f64) as usize,
        None => 0,
    };
    let mut out = String::with_capacity(width);
    out.extend(std::iter::repeat_n(full, filled));
    out.extend(std::iter::repeat_n(empty, width - filled));
    out
}

fn max_present(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let present: Vec<f64> = values.flatten().filter(|v| v.is_finite()).collect();
    present.into_iter().reduce(f64::max)
}

fn sum_present(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let present: Vec<f64> = values.flatten().filter(|v| v.is_finite()).collect();
    if present.is_empty() {
        None
    } else {
        Some(present.into_iter().sum())
    }
}

/// Aggregate per-card readings using the Overview's multi-card rules.
///
/// Returns `None` for an empty device list. Missing readings stay missing and
/// never turn into zero.
pub fn aggregate_devices(devices: &[GpuSnapshot]) -> Option<DeviceAggregate> {
    if devices.is_empty() {
        return None;
    }
    Some(DeviceAggregate {
        count: devices.len(),
        util: max_present(devices.iter().map(|d| d.util)),
        mem_used_bytes: sum_present(devices.iter().map(|d| d.mem_used_bytes)),
        mem_total_bytes: sum_present(devices.iter().map(|d| d.mem_total_bytes)),
        temp: max_present(devices.iter().map(|d| d.temp)),
        power: sum_present(devices.iter().map(|d| d.power)),
    })
}

/// Throughput rows: aggregate output, prompt (prefill) and answer (decode).
pub fn throughput_rows(snapshot: &MonitorSnapshot) -> Vec<MetricRow> {
    let rates = &snapshot.rates;
    [
        ("ALL OUTPUT", rates.aggregate_output_tok_s),
        ("PROMPT", rates.prefill_tok_s),
        ("ANSWER", rates.answer_tok_s),
    ]
    .into_iter()
    .map(|(label, value)| MetricRow {
        label: label.to_string(),
        value: format_number(value, " tok/s", 1),
        detail: None,
        fraction: None,
    })
    .collect()
}

/// One row per GPU: `GPU n`, load %, card name, VRAM meter/figures, temp,
/// power. The row fraction is the load in `0..=1`.
pub fn gpu_rows(snapshot: &MonitorSnapshot, glyphs: Glyphs) -> Vec<MetricRow> {
    snapshot
        .devices
        .iter()
        .map(|device| {
            let index = device
                .index
                .map(|index| index.to_string())
                .unwrap_or_else(|| "--".to_string());
            let name = device
                .name
                .as_deref()
                .filter(|name| !name.is_empty())
                .unwrap_or("--");
            let used = finite(device.mem_used_bytes);
            let total = finite(device.mem_total_bytes);
            let detail = format!(
                "{name}  VRAM {} {}/{}G  temp {}  power {}",
                meter(used, total, 12, glyphs),
                format_gib(used),
                format_gib(total),
                format_number(device.temp, "C", 0),
                format_number(device.power, "W", 0),
            );
            let util = finite(device.util);
            MetricRow {
                label: format!("GPU {index}"),
                value: format_number(util, "%", 0),
                detail: Some(detail),
                fraction: util
                    .filter(|util| (0.0..=100.0).contains(util))
                    .map(|util| util / 100.0),
            }
        })
        .collect()
}

/// Aggregate VRAM row: used / total GB, a used/total fraction and, with more
/// than one card, the `all N cards` note.
pub fn vram_row(snapshot: &MonitorSnapshot) -> MetricRow {
    let aggregate = aggregate_devices(&snapshot.devices);
    let used_gb = aggregate
        .and_then(|a| finite(a.mem_used_bytes))
        .map(|b| b / GIB);
    let total_gb = aggregate
        .and_then(|a| finite(a.mem_total_bytes))
        .map(|b| b / GIB);
    let fraction = match (used_gb, total_gb) {
        (Some(used), Some(total)) if total > 0.0 && used >= 0.0 && used <= total => {
            Some(used / total)
        }
        _ => None,
    };
    MetricRow {
        label: "VRAM".to_string(),
        value: format!(
            "{} / {} GB",
            format_number(used_gb, "", 1),
            format_number(total_gb, "", 0)
        ),
        detail: aggregate
            .filter(|a| a.count > 1)
            .map(|a| format!("all {} cards", a.count)),
        fraction,
    }
}

/// Experts-in-VRAM row: cached slot count (and cache size when known), an
/// occupied/total fraction, and the total slot count as detail.
pub fn experts_row(snapshot: &MonitorSnapshot, glyphs: Glyphs) -> MetricRow {
    let slots = finite(snapshot.experts.slots);
    let total = finite(snapshot.experts.total);
    let cache_gb = finite(snapshot.experts.cache_gb);
    let dot = match glyphs {
        Glyphs::Ascii => "-",
        Glyphs::Unicode => "·",
    };
    let mut value = format_number(slots, "", 0);
    if let Some(gb) = cache_gb {
        value.push_str(&format!(" {dot} {}", format_number(Some(gb), " GB", 1)));
    }
    let fraction = match (slots, total) {
        (Some(slots), Some(total)) if total > 0.0 && slots >= 0.0 && slots <= total => {
            Some(slots / total)
        }
        _ => None,
    };
    MetricRow {
        label: "Experts in VRAM".to_string(),
        value,
        detail: total.map(|total| format!("of {} total", format_number(Some(total), "", 0))),
        fraction,
    }
}

/// GPU rows followed by the aggregate VRAM and experts rows.
pub fn hardware_rows(snapshot: &MonitorSnapshot, glyphs: Glyphs) -> Vec<MetricRow> {
    let mut rows = gpu_rows(snapshot, glyphs);
    rows.push(vram_row(snapshot));
    rows.push(experts_row(snapshot, glyphs));
    rows
}

/// All monitor metric rows: throughput first, then hardware.
pub fn metrics_rows(snapshot: &MonitorSnapshot, glyphs: Glyphs) -> Vec<MetricRow> {
    let mut rows = throughput_rows(snapshot);
    rows.extend(hardware_rows(snapshot, glyphs));
    rows
}

/// Status label for a finished request, using the Overview's normalization:
/// an error flag or normalized `Error` is `Error`; cancelled/error/abort finish
/// reasons and `Stopped` are `Stopped`; everything else is `Done`.
pub fn recent_status_label(row: &RecentRequestSnapshot) -> &'static str {
    if row.error || row.state.as_deref() == Some("Error") {
        return "Error";
    }
    let raw = row.state.as_deref().or(row.finish.as_deref());
    match raw.map(str::to_ascii_lowercase).as_deref() {
        Some("cancelled") | Some("canceled") | Some("error") | Some("abort") | Some("aborted")
        | Some("stopped") => "Stopped",
        _ => "Done",
    }
}

/// Decode speed for a finished request: an explicit `tps` wins, else
/// `output / decode_ms`, and a single-token output has no decode span
/// (`output >= 2` and `decode_ms > 0`, like the reference `request_speed`).
pub fn recent_request_speed(row: &RecentRequestSnapshot) -> Option<f64> {
    if let Some(tps) = finite(row.tps) {
        return Some(tps);
    }
    let output = row.output? as f64;
    let ms = finite(row.decode_ms)?;
    if output >= 2.0 && ms > 0.0 {
        let speed = output / (ms / 1000.0);
        Some((speed * 10.0).round() / 10.0)
    } else {
        None
    }
}

/// Build the recent-requests table.
///
/// Wide columns follow the Overview: TIME, STATUS, PROMPT, REUSED, OUTPUT,
/// TOK/S, DURATION. Narrow columns follow its narrow terminal variant: TIME,
/// STATE, IN, OUT, TOK/S, TOOK. An empty list yields the reference
/// `No requests yet` row.
pub fn recent_requests_table(
    snapshot: &MonitorSnapshot,
    max_rows: usize,
    narrow: bool,
) -> RequestTable {
    let (headers, drop_reused) = if narrow {
        (vec!["TIME", "STATE", "IN", "OUT", "TOK/S", "TOOK"], true)
    } else {
        (
            vec![
                "TIME", "STATUS", "PROMPT", "REUSED", "OUTPUT", "TOK/S", "DURATION",
            ],
            false,
        )
    };
    let mut rows = Vec::new();
    if snapshot.recent.is_empty() {
        let mut row = vec![String::from("No requests yet")];
        row.extend((1..headers.len()).map(|_| String::new()));
        rows.push(row);
    } else {
        for request in snapshot.recent.iter().take(max_rows) {
            let mut cells = vec![
                format_time_hms(request.time),
                recent_status_label(request).to_string(),
                format_tokens(request.prompt.map(|v| v as f64)),
                format_tokens(request.reused.map(|v| v as f64)),
                format_tokens(request.output.map(|v| v as f64)),
                format_number(recent_request_speed(request), "", 1),
                format_number(request.duration, " s", 1),
            ];
            if drop_reused {
                cells.remove(3);
            }
            rows.push(cells);
        }
    }
    RequestTable { headers, rows }
}

fn align_cell(cell: &str, width: usize, column: usize) -> String {
    let len = cell.chars().count();
    let padding = " ".repeat(width.saturating_sub(len));
    if column < 2 {
        format!("{cell}{padding}")
    } else {
        format!("{padding}{cell}")
    }
}

/// Render a [`RequestTable`] as ratatui lines: a dim header, then rows with
/// the status cell colored green (Done), yellow (Stopped) or red (Error).
/// The first two columns are left-aligned; numeric columns are right-aligned.
pub fn recent_table_lines(table: &RequestTable) -> Vec<Line<'static>> {
    if table.headers.is_empty() {
        return Vec::new();
    }
    let mut widths: Vec<usize> = table.headers.iter().map(|h| h.chars().count()).collect();
    for row in &table.rows {
        for (i, cell) in row.iter().enumerate().take(widths.len()) {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    let header = table
        .headers
        .iter()
        .enumerate()
        .map(|(i, cell)| align_cell(cell, widths[i], i))
        .collect::<Vec<_>>()
        .join("  ");
    let mut lines = vec![Line::from(Span::styled(
        header,
        Style::default().add_modifier(Modifier::DIM),
    ))];
    for row in &table.rows {
        let last = (0..table.headers.len())
            .rev()
            .find(|&i| row.get(i).is_some_and(|cell| !cell.is_empty()))
            .unwrap_or(0);
        let mut spans = Vec::new();
        for (i, width) in widths.iter().enumerate().take(last + 1) {
            if i > 0 {
                spans.push(Span::raw("  "));
            }
            let cell = row.get(i).map(String::as_str).unwrap_or("");
            let text = align_cell(cell, *width, i);
            let style = if i != 1 {
                Style::default()
            } else {
                match cell {
                    "Done" => Style::default().fg(Color::Green),
                    "Stopped" => Style::default().fg(Color::Yellow),
                    "Error" => Style::default().fg(Color::Red),
                    _ => Style::default(),
                }
            };
            spans.push(Span::styled(text, style));
        }
        lines.push(Line::from(spans));
    }
    lines
}

/// One metric row as a ratatui line: cyan label, value, an optional 12-cell
/// bar from the row fraction, and dim detail text.
pub fn metric_row_line(row: &MetricRow, glyphs: Glyphs) -> Line<'static> {
    let mut spans = vec![
        Span::styled(row.label.clone(), Style::default().fg(Color::Cyan)),
        Span::raw(format!("  {}", row.value)),
    ];
    if let Some(fraction) = row.fraction {
        spans.push(Span::raw(format!(
            "  {}",
            bar_fraction(Some(fraction), 12, glyphs)
        )));
    }
    if let Some(detail) = &row.detail {
        spans.push(Span::styled(
            format!("  {detail}"),
            Style::default().fg(Color::DarkGray),
        ));
    }
    Line::from(spans)
}

/// Screen-state label used in the monitor heading, following
/// `dashboard._state`: telemetry-missing and frozen-style states keep their
/// exact reference spelling.
pub fn connection_label(snapshot: &MonitorSnapshot) -> &'static str {
    match snapshot.connection_state.as_deref() {
        Some("connected") if snapshot.telemetry.as_deref() == Some("unavailable") => "NO TELEMETRY",
        Some("connected") => "LIVE",
        Some("connecting") => "CONNECTING",
        Some("stale") => "STALE",
        Some("disconnected") => "DISCONNECTED",
        Some("auth_required") => "AUTH REQUIRED",
        Some("incompatible") => "INCOMPATIBLE",
        Some("telemetry_unavailable") => "NO TELEMETRY",
        _ => "UNKNOWN",
    }
}

/// Recent-request lines for a table built from `snapshot`.
pub fn recent_request_lines(
    snapshot: &MonitorSnapshot,
    max_rows: usize,
    narrow: bool,
) -> Vec<Line<'static>> {
    recent_table_lines(&recent_requests_table(snapshot, max_rows, narrow))
}

/// Build the monitor card as ratatui lines: heading, throughput rows, hardware
/// rows (GPU/VRAM/experts) and the recent-requests table.
pub fn monitor_lines(
    snapshot: &MonitorSnapshot,
    options: MonitorLineOptions,
) -> Vec<Line<'static>> {
    let section = Style::default()
        .fg(Color::Cyan)
        .add_modifier(Modifier::BOLD);
    let mut heading = vec![
        Span::styled(format!("{BRAND}  /  MONITOR"), section),
        Span::raw("   "),
        Span::styled(
            connection_label(snapshot),
            Style::default().add_modifier(Modifier::BOLD),
        ),
    ];
    if let Some(model) = snapshot.model.as_deref().filter(|model| !model.is_empty()) {
        heading.push(Span::raw(format!("   {model}")));
    }
    let mut lines = vec![Line::from(heading)];

    lines.push(Line::from(Span::styled("Throughput", section)));
    for row in throughput_rows(snapshot) {
        lines.push(metric_row_line(&row, options.glyphs));
    }

    lines.push(Line::from(Span::styled("Hardware", section)));
    for row in hardware_rows(snapshot, options.glyphs) {
        lines.push(metric_row_line(&row, options.glyphs));
    }

    lines.push(Line::from(Span::styled("Recent requests", section)));
    lines.extend(recent_request_lines(
        snapshot,
        options.max_recent,
        options.narrow_recent,
    ));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    fn sample_snapshot() -> MonitorSnapshot {
        MonitorSnapshot {
            connection_state: Some("connected".into()),
            telemetry: Some("ok".into()),
            model: Some("qwen3-30b".into()),
            sampled_at: Some(100.0),
            devices: vec![
                GpuSnapshot {
                    index: Some(0),
                    name: Some("RTX 4090".into()),
                    util: Some(20.0),
                    mem_used_bytes: Some(4.0 * GIB),
                    mem_total_bytes: Some(8.0 * GIB),
                    temp: Some(50.0),
                    power: Some(100.0),
                    power_limit: Some(450.0),
                },
                GpuSnapshot {
                    index: Some(1),
                    name: Some("RTX 4090".into()),
                    util: Some(80.0),
                    mem_used_bytes: Some(8.0 * GIB),
                    mem_total_bytes: Some(24.0 * GIB),
                    temp: Some(70.0),
                    power: Some(250.0),
                    power_limit: Some(450.0),
                },
            ],
            experts: ExpertsSnapshot {
                slots: Some(96.0),
                total: Some(128.0),
                cache_gb: Some(12.0),
            },
            rates: RateSnapshot {
                aggregate_output_tok_s: Some(42.5),
                prefill_tok_s: Some(10.0),
                answer_tok_s: Some(30.0),
            },
            recent: vec![RecentRequestSnapshot {
                time: Some(3661.0),
                state: Some("Done".into()),
                finish: None,
                error: false,
                prompt: Some(1234),
                reused: Some(512),
                output: Some(1000),
                tps: Some(42.26),
                decode_ms: None,
                duration: Some(2.34),
            }],
        }
    }

    #[test]
    fn number_formatting_matches_reference_contract() {
        assert_eq!(format_number(None, " tok/s", 1), "--");
        assert_eq!(format_number(Some(f64::NAN), " tok/s", 1), "--");
        assert_eq!(format_number(Some(f64::INFINITY), "", 0), "--");
        assert_eq!(format_number(Some(1234.5), " tok/s", 1), "1,234.5 tok/s");
        assert_eq!(format_number(Some(1234.4), "", 0), "1,234");
        assert_eq!(format_number(Some(-1234.5), "", 1), "-1,234.5");
        assert_eq!(format_number(Some(0.0), "", 0), "0");
        assert_eq!(format_tokens(Some(1234567.0)), "1,234,567");
        assert_eq!(format_tokens(None), "--");
        assert_eq!(format_gib(Some(12.0 * GIB)), "12.0");
        assert_eq!(format_gib(Some(1.5 * GIB)), "1.5");
        assert_eq!(format_gib(None), "--");
    }

    #[test]
    fn time_formatting_is_deterministic_utc() {
        assert_eq!(format_time_hms(Some(3661.0)), "01:01:01");
        assert_eq!(format_time_hms(Some(3661.9)), "01:01:01");
        assert_eq!(format_time_hms(Some(0.0)), "--:--:--");
        assert_eq!(format_time_hms(None), "--:--:--");
        assert_eq!(format_time_hms(Some(f64::NAN)), "--:--:--");
    }

    #[test]
    fn meters_and_bars_follow_glyph_sets() {
        assert_eq!(
            meter(Some(5.0), Some(10.0), 10, Glyphs::Unicode),
            "[█████░░░░░]"
        );
        assert_eq!(
            meter(Some(5.0), Some(10.0), 10, Glyphs::Ascii),
            "[#####.....]"
        );
        assert_eq!(meter(None, Some(10.0), 4, Glyphs::Unicode), "[????]");
        assert_eq!(meter(Some(11.0), Some(10.0), 4, Glyphs::Unicode), "[????]");
        assert_eq!(meter(Some(1.0), Some(0.0), 4, Glyphs::Unicode), "[????]");
        assert_eq!(meter(Some(-1.0), Some(10.0), 4, Glyphs::Ascii), "[????]");
        assert_eq!(bar_fraction(Some(0.5), 4, Glyphs::Unicode), "██░░");
        assert_eq!(bar_fraction(Some(2.0), 4, Glyphs::Ascii), "####");
        assert_eq!(bar_fraction(None, 3, Glyphs::Ascii), "...");
        assert_eq!(bar_fraction(Some(f64::NAN), 3, Glyphs::Unicode), "░░░");
    }

    #[test]
    fn device_aggregate_uses_overview_multi_card_rules() {
        let snapshot = sample_snapshot();
        let aggregate = aggregate_devices(&snapshot.devices).expect("two devices");
        assert_eq!(aggregate.count, 2);
        assert_eq!(aggregate.util, Some(80.0));
        assert_eq!(aggregate.mem_used_bytes, Some(12.0 * GIB));
        assert_eq!(aggregate.mem_total_bytes, Some(32.0 * GIB));
        assert_eq!(aggregate.temp, Some(70.0));
        assert_eq!(aggregate.power, Some(350.0));
        assert_eq!(aggregate_devices(&[]), None);
    }

    #[test]
    fn gpu_rows_format_card_metrics() {
        let snapshot = sample_snapshot();
        let rows = gpu_rows(&snapshot, Glyphs::Ascii);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].label, "GPU 0");
        assert_eq!(rows[0].value, "20%");
        assert_eq!(rows[0].fraction, Some(0.2));
        assert_eq!(
            rows[0].detail.as_deref(),
            Some("RTX 4090  VRAM [######......] 4.0/8.0G  temp 50C  power 100W")
        );
        assert_eq!(rows[1].label, "GPU 1");
        assert_eq!(rows[1].value, "80%");
        assert_eq!(rows[1].fraction, Some(0.8));
        assert_eq!(
            rows[1].detail.as_deref(),
            Some("RTX 4090  VRAM [####........] 8.0/24.0G  temp 70C  power 250W")
        );
    }

    #[test]
    fn gpu_rows_mark_missing_readings_without_zeroing_them() {
        let snapshot = MonitorSnapshot {
            devices: vec![GpuSnapshot::default()],
            ..MonitorSnapshot::default()
        };
        let rows = gpu_rows(&snapshot, Glyphs::Unicode);
        assert_eq!(rows[0].label, "GPU --");
        assert_eq!(rows[0].value, "--");
        assert_eq!(rows[0].fraction, None);
        assert_eq!(
            rows[0].detail.as_deref(),
            Some("--  VRAM [????????????] --/--G  temp --  power --")
        );
    }

    #[test]
    fn vram_and_experts_rows_match_overview_cards() {
        let snapshot = sample_snapshot();
        let vram = vram_row(&snapshot);
        assert_eq!(vram.label, "VRAM");
        assert_eq!(vram.value, "12.0 / 32 GB");
        assert_eq!(vram.detail.as_deref(), Some("all 2 cards"));
        assert_eq!(vram.fraction, Some(0.375));

        let experts = experts_row(&snapshot, Glyphs::Unicode);
        assert_eq!(experts.label, "Experts in VRAM");
        assert_eq!(experts.value, "96 · 12.0 GB");
        assert_eq!(experts.detail.as_deref(), Some("of 128 total"));
        assert_eq!(experts.fraction, Some(0.75));

        let ascii = experts_row(&snapshot, Glyphs::Ascii);
        assert_eq!(ascii.value, "96 - 12.0 GB");
    }

    #[test]
    fn missing_metrics_render_placeholders_and_clear_fractions() {
        let snapshot = MonitorSnapshot::default();
        let vram = vram_row(&snapshot);
        assert_eq!(vram.value, "-- / -- GB");
        assert_eq!(vram.detail, None);
        assert_eq!(vram.fraction, None);

        let experts = experts_row(&snapshot, Glyphs::Ascii);
        assert_eq!(experts.value, "--");
        assert_eq!(experts.detail, None);
        assert_eq!(experts.fraction, None);

        let throughput = throughput_rows(&snapshot);
        assert_eq!(throughput.len(), 3);
        assert_eq!(throughput[0].label, "ALL OUTPUT");
        assert_eq!(throughput[0].value, "--");
        assert_eq!(throughput[1].label, "PROMPT");
        assert_eq!(throughput[2].label, "ANSWER");
        assert!(throughput.iter().all(|row| row.fraction.is_none()));

        let invalid = MonitorSnapshot {
            experts: ExpertsSnapshot {
                slots: Some(200.0),
                total: Some(128.0),
                cache_gb: Some(f64::NAN),
            },
            ..MonitorSnapshot::default()
        };
        let experts = experts_row(&invalid, Glyphs::Unicode);
        assert_eq!(experts.value, "200");
        assert_eq!(experts.fraction, None);
    }

    #[test]
    fn throughput_rows_use_rates() {
        let snapshot = sample_snapshot();
        let rows = throughput_rows(&snapshot);
        assert_eq!(rows[0].value, "42.5 tok/s");
        assert_eq!(rows[1].value, "10.0 tok/s");
        assert_eq!(rows[2].value, "30.0 tok/s");
        let all = metrics_rows(&snapshot, Glyphs::Ascii);
        assert_eq!(all.len(), 3 + 2 + 2);
    }

    #[test]
    fn recent_request_speed_matches_reference_rules() {
        let mut row = RecentRequestSnapshot {
            tps: Some(55.5),
            output: Some(10),
            decode_ms: Some(500.0),
            ..RecentRequestSnapshot::default()
        };
        assert_eq!(recent_request_speed(&row), Some(55.5));
        row.tps = None;
        assert_eq!(recent_request_speed(&row), Some(20.0));
        row.output = Some(1);
        assert_eq!(recent_request_speed(&row), None);
        row.output = Some(10);
        row.decode_ms = Some(0.0);
        assert_eq!(recent_request_speed(&row), None);
        row.decode_ms = None;
        assert_eq!(recent_request_speed(&row), None);
    }

    #[test]
    fn recent_status_label_follows_overview_normalization() {
        let mut row = RecentRequestSnapshot::default();
        assert_eq!(recent_status_label(&row), "Done");
        row.state = Some("length".into());
        assert_eq!(recent_status_label(&row), "Done");
        row.finish = Some("cancelled".into());
        row.state = None;
        assert_eq!(recent_status_label(&row), "Stopped");
        row.finish = Some("error".into());
        assert_eq!(recent_status_label(&row), "Stopped");
        row.error = true;
        row.finish = Some("stop".into());
        assert_eq!(recent_status_label(&row), "Error");
        row.error = false;
        row.finish = None;
        row.state = Some("Error".into());
        assert_eq!(recent_status_label(&row), "Error");
        row.state = Some("Stopped".into());
        assert_eq!(recent_status_label(&row), "Stopped");
    }

    #[test]
    fn recent_requests_table_has_wide_and_narrow_columns() {
        let snapshot = MonitorSnapshot {
            recent: vec![
                RecentRequestSnapshot {
                    time: Some(3661.0),
                    state: Some("Done".into()),
                    prompt: Some(1234),
                    reused: Some(512),
                    output: Some(1000),
                    tps: Some(42.26),
                    duration: Some(2.34),
                    ..RecentRequestSnapshot::default()
                },
                RecentRequestSnapshot {
                    time: None,
                    error: true,
                    finish: Some("length".into()),
                    ..RecentRequestSnapshot::default()
                },
                RecentRequestSnapshot {
                    time: Some(0.0),
                    finish: Some("cancelled".into()),
                    ..RecentRequestSnapshot::default()
                },
            ],
            ..MonitorSnapshot::default()
        };

        let wide = recent_requests_table(&snapshot, 10, false);
        assert_eq!(
            wide.headers,
            vec!["TIME", "STATUS", "PROMPT", "REUSED", "OUTPUT", "TOK/S", "DURATION"]
        );
        assert_eq!(wide.rows.len(), 3);
        assert_eq!(
            wide.rows[0],
            vec!["01:01:01", "Done", "1,234", "512", "1,000", "42.3", "2.3 s"]
        );
        assert_eq!(
            wide.rows[1],
            vec!["--:--:--", "Error", "--", "--", "--", "--", "--"]
        );
        assert_eq!(
            wide.rows[2],
            vec!["--:--:--", "Stopped", "--", "--", "--", "--", "--"]
        );

        let narrow = recent_requests_table(&snapshot, 10, true);
        assert_eq!(
            narrow.headers,
            vec!["TIME", "STATE", "IN", "OUT", "TOK/S", "TOOK"]
        );
        assert_eq!(
            narrow.rows[0],
            vec!["01:01:01", "Done", "1,234", "1,000", "42.3", "2.3 s"]
        );
        assert_eq!(narrow.rows[2][1], "Stopped");

        let limited = recent_requests_table(&snapshot, 1, false);
        assert_eq!(limited.rows.len(), 1);
        assert_eq!(limited.rows[0][0], "01:01:01");
    }

    #[test]
    fn empty_recent_table_has_reference_placeholder() {
        let snapshot = MonitorSnapshot::default();
        let wide = recent_requests_table(&snapshot, 6, false);
        assert_eq!(wide.rows.len(), 1);
        assert_eq!(wide.rows[0].len(), wide.headers.len());
        assert_eq!(wide.rows[0][0], "No requests yet");
        assert!(wide.rows[0][1..].iter().all(String::is_empty));

        let narrow = recent_requests_table(&snapshot, 6, true);
        assert_eq!(narrow.rows[0].len(), narrow.headers.len());
        assert_eq!(narrow.rows[0][0], "No requests yet");
    }

    #[test]
    fn snapshot_deserializes_raw_telemetry_aliases_and_roundtrips() {
        let raw = json!({
            "connection_state": "connected",
            "model": "qwen3-30b",
            "devices": [{
                "index": 0,
                "name": "RTX 4090",
                "util": 42.0,
                "mem_used": 8589934592.0,
                "mem_total": 25769803776.0,
                "temp": 61.0,
                "power": 120.0
            }],
            "experts": {"slots": 96.0, "total": 128.0, "gb": 12.5},
            "rates": {
                "aggregate_output_tok_s": 42.5,
                "prefill_tok_s": 10.0,
                "answer_tok_s": 30.0
            },
            "recent": [{
                "time": 3661.0,
                "finish": "stop",
                "prompt_tokens": 100,
                "reused": 50,
                "output_tokens": 40,
                "tps": 20.0,
                "duration_s": 2.5
            }],
            "unknown_future_field": true
        });
        let snapshot: MonitorSnapshot = serde_json::from_value(raw).expect("aliases deserialize");
        assert_eq!(snapshot.devices[0].mem_used_bytes, Some(8589934592.0));
        assert_eq!(snapshot.devices[0].mem_total_bytes, Some(25769803776.0));
        assert_eq!(snapshot.experts.cache_gb, Some(12.5));
        assert_eq!(snapshot.recent[0].prompt, Some(100));
        assert_eq!(snapshot.recent[0].output, Some(40));
        assert_eq!(snapshot.recent[0].finish.as_deref(), Some("stop"));
        assert_eq!(snapshot.recent[0].duration, Some(2.5));
        assert_eq!(recent_status_label(&snapshot.recent[0]), "Done");

        let encoded = serde_json::to_value(&snapshot).expect("serializes");
        let decoded: MonitorSnapshot =
            serde_json::from_value(encoded).expect("roundtrip deserializes");
        assert_eq!(decoded, snapshot);

        let empty: MonitorSnapshot =
            serde_json::from_value(json!({})).expect("defaults fill every field");
        assert_eq!(empty, MonitorSnapshot::default());
    }

    #[test]
    fn connection_label_follows_dashboard_state_names() {
        let mut snapshot = MonitorSnapshot::default();
        assert_eq!(connection_label(&snapshot), "UNKNOWN");
        snapshot.connection_state = Some("connected".into());
        assert_eq!(connection_label(&snapshot), "LIVE");
        snapshot.telemetry = Some("unavailable".into());
        assert_eq!(connection_label(&snapshot), "NO TELEMETRY");
        snapshot.connection_state = Some("connected".into());
        assert_eq!(connection_label(&snapshot), "NO TELEMETRY");
        for (state, label) in [
            ("connecting", "CONNECTING"),
            ("stale", "STALE"),
            ("disconnected", "DISCONNECTED"),
            ("auth_required", "AUTH REQUIRED"),
            ("incompatible", "INCOMPATIBLE"),
            ("telemetry_unavailable", "NO TELEMETRY"),
        ] {
            snapshot.connection_state = Some(state.into());
            snapshot.telemetry = None;
            assert_eq!(connection_label(&snapshot), label);
        }
    }

    #[test]
    fn recent_table_lines_keep_alignment_and_status_colors() {
        let table = recent_requests_table(&sample_snapshot(), 6, false);
        let lines = recent_table_lines(&table);
        assert_eq!(lines.len(), 2);
        let header = line_text(&lines[0]);
        assert!(header.starts_with("TIME      STATUS"));
        assert!(header.contains("DURATION"));
        let row = line_text(&lines[1]);
        assert!(row.contains("01:01:01  Done"));
        assert!(row.contains("1,234"));
        assert!(row.contains("1,000"));
        assert!(row.ends_with("2.3 s"));
        let status_span = lines[1]
            .spans
            .iter()
            .find(|span| span.content.contains("Done"))
            .expect("status span");
        assert_eq!(status_span.style.fg, Some(Color::Green));
    }

    #[test]
    fn monitor_lines_render_all_sections() {
        let snapshot = sample_snapshot();
        let lines = monitor_lines(&snapshot, MonitorLineOptions::default());
        let text: Vec<String> = lines.iter().map(line_text).collect();
        assert_eq!(text[0], format!("{BRAND}  /  MONITOR   LIVE   qwen3-30b"));
        assert!(text.contains(&"Throughput".to_string()));
        assert!(text.contains(&"ALL OUTPUT  42.5 tok/s".to_string()));
        assert!(text.contains(&"PROMPT  10.0 tok/s".to_string()));
        assert!(text.contains(&"ANSWER  30.0 tok/s".to_string()));
        assert!(text.contains(&"Hardware".to_string()));
        let gpu_line = text
            .iter()
            .find(|line| line.starts_with("GPU 0  20%"))
            .expect("GPU 0 line");
        assert!(gpu_line.contains("VRAM [######......]"));
        let vram_line = text
            .iter()
            .find(|line| line.starts_with("VRAM  12.0 / 32 GB"))
            .expect("VRAM line");
        assert!(vram_line.contains("all 2 cards"));
        let experts_line = text
            .iter()
            .find(|line| line.starts_with("Experts in VRAM"))
            .expect("experts line");
        assert!(experts_line.contains("96 - 12.0 GB"));
        assert!(text.contains(&"Recent requests".to_string()));
        assert!(text.iter().any(|line| line.starts_with("TIME")));
        assert!(text
            .iter()
            .any(|line| line.contains("01:01:01") && line.contains("Done")));
    }

    #[test]
    fn monitor_lines_ascii_mode_emits_only_ascii() {
        let snapshot = sample_snapshot();
        let lines = monitor_lines(&snapshot, MonitorLineOptions::default());
        for line in lines {
            assert!(
                line_text(&line).is_ascii(),
                "non-ASCII text in ASCII mode: {}",
                line_text(&line)
            );
        }
        let unicode = monitor_lines(
            &snapshot,
            MonitorLineOptions {
                glyphs: Glyphs::Unicode,
                ..MonitorLineOptions::default()
            },
        );
        assert!(unicode
            .iter()
            .map(line_text)
            .any(|line| line.contains("96 · 12.0 GB")));
    }

    #[test]
    fn monitor_lines_handle_empty_snapshot_and_zero_recent_rows() {
        let empty = MonitorSnapshot::default();
        let lines = monitor_lines(&empty, MonitorLineOptions::default());
        let text: Vec<String> = lines.iter().map(line_text).collect();
        assert_eq!(text[0], format!("{BRAND}  /  MONITOR   UNKNOWN"));
        assert!(text.contains(&"ALL OUTPUT  --".to_string()));
        assert!(text.contains(&"VRAM  -- / -- GB".to_string()));
        assert!(text.contains(&"Experts in VRAM  --".to_string()));
        assert!(text.contains(&"No requests yet".to_string()));

        let snapshot = sample_snapshot();
        let options = MonitorLineOptions {
            max_recent: 0,
            narrow_recent: true,
            ..MonitorLineOptions::default()
        };
        let lines = monitor_lines(&snapshot, options);
        let text: Vec<String> = lines.iter().map(line_text).collect();
        assert!(text.iter().any(|line| line.starts_with("TIME")));
        assert!(!text.iter().any(|line| line.contains("01:01:01")));
        assert!(!text.iter().any(|line| line.contains("REUSED")));
    }
}
