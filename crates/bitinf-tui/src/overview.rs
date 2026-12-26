//! Terminal Overview (view 1) for BitInf, ported from the reference implementation.
//!
//! The slice is split in two layers:
//!
//! * [`OverviewModel`] holds the plain numbers the Overview draws (`None`
//!   where the server did not report a number, never an invented zero).
//!   [`OverviewModel::from_metrics`] maps the server's `/metrics` JSON onto it.
//! * [`OverviewModel::text_lines`] and [`OverviewModel::styled_lines`] produce
//!   deterministic, already-cropped lines for a terminal width; the first is
//!   plain text for tests and logs, the second is ratatui `Line`s.
//!   [`OverviewModel::render`] paints those lines into a ratatui `Buffer`.
//!
//! The header keeps the semantics of the Python reference: the state and the
//! `[LIVE]`/`[STALE]` marker never give way, then the model name is shortened,
//! then the connection address. Very narrow windows fall back to a two-line
//! header and a one-state summary. Every emitted line fits the given width.

use std::time::{SystemTime, UNIX_EPOCH};

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span as RatatuiSpan, Text};
use ratatui::widgets::{Paragraph, Widget};
use serde_json::Value;

use crate::shell::BRAND;

/// One GiB in bytes, the unit of the hardware figures in `/metrics`.
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Colours from the Python reference (`BLUE`, `AMBER`, `RED`, `ACCENT`).
const ACCENT_RGB: (u8, u8, u8) = (52, 211, 153);
const BLUE_RGB: (u8, u8, u8) = (90, 169, 255);
const AMBER_RGB: (u8, u8, u8) = (245, 197, 107);
const RED_RGB: (u8, u8, u8) = (242, 139, 130);

/// The five model states, in the order the state bar shows them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverviewState {
    #[default]
    Idle,
    Reading,
    Generating,
    Queued,
    Error,
}

impl OverviewState {
    /// Every state in the reference's state-bar order.
    pub const ALL: [OverviewState; 5] = [
        OverviewState::Idle,
        OverviewState::Reading,
        OverviewState::Generating,
        OverviewState::Queued,
        OverviewState::Error,
    ];

    /// The short label (`Idle`, `Reading`, ...).
    pub fn label(self) -> &'static str {
        match self {
            OverviewState::Idle => "Idle",
            OverviewState::Reading => "Reading",
            OverviewState::Generating => "Generating",
            OverviewState::Queued => "Queued",
            OverviewState::Error => "Error",
        }
    }

    /// The long phrase shown in the header (`phase_text` in the reference).
    pub fn phase_text(self) -> &'static str {
        match self {
            OverviewState::Idle => "Waiting for a request",
            OverviewState::Reading => "Reading prompt",
            OverviewState::Generating => "Generating a reply",
            OverviewState::Queued => "Requests are queued",
            OverviewState::Error => "Model unavailable",
        }
    }

    fn is_active(self) -> bool {
        matches!(self, OverviewState::Reading | OverviewState::Generating)
    }
}

/// The connection marker shown at the right edge of the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConnectionState {
    #[default]
    Connected,
    Stale,
    Connecting,
    Disconnected,
    AuthRequired,
    Incompatible,
    /// The server serves telemetry without `/metrics`; the reference keeps
    /// the marker `LIVE`.
    TelemetryUnavailable,
}

/// Glyph sets: Unicode (default), pure ASCII, or the classic Windows
/// console's solid blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Glyphs {
    #[default]
    Unicode,
    Ascii,
    Solid,
}

impl Glyphs {
    fn is_ascii(self) -> bool {
        matches!(self, Glyphs::Ascii)
    }
}

/// The plain numbers the Overview draws. Missing values stay `None` so the
/// renderer can show `--` instead of a made-up zero.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OverviewModel {
    /// The loaded model's name (`IQ3_S` in the reference fixture).
    pub model: Option<String>,
    pub state: OverviewState,
    pub queued: u32,
    /// Context used and the context limit, in tokens.
    pub context_used: Option<f64>,
    pub context_max: Option<f64>,
    /// Current prompt/reply progress, in tokens.
    pub progress_done: Option<f64>,
    pub progress_total: Option<f64>,
    pub gpu_name: Option<String>,
    pub gpu_util_pct: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    pub gpu_power_w: Option<f64>,
    pub gpu_power_limit_w: Option<f64>,
    /// VRAM used/total in GiB.
    pub vram_used_gib: Option<f64>,
    pub vram_total_gib: Option<f64>,
    /// System RAM used/total in GiB.
    pub ram_used_gib: Option<f64>,
    pub ram_total_gib: Option<f64>,
    /// Experts cached in VRAM and the expert count; cache size in GiB.
    pub experts_slots: Option<f64>,
    pub experts_total: Option<f64>,
    pub expert_cache_gib: Option<f64>,
    /// When the metrics sample was taken (seconds since the Unix epoch).
    pub sampled_at: Option<f64>,
}

/// Rendering options. `now` is injectable so tests stay deterministic; when
/// omitted the wall clock decides whether a sample is stale.
#[derive(Debug, Clone, PartialEq)]
pub struct OverviewOptions {
    pub connection: String,
    pub connection_state: ConnectionState,
    pub frozen: bool,
    pub glyphs: Glyphs,
    /// Colour the ratatui output; plain text is unaffected.
    pub color: bool,
    pub now: Option<f64>,
}

impl Default for OverviewOptions {
    fn default() -> Self {
        Self {
            connection: "http://127.0.0.1:8080".to_string(),
            connection_state: ConnectionState::Connected,
            frozen: false,
            glyphs: Glyphs::Unicode,
            color: true,
            now: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Numeric helpers (parity with overview.py's _num/_gib/fmt/tokens/k)

fn num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        _ => None,
    }
}

fn num_opt(v: Option<&Value>) -> Option<f64> {
    v.and_then(num)
}

fn gib(v: Option<&Value>) -> Option<f64> {
    num_opt(v).map(|n| n / GIB)
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// Python truthiness for an optional float: `0.0` is "missing".
fn nonzero(v: Option<f64>) -> Option<f64> {
    v.filter(|x| *x != 0.0)
}

/// Python's `round()`/`format` tie-to-even rounding to an integer.
fn py_round_i64(x: f64) -> i64 {
    if !x.is_finite() {
        return 0;
    }
    let floor = x.floor();
    let frac = x - floor;
    if frac > 0.5 {
        floor as i64 + 1
    } else if frac < 0.5 || (floor as i64).rem_euclid(2) == 0 {
        floor as i64
    } else {
        floor as i64 + 1
    }
}

fn group_digits(digits: &str) -> String {
    let mut out = String::new();
    let len = digits.len();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Fixed-point formatting with thousands separators (`fmt` in the reference).
fn fmt_value(v: f64, digits: usize) -> String {
    if !v.is_finite() {
        return "--".to_string();
    }
    let raw = format!("{:.*}", digits, v);
    let (sign, body) = match raw.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", raw.as_str()),
    };
    match body.split_once('.') {
        Some((int_part, frac)) => format!("{sign}{}.{frac}", group_digits(int_part)),
        None => format!("{sign}{}", group_digits(body)),
    }
}

/// `fmt(v, digits)` from the reference: `--` for a missing number.
fn fmt(v: Option<f64>, digits: usize) -> String {
    match v {
        Some(n) => fmt_value(n, digits),
        None => "--".to_string(),
    }
}

fn tokens(v: Option<f64>) -> String {
    fmt(v, 0)
}

/// Context size compact form (`128K`, `36K`, plain below 1024).
fn k(v: Option<f64>) -> String {
    match v {
        None => "--".to_string(),
        Some(n) if n >= 1024.0 => format!("{:.0}K", n / 1024.0),
        Some(n) => format!("{:.0}", n),
    }
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn truncate_chars(s: &str, max: usize) -> String {
    s.chars().take(max).collect()
}

fn truncate_ellipsis(s: &str, max: usize, ellipsis: &str) -> String {
    if char_len(s) <= max {
        return s.to_string();
    }
    let ell = char_len(ellipsis);
    if max <= ell {
        return truncate_chars(s, max);
    }
    format!("{}{}", truncate_chars(s, max - ell), ellipsis)
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn ratio(used: Option<f64>, total: Option<f64>) -> Option<f64> {
    match (used, total) {
        (Some(u), Some(t)) if t != 0.0 => {
            let r = u / t;
            if r.is_finite() {
                Some(r)
            } else {
                None
            }
        }
        _ => None,
    }
}

impl OverviewModel {
    /// Map the server's `/metrics` JSON onto the simplified model.
    ///
    /// Returns `None` when the payload is not an object with a `live` object
    /// (the reference's "old server without /metrics" case).
    pub fn from_metrics(metrics: &Value) -> Option<Self> {
        let obj = metrics.as_object()?;
        let live = obj.get("live")?.as_object()?;
        let engine = obj.get("engine").and_then(Value::as_object);
        let hw = obj.get("hardware").and_then(Value::as_object);
        let static_hw = obj.get("hardware_static").and_then(Value::as_object);
        let recent: Vec<&serde_json::Map<String, Value>> = obj
            .get("requests")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_object).collect())
            .unwrap_or_default();

        let state_raw = live
            .get("state")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("idle");
        let queued_num = num_opt(live.get("queued")).unwrap_or(0.0);
        let queued = if queued_num > 0.0 {
            queued_num as u32
        } else {
            0
        };
        let has_error = engine.map(|e| truthy(e.get("error"))).unwrap_or(false);
        let state = if has_error || state_raw == "error" {
            OverviewState::Error
        } else if state_raw == "reading" {
            OverviewState::Reading
        } else if state_raw == "generating" {
            OverviewState::Generating
        } else if queued_num > 0.0 {
            OverviewState::Queued
        } else {
            OverviewState::Idle
        };
        let active = state.is_active();

        let prompt_read = num_opt(live.get("prompt_read"));
        let prompt_total = nonzero(num_opt(live.get("prompt_total")));
        let generated = num_opt(live.get("generated"));
        let max_tokens = nonzero(num_opt(live.get("max_tokens")));
        let (progress_done, progress_total) = match state {
            OverviewState::Reading => match prompt_total {
                Some(total) => (Some(prompt_read.unwrap_or(0.0)), Some(total)),
                None => (None, None),
            },
            OverviewState::Generating => match max_tokens {
                Some(total) => (Some(generated.unwrap_or(0.0)), Some(total)),
                None => (None, None),
            },
            _ => (None, None),
        };

        let context_max = engine.and_then(|e| num_opt(e.get("max_context")));
        let prompt_tokens = num_opt(live.get("prompt_tokens"));
        let last_request_used = recent.first().and_then(|r| {
            let prompt = num_opt(r.get("prompt_tokens"));
            let output = num_opt(r.get("output_tokens"));
            prompt.zip(output).map(|(p, o)| p + o)
        });
        let context_used = match (active, prompt_tokens, generated) {
            (true, Some(prompt), Some(generated)) => Some(prompt + generated),
            _ => last_request_used,
        };

        let hw_get = |key: &str| hw.and_then(|m| m.get(key));
        let static_get = |key: &str| static_hw.and_then(|m| m.get(key));

        let gpu_name = static_get("gpu_name")
            .and_then(Value::as_str)
            .map(str::to_string);
        let gpu_util_pct = num_opt(hw_get("gpu_util"));
        let gpu_temp_c = num_opt(hw_get("gpu_temp"));
        let gpu_power_w = num_opt(hw_get("gpu_power"));
        let gpu_power_limit_w = num_opt(hw_get("gpu_power_limit"));
        let vram_used_gib = gib(hw_get("gpu_mem_used"));
        let vram_total_gib = nonzero(gib(hw_get("gpu_mem_total")))
            .or_else(|| nonzero(num_opt(static_get("gpu_vram_total_mib"))).map(|mib| mib / 1024.0));
        let ram_used_gib = gib(hw_get("ram_used"));
        let ram_total_gib = gib(hw_get("ram_total"));
        let experts_slots = engine.and_then(|e| num_opt(e.get("expert_slots")));
        let experts_total = engine.and_then(|e| num_opt(e.get("experts")));
        let expert_cache_gib = engine
            .and_then(|e| num_opt(e.get("expert_cache_mib")))
            .map(|mib| mib / 1024.0);
        let sampled_at = obj.get("time").and_then(num);

        Some(Self {
            model: engine
                .and_then(|e| e.get("model"))
                .and_then(Value::as_str)
                .map(str::to_string),
            state,
            queued,
            context_used,
            context_max,
            progress_done,
            progress_total,
            gpu_name,
            gpu_util_pct,
            gpu_temp_c,
            gpu_power_w,
            gpu_power_limit_w,
            vram_used_gib,
            vram_total_gib,
            ram_used_gib,
            ram_total_gib,
            experts_slots,
            experts_total,
            expert_cache_gib,
            sampled_at,
        })
    }

    // ---- rendering ---------------------------------------------------------

    /// Plain-text lines for `width` columns. Every line fits `width`; the
    /// header collapses to two lines when a single line cannot hold it.
    pub fn text_lines(&self, width: usize, opts: &OverviewOptions) -> Vec<String> {
        self.build_lines(width, opts)
            .into_iter()
            .map(|line| line.into_iter().map(|s| s.text).collect::<String>())
            .collect()
    }

    /// Ratatui lines for `width` characters, with the semantic styles of the
    /// reference (accent, amber, red, dim, bold).
    pub fn styled_lines(&self, width: usize, opts: &OverviewOptions) -> Vec<Line<'static>> {
        self.build_lines(width, opts)
            .into_iter()
            .map(|line| {
                Line::from(
                    line.into_iter()
                        .map(|s| RatatuiSpan::styled(s.text, ratatui_style(s.tone, opts.color)))
                        .collect::<Vec<_>>(),
                )
            })
            .collect()
    }

    /// Number of rows [`OverviewModel::render`] paints at this width.
    pub fn height(&self, width: usize, opts: &OverviewOptions) -> u16 {
        self.build_lines(width, opts).len().min(u16::MAX as usize) as u16
    }

    /// Paint the Overview into `buf` at `area`. Lines are already cropped to
    /// the area width and never wrap.
    pub fn render(&self, area: Rect, buf: &mut Buffer, opts: &OverviewOptions) {
        let lines = self.styled_lines(area.width as usize, opts);
        Paragraph::new(Text::from(lines)).render(area, buf);
    }

    fn marker(&self, opts: &OverviewOptions, now: f64) -> &'static str {
        if opts.frozen {
            return "FROZEN";
        }
        let mut marker = match opts.connection_state {
            ConnectionState::Connected | ConnectionState::TelemetryUnavailable => "LIVE",
            ConnectionState::Stale => "STALE",
            ConnectionState::Connecting => "CONNECTING",
            ConnectionState::Disconnected => "DISCONNECTED",
            ConnectionState::AuthRequired => "AUTH REQUIRED",
            ConnectionState::Incompatible => "INCOMPATIBLE",
        };
        if marker == "LIVE" {
            if let Some(sampled_at) = self.sampled_at {
                if now - sampled_at > 6.0 {
                    marker = "STALE";
                }
            }
        }
        marker
    }

    fn progress_pct(&self) -> Option<i64> {
        match (self.progress_done, self.progress_total) {
            (Some(done), Some(total)) if total != 0.0 => {
                let pct = 100.0 * done / total;
                if pct.is_finite() {
                    Some(py_round_i64(pct))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn build_lines(&self, width: usize, opts: &OverviewOptions) -> Vec<SLine> {
        if width == 0 {
            return Vec::new();
        }
        let glyphs = opts.glyphs;
        let ascii = glyphs.is_ascii();
        let dot = if ascii { "-" } else { "·" };
        let bullet = if ascii { "*" } else { "●" };
        let ellipsis = if ascii { "." } else { "…" };
        let cap_width = width.min(110);
        let now = opts.now.unwrap_or_else(unix_now);
        let marker = self.marker(opts, now);
        let marker_text = format!("[{marker}]");
        let state = self.state;
        let state_tone = state_tone(state);
        let pct = self.progress_pct();

        let mut lines: Vec<SLine> = Vec::new();

        // ---- header -------------------------------------------------------
        let label_ctx_tail = nonzero(self.context_max)
            .map(|max| k(Some(max)))
            .unwrap_or_default();
        let model_name = self.model.as_deref().unwrap_or("");
        let label_full = format!("{} {}", model_name, label_ctx_tail)
            .trim()
            .to_string();
        let pct_suffix = if state.is_active() {
            pct.map(|p| format!(" {dot} {p}%")).unwrap_or_default()
        } else {
            String::new()
        };
        let phase_right = format!("{bullet} {}{}", state.phase_text(), pct_suffix);
        let short_right = format!("{bullet} {}{}", state.label(), pct_suffix);
        let right_tone = if state == OverviewState::Idle {
            Tone::Dim
        } else {
            state_tone
        };
        let marker_tone = if marker == "LIVE" {
            Tone::BoldAccent
        } else {
            Tone::BoldAmber
        };

        let make_right = |text: &str| -> SLine {
            let mut r = Vec::new();
            push(&mut r, text, right_tone);
            push(&mut r, "   ", Tone::Normal);
            push(&mut r, &marker_text, marker_tone);
            r
        };

        let prefix = format!("{}  Overview   ", BRAND);
        let mut connection = opts.connection.clone();
        let mut label = label_full.clone();
        let mut right = make_right(&phase_right);
        let prefix_w = char_len(&prefix);
        let mut right_w = spans_width(&right);
        let mut room = width as isize - right_w as isize - 2 - prefix_w as isize;
        let conn_len = char_len(&connection);

        if conn_len as isize + 3 + char_len(&label) as isize > room {
            // The long wording gives way to the state's short name first.
            right = make_right(&short_right);
            right_w = spans_width(&right);
            room = width as isize - right_w as isize - 2 - prefix_w as isize;
        }

        if conn_len as isize + 3 + char_len(&label) as isize > room {
            let keep = room - conn_len as isize - 3 - char_len(&label_ctx_tail) as isize - 2;
            if !model_name.is_empty() && keep >= 6 {
                let mut shortened = truncate_chars(model_name, keep as usize);
                shortened.push_str(ellipsis);
                if !label_ctx_tail.is_empty() {
                    shortened.push(' ');
                    shortened.push_str(&label_ctx_tail);
                }
                label = shortened;
            } else {
                label.clear();
                if conn_len as isize > room {
                    let take = std::cmp::max(8, room - 1).max(0) as usize;
                    connection = format!("{}{}", truncate_chars(&connection, take), ellipsis);
                }
            }
        }

        let mut head: SLine = Vec::new();
        push(&mut head, &prefix, Tone::BoldAccent);
        push(&mut head, &connection, Tone::BoldAccent);
        if !label.is_empty() {
            push(&mut head, "   ", Tone::Normal);
            push(&mut head, &label, Tone::Bold);
        }
        let head_w = spans_width(&head);

        if head_w + right_w + 2 <= width {
            push(
                &mut head,
                &" ".repeat(width - head_w - right_w),
                Tone::Normal,
            );
            head.extend(right);
            lines.push(crop_spans(head, width));
        } else {
            // Compact two-line header for narrow windows.
            let title = format!("{}  Overview", BRAND);
            let title_w = char_len(&title);
            let marker_w = char_len(&marker_text);
            let mut first: SLine = Vec::new();
            if title_w + 2 + marker_w <= width {
                push(&mut first, &title, Tone::BoldAccent);
                push(
                    &mut first,
                    &" ".repeat(width - title_w - marker_w),
                    Tone::Normal,
                );
                push(&mut first, &marker_text, marker_tone);
            } else if title_w + 1 + marker_w <= width {
                push(&mut first, &title, Tone::BoldAccent);
                push(&mut first, " ", Tone::Normal);
                push(&mut first, &marker_text, marker_tone);
            } else if marker_w <= width && width > marker_w + 1 {
                let room_for_title = width - marker_w - 1;
                push(
                    &mut first,
                    &truncate_ellipsis(&title, room_for_title, ellipsis),
                    Tone::BoldAccent,
                );
                push(&mut first, " ", Tone::Normal);
                push(&mut first, &marker_text, marker_tone);
            } else {
                let combined = format!("{title} {marker_text}");
                push(
                    &mut first,
                    &truncate_chars(&combined, width),
                    Tone::BoldAccent,
                );
            }
            lines.push(crop_spans(first, width));

            let mut second_text = opts.connection.clone();
            if !label_full.is_empty() {
                second_text.push_str("   ");
                second_text.push_str(&label_full);
            }
            lines.push(vec![S {
                text: truncate_ellipsis(&second_text, width, ellipsis),
                tone: Tone::BoldAccent,
            }]);
        }

        // Rule under the header.
        let rule = if ascii { '-' } else { '─' };
        lines.push(vec![S {
            text: rule.to_string().repeat(cap_width),
            tone: Tone::Dim,
        }]);

        // ---- state line and bar -------------------------------------------
        let mut st: SLine = Vec::new();
        push(&mut st, "Model state  ", Tone::BoldAccent);
        for candidate in OverviewState::ALL {
            let txt = if candidate == state {
                format!("[{}]", candidate.label())
            } else {
                candidate.label().to_string()
            };
            let tone = if candidate == state && state != OverviewState::Idle {
                state_tone
            } else if candidate == state {
                Tone::Bold
            } else {
                Tone::Dim
            };
            push(&mut st, &format!("{txt}  "), tone);
        }

        let progress_total = nonzero(self.progress_total);
        let has_progress = self.progress_done.is_some() && progress_total.is_some();
        let mut right_txt = if let (true, Some(done), Some(total), Some(p)) =
            (has_progress, self.progress_done, progress_total, pct)
        {
            format!(
                "{} / {} tokens {} {}%",
                tokens(Some(done)),
                tokens(Some(total)),
                dot,
                p
            )
        } else if self.queued > 0 {
            format!("{} queued", self.queued)
        } else {
            String::new()
        };
        let st_w = spans_width(&st);
        if has_progress && st_w + 2 + char_len(&right_txt) > cap_width {
            if let (Some(done), Some(total), Some(p)) = (self.progress_done, progress_total, pct) {
                right_txt = format!(
                    "{} / {} {} {}%",
                    tokens(Some(done)),
                    tokens(Some(total)),
                    dot,
                    p
                );
                if st_w + 2 + char_len(&right_txt) > cap_width {
                    right_txt = format!("{p}%");
                }
            }
        }
        let state_line: SLine = if st_w + 2 + char_len(&right_txt) <= cap_width {
            push(
                &mut st,
                &" ".repeat(cap_width - st_w - char_len(&right_txt)),
                Tone::Normal,
            );
            push(&mut st, &right_txt, Tone::Dim);
            st
        } else {
            // Narrow window: one state and the shortest progress figure.
            let mut compact: SLine = Vec::new();
            push(&mut compact, "Model state  ", Tone::BoldAccent);
            push(
                &mut compact,
                &format!("[{}]", state.label()),
                if state == OverviewState::Idle {
                    Tone::Bold
                } else {
                    state_tone
                },
            );
            let compact_right = if has_progress {
                pct.map(|p| format!("{p}%")).unwrap_or_default()
            } else if self.queued > 0 {
                format!("{} queued", self.queued)
            } else {
                String::new()
            };
            if !compact_right.is_empty() {
                push(&mut compact, "  ", Tone::Normal);
                push(&mut compact, &compact_right, Tone::Dim);
            }
            compact
        };
        lines.push(crop_spans(state_line, width));

        let mut bar_w = cap_width.saturating_sub(2);
        if bar_w < 20 {
            bar_w = 20;
        }
        bar_w = bar_w.min(width);
        let progress_frac = if has_progress {
            ratio(self.progress_done, progress_total)
        } else {
            None
        };
        lines.push(bar_spans(
            progress_frac,
            bar_w,
            glyphs,
            if state == OverviewState::Idle {
                Tone::Accent
            } else {
                state_tone
            },
        ));
        lines.push(Vec::new());

        let left_w = std::cmp::max(32, cap_width * 2 / 5).min(width);

        // ---- context ------------------------------------------------------
        let ctx_frac = ratio(self.context_used, self.context_max);
        let mut ctx: SLine = Vec::new();
        push(&mut ctx, "Context fill  ", Tone::BoldAccent);
        push(
            &mut ctx,
            &format!("{} / {}", k(self.context_used), k(self.context_max)),
            Tone::Normal,
        );
        if let Some(frac) = ctx_frac {
            push(&mut ctx, &format!("  {:.0}%", frac * 100.0), Tone::Normal);
        }
        lines.push(crop_spans(ctx, width));
        lines.push(bar_spans(ctx_frac, left_w, glyphs, Tone::Accent));

        // ---- GPU ----------------------------------------------------------
        let mut gpu: SLine = Vec::new();
        push(&mut gpu, "GPU               ", Tone::BoldAccent);
        let mut parts: Vec<String> = Vec::new();
        if let Some(name) = self.gpu_name.as_deref().filter(|n| !n.is_empty()) {
            parts.push(name.to_string());
        }
        parts.push(format!("{} %", fmt(self.gpu_util_pct, 0)));
        if let Some(temp) = self.gpu_temp_c {
            let rendered = fmt(Some(temp), 0);
            parts.push(if ascii {
                format!("{rendered} C")
            } else {
                format!("{rendered} °C")
            });
        }
        if let Some(power) = self.gpu_power_w {
            let mut rendered = format!("{} W", fmt(Some(power), 0));
            if let Some(limit) = nonzero(self.gpu_power_limit_w) {
                rendered.push_str(&format!(" of {} W limit", fmt(Some(limit), 0)));
            }
            parts.push(rendered);
        }
        push(&mut gpu, &parts.join("  "), Tone::Normal);
        lines.push(crop_spans(gpu, width));

        // ---- VRAM ---------------------------------------------------------
        let vram_frac = ratio(self.vram_used_gib, self.vram_total_gib);
        let mut vram: SLine = Vec::new();
        push(&mut vram, "VRAM              ", Tone::BoldAccent);
        push(
            &mut vram,
            &format!(
                "{} / {} GB",
                fmt(self.vram_used_gib, 1),
                fmt(self.vram_total_gib, 0)
            ),
            Tone::Normal,
        );
        lines.push(crop_spans(vram, width));
        lines.push(bar_spans(vram_frac, left_w, glyphs, Tone::Accent));

        // ---- experts in VRAM ----------------------------------------------
        let experts_frac = ratio(self.experts_slots, self.experts_total);
        let mut experts: SLine = Vec::new();
        push(&mut experts, "Experts in VRAM   ", Tone::Normal);
        let mut expert_value = fmt(self.experts_slots, 0);
        if let Some(gb) = self.expert_cache_gib {
            expert_value.push_str(&format!(" {dot} {gb:.1} GB"));
        }
        push(&mut experts, &expert_value, Tone::Dim);
        lines.push(crop_spans(experts, width));
        lines.push(bar_spans(experts_frac, left_w, glyphs, Tone::Accent));

        // ---- system RAM ---------------------------------------------------
        let ram_frac = ratio(self.ram_used_gib, self.ram_total_gib);
        let mut ram: SLine = Vec::new();
        push(&mut ram, "System RAM        ", Tone::Normal);
        push(
            &mut ram,
            &format!(
                "{} / {} GB",
                fmt(self.ram_used_gib, 1),
                fmt(self.ram_total_gib, 0)
            ),
            Tone::Dim,
        );
        lines.push(crop_spans(ram, width));
        let ram_tone = if ram_frac.map(|f| f > 0.9).unwrap_or(false) {
            Tone::Red
        } else {
            Tone::Accent
        };
        lines.push(bar_spans(ram_frac, left_w, glyphs, ram_tone));

        lines
    }
}

// ---------------------------------------------------------------------------
// Styled line internals

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tone {
    Normal,
    Dim,
    Bold,
    Accent,
    BoldAccent,
    Blue,
    Amber,
    Red,
    BoldAmber,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct S {
    text: String,
    tone: Tone,
}

type SLine = Vec<S>;

fn state_tone(state: OverviewState) -> Tone {
    match state {
        OverviewState::Idle => Tone::Normal,
        OverviewState::Reading => Tone::Blue,
        OverviewState::Generating => Tone::Accent,
        OverviewState::Queued => Tone::Amber,
        OverviewState::Error => Tone::Red,
    }
}

fn push(line: &mut SLine, text: &str, tone: Tone) {
    if !text.is_empty() {
        line.push(S {
            text: text.to_string(),
            tone,
        });
    }
}

fn spans_width(spans: &[S]) -> usize {
    spans.iter().map(|s| char_len(&s.text)).sum()
}

fn crop_spans(spans: SLine, width: usize) -> SLine {
    let mut out = Vec::new();
    let mut remaining = width;
    for s in spans {
        if remaining == 0 {
            break;
        }
        let len = char_len(&s.text);
        if len <= remaining {
            out.push(s);
            remaining -= len;
        } else {
            out.push(S {
                text: truncate_chars(&s.text, remaining),
                tone: s.tone,
            });
            remaining = 0;
        }
    }
    out
}

fn bar_spans(frac: Option<f64>, width: usize, glyphs: Glyphs, fill_tone: Tone) -> SLine {
    if width == 0 {
        return Vec::new();
    }
    let (full, hollow) = match glyphs {
        Glyphs::Unicode | Glyphs::Solid => (
            "█",
            if glyphs == Glyphs::Solid {
                "▄"
            } else {
                "░"
            },
        ),
        Glyphs::Ascii => ("#", "."),
    };
    match frac.filter(|f| f.is_finite()) {
        Some(f) => {
            let clamped = f.clamp(0.0, 1.0);
            let filled = py_round_i64(clamped * width as f64).clamp(0, width as i64) as usize;
            let mut out = Vec::new();
            push(&mut out, &full.repeat(filled), fill_tone);
            push(&mut out, &hollow.repeat(width - filled), Tone::Dim);
            out
        }
        None => vec![S {
            text: hollow.repeat(width),
            tone: Tone::Dim,
        }],
    }
}

fn ratatui_style(tone: Tone, color: bool) -> Style {
    let rgb = |c: (u8, u8, u8)| Color::Rgb(c.0, c.1, c.2);
    let mut style = Style::default();
    if color {
        style = match tone {
            Tone::Normal | Tone::Dim | Tone::Bold => style,
            Tone::Accent | Tone::BoldAccent => style.fg(rgb(ACCENT_RGB)),
            Tone::Blue => style.fg(rgb(BLUE_RGB)),
            Tone::Amber | Tone::BoldAmber => style.fg(rgb(AMBER_RGB)),
            Tone::Red => style.fg(rgb(RED_RGB)),
        };
    }
    match tone {
        Tone::Dim => style.add_modifier(Modifier::DIM),
        Tone::Bold | Tone::BoldAccent | Tone::BoldAmber => style.add_modifier(Modifier::BOLD),
        _ => style,
    }
}

/// Build the simplified Overview model from `/metrics` JSON.
pub fn build(metrics: &Value) -> Option<OverviewModel> {
    OverviewModel::from_metrics(metrics)
}

/// Free-function form of [`OverviewModel::render`].
pub fn render_overview(
    model: &OverviewModel,
    area: Rect,
    buf: &mut Buffer,
    opts: &OverviewOptions,
) {
    model.render(area, buf, opts);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    const GIB_F: f64 = 1024.0 * 1024.0 * 1024.0;
    const NOW: f64 = 1_700_000_000.0;

    fn metrics(state: &str) -> Value {
        let reading = state == "reading";
        let generating = state == "generating";
        json!({
            "time": NOW,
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
                "prompt_read": if reading { json!(35610) } else { Value::Null },
                "prompt_total": if reading { json!(36742) } else { Value::Null },
                "prompt_tokens": 36742,
                "generated": if generating { json!(120) } else { json!(0) },
                "max_tokens": 4096,
                "tok_s": if generating { json!(50.4) } else { Value::Null },
                "prefill_tok_s_mean": 820.0
            },
            "hardware": {
                "gpu_util": 88,
                "gpu_mem_used": 11.2 * GIB_F,
                "gpu_mem_total": 12.0 * GIB_F,
                "gpu_temp": 54,
                "gpu_power": 114,
                "gpu_power_limit": 250,
                "cpu": 14,
                "ram_used": 58.5 * GIB_F,
                "ram_total": 63.0 * GIB_F
            },
            "hardware_static": {
                "gpu_name": "RTX 5070",
                "gpu_count": 1,
                "cores": 6,
                "threads": 12
            },
            "requests": [
                {
                    "id": "a",
                    "time": NOW - 5.0,
                    "duration_s": 429.8,
                    "finish_reason": "stop",
                    "prompt_tokens": 17183,
                    "reused": 0,
                    "output_tokens": 19511,
                    "decode_ms": 386000
                },
                {
                    "id": "b",
                    "time": NOW - 9.0,
                    "duration_s": 4.0,
                    "finish_reason": "stop",
                    "prompt_tokens": 626,
                    "reused": 0,
                    "output_tokens": 11,
                    "decode_ms": 410
                }
            ]
        })
    }

    fn opts() -> OverviewOptions {
        OverviewOptions {
            now: Some(NOW),
            ..OverviewOptions::default()
        }
    }

    fn draw(model: &OverviewModel, width: usize, opts: &OverviewOptions) -> String {
        model.text_lines(width, opts).join("\n")
    }

    #[test]
    fn reading_state_and_progress() {
        let m = build(&metrics("reading")).unwrap();
        assert_eq!(m.state, OverviewState::Reading);
        assert_eq!(m.progress_done, Some(35610.0));
        assert_eq!(m.progress_total, Some(36742.0));
        assert_eq!(m.context_used, Some(36742.0));
        assert_eq!(m.context_max, Some(131072.0));
    }

    #[test]
    fn generating_uses_prompt_plus_generated_for_context() {
        let m = build(&metrics("generating")).unwrap();
        assert_eq!(m.state, OverviewState::Generating);
        assert_eq!(m.context_used, Some(36742.0 + 120.0));
        assert_eq!(m.progress_done, Some(120.0));
        assert_eq!(m.progress_total, Some(4096.0));
    }

    #[test]
    fn idle_uses_last_request_context_and_no_progress() {
        let m = build(&metrics("idle")).unwrap();
        assert_eq!(m.state, OverviewState::Idle);
        assert_eq!(m.context_used, Some(17183.0 + 19511.0));
        assert_eq!(m.progress_done, None);
        assert_eq!(m.progress_total, None);
    }

    #[test]
    fn queued_and_error_states() {
        let mut raw = metrics("idle");
        raw["live"]["queued"] = json!(3);
        assert_eq!(build(&raw).unwrap().state, OverviewState::Queued);

        let mut raw = metrics("idle");
        raw["engine"]["error"] = json!("boom");
        assert_eq!(build(&raw).unwrap().state, OverviewState::Error);
    }

    #[test]
    fn hardware_is_reported_in_gib() {
        let m = build(&metrics("reading")).unwrap();
        assert!((m.vram_used_gib.unwrap() - 11.2).abs() < 1e-9);
        assert_eq!(m.vram_total_gib, Some(12.0));
        assert!((m.ram_used_gib.unwrap() - 58.5).abs() < 1e-9);
        assert_eq!(m.ram_total_gib, Some(63.0));
        assert_eq!(m.experts_slots, Some(1644.0));
        assert_eq!(m.experts_total, Some(5120.0));
        assert!((m.expert_cache_gib.unwrap() - 3280.0 / 1024.0).abs() < 1e-12);
    }

    #[test]
    fn missing_numbers_stay_missing() {
        let m = build(&json!({
            "live": {"state": "idle"},
            "engine": {},
            "hardware": {},
            "requests": []
        }))
        .unwrap();
        assert_eq!(m.gpu_util_pct, None);
        assert_eq!(m.context_used, None);
        assert_eq!(m.progress_done, None);
        let text = draw(&m, 100, &opts());
        assert!(text.contains("-- %"));
        assert!(text.contains("-- / -- GB"));
        assert!(!text.replace("-- %", "").contains("0 %"));
    }

    #[test]
    fn non_numeric_values_are_not_coerced() {
        let mut raw = metrics("idle");
        raw["hardware"]["gpu_util"] = json!(true);
        assert_eq!(build(&raw).unwrap().gpu_util_pct, None);
        raw["hardware"]["gpu_util"] = json!("88");
        assert_eq!(build(&raw).unwrap().gpu_util_pct, None);
    }

    #[test]
    fn a_server_without_metrics_gives_none() {
        assert!(build(&Value::Null).is_none());
        assert!(build(&json!({"engine": {}})).is_none());
    }

    #[test]
    fn approved_layout_parts_are_present() {
        let model = build(&metrics("reading")).unwrap();
        let text = draw(&model, 120, &opts());
        let title = format!("{}  Overview", BRAND);
        for part in [
            title.as_str(),
            "http://127.0.0.1:8080",
            "IQ3_S 128K",
            "● Reading prompt · 97%",
            "[LIVE]",
            "Model state",
            "[Reading]",
            "35,610 / 36,742 tokens · 97%",
            "Context fill",
            "36K / 128K",
            "28%",
            "GPU",
            "RTX 5070",
            "88 %",
            "54 °C",
            "114 W",
            "of 250 W limit",
            "VRAM",
            "11.2 / 12 GB",
            "Experts in VRAM",
            "1,644 · 3.2 GB",
            "System RAM",
            "58.5 / 63 GB",
        ] {
            assert!(text.contains(part), "missing {part:?} in:\n{text}");
        }
    }

    #[test]
    fn ascii_look_is_pure_ascii() {
        let model = build(&metrics("reading")).unwrap();
        let ascii = OverviewOptions {
            glyphs: Glyphs::Ascii,
            color: false,
            ..opts()
        };
        let text = draw(&model, 110, &ascii);
        assert!(text.is_ascii(), "{text}");
        assert!(text.contains('#'));
        assert!(text.contains("54 C"));
        assert!(!text.contains('●'));
        let unicode = draw(&model, 110, &opts());
        assert!(unicode.contains('·'));
    }

    #[test]
    fn lines_fit_the_width_they_are_given() {
        let model = build(&metrics("reading")).unwrap();
        for width in [20usize, 32, 40, 60, 78, 80, 100, 110, 120] {
            for glyphs in [Glyphs::Unicode, Glyphs::Ascii, Glyphs::Solid] {
                let o = OverviewOptions { glyphs, ..opts() };
                let lines = model.text_lines(width, &o);
                assert!(!lines.is_empty());
                for line in &lines {
                    assert!(
                        line.chars().count() <= width,
                        "width {width} glyphs {glyphs:?}: {line:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn narrow_header_stays_complete() {
        let model = build(&metrics("reading")).unwrap();
        let lines = model.text_lines(40, &opts());
        assert!(lines[0].contains(&format!("{}  Overview", BRAND)));
        assert!(lines[0].contains("[LIVE]"));
        assert!(lines[1].starts_with("http://127.0.0.1:8080"));
        assert!(lines[1].contains("IQ3_S"));
        let all = lines.join("\n");
        assert!(all.contains("Model state  [Reading]  97%"));
        assert!(all.contains("Context fill"));
        assert!(all.contains("Experts in VRAM"));
        assert!(all.contains("System RAM"));
    }

    #[test]
    fn header_gives_up_model_before_state_and_marker() {
        let model = build(&metrics("reading")).unwrap();
        let text80 = draw(&model, 80, &opts());
        assert!(text80.contains("● Reading · 97%"));
        assert!(text80.contains("[LIVE]"));
        assert!(text80.contains("IQ3_S 128K"));

        let text78 = draw(&model, 78, &opts());
        let header = text78.lines().next().unwrap();
        assert!(header.contains("[LIVE]"));
        assert!(header.contains("● Reading · 97%"));
        assert!(!header.contains("IQ3_S"));
        assert!(header.contains("http://127.0.0.1:8080"));
    }

    #[test]
    fn stale_and_frozen_markers() {
        let model = build(&metrics("reading")).unwrap();
        let mut o = opts();
        o.now = Some(NOW + 6.0);
        assert!(draw(&model, 120, &o).contains("[LIVE]"));
        o.now = Some(NOW + 7.0);
        assert!(draw(&model, 120, &o).contains("[STALE]"));
        o.frozen = true;
        assert!(draw(&model, 120, &o).contains("[FROZEN]"));
    }

    #[test]
    fn connection_states_map_to_markers() {
        let model = build(&metrics("reading")).unwrap();
        for (connection_state, marker) in [
            (ConnectionState::Connected, "[LIVE]"),
            (ConnectionState::Stale, "[STALE]"),
            (ConnectionState::Connecting, "[CONNECTING]"),
            (ConnectionState::Disconnected, "[DISCONNECTED]"),
            (ConnectionState::AuthRequired, "[AUTH REQUIRED]"),
            (ConnectionState::Incompatible, "[INCOMPATIBLE]"),
            (ConnectionState::TelemetryUnavailable, "[LIVE]"),
        ] {
            let o = OverviewOptions {
                connection_state,
                ..opts()
            };
            assert!(
                draw(&model, 120, &o).contains(marker),
                "{connection_state:?} -> {marker}"
            );
        }
    }

    #[test]
    fn ratatui_buffer_matches_text_lines() {
        let model = build(&metrics("reading")).unwrap();
        let o = opts();
        let width = 100usize;
        let expected = model.text_lines(width, &o);
        let height = model.height(width, &o) as usize;
        assert_eq!(height, expected.len());
        let area = Rect::new(0, 0, width as u16, height as u16);
        let mut buf = Buffer::empty(area);
        model.render(area, &mut buf, &o);
        for (y, line) in expected.iter().enumerate() {
            let row: String = buf.content[y * width..(y + 1) * width]
                .iter()
                .map(|cell| cell.symbol())
                .collect();
            assert_eq!(row.trim_end(), line.trim_end(), "row {y}");
        }
    }

    #[test]
    fn styled_lines_carry_accent_and_bold() {
        let model = build(&metrics("reading")).unwrap();
        let lines = model.styled_lines(120, &opts());
        let first = &lines[0].spans[0];
        assert_eq!(first.content, format!("{}  Overview   ", BRAND));
        assert_eq!(first.style.fg, Some(Color::Rgb(52, 211, 153)));
        assert!(first.style.add_modifier.contains(Modifier::BOLD));
    }

    #[test]
    fn formatting_helpers_match_reference() {
        assert_eq!(fmt(Some(1234.5), 1), "1,234.5");
        assert_eq!(fmt(None, 0), "--");
        assert_eq!(tokens(Some(35610.0)), "35,610");
        assert_eq!(k(Some(131072.0)), "128K");
        assert_eq!(k(Some(900.0)), "900");
        assert_eq!(k(None), "--");
        assert_eq!(py_round_i64(2.5), 2);
        assert_eq!(py_round_i64(3.5), 4);
        assert_eq!(py_round_i64(0.5), 0);
        let bar: String = bar_spans(Some(0.5), 4, Glyphs::Unicode, Tone::Accent)
            .iter()
            .map(|s| s.text.clone())
            .collect();
        assert_eq!(bar, "██░░");
        let ascii_bar: String = bar_spans(Some(0.5), 4, Glyphs::Ascii, Tone::Accent)
            .iter()
            .map(|s| s.text.clone())
            .collect();
        assert_eq!(ascii_bar, "##..");
    }
}
