//! Runnable BitInf terminal UI.
//!
//! Every tab is rendered from the shared [`ViewModel`]: saved `/metrics`
//! payloads (`--metrics <FILE>`), the embedded deterministic fixture
//! (`--demo`), or loopback polling (`--url http://127.0.0.1:PORT`) all bind to
//! the same seven views. The interactive shell adds the monitor parity keys:
//! filtering, row selection and detail scrolling, help, Logs follow/paging,
//! Connect app selection/config preview and theme/colour toggles.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io;
use std::io::Write as IoWrite;
use std::path::PathBuf;
use std::process::{Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use bitinf_tui::connect::{self, ConnectInfo};
use bitinf_tui::monitor::{
    self, ExpertsSnapshot, GpuSnapshot, MonitorSnapshot, RateSnapshot, RecentRequestSnapshot,
};
use bitinf_tui::overview::{ConnectionState, OverviewModel, OverviewOptions};
use bitinf_tui::poll::{PollClient, PollEndpoint, PollOutcome, PollState};
use bitinf_tui::shell::{self, KeyOutcome, Shell, View};
use bitinf_tui::views::{
    normalized_sparkline_with, rate_trend_line_with, sparkline_with, work_trend_line_with,
    ActiveRequestRow, DeviceRow, EnginePayload, HardwarePayload, MonitorHistory, RecentRequestRow,
    RequestsPayload, ServingPayload, SlotRow, SparkGlyphs, ViewModel, ViewPayload,
    ViewRenderOptions,
};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span, Text};
use ratatui::widgets::{Block, Borders, Clear, Paragraph};
use ratatui::Frame;
use serde_json::{json, Map, Value};

const DEMO_NOW: f64 = 1_700_000_000.0;
/// How often `--url` mode starts a fresh poll cycle.
const REFRESH_INTERVAL: Duration = Duration::from_secs(2);
/// How long the live event loop waits for input before checking poll results.
const EVENT_TICK: Duration = Duration::from_millis(50);
/// The filter box matches BitInf's capped input length.
const FILTER_MAX_CHARS: usize = 80;
/// BitInf's help overlay stays up for 15 seconds unless toggled away sooner.
const HELP_SECONDS: u64 = 15;
/// A launch-record paragraph about the previous run stays visible this long.
const LAST_RUN_SECONDS: u64 = 90;

const USAGE: &str = "\
Usage: bitinf-tui (--demo | --metrics <FILE> | --url <URL>)

Options:
  --demo             Render the embedded deterministic metrics fixture
  --metrics <FILE>   Render a saved /metrics JSON payload
  --url <URL>        Poll a loopback server every 2s (e.g. http://127.0.0.1:8080)
  --theme <THEME>    auto | terminal | dark | light (default auto=terminal)
  --color <WHEN>     auto | always | never (NO_COLOR wins)
  --glyphs <SET>     auto | unicode | braille | ascii (braille maps to unicode)
  -h, --help         Show this help

Keys:
  1-7 / Left Right  switch views
  /                 filter requests and logs (Enter apply, Esc cancel)
  Tab / Shift+Tab   Serving: cycle Devices / Requests / Groups
  Up/Down           select row, scroll detail, cycle Connect app or select log event
  PgUp/PgDn/Home/End select page, scroll detail or page logs
  Enter             toggle row detail; Esc closes it
  f                 Logs: follow newest (on/off)
  Space             freeze/unfreeze the display (collection continues)
  b                 open the server root in the browser
  k                 Connect: reveal/hide API key
  c                 Connect: copy setup; elsewhere toggle colour
  w / h             Connect: write configs with backup / check this server
  C                 toggle colour
  t                 cycle theme (terminal, dark, light)
  r                 request an immediate live refresh
  ? / F1            toggle help (auto-dismisses after 15s)
  q / Ctrl+C        quit";

const DEMO_METRICS: &str = r#"{
  "time": 1700000000.0,
  "engine": {
    "model": "IQ3_S",
    "max_context": 131072,
    "expert_slots": 1644,
    "experts": 5120,
    "expert_cache_mib": 3280
  },
  "live": {
    "state": "reading",
    "queued": 0,
    "prompt_read": 35610,
    "prompt_total": 36742,
    "prompt_tokens": 36742,
    "generated": 0,
    "max_tokens": 4096,
    "tok_s": null,
    "prefill_tok_s_mean": 820.0
  },
  "hardware": {
    "gpu_util": 88,
    "gpu_mem_used": 12025908428.8,
    "gpu_mem_total": 12884901888.0,
    "gpu_temp": 54,
    "gpu_power": 114,
    "gpu_power_limit": 250,
    "cpu": 14,
    "ram_used": 62812435210.24,
    "ram_total": 67645734912.0
  },
  "hardware_static": {
    "gpu_name": "RTX 5070",
    "gpu_count": 1,
    "cores": 6,
    "threads": 12
  },
  "rates": {
    "aggregate_output_tok_s": 42.5,
    "prefill_tok_s": 820.0,
    "answer_tok_s": 50.4
  },
  "requests": [
    {
      "id": "a",
      "time": 1699999995.0,
      "duration_s": 429.8,
      "finish_reason": "stop",
      "prompt_tokens": 17183,
      "reused": 0,
      "output_tokens": 19511,
      "decode_ms": 386000
    },
    {
      "id": "b",
      "time": 1699999991.0,
      "duration_s": 4.0,
      "finish_reason": "stop",
      "prompt_tokens": 626,
      "reused": 0,
      "output_tokens": 11,
      "decode_ms": 410
    }
  ]
}"#;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Source {
    Demo,
    Metrics(PathBuf),
    Url(PollEndpoint),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParsedArgs {
    Run(Source),
    RunWith {
        source: Source,
        display: DisplayOptions,
    },
    Help,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColorChoice {
    Auto,
    Always,
    Never,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlyphChoice {
    Auto,
    Unicode,
    Braille,
    Ascii,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DisplayOptions {
    theme: Option<ThemeChoice>,
    color: ColorChoice,
    glyphs: GlyphChoice,
}

impl Default for DisplayOptions {
    fn default() -> Self {
        Self {
            theme: None,
            color: ColorChoice::Auto,
            glyphs: GlyphChoice::Auto,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServingPane {
    Devices,
    Requests,
    Groups,
}

impl ServingPane {
    fn next(self) -> Self {
        match self {
            Self::Devices => Self::Requests,
            Self::Requests => Self::Groups,
            Self::Groups => Self::Devices,
        }
    }

    fn previous(self) -> Self {
        match self {
            Self::Devices => Self::Groups,
            Self::Requests => Self::Devices,
            Self::Groups => Self::Requests,
        }
    }

    const fn title(self) -> &'static str {
        match self {
            Self::Devices => "Devices",
            Self::Requests => "Requests",
            Self::Groups => "Groups",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ThemeChoice {
    Terminal,
    Dark,
    Light,
}

impl ThemeChoice {
    fn next(self) -> Self {
        match self {
            Self::Terminal => Self::Dark,
            Self::Dark => Self::Light,
            Self::Light => Self::Terminal,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Palette {
    base: Style,
    accent: Style,
    muted: Style,
    warning: Style,
    error: Style,
    selected: Style,
}

#[derive(Debug)]
struct App {
    shell: Shell,
    overview: OverviewModel,
    overview_options: OverviewOptions,
    monitor: MonitorSnapshot,
    /// Shared binding for every tab, including the interactive views.
    view_model: ViewModel,
    /// Bounded display history used by wide-dashboard sparklines.
    history: MonitorHistory,
    connect: ConnectInfo,
    show_key: bool,
    /// True when the data comes from `--url` polling rather than a fixture.
    live: bool,
    /// Whether a metrics payload has ever mapped successfully in live mode.
    has_data: bool,
    /// Keep the displayed sample while polls continue in the background.
    frozen: bool,
    /// Latest poll outcome bookkeeping (empty for fixtures).
    poll: PollState,
    /// A fetched snapshot whose `/metrics` body could not be mapped.
    map_error: Option<String>,
    // Interactive shell state. Row selection resets on a view change, while
    // the filter persists across tabs like BitInf's monitor.
    theme: ThemeChoice,
    color: bool,
    glyph_choice: GlyphChoice,
    filter_text: String,
    filter_input: Option<String>,
    serving_pane: ServingPane,
    selected: usize,
    selected_identity: Option<String>,
    detail: bool,
    detail_scroll: usize,
    detail_scroll_max: usize,
    detail_page: usize,
    list_page: usize,
    logs_page: usize,
    logs_follow: bool,
    logs_page_size: usize,
    connect_app: usize,
    help_until: Option<Instant>,
    last_run: Option<String>,
    last_run_until: Option<Instant>,
    selection_notice: Option<String>,
    refresh_requested: bool,
    /// Home directory used to expand `~` for Connect config writes.
    home_dir: PathBuf,
    /// Last copied Connect setup (OSC 52 payload), kept for tests/evidence.
    last_clipboard: Option<String>,
    /// Write the OSC 52 sequence to stdout (disabled by headless tests).
    clipboard_terminal: bool,
    /// Launch the system browser on `b` (disabled by headless tests).
    browser_launcher: bool,
    /// Last Connect write outcomes.
    last_write: Vec<connect::WriteOutcome>,
    /// Background harness check result channel.
    check_rx: Option<mpsc::Receiver<(String, Vec<connect::CheckResult>)>>,
    check_running: Option<String>,
    check_results: HashMap<String, Vec<connect::CheckResult>>,
}

impl App {
    fn from_metrics(metrics: &Value, demo: bool) -> Result<Self, String> {
        let overview = OverviewModel::from_metrics(metrics)
            .ok_or_else(|| "metrics JSON must be an object with a `live` object".to_string())?;
        let mut overview_options = OverviewOptions {
            connection: connect::DEFAULT_LOCAL_URL.to_string(),
            ..OverviewOptions::default()
        };
        if demo {
            // Keep the embedded fixture deterministic instead of ageing it out
            // against the wall clock as soon as the binary starts.
            overview_options.now = overview.sampled_at.or(Some(DEMO_NOW));
        }
        let monitor = monitor_snapshot_from_metrics(metrics);
        let view_model = ViewModel::from_value(metrics)
            .map_err(|error| format!("metrics JSON could not bind the views: {error}"))?;
        let mut connect = match view_model.payload(View::Connect) {
            Some(ViewPayload::Connect(payload)) => payload.info.clone(),
            _ => ConnectInfo::default(),
        };
        if connect.url.trim().is_empty() {
            connect.url = overview_options.connection.clone();
        }
        if connect.model.is_none() {
            connect.model = overview.model.clone();
        }
        if connect.context.is_none() {
            connect.context = overview
                .context_max
                .filter(|max| *max > 0.0 && *max <= u32::MAX as f64)
                .map(|max| max as u32);
        }
        let color = env::var_os("NO_COLOR").is_none();
        let home_dir = env::var_os("HOME")
            .or_else(|| env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
        let mut app = Self {
            shell: Shell::with_connect(true),
            overview,
            overview_options,
            monitor,
            view_model,
            history: MonitorHistory::default(),
            connect,
            show_key: false,
            live: false,
            has_data: true,
            frozen: false,
            poll: PollState::new(),
            map_error: None,
            theme: ThemeChoice::Terminal,
            color,
            glyph_choice: GlyphChoice::Auto,
            filter_text: String::new(),
            filter_input: None,
            serving_pane: ServingPane::Devices,
            selected: 0,
            selected_identity: None,
            detail: false,
            detail_scroll: 0,
            detail_scroll_max: 0,
            detail_page: 1,
            list_page: 8,
            logs_page: 0,
            logs_follow: true,
            logs_page_size: 8,
            connect_app: 0,
            help_until: None,
            last_run: None,
            last_run_until: None,
            selection_notice: None,
            refresh_requested: false,
            home_dir,
            last_clipboard: None,
            clipboard_terminal: true,
            browser_launcher: true,
            last_write: Vec::new(),
            check_rx: None,
            check_running: None,
            check_results: HashMap::new(),
        };
        app.overview_options.color = app.color;
        app.sync_view_model_connect();
        app.history.add(&app.view_model);
        if let Some(ViewPayload::Connect(payload)) = app.view_model.payload(View::Connect) {
            if let Some(message) = payload.last_run.clone().filter(|text| !text.is_empty()) {
                app.last_run = Some(message);
                app.last_run_until = Some(Instant::now() + Duration::from_secs(LAST_RUN_SECONDS));
            }
        }
        Ok(app)
    }

    /// An empty live-mode app that stays usable before the first poll lands.
    fn connecting(endpoint: PollEndpoint) -> Self {
        let metrics = json!({ "live": {} });
        let mut app = Self::from_metrics(&metrics, false).expect("empty metrics fixture is valid");
        let url = endpoint.base_url();
        app.overview_options.connection = url.clone();
        app.overview_options.connection_state = ConnectionState::Connecting;
        app.connect.url = url;
        app.monitor.connection_state = Some("connecting".to_string());
        app.view_model.connection = app.overview_options.connection.clone();
        app.view_model.connection_state = ConnectionState::Connecting;
        app.view_model.monitor.connection_state = Some("connecting".to_string());
        app.live = true;
        app.has_data = false;
        app.history = MonitorHistory::default();
        app.sync_view_model_connect();
        app
    }

    /// Map one successful poll snapshot onto the shared ViewModel and the
    /// legacy fields kept for callers of this binary's tests.
    fn apply_snapshot(&mut self, status: &Value, metrics: &Value) -> Result<(), String> {
        let enriched = with_model_fallback(metrics, status);
        let overview = OverviewModel::from_metrics(&enriched)
            .ok_or_else(|| "metrics JSON must be an object with a `live` object".to_string())?;
        let monitor = monitor_snapshot_from_metrics(&enriched);
        let view_model = ViewModel::from_value(&enriched)
            .map_err(|error| format!("metrics JSON could not bind the views: {error}"))?;
        let mut connect = match view_model.payload(View::Connect) {
            Some(ViewPayload::Connect(payload)) => payload.info.clone(),
            _ => ConnectInfo::default(),
        };
        if self.live || connect.url.trim().is_empty() {
            connect.url = self.overview_options.connection.clone();
        }
        if connect.model.is_none() {
            connect.model = overview.model.clone();
        }
        if connect.context.is_none() {
            connect.context = overview
                .context_max
                .filter(|max| *max > 0.0 && *max <= u32::MAX as f64)
                .map(|max| max as u32);
        }
        self.connect = connect;
        self.overview = overview;
        self.monitor = monitor;
        self.view_model = view_model;
        self.view_model.connection = self.overview_options.connection.clone();
        self.sync_view_model_connect();
        self.history.add(&self.view_model);
        self.has_data = true;
        Ok(())
    }

    /// Record a poll outcome and refresh the rendered data. Failures keep the
    /// last good snapshot so the views show stale data beside the error.
    fn apply_poll_outcome(&mut self, outcome: PollOutcome) {
        self.poll.apply(outcome.clone());
        if !self.frozen {
            if let PollOutcome::Success(snapshot) = outcome {
                match self.apply_snapshot(&snapshot.status, &snapshot.metrics) {
                    Ok(()) => self.map_error = None,
                    Err(error) => self.map_error = Some(error),
                }
            }
        }
        self.sync_connection_state();
        self.sync_view_model_connect();
        if !self.frozen {
            if self.poll.error().is_some() || self.map_error.is_some() {
                self.history.gap();
            }
            if self.logs_follow {
                self.logs_page = 0;
            }
            self.restore_selection();
        }
    }

    fn sync_connection_state(&mut self) {
        if !self.live {
            return;
        }
        let failed = self.poll.error().is_some() || self.map_error.is_some();
        let (connection_state, monitor_state) = if self.has_data {
            if failed {
                (ConnectionState::Stale, "stale")
            } else {
                (ConnectionState::Connected, "connected")
            }
        } else if failed {
            (ConnectionState::Disconnected, "disconnected")
        } else {
            (ConnectionState::Connecting, "connecting")
        };
        self.overview_options.connection_state = connection_state;
        // Live snapshots age against the wall clock, never a frozen demo clock.
        self.overview_options.now = None;
        self.monitor.connection_state = Some(monitor_state.to_string());
        self.view_model.connection = self.overview_options.connection.clone();
        self.view_model.connection_state = connection_state;
        self.view_model.monitor.connection_state = Some(monitor_state.to_string());
    }

    /// Keep the Connect payload and the legacy ConnectInfo in lockstep.
    fn sync_view_model_connect(&mut self) {
        let info = self.connect.clone();
        self.view_model.connection = self.overview_options.connection.clone();
        for payload in &mut self.view_model.views {
            if let ViewPayload::Connect(payload) = payload {
                payload.info = info;
                break;
            }
        }
    }

    /// The poll or mapping error the footer should show, if any.
    fn error_text(&self) -> Option<String> {
        self.poll
            .error()
            .map(ToString::to_string)
            .or_else(|| self.map_error.clone())
    }

    fn take_refresh_request(&mut self) -> bool {
        let requested = self.refresh_requested;
        self.refresh_requested = false;
        requested
    }

    fn view_options(&self, width: usize, height: usize) -> ViewRenderOptions {
        ViewRenderOptions {
            width,
            height,
            now: self.overview_options.now,
            glyphs: match self.overview_options.glyphs {
                bitinf_tui::overview::Glyphs::Ascii => monitor::Glyphs::Ascii,
                _ => monitor::Glyphs::Unicode,
            },
            show_key: self.show_key,
            frozen: self.frozen,
        }
    }

    fn palette(&self) -> Palette {
        if !self.color || self.theme == ThemeChoice::Terminal {
            return Palette {
                base: Style::default(),
                accent: Style::default().add_modifier(Modifier::BOLD),
                muted: Style::default().add_modifier(Modifier::DIM),
                warning: Style::default().add_modifier(Modifier::BOLD),
                error: Style::default().add_modifier(Modifier::BOLD),
                selected: Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED),
            };
        }
        let (bg, fg, accent, muted, warning, error) = match self.theme {
            ThemeChoice::Light => (
                Color::Rgb(249, 250, 251),
                Color::Rgb(34, 30, 31),
                Color::Rgb(12, 138, 96),
                Color::Rgb(111, 111, 111),
                Color::Rgb(180, 83, 9),
                Color::Rgb(185, 28, 28),
            ),
            _ => (
                Color::Rgb(14, 17, 19),
                Color::Rgb(238, 241, 243),
                Color::Rgb(52, 211, 153),
                Color::Rgb(142, 151, 159),
                Color::Rgb(245, 158, 11),
                Color::Rgb(242, 139, 130),
            ),
        };
        let base = Style::default().fg(fg).bg(bg);
        Palette {
            base,
            accent: base.fg(accent).add_modifier(Modifier::BOLD),
            muted: base.fg(muted),
            warning: base.fg(warning).add_modifier(Modifier::BOLD),
            error: base.fg(error).add_modifier(Modifier::BOLD),
            selected: base.fg(bg).bg(accent).add_modifier(Modifier::BOLD),
        }
    }

    fn spark_glyphs(&self) -> SparkGlyphs {
        match self.glyph_choice {
            GlyphChoice::Ascii => SparkGlyphs::Ascii,
            GlyphChoice::Braille => SparkGlyphs::Braille,
            GlyphChoice::Auto | GlyphChoice::Unicode => SparkGlyphs::Unicode,
        }
    }

    fn big_digits_enabled(&self) -> bool {
        !matches!(self.glyph_choice, GlyphChoice::Ascii)
    }

    fn help_is_open(&self, now: Instant) -> bool {
        self.help_until.is_some_and(|until| now < until)
    }

    fn expire_help(&mut self, now: Instant) {
        if self.help_until.is_some_and(|until| now >= until) {
            self.help_until = None;
        }
    }

    fn toggle_help(&mut self, now: Instant) {
        if self.help_is_open(now) {
            self.help_until = None;
        } else {
            self.help_until = Some(now + Duration::from_secs(HELP_SECONDS));
        }
    }

    fn last_run_is_open(&self, now: Instant) -> bool {
        self.last_run_until.is_some_and(|until| now < until)
    }

    fn expire_last_run(&mut self, now: Instant) {
        if self.last_run_until.is_some_and(|until| now >= until) {
            self.last_run_until = None;
        }
    }

    /// Drain completed background harness checks without blocking a draw.
    fn drain_checks(&mut self) {
        let mut outcome = None;
        if let Some(receiver) = &self.check_rx {
            match receiver.try_recv() {
                Ok(value) => outcome = Some(Some(value)),
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => outcome = Some(None),
            }
        }
        match outcome {
            Some(Some((id, results))) => {
                let passed = results.iter().filter(|check| check.ok).count();
                let total = results.len();
                self.check_results.insert(id.clone(), results);
                if self.check_running.as_deref() == Some(id.as_str()) {
                    self.check_running = None;
                }
                self.selection_notice = Some(format!(
                    "Checked {}: {} of {} checks passed.",
                    connect::connect_app(self.connect_app).title,
                    passed,
                    total
                ));
                self.check_rx = None;
            }
            Some(None) => {
                self.check_running = None;
                self.check_rx = None;
                self.selection_notice = Some("The check could not finish.".to_string());
            }
            None => {}
        }
    }

    fn start_check(&mut self) {
        let app = connect::connect_app(self.connect_app);
        let id = app.id.to_string();
        let info = self.connect.clone();
        let (sender, receiver) = mpsc::channel();
        self.check_rx = Some(receiver);
        self.check_running = Some(id.clone());
        self.selection_notice =
            Some("Checking: one prompt and one tool call. This can take a minute.".to_string());
        thread::spawn(move || {
            let results = connect::run_harness_checks(&id, &info);
            let _ = sender.send((id, results));
        });
    }

    fn connect_app_status(&self, app: &connect::ConnectApp) -> (String, bool) {
        if self.check_running.as_deref() == Some(app.id) {
            return ("Checking...".to_string(), true);
        }
        if let Some(results) = self
            .check_results
            .get(app.id)
            .filter(|results| !results.is_empty())
        {
            let passed = results.iter().filter(|check| check.ok).count();
            if passed == results.len() {
                return (format!("Passed ({passed}/{})", results.len()), true);
            }
            return (format!("Failed ({passed}/{})", results.len()), false);
        }
        ("Not checked".to_string(), false)
    }

    fn copy_selected_connect(&mut self) {
        let app = connect::connect_app(self.connect_app);
        let config = connect::harness_config(&self.connect, app);
        let mut text = Vec::new();
        for file in &config.files {
            text.push(format!("# {}\n{}", file.path, file.text.trim_end()));
        }
        for (key, value) in &config.env {
            text.push(format!("{key}={value}"));
        }
        let payload = text.join("\n\n");
        self.last_clipboard = Some(payload.clone());
        let sequence = connect::osc52_sequence(&payload);
        let copied = if self.clipboard_terminal {
            io::stdout()
                .write_all(sequence.as_bytes())
                .and_then(|_| io::stdout().flush())
                .is_ok()
        } else {
            true
        };
        self.selection_notice = Some(if copied {
            "Copied (if your terminal allows it).".to_string()
        } else {
            format!(
                "! Your terminal does not allow copying; use: bitinf connect {}",
                app.id
            )
        });
    }

    fn write_selected_connect(&mut self) {
        let app = connect::connect_app(self.connect_app);
        let config = connect::harness_config(&self.connect, app);
        if config.files.is_empty() {
            self.selection_notice = Some("! Nothing to write for this app.".to_string());
            return;
        }
        let mut outcomes = Vec::new();
        let mut messages = Vec::new();
        for file in &config.files {
            match connect::write_harness_file(file, &self.home_dir, true, true) {
                Ok(outcome) => {
                    let mut message = format!("{} {}", outcome.action, outcome.path.display());
                    if let Some(backup) = &outcome.backup {
                        message.push_str(&format!(" (backup {})", backup.display()));
                    }
                    messages.push(message);
                    outcomes.push(outcome);
                }
                Err(error) => messages.push(format!("could not write {}: {error}", file.path)),
            }
        }
        self.last_write = outcomes;
        self.selection_notice = Some(messages.join("; "));
    }

    fn toggle_freeze(&mut self) {
        self.frozen = !self.frozen;
        if !self.frozen {
            if let Some(snapshot) = self.poll.latest() {
                let status = snapshot.status.clone();
                let metrics = snapshot.metrics.clone();
                match self.apply_snapshot(&status, &metrics) {
                    Ok(()) => self.map_error = None,
                    Err(error) => self.map_error = Some(error),
                }
                self.sync_connection_state();
                self.sync_view_model_connect();
                if self.logs_follow {
                    self.logs_page = 0;
                }
                self.restore_selection();
            }
        }
    }

    fn open_browser(&mut self) {
        let url = self.overview_options.connection.clone();
        let opened = if self.browser_launcher {
            launch_browser(&url)
        } else {
            false
        };
        self.selection_notice = Some(if opened {
            format!("Opened {url} in your browser")
        } else {
            format!("Open {url} in a browser (none could be started here)")
        });
    }

    fn apply_display_options(&mut self, display: &DisplayOptions) {
        if let Some(theme) = display.theme {
            self.theme = theme;
        }
        self.glyph_choice = display.glyphs;
        let no_color = env::var_os("NO_COLOR").is_some();
        self.color = if no_color {
            false
        } else {
            !matches!(display.color, ColorChoice::Never)
        };
        self.overview_options.color = self.color && self.theme != ThemeChoice::Terminal;
        self.overview_options.glyphs = match display.glyphs {
            GlyphChoice::Ascii => bitinf_tui::overview::Glyphs::Ascii,
            GlyphChoice::Auto | GlyphChoice::Unicode | GlyphChoice::Braille => {
                bitinf_tui::overview::Glyphs::Unicode
            }
        };
    }

    fn restore_selection(&mut self) {
        let count = selectable_count(self);
        let Some(identity) = self.selected_identity.clone() else {
            self.selected = self.selected.min(count.saturating_sub(1));
            if self.detail && count == 0 {
                self.detail = false;
            }
            return;
        };
        match find_identity(self, &identity) {
            Some((index, identity)) => {
                self.selected = index;
                self.selected_identity = Some(identity);
            }
            None => {
                self.selected_identity = None;
                self.detail = false;
                self.detail_scroll = 0;
                self.selected = self.selected.min(count.saturating_sub(1));
                self.selection_notice = Some("No longer retained; select another row".to_string());
            }
        }
    }
}

/// Start the platform browser for the server root. The child is detached so
/// the full-screen UI never waits for a browser process.
fn launch_browser(url: &str) -> bool {
    if url.trim().is_empty() {
        return false;
    }
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = Command::new("open");
        command.arg(url);
        command
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut command = {
        let mut command = Command::new("xdg-open");
        command.arg(url);
        command
    };
    #[cfg(windows)]
    let mut command = {
        let mut command = Command::new("cmd");
        command.args(["/C", "start", "", url]);
        command
    };
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .is_ok()
}

/// Insert the `/v1/status` model fallback when `/metrics` has no engine model.
fn with_model_fallback(metrics: &Value, status: &Value) -> Value {
    let mut enriched = metrics.clone();
    let Some(model) = status_model(status) else {
        return enriched;
    };
    let missing = metrics
        .get("engine")
        .and_then(Value::as_object)
        .and_then(|engine| engine.get("model"))
        .and_then(Value::as_str)
        .is_none_or(str::is_empty);
    if missing {
        if let Some(root) = enriched.as_object_mut() {
            match root.get_mut("engine") {
                Some(Value::Object(engine)) => {
                    engine.insert("model".to_string(), Value::String(model));
                }
                _ => {
                    root.insert("engine".to_string(), json!({ "model": model }));
                }
            }
        }
    }
    enriched
}

/// Model name fallback from `/v1/status` (`model`, `engine.model`, or a string
/// `engine`). Only used when `/metrics` itself has no `engine.model`.
fn status_model(status: &Value) -> Option<String> {
    let root = status.as_object()?;
    let non_empty = |value: Option<&Value>| {
        value
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
    };
    non_empty(root.get("model"))
        .or_else(|| {
            root.get("engine")
                .and_then(Value::as_object)
                .and_then(|engine| non_empty(engine.get("model")))
        })
        .or_else(|| non_empty(root.get("engine")))
}

/// Poll in a background thread so key handling never waits on a request
/// deadline. A `refresh` command wakes the interval sleep immediately; the
/// thread exits when the UI drops the command or outcome channel.
fn spawn_poller(
    client: PollClient,
    interval: Duration,
) -> (mpsc::Sender<()>, mpsc::Receiver<PollOutcome>) {
    let (command_sender, command_receiver) = mpsc::channel();
    let (outcome_sender, outcome_receiver) = mpsc::channel();
    thread::spawn(move || loop {
        let outcome = client.poll();
        if outcome_sender.send(outcome).is_err() {
            break;
        }
        match command_receiver.recv_timeout(interval) {
            Ok(()) | Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    });
    (command_sender, outcome_receiver)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("bitinf-tui: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), String> {
    match parse_args(env::args().skip(1))? {
        ParsedArgs::Help => {
            println!("{USAGE}");
            Ok(())
        }
        ParsedArgs::Run(source) => run_source(source, &DisplayOptions::default()),
        ParsedArgs::RunWith { source, display } => run_source(source, &display),
    }
}

fn run_source(source: Source, display: &DisplayOptions) -> Result<(), String> {
    match source {
        Source::Url(endpoint) => {
            let mut app = App::connecting(endpoint);
            app.apply_display_options(display);
            let (refresh, receiver) =
                spawn_poller(PollClient::from_endpoint(endpoint), REFRESH_INTERVAL);
            run_interactive(&mut app, Some(&receiver), Some(&refresh))
                .map_err(|error| format!("terminal error: {error}"))
        }
        source => {
            let demo = matches!(source, Source::Demo);
            let metrics = load_metrics(&source)?;
            let mut app = App::from_metrics(&metrics, demo)?;
            app.apply_display_options(display);
            run_interactive(&mut app, None, None)
                .map_err(|error| format!("terminal error: {error}"))
        }
    }
}

fn parse_theme(value: &str) -> Result<ThemeChoice, String> {
    match value {
        "auto" | "terminal" => Ok(ThemeChoice::Terminal),
        "dark" => Ok(ThemeChoice::Dark),
        "light" => Ok(ThemeChoice::Light),
        _ => Err(format!(
            "invalid --theme `{value}` (expected auto, terminal, dark or light)"
        )),
    }
}

fn parse_color(value: &str) -> Result<ColorChoice, String> {
    match value {
        "auto" => Ok(ColorChoice::Auto),
        "always" => Ok(ColorChoice::Always),
        "never" => Ok(ColorChoice::Never),
        _ => Err(format!(
            "invalid --color `{value}` (expected auto, always or never)"
        )),
    }
}

fn parse_glyphs(value: &str) -> Result<GlyphChoice, String> {
    match value {
        "auto" => Ok(GlyphChoice::Auto),
        "unicode" => Ok(GlyphChoice::Unicode),
        "braille" => Ok(GlyphChoice::Braille),
        "ascii" => Ok(GlyphChoice::Ascii),
        _ => Err(format!(
            "invalid --glyphs `{value}` (expected auto, unicode, braille or ascii)"
        )),
    }
}

fn parse_args<I, S>(args: I) -> Result<ParsedArgs, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let args: Vec<String> = args
        .into_iter()
        .map(|argument| argument.as_ref().to_string())
        .collect();
    let mut source: Option<Source> = None;
    let mut display = DisplayOptions::default();
    let mut display_touched = false;
    let mut index = 0;
    while index < args.len() {
        let argument = args[index].as_str();
        match argument {
            "-h" | "--help" => return Ok(ParsedArgs::Help),
            "--demo" => set_source(&mut source, Source::Demo)?,
            "--metrics" => {
                let Some(path) = args.get(index + 1) else {
                    return Err(usage_error("--metrics needs a FILE"));
                };
                if path.starts_with("--") {
                    return Err(usage_error("--metrics needs a FILE"));
                }
                set_source(&mut source, Source::Metrics(PathBuf::from(path)))?;
                index += 1;
            }
            "--url" => {
                let Some(url) = args.get(index + 1) else {
                    return Err(usage_error("--url needs a URL"));
                };
                if url.starts_with("--") {
                    return Err(usage_error("--url needs a URL"));
                }
                let endpoint = PollEndpoint::parse(url)
                    .map_err(|error| usage_error(&format!("invalid --url: {error}")))?;
                set_source(&mut source, Source::Url(endpoint))?;
                index += 1;
            }
            "--theme" => {
                let Some(value) = args.get(index + 1) else {
                    return Err(usage_error("--theme needs auto, terminal, dark or light"));
                };
                display.theme = Some(parse_theme(value)?);
                display_touched = true;
                index += 1;
            }
            "--color" => {
                let Some(value) = args.get(index + 1) else {
                    return Err(usage_error("--color needs auto, always or never"));
                };
                display.color = parse_color(value)?;
                display_touched = true;
                index += 1;
            }
            "--glyphs" => {
                let Some(value) = args.get(index + 1) else {
                    return Err(usage_error(
                        "--glyphs needs auto, unicode, braille or ascii",
                    ));
                };
                display.glyphs = parse_glyphs(value)?;
                display_touched = true;
                index += 1;
            }
            _ => {
                if let Some(value) = argument.strip_prefix("--theme=") {
                    display.theme = Some(parse_theme(value)?);
                    display_touched = true;
                } else if let Some(value) = argument.strip_prefix("--color=") {
                    display.color = parse_color(value)?;
                    display_touched = true;
                } else if let Some(value) = argument.strip_prefix("--glyphs=") {
                    display.glyphs = parse_glyphs(value)?;
                    display_touched = true;
                } else if let Some(path) = argument.strip_prefix("--metrics=") {
                    if path.is_empty() {
                        return Err(usage_error("--metrics needs a FILE"));
                    }
                    set_source(&mut source, Source::Metrics(PathBuf::from(path)))?;
                } else if let Some(url) = argument.strip_prefix("--url=") {
                    if url.is_empty() {
                        return Err(usage_error("--url needs a URL"));
                    }
                    let endpoint = PollEndpoint::parse(url)
                        .map_err(|error| usage_error(&format!("invalid --url: {error}")))?;
                    set_source(&mut source, Source::Url(endpoint))?;
                } else {
                    return Err(usage_error(&format!("unknown argument `{argument}`")));
                }
            }
        }
        index += 1;
    }
    match source {
        Some(source) if display_touched => Ok(ParsedArgs::RunWith { source, display }),
        Some(source) => Ok(ParsedArgs::Run(source)),
        None => Err(usage_error(
            "expected --demo, --metrics <FILE> or --url <URL>",
        )),
    }
}

fn set_source(source: &mut Option<Source>, next: Source) -> Result<(), String> {
    if source.is_some() {
        return Err(usage_error(
            "choose only one of --demo, --metrics <FILE> and --url <URL>",
        ));
    }
    *source = Some(next);
    Ok(())
}

fn usage_error(message: &str) -> String {
    format!("{message}\n{USAGE}")
}

fn load_metrics(source: &Source) -> Result<Value, String> {
    match source {
        Source::Demo => parse_metrics(DEMO_METRICS, "--demo fixture"),
        Source::Metrics(path) => {
            let text = fs::read_to_string(path)
                .map_err(|error| format!("could not read {}: {error}", path.display()))?;
            parse_metrics(&text, &path.display().to_string())
        }
        Source::Url(_) => Err("--url streams live telemetry and has no fixture".to_string()),
    }
}

fn parse_metrics(text: &str, label: &str) -> Result<Value, String> {
    serde_json::from_str(text).map_err(|error| format!("invalid metrics JSON in {label}: {error}"))
}

fn run_interactive(
    app: &mut App,
    receiver: Option<&mpsc::Receiver<PollOutcome>>,
    refresh: Option<&mpsc::Sender<()>>,
) -> io::Result<()> {
    let mut terminal = ratatui::try_init()?;
    let result = event_loop(&mut terminal, app, receiver, refresh);
    let restored = ratatui::try_restore();
    result.and(restored)
}

fn event_loop(
    terminal: &mut ratatui::DefaultTerminal,
    app: &mut App,
    receiver: Option<&mpsc::Receiver<PollOutcome>>,
    refresh: Option<&mpsc::Sender<()>>,
) -> io::Result<()> {
    loop {
        if let Some(receiver) = receiver {
            while let Ok(outcome) = receiver.try_recv() {
                app.apply_poll_outcome(outcome);
            }
        }
        app.drain_checks();
        app.expire_help(Instant::now());
        app.expire_last_run(Instant::now());
        terminal.draw(|frame| render_app(frame, app))?;
        if receiver.is_some() || app.check_rx.is_some() {
            // Live mode wakes up often enough to show poll outcomes promptly
            // without blocking key events behind a network request.
            if event::poll(EVENT_TICK)? {
                loop {
                    match event::read()? {
                        Event::Key(key) => {
                            if handle_key(app, key) {
                                return Ok(());
                            }
                            if app.take_refresh_request() {
                                if let Some(refresh) = refresh {
                                    let _ = refresh.send(());
                                }
                            }
                        }
                        Event::Resize(_, _) => {}
                        _ => {}
                    }
                    if !event::poll(Duration::ZERO)? {
                        break;
                    }
                }
            }
        } else if let Event::Key(key) = event::read()? {
            if handle_key(app, key) {
                return Ok(());
            }
            let _ = app.take_refresh_request();
        }
    }
}

/// Apply one key event. Returns `true` when the application should quit.
fn handle_key(app: &mut App, key: KeyEvent) -> bool {
    if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
        return false;
    }
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    if ctrl && key.code == KeyCode::Char('c') {
        return true;
    }
    if alt {
        return false;
    }
    let shift = key.modifiers.contains(KeyModifiers::SHIFT);
    let plain = key.modifiers.is_empty() || key.modifiers == KeyModifiers::SHIFT;
    let unmodified = key.modifiers == KeyModifiers::NONE;

    // The filter editor owns printable keys (including q and `/`).
    if let Some(input) = app.filter_input.as_mut() {
        if ctrl {
            return false;
        }
        match key.code {
            KeyCode::Char(ch) if plain && !ch.is_control() => {
                if input.chars().count() < FILTER_MAX_CHARS {
                    input.push(ch);
                }
            }
            KeyCode::Backspace => {
                input.pop();
            }
            KeyCode::Enter => {
                let value = app.filter_input.take().unwrap_or_default();
                app.filter_text = value;
                reset_selection_after_filter(app);
            }
            KeyCode::Esc => {
                app.filter_input = None;
                app.filter_text.clear();
                reset_selection_after_filter(app);
            }
            _ => {}
        }
        return false;
    }

    // Help is a modal overlay: `?`, F1 and Esc close it; it also expires after
    // HELP_SECONDS. q still detaches.
    let now = Instant::now();
    app.expire_help(now);
    if app.help_is_open(now) {
        match key.code {
            KeyCode::Char('?') | KeyCode::F(1) | KeyCode::Esc => app.help_until = None,
            KeyCode::Char('q') if plain && !shift => return true,
            _ => {}
        }
        return false;
    }

    if plain && key.code == KeyCode::Char('q') {
        return true;
    }

    // Detail is a modal scrolling pane. Enter/Esc closes it.
    if app.detail {
        match key.code {
            KeyCode::Up => app.detail_scroll = app.detail_scroll.saturating_sub(1),
            KeyCode::Down => {
                app.detail_scroll = (app.detail_scroll + 1).min(app.detail_scroll_max);
            }
            KeyCode::PageUp => {
                app.detail_scroll = app.detail_scroll.saturating_sub(app.detail_page.max(1));
            }
            KeyCode::PageDown => {
                app.detail_scroll =
                    (app.detail_scroll + app.detail_page.max(1)).min(app.detail_scroll_max);
            }
            KeyCode::Home => app.detail_scroll = 0,
            KeyCode::End => app.detail_scroll = app.detail_scroll_max,
            KeyCode::Enter | KeyCode::Esc => {
                app.detail = false;
                app.detail_scroll = 0;
            }
            _ => {}
        }
        return false;
    }

    // Global toggles.
    if (key.code == KeyCode::Char('?') || key.code == KeyCode::F(1)) && plain {
        if app.last_run_is_open(now) {
            app.last_run_until = None;
        } else {
            app.toggle_help(now);
        }
        return false;
    }
    if plain && key.code == KeyCode::Char('t') && !shift {
        app.theme = app.theme.next();
        app.overview_options.color = app.color && app.theme != ThemeChoice::Terminal;
        return false;
    }
    if plain && key.code == KeyCode::Char('C') {
        app.color = !app.color;
        app.overview_options.color = app.color && app.theme != ThemeChoice::Terminal;
        return false;
    }
    if plain && key.code == KeyCode::Char('c') && !shift {
        if app.shell.view() == View::Connect {
            app.copy_selected_connect();
        } else {
            app.color = !app.color;
            app.overview_options.color = app.color && app.theme != ThemeChoice::Terminal;
        }
        return false;
    }
    if plain && key.code == KeyCode::Char('/') {
        app.filter_input = Some(app.filter_text.clone());
        return false;
    }
    if plain && key.code == KeyCode::Char('r') && !shift {
        if app.live {
            app.refresh_requested = true;
        } else {
            app.selection_notice = Some("Refresh is available in --url mode".to_string());
        }
        return false;
    }

    if plain && key.code == KeyCode::Char(' ') {
        app.toggle_freeze();
        return false;
    }
    if plain && key.code == KeyCode::Char('b') && !shift {
        app.open_browser();
        return false;
    }

    // Esc clears an applied filter before the shell's own Clear action.
    if plain && key.code == KeyCode::Esc && !app.filter_text.is_empty() {
        app.filter_text.clear();
        reset_selection_after_filter(app);
        return false;
    }

    // Shell navigation: number keys, Left/Right, and Esc (back from Connect).
    match app.shell.handle_key(key) {
        KeyOutcome::View(_) | KeyOutcome::Clear => reset_after_view_change(app),
        KeyOutcome::Ignored => {}
    }

    match app.shell.view() {
        View::Connect => {
            if unmodified || key.modifiers == KeyModifiers::SHIFT {
                match key.code {
                    KeyCode::Up => app.connect_app = app.connect_app.saturating_sub(1),
                    KeyCode::Down => {
                        app.connect_app = (app.connect_app + 1) % connect::connect_app_count();
                    }
                    KeyCode::PageUp => app.connect_app = app.connect_app.saturating_sub(3),
                    KeyCode::PageDown => {
                        app.connect_app =
                            (app.connect_app + 3).min(connect::connect_app_count() - 1);
                    }
                    KeyCode::Home => app.connect_app = 0,
                    KeyCode::End => app.connect_app = connect::connect_app_count() - 1,
                    KeyCode::Char('k') if unmodified => app.show_key = !app.show_key,
                    KeyCode::Char('w') if unmodified => app.write_selected_connect(),
                    KeyCode::Char('h') if unmodified => app.start_check(),
                    _ => {}
                }
            }
        }
        View::Serving if unmodified || key.modifiers == KeyModifiers::SHIFT => match key.code {
            KeyCode::Tab => switch_serving_pane(app, app.serving_pane.next()),
            KeyCode::BackTab => switch_serving_pane(app, app.serving_pane.previous()),
            KeyCode::Up => move_selection(app, -1),
            KeyCode::Down => move_selection(app, 1),
            KeyCode::PageUp => move_selection_by(app, -(app.list_page.max(1) as isize)),
            KeyCode::PageDown => move_selection_by(app, app.list_page.max(1) as isize),
            KeyCode::Home => select_edge(app, false),
            KeyCode::End => select_edge(app, true),
            KeyCode::Enter if selectable_count(app) > 0 => {
                app.detail = true;
                app.detail_scroll = 0;
            }
            _ => {}
        },
        View::Logs => {
            if unmodified || key.modifiers == KeyModifiers::SHIFT {
                match key.code {
                    KeyCode::Up => logs_select_move(app, -1),
                    KeyCode::Down => logs_select_move(app, 1),
                    KeyCode::PageUp => logs_move(app, true),
                    KeyCode::PageDown => logs_move(app, false),
                    KeyCode::Home => logs_oldest(app),
                    KeyCode::End => logs_latest(app),
                    KeyCode::Enter if selectable_count(app) > 0 => {
                        app.detail = true;
                        app.detail_scroll = 0;
                    }
                    KeyCode::Char('f') if unmodified => {
                        app.logs_follow = !app.logs_follow;
                        if app.logs_follow {
                            app.logs_page = 0;
                            let total = logs_filtered_count(app);
                            if total > 0 {
                                app.selected = total - 1;
                                remember_selection(app);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        View::Requests | View::Hardware if unmodified || key.modifiers == KeyModifiers::SHIFT => {
            match key.code {
                KeyCode::Up => move_selection(app, -1),
                KeyCode::Down => move_selection(app, 1),
                KeyCode::PageUp => move_selection_by(app, -(app.list_page.max(1) as isize)),
                KeyCode::PageDown => move_selection_by(app, app.list_page.max(1) as isize),
                KeyCode::Home => select_edge(app, false),
                KeyCode::End => select_edge(app, true),
                KeyCode::Enter if selectable_count(app) > 0 => {
                    app.detail = true;
                    app.detail_scroll = 0;
                }
                _ => {}
            }
        }
        _ => {}
    }
    false
}

fn reset_after_view_change(app: &mut App) {
    app.selected = 0;
    app.selected_identity = None;
    app.detail = false;
    app.detail_scroll = 0;
    app.help_until = None;
    app.selection_notice = None;
    app.show_key = false;
    app.filter_input = None;
    if app.shell.view() == View::Logs {
        let total = logs_filtered_count(app);
        if app.logs_follow && total > 0 {
            app.selected = total - 1;
            app.selected_identity = identity_for_index(app, app.selected);
        }
    }
}

fn reset_selection_after_filter(app: &mut App) {
    app.selected = 0;
    app.selected_identity = None;
    app.detail = false;
    app.detail_scroll = 0;
    app.selection_notice = None;
    if app.shell.view() == View::Logs {
        let total = logs_filtered_count(app);
        if total > 0 {
            let page_size = app.logs_page_size.max(1);
            if app.logs_follow {
                app.selected = total - 1;
                app.logs_page = 0;
            } else {
                app.selected = 0;
                app.logs_page = (total - 1) / page_size;
            }
            app.selected_identity = identity_for_index(app, app.selected);
        }
    }
}

fn switch_serving_pane(app: &mut App, pane: ServingPane) {
    app.serving_pane = pane;
    app.selected = 0;
    app.selected_identity = None;
    app.detail = false;
    app.detail_scroll = 0;
    app.selection_notice = None;
}

fn serving_payload(app: &App) -> Option<&ServingPayload> {
    match app.view_model.payload(View::Serving)? {
        ViewPayload::Serving(payload) => Some(payload),
        _ => None,
    }
}

fn serving_devices(app: &App) -> Option<&[DeviceRow]> {
    serving_payload(app).map(|payload| payload.devices.as_slice())
}

fn serving_slots(app: &App) -> Option<&[SlotRow]> {
    serving_payload(app).map(|payload| payload.slots.as_slice())
}

fn requests_payload(app: &App) -> Option<&RequestsPayload> {
    match app.view_model.payload(View::Requests)? {
        ViewPayload::Requests(payload) => Some(payload),
        _ => None,
    }
}

fn engine_payload(app: &App) -> Option<&EnginePayload> {
    match app.view_model.payload(View::Engine)? {
        ViewPayload::Engine(payload) => Some(payload),
        _ => None,
    }
}

fn hardware_payload(app: &App) -> Option<&HardwarePayload> {
    match app.view_model.payload(View::Hardware)? {
        ViewPayload::Hardware(payload) => Some(payload),
        _ => None,
    }
}

fn serving_live_requests(app: &App) -> Vec<&ActiveRequestRow> {
    match app.view_model.payload(View::Requests) {
        Some(ViewPayload::Requests(payload)) => payload.matching_active(&app.filter_text),
        _ => Vec::new(),
    }
}

fn request_lists(app: &App) -> Option<(Vec<&ActiveRequestRow>, Vec<&RecentRequestRow>)> {
    let ViewPayload::Requests(payload) = app.view_model.payload(View::Requests)? else {
        return None;
    };
    Some((
        payload.matching_active(&app.filter_text),
        payload.matching_recent(&app.filter_text),
    ))
}

fn hardware_devices(app: &App) -> Option<&[DeviceRow]> {
    match app.view_model.payload(View::Hardware)? {
        ViewPayload::Hardware(payload) => Some(payload.devices.as_slice()),
        _ => None,
    }
}

fn selectable_count(app: &App) -> usize {
    match app.shell.view() {
        View::Requests => request_lists(app)
            .map(|(active, recent)| active.len() + recent.len())
            .unwrap_or(0),
        View::Hardware => hardware_devices(app).map_or(0, <[DeviceRow]>::len),
        View::Serving => match app.serving_pane {
            ServingPane::Devices => serving_devices(app).map_or(0, <[DeviceRow]>::len),
            ServingPane::Requests => serving_live_requests(app).len(),
            ServingPane::Groups => serving_slots(app).map_or(0, <[SlotRow]>::len),
        },
        View::Logs => logs_filtered_count(app),
        _ => 0,
    }
}

fn identity_for_index(app: &App, index: usize) -> Option<String> {
    match app.shell.view() {
        View::Requests => {
            let (active, recent) = request_lists(app)?;
            if index < active.len() {
                active[index]
                    .id
                    .as_deref()
                    .filter(|id| !id.is_empty())
                    .map(|id| format!("live:{id}"))
            } else {
                recent
                    .get(index - active.len())
                    .and_then(|row| row.id.as_deref())
                    .filter(|id| !id.is_empty())
                    .map(|id| format!("recent:{id}"))
            }
        }
        View::Hardware => hardware_devices(app)?
            .get(index)
            .and_then(|device| device.index)
            .map(|index| format!("device:{index}")),
        View::Serving => match app.serving_pane {
            ServingPane::Devices => serving_devices(app)?
                .get(index)
                .and_then(|device| device.index)
                .map(|index| format!("serving-device:{index}")),
            ServingPane::Requests => serving_live_requests(app)
                .get(index)
                .and_then(|row| row.id.as_deref())
                .filter(|id| !id.is_empty())
                .map(|id| format!("live:{id}")),
            ServingPane::Groups => serving_slots(app)?
                .get(index)
                .and_then(|slot| slot.slot)
                .map(|slot| format!("slot:{slot}")),
        },
        View::Logs => {
            let ViewPayload::Logs(payload) = app.view_model.payload(View::Logs)? else {
                return None;
            };
            payload
                .matching_events(&app.filter_text)
                .get(index)
                .and_then(|event| event.seq)
                .map(|seq| format!("log:{seq}"))
        }
        _ => None,
    }
}

fn find_identity(app: &App, identity: &str) -> Option<(usize, String)> {
    for index in 0..selectable_count(app) {
        if identity_for_index(app, index).as_deref() == Some(identity) {
            return Some((index, identity.to_string()));
        }
    }
    // A live request may finish between polls; follow its id into recent rows.
    if app.shell.view() == View::Requests {
        let id = identity.split_once(':').map(|(_, id)| id)?;
        let (active, recent) = request_lists(app)?;
        if let Some(index) = active.iter().position(|row| row.id.as_deref() == Some(id)) {
            return Some((
                index,
                identity_for_index(app, index).unwrap_or_else(|| identity.to_string()),
            ));
        }
        if let Some(index) = recent.iter().position(|row| row.id.as_deref() == Some(id)) {
            let index = active.len() + index;
            return Some((
                index,
                identity_for_index(app, index).unwrap_or_else(|| identity.to_string()),
            ));
        }
    }
    None
}

fn remember_selection(app: &mut App) {
    app.selected_identity = identity_for_index(app, app.selected);
    app.selection_notice = None;
    app.detail_scroll = 0;
}

fn move_selection(app: &mut App, delta: isize) {
    let count = selectable_count(app);
    if count == 0 {
        app.selected = 0;
        return;
    }
    let next = (app.selected as isize + delta).clamp(0, count as isize - 1) as usize;
    app.selected = next;
    remember_selection(app);
}

fn move_selection_by(app: &mut App, delta: isize) {
    move_selection(app, delta);
}

fn select_edge(app: &mut App, last: bool) {
    let count = selectable_count(app);
    app.selected = if last { count.saturating_sub(1) } else { 0 };
    remember_selection(app);
}

fn logs_filtered_count(app: &App) -> usize {
    let Some(ViewPayload::Logs(payload)) = app.view_model.payload(View::Logs) else {
        return 0;
    };
    payload.matching_events(&app.filter_text).len()
}

fn logs_page_bounds(app: &App) -> (usize, usize, usize, usize, usize) {
    let total = logs_filtered_count(app);
    let page_size = app.logs_page_size.max(1);
    let max_page = if total == 0 {
        0
    } else {
        (total - 1) / page_size
    };
    let page = if app.logs_follow {
        0
    } else {
        app.logs_page.min(max_page)
    };
    let end = total.saturating_sub(page * page_size);
    let start = end.saturating_sub(page_size);
    (start, end, total, page_size, page)
}

fn logs_select_move(app: &mut App, delta: isize) {
    let total = logs_filtered_count(app);
    if total == 0 {
        app.selected = 0;
        app.selected_identity = None;
        return;
    }
    let current = app.selected.min(total - 1);
    let next = (current as isize + delta).clamp(0, total as isize - 1) as usize;
    let page_size = app.logs_page_size.max(1);
    app.selected = next;
    app.selected_identity = identity_for_index(app, next);
    app.logs_page = (total - 1 - next) / page_size;
    app.logs_follow = app.logs_page == 0 && next == total - 1;
    app.selection_notice = None;
    app.detail_scroll = 0;
}

fn logs_move(app: &mut App, older: bool) {
    let (_, _, total, page_size, mut page) = logs_page_bounds(app);
    if total == 0 {
        app.logs_page = 0;
        app.logs_follow = !older;
        app.selected = 0;
        app.selected_identity = None;
        return;
    }
    let max_page = (total - 1) / page_size;
    if older {
        page = (page + 1).min(max_page);
        app.logs_follow = false;
    } else if page > 0 {
        page -= 1;
        app.logs_follow = page == 0;
    } else {
        app.logs_follow = true;
    }
    app.logs_page = page;
    let end = total.saturating_sub(page * page_size);
    let start = end.saturating_sub(page_size);
    if app.selected < start || app.selected >= end || app.selected_identity.is_none() {
        app.selected = end.saturating_sub(1);
    }
    app.selected_identity = identity_for_index(app, app.selected);
    app.detail_scroll = 0;
}

fn logs_oldest(app: &mut App) {
    let (_, _, total, page_size, _) = logs_page_bounds(app);
    app.logs_page = if total == 0 {
        0
    } else {
        (total - 1) / page_size
    };
    app.logs_follow = false;
    app.selected = 0;
    app.selected_identity = identity_for_index(app, 0);
    app.selection_notice = None;
    app.detail_scroll = 0;
}

fn logs_latest(app: &mut App) {
    let (_, _, total, _, _) = logs_page_bounds(app);
    app.logs_page = 0;
    app.logs_follow = true;
    app.selected = total.saturating_sub(1);
    app.selected_identity = if total == 0 {
        None
    } else {
        identity_for_index(app, app.selected)
    };
    app.selection_notice = None;
    app.detail_scroll = 0;
}

fn square_panel(title: &str, content: &[String], width: usize) -> Vec<String> {
    if width < 4 {
        return Vec::new();
    }
    let inner = width - 2;
    let title_text = connect::fit_line(&format!(" {title} "), inner);
    let fill = inner.saturating_sub(title_text.chars().count());
    let mut lines = vec![format!("╭{title_text}{}╮", "─".repeat(fill))];
    for line in content {
        let fitted = connect::fit_line(line, inner);
        let pad = inner.saturating_sub(fitted.chars().count());
        lines.push(format!("│{fitted}{}│", " ".repeat(pad)));
    }
    lines.push(format!("╰{}╯", "─".repeat(inner)));
    lines
}

fn join_panels(left: &[String], right: &[String], gap: usize) -> Vec<String> {
    let left_width = left.first().map_or(0, |line| line.chars().count());
    let rows = left.len().max(right.len());
    (0..rows)
        .map(|index| {
            let left_line = left.get(index).map(String::as_str).unwrap_or("");
            let right_line = right.get(index).map(String::as_str).unwrap_or("");
            format!(
                "{left_line}{}{right_line}",
                " ".repeat(left_width.saturating_sub(left_line.chars().count()) + gap)
            )
        })
        .collect()
}

fn paired_panels(
    width: usize,
    left_title: &str,
    left_content: &[String],
    right_title: &str,
    right_content: &[String],
    ratios: (usize, usize),
    max_height: usize,
) -> Vec<String> {
    let gap = 2;
    let budget = width.saturating_sub(gap);
    let left_width = budget * ratios.0 / (ratios.0 + ratios.1);
    let right_width = budget.saturating_sub(left_width);
    let content_cap = max_height.saturating_sub(2).max(1);
    let mut left: Vec<String> = left_content.iter().take(content_cap).cloned().collect();
    let mut right: Vec<String> = right_content.iter().take(content_cap).cloned().collect();
    let rows = left.len().max(right.len());
    left.resize(rows, String::new());
    right.resize(rows, String::new());
    join_panels(
        &square_panel(left_title, &left, left_width),
        &square_panel(right_title, &right, right_width),
        gap,
    )
}

fn render_app(frame: &mut Frame<'_>, app: &mut App) {
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }
    let palette = app.palette();
    frame.buffer_mut().set_style(area, palette.base);
    let footer_height = if area.height >= 3 {
        2
    } else if area.height == 2 {
        1
    } else {
        0
    };
    let content_height = area.height - footer_height;
    if content_height > 0 {
        let content = Rect {
            x: area.x,
            y: area.y,
            width: area.width,
            height: content_height,
        };
        let base_list_page = usize::from(content_height).saturating_sub(8).max(1);
        let detail_count = if app.detail {
            detail_lines(app).len()
        } else {
            0
        };
        let inline_detail = app.detail
            && content.width >= 60
            && content.height >= 18
            && detail_count + 8 <= usize::from(content_height);
        app.list_page = if inline_detail {
            base_list_page.saturating_sub(detail_count + 1).max(1)
        } else {
            base_list_page
        };
        app.logs_page_size = usize::from(content_height).saturating_sub(8).max(1);
        render_view(frame, content, app, inline_detail);
        if app.detail && !inline_detail {
            render_detail_overlay(frame, content, app);
        }
    }
    if footer_height > 0 {
        let footer = Rect {
            x: area.x,
            y: area.y + content_height,
            width: area.width,
            height: footer_height,
        };
        render_footer(frame, footer, app);
    }
    if app.help_is_open(Instant::now()) {
        render_help_overlay(frame, area, app);
    }
}

fn digit_rows(character: char) -> [&'static str; 5] {
    match character {
        '0' => [" ███ ", "█   █", "█   █", "█   █", " ███ "],
        '1' => ["  █  ", " ██  ", "  █  ", "  █  ", " ███ "],
        '2' => [" ███ ", "█   █", "   █ ", "  █  ", "█████"],
        '3' => ["████ ", "    █", " ███ ", "    █", "████ "],
        '4' => ["█   █", "█   █", "█████", "    █", "    █"],
        '5' => ["█████", "█    ", "████ ", "    █", "████ "],
        '6' => [" ███ ", "█    ", "████ ", "█   █", " ███ "],
        '7' => ["█████", "    █", "   █ ", "  █  ", " █   "],
        '8' => [" ███ ", "█   █", " ███ ", "█   █", " ███ "],
        '9' => [" ███ ", "█   █", " ████", "    █", " ███ "],
        '.' => ["  ", "  ", "  ", "██", "██"],
        ',' => ["   ", "   ", "   ", " ██", " █ "],
        '-' => ["     ", "     ", "█████", "     ", "     "],
        _ => ["     ", "     ", "     ", "     ", "     "],
    }
}

fn big_rate_lines(value: Option<f64>, enabled: bool) -> Vec<String> {
    let label = monitor::format_number(value, "", 1);
    if !enabled || label.chars().count() > 9 {
        return vec![format!("{label} tok/s")];
    }
    (0..5)
        .map(|row| {
            label
                .chars()
                .map(|character| digit_rows(character)[row])
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

fn history_values(series: &std::collections::VecDeque<Option<f64>>) -> Vec<Option<f64>> {
    series.iter().copied().collect()
}

fn wide_gpu_content(app: &App, glyphs: monitor::Glyphs) -> Vec<String> {
    let devices = serving_payload(app)
        .map(|payload| payload.devices.as_slice())
        .or_else(|| hardware_devices(app))
        .unwrap_or(&[]);
    if devices.is_empty() {
        return vec!["Per-device sensors unavailable".to_string()];
    }
    let mut lines = Vec::new();
    for device in devices.iter().take(4) {
        let index = device.index;
        let history_util: Vec<Option<f64>> = index
            .and_then(|index| app.history.device_util.get(&index))
            .map(history_values)
            .unwrap_or_default();
        let history_vram: Vec<Option<f64>> = index
            .and_then(|index| app.history.device_vram.get(&index))
            .map(history_values)
            .unwrap_or_default();
        lines.push(format!(
            "GPU {}  {}  load {}  power {}  temp {}",
            index
                .map(|index| index.to_string())
                .unwrap_or_else(|| "--".to_string()),
            device.name.as_deref().unwrap_or("--"),
            num_or_none(device.util, "%", 0),
            num_or_none(device.power, "W", 0),
            num_or_none(device.temp, "C", 0),
        ));
        lines.push(format!(
            "   LOAD {}  VRAM {} {}/{}G  {}  {}",
            monitor::meter(device.util, Some(100.0), 14, glyphs),
            monitor::meter(device.mem_used_bytes, device.mem_total_bytes, 12, glyphs),
            monitor::format_gib(device.mem_used_bytes),
            monitor::format_gib(device.mem_total_bytes),
            sparkline_with(&history_util, app.spark_glyphs(), 8),
            sparkline_with(&history_vram, app.spark_glyphs(), 8),
        ));
    }
    if devices.len() > 4 {
        lines.push(format!(
            "+{} more devices · press 5 for all",
            devices.len() - 4
        ));
    }
    lines
}

fn wide_slot_content(app: &App, glyphs: monitor::Glyphs) -> Vec<String> {
    let Some(payload) = serving_payload(app) else {
        return vec!["Slot detail unavailable".to_string()];
    };
    let mut lines =
        vec!["SLOT  GROUP  STATE       REQUEST       HELD / CAP       TOK/S".to_string()];
    if payload.slots.is_empty() {
        lines.push("Complete slot map unavailable".to_string());
        return lines;
    }
    for (position, slot) in payload.slots.iter().enumerate() {
        let marker = if app.shell.view() == View::Serving
            && app.serving_pane == ServingPane::Groups
            && position == app.selected
        {
            '>'
        } else {
            ' '
        };
        lines.push(format!(
            "{marker} S{:<3} G{:<4} {:<10} {:<12} {} {}/{} {}/{}{}",
            slot.slot
                .map(|value| value.to_string())
                .unwrap_or_else(|| "-".to_string()),
            slot.group
                .map(|value| value.to_string())
                .unwrap_or_else(|| "-".to_string()),
            slot.state.as_deref().unwrap_or("--"),
            slot.request_id.as_deref().unwrap_or("--"),
            monitor::meter(slot.held_tokens, payload.context, 10, glyphs),
            tokens_or_none(slot.held_tokens),
            tokens_or_none(payload.context),
            tokens_or_none(slot.prompt_tokens),
            tokens_or_none(slot.generated),
            num_or_none(slot.tok_s, "", 1),
        ));
    }
    lines
}

fn wide_request_history_content(app: &App) -> Vec<String> {
    let mut rows: Vec<&RecentRequestRow> = app.history.request_history.iter().collect();
    if rows.is_empty() {
        if let Some(payload) = requests_payload(app) {
            rows = payload.recent.iter().collect();
        }
    }
    let mut lines = vec!["ID           FINISH      IN   CACHE   OUT    TOOK   FIRST".to_string()];
    if rows.is_empty() {
        lines.push("No completed request history retained".to_string());
        return lines;
    }
    for row in rows.into_iter().take(16) {
        lines.push(format!(
            "{:<12} {:<10} {:>5} {:>7} {:>6} {:>7} {:>7}",
            row.id.as_deref().unwrap_or("--"),
            row.finish
                .as_deref()
                .or(row.state.as_deref())
                .unwrap_or("--"),
            tokens_or_none(row.prompt_tokens),
            tokens_or_none(row.reused),
            tokens_or_none(row.output_tokens),
            num_or_none(row.duration_s, "s", 1),
            num_or_none(row.first_engine_token_s, "s", 2),
        ));
    }
    lines
}

fn wide_request_flow_content(app: &App, _glyphs: monitor::Glyphs) -> Vec<String> {
    let active = serving_live_requests(app);
    let mut lines = vec![
        "    ID           STATE      ROUTE    PROMPT        OUT   TOK/S   WAIT   FIRST".to_string(),
    ];
    if active.is_empty() {
        lines.push("No active requests".to_string());
        return lines;
    }
    let sampled = requests_payload(app).and_then(|payload| payload.sampled_at);
    for (position, row) in active.iter().enumerate().take(12) {
        let marker = if app.shell.view() == View::Serving
            && app.serving_pane == ServingPane::Requests
            && position == app.selected
        {
            '>'
        } else {
            ' '
        };
        let prompt = if row.state.as_deref() == Some("reading") {
            format!(
                "{}/{}",
                tokens_or_none(row.prompt_read),
                tokens_or_none(row.prompt_tokens)
            )
        } else {
            tokens_or_none(row.prompt_tokens)
        };
        lines.push(format!(
            "{marker} {:<12} {:<10} {:<7} {:<12} {:>5} {:>7} {:>6} {:>7}",
            row.id.as_deref().unwrap_or("--"),
            row.state.as_deref().unwrap_or("--"),
            request_route(row),
            prompt,
            tokens_or_none(row.generated),
            num_or_none(row.tok_s, "", 1),
            num_or_none(queue_wait(row, sampled), "s", 1),
            num_or_none(row.first_engine_token_s, "s", 2),
        ));
    }
    if active.len() > 12 {
        lines.push(format!(
            "+{} more · press 3 for the full list",
            active.len() - 12
        ));
    }
    lines
}

fn wide_phase_content(app: &App, glyphs: monitor::Glyphs) -> Vec<String> {
    let Some(payload) = serving_payload(app) else {
        return vec!["Slot phases unavailable".to_string()];
    };
    let total = payload.slots.len();
    let count = |state: &str| {
        payload
            .slots
            .iter()
            .filter(|slot| slot.state.as_deref() == Some(state))
            .count()
    };
    let reading = count("reading");
    let decoding = count("decoding");
    let idle = count("idle");
    let lines = vec![
        format!(
            "Slots {}/{} occupied · {} groups",
            num_or_none(payload.occupied_slots, "", 0),
            num_or_none(payload.slots_effective, "", 0),
            num_or_none(payload.groups, "", 0),
        ),
        format!(
            "Oldest wait {} · {} waiting · {} queued",
            num_or_none(payload.oldest_queue_s, "s", 1),
            num_or_none(payload.waiting, "", 0),
            num_or_none(payload.queued, "", 0),
        ),
        format!(
            "PREFILL {:<3} {}",
            if total == 0 {
                "--".to_string()
            } else {
                reading.to_string()
            },
            monitor::meter(
                (total > 0).then_some(reading as f64),
                (total > 0).then_some(total as f64),
                16,
                glyphs
            )
        ),
        format!(
            "DECODE  {:<3} {}",
            if total == 0 {
                "--".to_string()
            } else {
                decoding.to_string()
            },
            monitor::meter(
                (total > 0).then_some(decoding as f64),
                (total > 0).then_some(total as f64),
                16,
                glyphs
            )
        ),
        format!(
            "IDLE    {:<3} {}",
            if total == 0 {
                "--".to_string()
            } else {
                idle.to_string()
            },
            monitor::meter(
                (total > 0).then_some(idle as f64),
                (total > 0).then_some(total as f64),
                16,
                glyphs
            )
        ),
        "Groups are pipeline batch groups, not GPU assignments.".to_string(),
    ];
    lines
}

fn render_wide_overview_lines(app: &App, width: usize, height: usize) -> Vec<String> {
    let opts = app.view_options(width, height);
    let header = app
        .view_model
        .lines(View::Overview, &opts)
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Overview", shell::BRAND));
    let glyphs = opts.glyphs;
    let serving = serving_payload(app);
    let engine = engine_payload(app);
    let output_values = history_values(&app.history.output_rate);
    let prefill_values = history_values(&app.history.prefill_rate);
    let answer_values = history_values(&app.history.answer_rate);
    let batch_values = history_values(&app.history.batch_rows);
    let pre_admit_values = history_values(&app.history.pre_admit);

    let mut throughput = vec![format!(
        "{}   {} active   {} pre-admit",
        app.overview.model.as_deref().unwrap_or("--"),
        num_or_none(serving.and_then(|payload| payload.active), "", 0),
        num_or_none(serving.and_then(|payload| payload.queued), "", 0),
    )];
    let aggregate = serving.and_then(|payload| payload.aggregate_output_tok_s);
    throughput.extend(big_rate_lines(aggregate, app.big_digits_enabled()));
    throughput.extend([
        format!("ALL REQUESTS {}", num_or_none(aggregate, " tok/s", 1)),
        format!(
            "PROMPT {}   ANSWER {}",
            num_or_none(
                serving.and_then(|payload| payload.prefill_tok_s),
                " tok/s",
                1
            ),
            num_or_none(
                serving.and_then(|payload| payload.answer_tok_s),
                " tok/s",
                1
            ),
        ),
        rate_trend_line_with("Output trend", &output_values, app.spark_glyphs(), 8),
        format!(
            "Prefill  {}   Answer  {}",
            normalized_sparkline_with(&prefill_values, app.spark_glyphs(), 8),
            normalized_sparkline_with(&answer_values, app.spark_glyphs(), 8),
        ),
    ]);

    let gpu_content = wide_gpu_content(app, glyphs);
    let mut lines = vec![header];
    lines.extend(paired_panels(
        width,
        "THROUGHPUT",
        &throughput,
        &format!(
            "GPUS · {} reported",
            serving.map_or(0, |payload| payload.devices.len())
        ),
        &gpu_content,
        (3, 4),
        12,
    ));

    let mut batch = vec![
        format!(
            "Slots {}/{}   waiting {}   queued {}   groups {}",
            num_or_none(serving.and_then(|payload| payload.occupied_slots), "", 0),
            num_or_none(serving.and_then(|payload| payload.slots_effective), "", 0),
            num_or_none(serving.and_then(|payload| payload.waiting), "", 0),
            num_or_none(serving.and_then(|payload| payload.queued), "", 0),
            num_or_none(serving.and_then(|payload| payload.groups), "", 0),
        ),
        format!(
            "Rows/window {} processed / {} active   oldest wait {}",
            num_or_none(
                engine.and_then(|payload| payload.batch.effective_rows_window),
                "",
                1
            ),
            num_or_none(
                engine.and_then(|payload| payload.batch.active_rows_window),
                "",
                1
            ),
            num_or_none(serving.and_then(|payload| payload.oldest_queue_s), "s", 1),
        ),
    ];
    if let Some(engine) = engine {
        for replica in engine.batch.replica_batches.iter().take(2) {
            let series: Vec<Option<f64>> = replica
                .replica
                .and_then(|replica| app.history.replica_batch_rows.get(&replica))
                .map(history_values)
                .unwrap_or_default();
            batch.push(format!(
                "R{} rows/window {} processed / {} active   {}",
                num_or_none(replica.replica.map(|value| value as f64), "", 0),
                num_or_none(replica.effective_rows_window, "", 1),
                num_or_none(replica.active_rows_window, "", 1),
                work_trend_line_with(
                    &format!("R{} rows", replica.replica.unwrap_or(0)),
                    &series,
                    app.spark_glyphs(),
                    "/win",
                    1
                )
                .unwrap_or_else(|| "--".to_string()),
            ));
        }
    }
    if let Some(trend) =
        work_trend_line_with("Rows trend", &batch_values, app.spark_glyphs(), "/win", 1)
    {
        batch.push(trend);
    }
    if let Some(trend) = work_trend_line_with(
        "Pre-admit",
        &pre_admit_values,
        app.spark_glyphs(),
        " req",
        0,
    ) {
        batch.push(trend);
    }
    batch.push("Rows/window is an engine sample; queue is before admission.".to_string());
    lines.extend(square_panel("CONTEXT / BATCHING", &batch, width));

    let remaining = height.saturating_sub(lines.len()).max(6);
    let slots = wide_slot_content(app, glyphs);
    let history = wide_request_history_content(app);
    lines.extend(paired_panels(
        width,
        "PARALLEL SLOTS",
        &slots,
        "REQUEST HISTORY",
        &history,
        (3, 4),
        remaining,
    ));
    lines.truncate(height);
    lines
}

fn render_wide_serving_lines(app: &App, width: usize, height: usize) -> Vec<String> {
    let opts = app.view_options(width, height);
    let header = app
        .view_model
        .lines(View::Serving, &opts)
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Serving", shell::BRAND));
    let glyphs = opts.glyphs;
    let serving = serving_payload(app);
    let engine = engine_payload(app);
    let batch_values = history_values(&app.history.batch_rows);
    let pre_admit_values = history_values(&app.history.pre_admit);

    let pressure = vec![
        format!(
            "{} ACTIVE   {}/{} SLOTS   {} WAITING   {} QUEUED",
            num_or_none(serving.and_then(|payload| payload.active), "", 0),
            num_or_none(serving.and_then(|payload| payload.occupied_slots), "", 0),
            num_or_none(serving.and_then(|payload| payload.slots_effective), "", 0),
            num_or_none(serving.and_then(|payload| payload.waiting), "", 0),
            num_or_none(serving.and_then(|payload| payload.queued), "", 0),
        ),
        format!(
            "ALL OUTPUT {}   PROMPT {}   ANSWER {}",
            num_or_none(
                serving.and_then(|payload| payload.aggregate_output_tok_s),
                " tok/s",
                1
            ),
            num_or_none(
                serving.and_then(|payload| payload.prefill_tok_s),
                " tok/s",
                1
            ),
            num_or_none(
                serving.and_then(|payload| payload.answer_tok_s),
                " tok/s",
                1
            ),
        ),
        format!(
            "Model {}   Context {}   State {}",
            serving
                .and_then(|payload| payload.model.as_deref())
                .unwrap_or("--"),
            tokens_or_none(serving.and_then(|payload| payload.context)),
            serving
                .and_then(|payload| payload.state.as_deref())
                .unwrap_or("--"),
        ),
        rate_trend_line_with(
            "Output trend",
            &history_values(&app.history.output_rate),
            app.spark_glyphs(),
            8,
        ),
        format!(
            "Prefill  {}   Answer  {}",
            normalized_sparkline_with(
                &history_values(&app.history.prefill_rate),
                app.spark_glyphs(),
                8
            ),
            normalized_sparkline_with(
                &history_values(&app.history.answer_rate),
                app.spark_glyphs(),
                8
            ),
        ),
    ];

    let mut batching = vec![
        format!(
            "Rows/window {} processed / {} active",
            num_or_none(
                engine.and_then(|payload| payload.batch.effective_rows_window),
                "",
                1
            ),
            num_or_none(
                engine.and_then(|payload| payload.batch.active_rows_window),
                "",
                1
            ),
        ),
        format!(
            "Sample {} windows / {}   age {}",
            num_or_none(
                engine.and_then(|payload| payload.batch.sample_windows),
                "",
                0
            ),
            num_or_none(
                engine.and_then(|payload| payload.batch.sample_span_s),
                "s",
                1
            ),
            num_or_none(
                engine.and_then(|payload| payload.batch.sample_age_s),
                "s",
                1
            ),
        ),
    ];
    if let Some(engine) = engine {
        for replica in engine.batch.replica_batches.iter().take(2) {
            let series: Vec<Option<f64>> = replica
                .replica
                .and_then(|replica| app.history.replica_batch_rows.get(&replica))
                .map(history_values)
                .unwrap_or_default();
            batching.push(format!(
                "R{} rows/window {} / {}   {}",
                num_or_none(replica.replica.map(|value| value as f64), "", 0),
                num_or_none(replica.effective_rows_window, "", 1),
                num_or_none(replica.active_rows_window, "", 1),
                work_trend_line_with(
                    &format!("R{} rows", replica.replica.unwrap_or(0)),
                    &series,
                    app.spark_glyphs(),
                    "/win",
                    1
                )
                .unwrap_or_else(|| "--".to_string()),
            ));
        }
    }
    if let Some(trend) =
        work_trend_line_with("Rows trend", &batch_values, app.spark_glyphs(), "/win", 1)
    {
        batching.push(trend);
    }
    if let Some(trend) = work_trend_line_with(
        "Pre-admit",
        &pre_admit_values,
        app.spark_glyphs(),
        " req",
        0,
    ) {
        batching.push(trend);
    }
    batching.push("Replica sample windows are independent.".to_string());

    let mut lines = vec![header];
    lines.extend(paired_panels(
        width,
        "SERVING / REQUEST PRESSURE",
        &pressure,
        "BATCHING / ADMISSION",
        &batching,
        (1, 1),
        8,
    ));
    let flow = wide_request_flow_content(app, glyphs);
    let phases = wide_phase_content(app, glyphs);
    lines.extend(paired_panels(
        width,
        &format!(
            "REQUEST FLOW · {} visible",
            serving_live_requests(app).len()
        ),
        &flow,
        "QUEUE / SLOT PHASES",
        &phases,
        (4, 3),
        7,
    ));
    let remaining = height.saturating_sub(lines.len()).max(6);
    let slots = wide_slot_content(app, glyphs);
    let gpus = wide_gpu_content(app, glyphs);
    lines.extend(paired_panels(
        width,
        "ENGINE SLOTS / CONTEXT",
        &slots,
        "GPU FLEET / POWER",
        &gpus,
        (4, 3),
        remaining,
    ));
    lines.truncate(height);
    lines
}

fn wide_request_rows(app: &App, kind: &str, width: usize) -> Vec<String> {
    let (active, recent) = request_lists(app).unwrap_or_default();
    let mut lines = vec![if kind == "live" {
        "    ID           STATE      ROUTE    PROMPT        OUT   TOK/S   WAIT   FIRST".to_string()
    } else {
        "    ID           FINISH      IN   CACHE   OUT    TOOK   FIRST".to_string()
    }];
    let sampled = requests_payload(app).and_then(|payload| payload.sampled_at);
    if kind == "live" {
        if active.is_empty() {
            lines.push("No live requests match the filter".to_string());
        }
        for (index, row) in active.iter().enumerate().take(64) {
            let marker = if index == app.selected { '>' } else { ' ' };
            let prompt = if row.state.as_deref() == Some("reading") {
                format!(
                    "{}/{}",
                    tokens_or_none(row.prompt_read),
                    tokens_or_none(row.prompt_tokens)
                )
            } else {
                tokens_or_none(row.prompt_tokens)
            };
            lines.push(connect::fit_line(
                &format!(
                    "{marker} {:<12} {:<10} {:<7} {:<11} {:>5} {:>7} {:>6} {:>7}",
                    row.id.as_deref().unwrap_or("--"),
                    row.state.as_deref().unwrap_or("--"),
                    request_route(row),
                    prompt,
                    tokens_or_none(row.generated),
                    num_or_none(row.tok_s, "", 1),
                    num_or_none(queue_wait(row, sampled), "s", 1),
                    num_or_none(row.first_engine_token_s, "s", 2),
                ),
                width,
            ));
        }
        if active.len() > 64 {
            lines.push(format!("+{} more live requests", active.len() - 64));
        }
    } else {
        if recent.is_empty() {
            lines.push("No completed request summaries retained".to_string());
        }
        for (index, row) in recent.iter().enumerate().take(64) {
            let global = active.len() + index;
            let marker = if global == app.selected { '>' } else { ' ' };
            lines.push(connect::fit_line(
                &format!(
                    "{marker} {:<12} {:<10} {:>5} {:>6} {:>6} {:>7} {:>7}",
                    row.id.as_deref().unwrap_or("--"),
                    row.finish
                        .as_deref()
                        .or(row.state.as_deref())
                        .unwrap_or("--"),
                    tokens_or_none(row.prompt_tokens),
                    tokens_or_none(row.reused),
                    tokens_or_none(row.output_tokens),
                    num_or_none(row.duration_s, "s", 1),
                    num_or_none(row.first_engine_token_s, "s", 2),
                ),
                width,
            ));
        }
        if recent.len() > 64 {
            lines.push(format!("+{} more recent requests", recent.len() - 64));
        }
    }
    lines
}

fn wide_requests_selected_lines(app: &App) -> Vec<String> {
    let (active, recent) = request_lists(app).unwrap_or_default();
    let selected = app.selected;
    let (kind, id, summary) = if selected < active.len() {
        let row = active[selected];
        (
            "LIVE",
            row.id.as_deref().unwrap_or("--").to_string(),
            vec![
                format!(
                    "{}  ·  {}",
                    row.state.as_deref().unwrap_or("--"),
                    request_route(row)
                ),
                format!(
                    "{} prompt tokens  ·  {} output",
                    tokens_or_none(row.prompt_tokens),
                    tokens_or_none(row.generated)
                ),
                format!(
                    "wait {}",
                    num_or_none(
                        queue_wait(
                            row,
                            requests_payload(app).and_then(|payload| payload.sampled_at)
                        ),
                        "s",
                        1
                    )
                ),
            ],
        )
    } else if let Some(row) = recent.get(selected.saturating_sub(active.len())) {
        (
            "RECENT",
            row.id.as_deref().unwrap_or("--").to_string(),
            vec![
                format!(
                    "{}  ·  {}",
                    row.finish
                        .as_deref()
                        .or(row.state.as_deref())
                        .unwrap_or("--"),
                    num_or_none(row.duration_s, "s", 2)
                ),
                format!(
                    "{} output tokens  ·  {} cached",
                    tokens_or_none(row.output_tokens),
                    tokens_or_none(row.reused)
                ),
                format!(
                    "First engine token {}",
                    num_or_none(row.first_engine_token_s, "s", 2)
                ),
            ],
        )
    } else {
        return vec!["Select a request to inspect its redacted telemetry".to_string()];
    };
    let mut lines = vec![format!("{id}  ·  {kind}")];
    if app.detail {
        lines.extend(detail_lines(app));
    } else {
        lines.extend(summary);
        lines.push("Read only. Request text is never collected.".to_string());
        lines.push("Enter expands the selected row".to_string());
    }
    lines
}

fn render_wide_requests_lines(app: &App, width: usize, height: usize) -> Vec<String> {
    let opts = app.view_options(width, height);
    let header = app
        .view_model
        .lines(View::Requests, &opts)
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Requests", shell::BRAND));
    let serving = serving_payload(app);
    let payload = requests_payload(app);
    let (active, recent) = request_lists(app).unwrap_or_default();
    let top_left = vec![
        format!(
            "{} LIVE   {} RECENT   {} PRE-ADMIT   {} ENGINE WAIT",
            active.len(),
            recent.len(),
            num_or_none(serving.and_then(|value| value.queued), "", 0),
            num_or_none(serving.and_then(|value| value.waiting), "", 0),
        ),
        format!(
            "ALL OUTPUT {}   ANSWER {}",
            num_or_none(
                payload.and_then(|value| value.aggregate_output_tok_s),
                " tok/s",
                1
            ),
            num_or_none(payload.and_then(|value| value.answer_tok_s), " tok/s", 1),
        ),
        "IDs and counts only · no prompt or tool text".to_string(),
    ];
    let top_right = vec![
        format!(
            "Occupied {}/{} slots    Context {} / slot",
            num_or_none(serving.and_then(|value| value.occupied_slots), "", 0),
            num_or_none(serving.and_then(|value| value.slots_effective), "", 0),
            tokens_or_none(serving.and_then(|value| value.context)),
        ),
        format!(
            "Oldest queue {}   Last first engine {}",
            num_or_none(serving.and_then(|value| value.oldest_queue_s), "s", 1),
            num_or_none(
                recent.first().and_then(|row| row.first_engine_token_s),
                "s",
                2
            ),
        ),
        "Up/Down selects · Enter opens detail · / filters".to_string(),
    ];
    let mut lines = vec![header];
    lines.extend(paired_panels(
        width,
        "REQUESTS / CONCURRENCY",
        &top_left,
        "LATENCY / CONTEXT",
        &top_right,
        (1, 1),
        6,
    ));
    let live_lines = wide_request_rows(app, "live", width.saturating_sub(4));
    let mid_content: Vec<String> = live_lines.into_iter().take(8).collect();
    lines.extend(square_panel(
        &format!("IN FLIGHT · {}", active.len()),
        &mid_content,
        width,
    ));
    let remaining = height.saturating_sub(lines.len()).max(6);
    let recent_lines = wide_request_rows(app, "recent", width / 2);
    let selected = wide_requests_selected_lines(app);
    lines.extend(paired_panels(
        width,
        &format!("RECENTLY FINISHED · {}", recent.len()),
        &recent_lines,
        "SELECTED REQUEST",
        &selected,
        (1, 1),
        remaining,
    ));
    lines.truncate(height);
    lines
}

fn wide_stage_lines(app: &App, glyphs: monitor::Glyphs) -> Vec<String> {
    let Some(engine) = engine_payload(app) else {
        return vec!["Stage/layer mapping unavailable".to_string()];
    };
    let mut lines = Vec::new();
    if !engine.replica_stages.is_empty() {
        for replica in engine.replica_stages.iter().take(4) {
            lines.push(format!(
                "R{}  stage host span · {} window",
                replica
                    .replica
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "--".to_string()),
                num_or_none(engine.stage_sample_span_s, "s", 1),
            ));
            for stage in replica.stages.iter().take(8) {
                let value = engine
                    .stage_in_flight
                    .iter()
                    .find(|row| row.stage == stage.stage.map(|value| value as u32))
                    .and_then(|row| row.percent);
                lines.push(format!(
                    "  S{:<2} GPU {:<2} L{}-{} {} {}",
                    num_or_none(stage.stage, "", 0),
                    num_or_none(stage.device_index, "", 0),
                    num_or_none(stage.layer_start, "", 0),
                    num_or_none(stage.layer_end, "", 0),
                    monitor::meter(value, Some(100.0), 16, glyphs),
                    num_or_none(value, "%", 0),
                ));
            }
        }
    } else if !engine.stages.is_empty() {
        for stage in engine.stages.iter().take(16) {
            let value = engine
                .stage_in_flight
                .iter()
                .find(|row| row.stage == stage.stage.map(|value| value as u32))
                .and_then(|row| row.percent);
            lines.push(format!(
                "S{:<2} GPU {:<2} LAYERS {}-{} {} {}",
                num_or_none(stage.stage, "", 0),
                num_or_none(stage.device_index, "", 0),
                num_or_none(stage.layer_start, "", 0),
                num_or_none(stage.layer_end, "", 0),
                monitor::meter(value, Some(100.0), 18, glyphs),
                num_or_none(value, "%", 0),
            ));
        }
    } else {
        lines.push("Stage/layer mapping unavailable".to_string());
    }
    lines.push("Host poll delay is included; this is not kernel occupancy.".to_string());
    lines
}

fn render_wide_engine_lines(app: &App, width: usize, height: usize) -> Vec<String> {
    let opts = app.view_options(width, height);
    let header = app
        .view_model
        .lines(View::Engine, &opts)
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Engine", shell::BRAND));
    let glyphs = opts.glyphs;
    let Some(engine) = engine_payload(app) else {
        return vec![header, "Engine payload unavailable".to_string()];
    };
    let top_left = vec![
        format!(
            "{}   {} SELECTED GPUS",
            engine.topology_mode.as_deref().unwrap_or("--"),
            num_or_none(Some(engine.selected_devices.len() as f64), "", 0),
        ),
        format!(
            "{} / {} SLOTS   {} BATCH GROUPS   {} CONTEXT",
            num_or_none(engine.occupied_slots, "", 0),
            num_or_none(engine.slots_effective, "", 0),
            num_or_none(engine.groups, "", 0),
            tokens_or_none(engine.context),
        ),
        "Layer mapping is from the engine start log when available.".to_string(),
    ];
    let top_right = vec![
        format!(
            "ANSWER {}   PROMPT {}",
            num_or_none(engine.answer_tok_s, " tok/s", 1),
            num_or_none(engine.prefill_tok_s, " tok/s", 1),
        ),
        format!(
            "ROWS/WIN {} processed / {} active",
            num_or_none(engine.batch.effective_rows_window, "", 1),
            num_or_none(engine.batch.active_rows_window, "", 1),
        ),
        format!(
            "Recent rows {}",
            normalized_sparkline_with(
                &history_values(&app.history.batch_rows),
                app.spark_glyphs(),
                8
            )
        ),
        "Host in-flight span is not GPU kernel utilization.".to_string(),
    ];
    let mut lines = vec![header];
    lines.extend(paired_panels(
        width,
        "ENGINE / TOPOLOGY",
        &top_left,
        "ENGINE / PERFORMANCE",
        &top_right,
        (1, 1),
        6,
    ));
    let stages = wide_stage_lines(app, glyphs);
    let mut batch = vec![
        format!(
            "Engine rows/window  {} processed  {} active",
            num_or_none(engine.batch.effective_rows_window, "", 1),
            num_or_none(engine.batch.active_rows_window, "", 1),
        ),
        format!(
            "Trend {}",
            normalized_sparkline_with(
                &history_values(&app.history.batch_rows),
                app.spark_glyphs(),
                8
            )
        ),
        format!(
            "Sample {} windows / {}   age {}",
            num_or_none(engine.batch.sample_windows, "", 0),
            num_or_none(engine.batch.sample_span_s, "s", 1),
            num_or_none(engine.batch.sample_age_s, "s", 1),
        ),
    ];
    for replica in engine.batch.replica_batches.iter().take(6) {
        batch.push(format!(
            "R{}  {} processed / {} active    age {}",
            num_or_none(replica.replica.map(|value| value as f64), "", 0),
            num_or_none(replica.effective_rows_window, "", 1),
            num_or_none(replica.active_rows_window, "", 1),
            num_or_none(replica.sample_age_s, "s", 1),
        ));
    }
    batch.push(format!(
        "{} engine waiting  ·  {} before admission",
        num_or_none(engine.waiting, "", 0),
        num_or_none(engine.queued, "", 0),
    ));
    batch.push("Rows/window counts engine batch work, not requests.".to_string());
    lines.extend(paired_panels(
        width,
        "STAGES / HOST SPAN",
        &stages,
        "BATCH WINDOW",
        &batch,
        (1, 1),
        11,
    ));
    let mut contexts =
        vec!["SLOT   STATE      HELD / CAPACITY                  REQUEST".to_string()];
    if engine.slots.is_empty() {
        contexts.push("Complete slot map unavailable".to_string());
    } else {
        for slot in engine.slots.iter().take(12) {
            contexts.push(format!(
                "S{:<4} {:<10} {} {:>6}/{:<7} {}",
                slot.slot
                    .map(|value| value.to_string())
                    .unwrap_or_else(|| "-".to_string()),
                slot.state.as_deref().unwrap_or("--"),
                monitor::meter(slot.held_tokens, engine.context, 14, glyphs),
                tokens_or_none(slot.held_tokens),
                tokens_or_none(engine.context),
                slot.request_id.as_deref().unwrap_or("--"),
            ));
        }
    }
    let notes = vec![
        "MEASUREMENT SOURCES".to_string(),
        "Layer ranges    engine start log".to_string(),
        "Stage in-flight host scheduling sample".to_string(),
        "GPU load        device sensor; see Hardware".to_string(),
        "Batch rows      engine window; may be unavailable".to_string(),
        "Context         held tokens in active slot".to_string(),
        String::new(),
        "Pipeline groups are concurrency partitions.".to_string(),
        "They do not identify GPU assignments.".to_string(),
    ];
    let remaining = height.saturating_sub(lines.len()).max(6);
    lines.extend(paired_panels(
        width,
        "SLOT CONTEXTS",
        &contexts,
        "READING THE NUMBERS",
        &notes,
        (4, 3),
        remaining,
    ));
    lines.truncate(height);
    lines
}

fn wide_device_card_lines(
    app: &App,
    device: &DeviceRow,
    selected: bool,
    glyphs: monitor::Glyphs,
) -> Vec<String> {
    let marker = if selected { '>' } else { ' ' };
    let index = device.index;
    let util_history: Vec<Option<f64>> = index
        .and_then(|index| app.history.device_util.get(&index))
        .map(history_values)
        .unwrap_or_default();
    let vram_history: Vec<Option<f64>> = index
        .and_then(|index| app.history.device_vram.get(&index))
        .map(history_values)
        .unwrap_or_default();
    vec![
        format!(
            "{marker} GPU {}  {}  load {}  temp {}  power {} of {}",
            index
                .map(|value| value.to_string())
                .unwrap_or_else(|| "--".to_string()),
            device.name.as_deref().unwrap_or("--"),
            num_or_none(device.util, "%", 0),
            num_or_none(device.temp, "C", 0),
            num_or_none(device.power, "W", 0),
            num_or_none(device.power_limit, "W", 0),
        ),
        format!(
            "  LOAD {}  VRAM {}  {}/{}G",
            monitor::meter(device.util, Some(100.0), 14, glyphs),
            monitor::meter(device.mem_used_bytes, device.mem_total_bytes, 12, glyphs),
            monitor::format_gib(device.mem_used_bytes),
            monitor::format_gib(device.mem_total_bytes),
        ),
        format!(
            "  RECENT {}  VRAM {}",
            sparkline_with(&util_history, app.spark_glyphs(), 17),
            sparkline_with(&vram_history, app.spark_glyphs(), 15),
        ),
        String::new(),
    ]
}

fn render_wide_hardware_lines(app: &App, width: usize, height: usize) -> Vec<String> {
    let opts = app.view_options(width, height);
    let header = app
        .view_model
        .lines(View::Hardware, &opts)
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Hardware", shell::BRAND));
    let glyphs = opts.glyphs;
    let Some(payload) = hardware_payload(app) else {
        return vec![header, "Hardware payload unavailable".to_string()];
    };
    let devices = &payload.devices;
    let total_power = devices
        .iter()
        .filter_map(|device| device.power.filter(|value| value.is_finite()))
        .reduce(|left, right| left + right);
    let top_left = vec![
        format!(
            "{} GPU DEVICES     {} TOTAL BOARD POWER",
            devices.len(),
            num_or_none(total_power, " W", 0),
        ),
        format!(
            "{}   selected {}",
            payload.topology_mode.as_deref().unwrap_or("--"),
            payload.selected_devices.len(),
        ),
        if payload.gpu_name.is_some() || payload.gpu_count.is_some() {
            format!(
                "GPU model {}   count {}",
                payload.gpu_name.as_deref().unwrap_or("--"),
                num_or_none(payload.gpu_count, "", 0),
            )
        } else {
            "Per-card values come from device sensors.".to_string()
        },
    ];
    let first_gpu_history: Vec<Option<f64>> = devices
        .first()
        .and_then(|device| device.index)
        .and_then(|index| app.history.device_util.get(&index))
        .map(history_values)
        .unwrap_or_default();
    let top_right = vec![
        format!(
            "HOST RAM {}/{} GiB  {}",
            monitor::format_gib(payload.ram_used_bytes),
            monitor::format_gib(payload.ram_total_bytes),
            monitor::meter(payload.ram_used_bytes, payload.ram_total_bytes, 20, glyphs),
        ),
        format!(
            "CPU {}   cores {}   threads {}   sockets {}   NUMA {}",
            num_or_none(payload.cpu_load_pct, "%", 0),
            num_or_none(payload.cpu_cores, "", 0),
            num_or_none(payload.cpu_threads, "", 0),
            num_or_none(payload.cpu_sockets, "", 0),
            num_or_none(payload.numa_nodes, "", 0),
        ),
        format!(
            "GPU load history  {}",
            normalized_sparkline_with(&first_gpu_history, app.spark_glyphs(), 8)
        ),
        "Up/Down select GPU · Enter placement details".to_string(),
    ];
    let mut lines = vec![header];
    lines.extend(paired_panels(
        width,
        "HARDWARE / GPU FLEET",
        &top_left,
        "HOST MEMORY / NAVIGATION",
        &top_right,
        (1, 1),
        6,
    ));
    let selected = app.selected.min(devices.len().saturating_sub(1));
    let page = ((selected / 4) * 4).min(devices.len().saturating_sub(4));
    let shown_end = (page + 4).min(devices.len());
    let mut columns: [Vec<String>; 2] = [Vec::new(), Vec::new()];
    for (offset, device) in devices[page..shown_end].iter().enumerate() {
        columns[offset / 2].extend(wide_device_card_lines(
            app,
            device,
            page + offset == selected,
            glyphs,
        ));
    }
    if devices.is_empty() {
        columns[0].push("Per-device sensor readings unavailable".to_string());
    }
    let page_note = if devices.is_empty() {
        "No selected cards reported".to_string()
    } else {
        format!(
            "Showing GPU {}-{} of {}",
            page + 1,
            shown_end,
            devices.len()
        )
    };
    columns[0].push(page_note.clone());
    columns[1].push(page_note);
    lines.extend(paired_panels(
        width,
        "GPU CARDS / A",
        &columns[0],
        "GPU CARDS / B",
        &columns[1],
        (1, 1),
        11,
    ));
    let mut trends = vec!["GPU     UTILIZATION TREND           VRAM TREND".to_string()];
    for device in devices.iter().take(16) {
        let index = device.index;
        let util_history: Vec<Option<f64>> = index
            .and_then(|index| app.history.device_util.get(&index))
            .map(history_values)
            .unwrap_or_default();
        let vram_history: Vec<Option<f64>> = index
            .and_then(|index| app.history.device_vram.get(&index))
            .map(history_values)
            .unwrap_or_default();
        trends.push(format!(
            "GPU {:<3} {:<23} {}",
            num_or_none(index.map(f64::from), "", 0),
            sparkline_with(&util_history, app.spark_glyphs(), 22),
            sparkline_with(&vram_history, app.spark_glyphs(), 18),
        ));
    }
    if devices.is_empty() {
        trends.push("History unavailable".to_string());
    }
    trends.push("Gaps in the sparkline mark missing samples.".to_string());
    let mut focus = if devices.is_empty() {
        vec!["Select a GPU when sensors become available".to_string()]
    } else {
        let detail = detail_lines(app);
        if app.detail {
            detail
        } else {
            detail.into_iter().skip(1).take(3).collect()
        }
    };
    focus.push(String::new());
    focus.push(format!(
        "HOST RAM   {}/{} GiB",
        monitor::format_gib(payload.ram_used_bytes),
        monitor::format_gib(payload.ram_total_bytes),
    ));
    focus.push(monitor::meter(
        payload.ram_used_bytes,
        payload.ram_total_bytes,
        24,
        glyphs,
    ));
    focus.push("Placement follows the resolved engine log when reported.".to_string());
    if !app.detail {
        focus.push("Enter expands selection; Tab changes Serving pane.".to_string());
    }
    let remaining = height.saturating_sub(lines.len()).max(6);
    lines.extend(paired_panels(
        width,
        "SENSOR HISTORY",
        &trends,
        "SELECTED DEVICE",
        &focus,
        (1, 1),
        remaining,
    ));
    lines.truncate(height);
    lines
}

fn render_wide_logs_lines(app: &App, width: usize, height: usize) -> Vec<String> {
    let opts = app.view_options(width, height);
    let header = app
        .view_model
        .lines(View::Logs, &opts)
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Logs", shell::BRAND));
    let Some(ViewPayload::Logs(payload)) = app.view_model.payload(View::Logs) else {
        return vec![header, "Logs payload unavailable".to_string()];
    };
    let filtered = payload.matching_events(&app.filter_text);
    let top_left = vec![
        format!(
            "{} VISIBLE EVENTS    LAST SEQ {}",
            filtered.len(),
            payload
                .last_seq
                .map(|value| value.to_string())
                .unwrap_or_else(|| "--".to_string()),
        ),
        "Recent request activity · redacted IDs and lifecycle".to_string(),
        "This is a recent telemetry ring, not durable server logs.".to_string(),
    ];
    let top_right = vec![
        format!(
            "CONTINUITY  {}",
            payload.continuity.as_deref().unwrap_or("No gap reported")
        ),
        format!(
            "Server source {}",
            payload.source.as_deref().unwrap_or("--")
        ),
        "/ filters by request ID, event, or outcome".to_string(),
    ];
    let mut lines = vec![header];
    lines.extend(paired_panels(
        width,
        "LOGS / REQUEST ACTIVITY",
        &top_left,
        "CONTINUITY / SOURCE",
        &top_right,
        (1, 1),
        6,
    ));
    let mid_h = 11usize
        .min(height.saturating_sub(1 + 6 + 6).max(6) + 6)
        .min(11);
    let low_h = height.saturating_sub(lines.len() + mid_h).max(6);
    let timeline_rows = mid_h.saturating_sub(3);
    let (start, end, total, _, _) = logs_page_bounds(app);
    let mut timeline = vec!["SEQ     TIME      REQUEST ID        EVENT / OUTCOME".to_string()];
    if !payload.available {
        timeline.push("Request activity unavailable on this server".to_string());
    } else if total == 0 {
        timeline.push(if app.filter_text.is_empty() {
            "No transitions retained".to_string()
        } else {
            "No events match the filter".to_string()
        });
    } else {
        for (position, event) in filtered
            .iter()
            .enumerate()
            .skip(start)
            .take(end.saturating_sub(start).min(timeline_rows))
        {
            let marker = if position == app.selected { '>' } else { ' ' };
            let outcome = event
                .outcome
                .as_deref()
                .filter(|outcome| !outcome.is_empty())
                .map(|outcome| format!(" ({outcome})"))
                .unwrap_or_default();
            timeline.push(connect::fit_line(
                &format!(
                    "{marker} #{:<5} {}  {:<12}  {}{}",
                    event
                        .seq
                        .map(|value| value.to_string())
                        .unwrap_or_else(|| "-".to_string()),
                    monitor::format_time_hms(event.at),
                    event.request_id.as_deref().unwrap_or("--"),
                    event.event.as_deref().unwrap_or("--"),
                    outcome,
                ),
                width.saturating_sub(4),
            ));
        }
        if total > timeline_rows {
            timeline.push(format!(
                "Showing {} of {} filtered events",
                timeline_rows, total
            ));
        }
    }
    lines.extend(square_panel("RECENT EVENT TIMELINE", &timeline, width));
    let mut flows: Vec<(String, Vec<String>)> = Vec::new();
    for event in &filtered {
        let id = event.request_id.as_deref().unwrap_or("--").to_string();
        let name = event.event.as_deref().unwrap_or("--").to_string();
        match flows.iter_mut().find(|(existing, _)| *existing == id) {
            Some((_, events)) => events.push(name),
            None => flows.push((id, vec![name])),
        }
    }
    let mut flow_lines = vec!["REQUEST ID      OBSERVED LIFECYCLE".to_string()];
    for (id, events) in flows.iter().rev().take(low_h.saturating_sub(4)) {
        let tail = &events[events.len().saturating_sub(5)..];
        flow_lines.push(format!("{id:<14} {}", tail.join(" → ")));
    }
    if flows.is_empty() {
        flow_lines.push("No request lifecycle available".to_string());
    }
    flow_lines.push("Only events retained in the current ring appear here.".to_string());
    let limits = vec![
        "PRIVACY / RETENTION".to_string(),
        "Request IDs are bounded telemetry identifiers.".to_string(),
        "Prompt bodies, output text and tool content are absent.".to_string(),
        "The ring may roll over between polls.".to_string(),
        "A sequence gap means events were missed.".to_string(),
        String::new(),
        format!(
            "Newest sequence {}",
            payload
                .last_seq
                .map(|value| value.to_string())
                .unwrap_or_else(|| "--".to_string())
        ),
        format!("Visible after filter {}", filtered.len()),
        "Use bitinf logs for a one-shot redacted snapshot.".to_string(),
    ];
    let (right_title, right_content) = if app.detail {
        ("SELECTED EVENT", detail_lines(app))
    } else {
        ("WHAT THIS VIEW CONTAINS", limits)
    };
    lines.extend(paired_panels(
        width,
        "REQUEST LIFECYCLES",
        &flow_lines,
        right_title,
        &right_content,
        (1, 1),
        low_h,
    ));
    lines.truncate(height);
    lines
}

fn render_view(frame: &mut Frame<'_>, area: Rect, app: &mut App, inline_detail: bool) {
    let width = usize::from(area.width);
    let height = usize::from(area.height);
    let opts = app.view_options(width, height);
    let wide_detail_page = matches!(
        app.shell.view(),
        View::Requests | View::Engine | View::Hardware | View::Logs
    ) && width >= 128
        && height >= 36;
    let append_inline_detail = inline_detail && !wide_detail_page;
    let detail_rows = if append_inline_detail {
        detail_lines(app).len() + 1
    } else {
        0
    };
    let available_height = height.saturating_sub(detail_rows);
    let mut lines = match app.shell.view() {
        View::Overview if width >= 126 && available_height >= 34 => {
            render_wide_overview_lines(app, width, available_height)
        }
        View::Serving if width >= 128 && available_height >= 34 => {
            render_wide_serving_lines(app, width, available_height)
        }
        View::Requests if wide_detail_page => {
            render_wide_requests_lines(app, width, available_height)
        }
        View::Engine if wide_detail_page => render_wide_engine_lines(app, width, available_height),
        View::Hardware if wide_detail_page => {
            render_wide_hardware_lines(app, width, available_height)
        }
        View::Logs if wide_detail_page => render_wide_logs_lines(app, width, available_height),
        View::Overview | View::Engine => app.view_model.lines(app.shell.view(), &opts),
        View::Serving => render_serving_lines(app, width, height),
        View::Requests => render_requests_lines(app, width, height),
        View::Hardware => {
            let mut lines = app.view_model.lines(View::Hardware, &opts);
            annotate_hardware_rows(&mut lines, app, width);
            lines
        }
        View::Logs => render_logs_lines(app, width, height),
        View::Connect => render_connect_lines(app, width, height),
    };
    if append_inline_detail && app.detail {
        let detail = detail_lines(app);
        if !detail.is_empty() {
            lines.push(String::new());
            lines.extend(detail);
        }
        lines.truncate(height);
    }
    render_styled_lines(frame, area, &lines, app);
}

fn render_styled_lines(frame: &mut Frame<'_>, area: Rect, lines: &[String], app: &App) {
    let palette = app.palette();
    let styled: Vec<Line<'static>> = lines
        .iter()
        .map(|line| styled_panel_line(line, &palette))
        .collect();
    frame.render_widget(Paragraph::new(Text::from(styled)).style(palette.base), area);
}

fn styled_panel_line(line: &str, palette: &Palette) -> Line<'static> {
    if let Some(inner) = line
        .strip_prefix('╭')
        .and_then(|rest| rest.strip_suffix('╮'))
    {
        let title_end = inner.find('─').unwrap_or(inner.len());
        let (title, fill) = inner.split_at(title_end);
        return Line::from(vec![
            Span::styled("╭", palette.muted),
            Span::styled(title.to_string(), palette.accent),
            Span::styled(format!("{fill}╮"), palette.muted),
        ]);
    }
    if line.starts_with('╰') {
        return Line::from(Span::styled(line.to_string(), palette.muted));
    }
    if let Some(inner) = line
        .strip_prefix('│')
        .and_then(|rest| rest.strip_suffix('│'))
    {
        return Line::from(vec![
            Span::styled("│", palette.muted),
            Span::styled(inner.to_string(), line_style(inner, palette)),
            Span::styled("│", palette.muted),
        ]);
    }
    Line::from(Span::styled(line.to_string(), line_style(line, palette)))
}

fn line_style(line: &str, palette: &Palette) -> Style {
    let trimmed = line.trim_start();
    if trimmed.contains("[DISCONNECTED]")
        || trimmed.contains("[INCOMPATIBLE]")
        || trimmed.contains("[AUTH REQUIRED]")
    {
        palette.error
    } else if trimmed.contains("[STALE]") || trimmed.contains("[CONNECTING]") {
        palette.warning
    } else if trimmed.starts_with(shell::BRAND) {
        palette.accent
    } else if trimmed.starts_with('>') {
        palette.selected
    } else if trimmed.starts_with('─')
        || trimmed.starts_with("---")
        || trimmed.starts_with('╭')
        || trimmed.starts_with('╰')
    {
        palette.muted
    } else {
        palette.base
    }
}

fn render_serving_lines(app: &App, width: usize, _height: usize) -> Vec<String> {
    let Some(payload) = serving_payload(app) else {
        return app
            .view_model
            .lines(View::Serving, &app.view_options(width, 30));
    };
    let base = app
        .view_model
        .lines(View::Serving, &app.view_options(width, 30));
    let header = base
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Serving", shell::BRAND));
    let glyphs = app.view_options(width, 30).glyphs;
    let mut lines = vec![
        header,
        connect::fit_line(
            &format!(
                "{} ACTIVE   {}/{} SLOTS   {} WAITING   {} QUEUED",
                num_or_none(payload.active, "", 0),
                num_or_none(payload.occupied_slots, "", 0),
                num_or_none(payload.slots_effective, "", 0),
                num_or_none(payload.waiting, "", 0),
                num_or_none(payload.queued, "", 0),
            ),
            width,
        ),
        connect::fit_line(
            &format!(
                "ALL OUTPUT {}   ANSWER {}   PROMPT {}",
                num_or_none(payload.aggregate_output_tok_s, " tok/s", 1),
                num_or_none(payload.answer_tok_s, " tok/s", 1),
                num_or_none(payload.prefill_tok_s, " tok/s", 1),
            ),
            width,
        ),
        connect::fit_line(
            &format!(
                "Model {}   Context {}   State {}   Groups {}   Outside slots {}",
                payload.model.as_deref().unwrap_or("--"),
                tokens_or_none(payload.context),
                payload.state.as_deref().unwrap_or("--"),
                num_or_none(payload.groups, "", 0),
                num_or_none(payload.outside_slots, "", 0),
            ),
            width,
        ),
    ];
    let filter = if app.filter_text.is_empty() {
        String::new()
    } else {
        format!(
            "   Filter: {}  (Esc clears)",
            connect::fit_line(&app.filter_text, 20)
        )
    };
    lines.push(connect::fit_line(
        &format!(
            "Pane: {}   Tab switches Devices / Requests / Groups{filter}",
            app.serving_pane.title()
        ),
        width,
    ));
    let capacity = app.list_page.max(1);

    match app.serving_pane {
        ServingPane::Devices => {
            let devices = &payload.devices;
            let total = devices.len();
            let start = app
                .selected
                .saturating_sub(capacity / 2)
                .min(total.saturating_sub(capacity));
            let end = (start + capacity).min(total);
            lines.push(connect::fit_line(
                &format!(
                    "Devices {}-{} of {}  (Up/Down scroll; Enter detail)",
                    if total == 0 { 0 } else { start + 1 },
                    end,
                    total
                ),
                width,
            ));
            if total == 0 {
                lines.push("Per-device sensor readings unavailable".to_string());
            }
            for (position, device) in devices
                .iter()
                .enumerate()
                .skip(start)
                .take(end.saturating_sub(start))
            {
                let cursor = if position == app.selected { '>' } else { ' ' };
                let vram =
                    monitor::meter(device.mem_used_bytes, device.mem_total_bytes, 10, glyphs);
                lines.push(connect::fit_line(
                    &format!(
                        "{cursor} GPU {}  {}  {}  VRAM {} {}/{}G  temp {}  power {}",
                        device
                            .index
                            .map(|index| index.to_string())
                            .unwrap_or_else(|| "--".to_string()),
                        device.name.as_deref().unwrap_or("--"),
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
        }
        ServingPane::Requests => {
            let active = serving_live_requests(app);
            let total = active.len();
            let start = app
                .selected
                .saturating_sub(capacity / 2)
                .min(total.saturating_sub(capacity));
            let end = (start + capacity).min(total);
            lines.push(connect::fit_line(
                &format!(
                    "Requests {}-{} of {}  (Up/Down scroll; Enter detail)",
                    if total == 0 { 0 } else { start + 1 },
                    end,
                    total
                ),
                width,
            ));
            lines.push(connect::fit_line(
                "    ID            STATE      ROUTE    PROMPT        OUT   TOK/S   WAIT   FIRST",
                width,
            ));
            if total == 0 {
                lines.push(if app.filter_text.is_empty() {
                    "No live request summaries".to_string()
                } else {
                    format!(
                        "No live requests match this filter ({}). Esc clears.",
                        connect::fit_line(&app.filter_text, 30)
                    )
                });
            }
            let sampled = match app.view_model.payload(View::Requests) {
                Some(ViewPayload::Requests(payload)) => payload.sampled_at,
                _ => app.view_model.sampled_at,
            };
            for (position, row) in active
                .iter()
                .enumerate()
                .skip(start)
                .take(end.saturating_sub(start))
            {
                let cursor = if position == app.selected { '>' } else { ' ' };
                let prompt = if row.state.as_deref() == Some("reading") {
                    format!(
                        "{}/{}",
                        tokens_or_none(row.prompt_read),
                        tokens_or_none(row.prompt_tokens)
                    )
                } else {
                    tokens_or_none(row.prompt_tokens)
                };
                lines.push(connect::fit_line(
                    &format!(
                        "{cursor} {:<12}  {:<10} {:<7} {:<12} {:>5} {:>7} {:>6} {:>7}",
                        row.id.as_deref().unwrap_or("--"),
                        row.state.as_deref().unwrap_or("--"),
                        request_route(row),
                        prompt,
                        tokens_or_none(row.generated),
                        num_or_none(row.tok_s, "", 1),
                        num_or_none(queue_wait(row, sampled), "s", 1),
                        num_or_none(row.first_engine_token_s, "s", 2),
                    ),
                    width,
                ));
            }
        }
        ServingPane::Groups => {
            let slots = &payload.slots;
            let total = slots.len();
            let start = app
                .selected
                .saturating_sub(capacity / 2)
                .min(total.saturating_sub(capacity));
            let end = (start + capacity).min(total);
            lines.push(connect::fit_line(
                &format!(
                    "Slots {}-{} of {}  (Up/Down scroll; Enter detail)",
                    if total == 0 { 0 } else { start + 1 },
                    end,
                    total
                ),
                width,
            ));
            lines.push(connect::fit_line(
                "    SLOT  STATE       REQUEST            HELD / CAPACITY    PROMPT    OUT   TOK/S",
                width,
            ));
            if total == 0 {
                lines.push("No slot rows reported".to_string());
            }
            for (position, slot) in slots
                .iter()
                .enumerate()
                .skip(start)
                .take(end.saturating_sub(start))
            {
                let cursor = if position == app.selected { '>' } else { ' ' };
                lines.push(connect::fit_line(
                    &format!(
                        "{cursor} S{:<3} {:<10}  {:<14} {:>6}/{:<7} {:>7} {:>6} {:>7}",
                        slot.slot
                            .map(|slot| slot.to_string())
                            .unwrap_or_else(|| "-".to_string()),
                        slot.state.as_deref().unwrap_or("--"),
                        slot.request_id.as_deref().unwrap_or("--"),
                        tokens_or_none(slot.held_tokens),
                        tokens_or_none(payload.context),
                        tokens_or_none(slot.prompt_tokens),
                        tokens_or_none(slot.generated),
                        num_or_none(slot.tok_s, "", 1),
                    ),
                    width,
                ));
            }
        }
    }
    lines
}

fn render_requests_lines(app: &App, width: usize, _height: usize) -> Vec<String> {
    let Some(ViewPayload::Requests(payload)) = app.view_model.payload(View::Requests) else {
        return app
            .view_model
            .lines(View::Requests, &app.view_options(width, 30));
    };
    let opts = app.view_options(width, 30);
    let base = app.view_model.lines(View::Requests, &opts);
    let header = base
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Requests", shell::BRAND));
    let active = payload.matching_active(&app.filter_text);
    let recent = payload.matching_recent(&app.filter_text);
    let total = active.len() + recent.len();
    let mut lines = vec![
        header,
        connect::fit_line(
            &format!(
                "{} LIVE   {} RECENT   {} PRE-ADMIT   {} ENGINE WAIT",
                active.len(),
                recent.len(),
                num_or_none(payload.queued, "", 0),
                num_or_none(payload.waiting, "", 0),
            ),
            width,
        ),
        connect::fit_line(
            &format!(
                "ALL OUTPUT {}   ANSWER {}",
                num_or_none(payload.aggregate_output_tok_s, " tok/s", 1),
                num_or_none(payload.answer_tok_s, " tok/s", 1),
            ),
            width,
        ),
    ];
    let disclaimer = "IDs and counts only; no prompt or tool text";
    if app.filter_text.is_empty() {
        lines.push(disclaimer.to_string());
    } else {
        lines.push(connect::fit_line(
            &format!(
                "{disclaimer}   Filter: {}  (Esc clears)",
                connect::fit_line(&app.filter_text, 20)
            ),
            width,
        ));
    }

    let capacity = app.list_page.max(1);
    let start = app
        .selected
        .saturating_sub(capacity / 2)
        .min(total.saturating_sub(capacity));
    let end = (start + capacity).min(total);
    lines.push(connect::fit_line(
        &format!(
            "Requests {}-{} of {}  (Up/Down scroll; Enter detail)",
            if total == 0 { 0 } else { start + 1 },
            end,
            total
        ),
        width,
    ));
    lines.push(connect::fit_line(
        "    KIND  ID            STATE/FINISH  DETAILS",
        width,
    ));

    if total == 0 {
        lines.push(connect::fit_line(
            &if app.filter_text.is_empty() {
                "No request summaries".to_string()
            } else {
                format!(
                    "No requests match this filter ({}). It looks at the id, the state, and live or done. Esc clears.",
                    connect::fit_line(&app.filter_text, 30)
                )
            },
            width,
        ));
        return lines;
    }

    for index in start..end {
        let cursor = if index == app.selected { '>' } else { ' ' };
        let line = if index < active.len() {
            let row = active[index];
            let prompt = if row.state.as_deref() == Some("reading") {
                format!(
                    "{}/{}",
                    tokens_or_none(row.prompt_read),
                    tokens_or_none(row.prompt_tokens)
                )
            } else {
                tokens_or_none(row.prompt_tokens)
            };
            format!(
                "{cursor} LIVE  {:<12}  {:<11} {:<7} in {:<12} out {:<6} {:>7} wait {:>6} first {:>6}",
                row.id.as_deref().unwrap_or("--"),
                row.state.as_deref().unwrap_or("--"),
                request_route(row),
                prompt,
                tokens_or_none(row.generated),
                num_or_none(row.tok_s, "", 1),
                num_or_none(queue_wait(row, payload.sampled_at), "s", 1),
                num_or_none(row.first_engine_token_s, "s", 2),
            )
        } else {
            let row = recent[index - active.len()];
            format!(
                "{cursor} DONE  {:<12}  {:<11} in {:<7} cache {:<6} out {:<6} {:>7}s first {:>6}",
                row.id.as_deref().unwrap_or("--"),
                row.finish
                    .as_deref()
                    .or(row.state.as_deref())
                    .unwrap_or("--"),
                tokens_or_none(row.prompt_tokens),
                tokens_or_none(row.reused),
                tokens_or_none(row.output_tokens),
                num_or_none(row.duration_s, "", 1),
                num_or_none(row.first_engine_token_s, "s", 2),
            )
        };
        lines.push(connect::fit_line(&line, width));
    }
    lines
}

fn annotate_hardware_rows(lines: &mut [String], app: &App, width: usize) {
    let Some(devices) = hardware_devices(app) else {
        return;
    };
    let selected = app.selected.min(devices.len().saturating_sub(1));
    for (position, device) in devices.iter().enumerate() {
        let Some(index) = device.index else {
            continue;
        };
        let prefix = format!("GPU {index}  ");
        if let Some(line) = lines.iter_mut().find(|line| line.starts_with(&prefix)) {
            let marker = if position == selected { ">" } else { " " };
            *line = connect::fit_line(&format!("{marker} {line}"), width);
        }
    }
}

fn render_logs_lines(app: &App, width: usize, _height: usize) -> Vec<String> {
    let Some(ViewPayload::Logs(payload)) = app.view_model.payload(View::Logs) else {
        return app
            .view_model
            .lines(View::Logs, &app.view_options(width, 30));
    };
    let base = app
        .view_model
        .lines(View::Logs, &app.view_options(width, 30));
    let header = base
        .first()
        .cloned()
        .unwrap_or_else(|| format!("{}  Logs", shell::BRAND));
    let filtered = payload.matching_events(&app.filter_text);
    let mut lines = vec![
        header,
        connect::fit_line(
            &format!(
                "{} VISIBLE EVENTS   {} RETAINED   LAST SEQ {}",
                filtered.len(),
                payload.events.len(),
                payload
                    .last_seq
                    .map(|seq| seq.to_string())
                    .unwrap_or_else(|| "--".to_string()),
            ),
            width,
        ),
        connect::fit_line(
            &format!(
                "Server source {}",
                payload.source.as_deref().unwrap_or("--")
            ),
            width,
        ),
        connect::fit_line(
            &format!(
                "CONTINUITY  {}",
                payload.continuity.as_deref().unwrap_or("No gap reported")
            ),
            width,
        ),
    ];
    if !app.filter_text.is_empty() {
        lines.push(connect::fit_line(
            &format!(
                "Filter: {}  (Esc clears)",
                connect::fit_line(&app.filter_text, 30)
            ),
            width,
        ));
    }
    lines.push(connect::fit_line(
        "     SEQ     TIME      REQUEST ID    EVENT / OUTCOME",
        width,
    ));

    let (start, end, total, _, page) = logs_page_bounds(app);
    let max_page = if total == 0 {
        0
    } else {
        (total - 1) / app.logs_page_size.max(1)
    };

    if !payload.available {
        lines.push(connect::fit_line(
            "Request activity unavailable on this server",
            width,
        ));
    } else if total == 0 {
        lines.push(connect::fit_line(
            if app.filter_text.is_empty() {
                "No request transitions retained"
            } else {
                "No matching request transitions"
            },
            width,
        ));
    } else {
        for (position, event) in filtered
            .iter()
            .enumerate()
            .skip(start)
            .take(end.saturating_sub(start))
        {
            let cursor = if position == app.selected { '>' } else { ' ' };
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
            lines.push(connect::fit_line(
                &format!(
                    "{cursor} #{:<5} {}  {:<12}  {}{}",
                    seq,
                    monitor::format_time_hms(event.at),
                    event.request_id.as_deref().unwrap_or("--"),
                    event.event.as_deref().unwrap_or("--"),
                    outcome,
                ),
                width,
            ));
        }
    }
    lines.push(connect::fit_line(
        &format!(
            "Logs {}-{} of {}  page {}/{}  [{}]  Up/Down select  PgUp/PgDn page  f follow  End latest",
            if total == 0 { 0 } else { start + 1 },
            end,
            total,
            page + 1,
            max_page + 1,
            if app.logs_follow { "FOLLOW" } else { "PAUSED" },
        ),
        width,
    ));
    lines
}

fn render_connect_lines(app: &App, width: usize, height: usize) -> Vec<String> {
    let info = match app.view_model.payload(View::Connect) {
        Some(ViewPayload::Connect(payload)) => &payload.info,
        _ => &app.connect,
    };
    let marker = format!("[{}]", monitor::connection_label(&app.monitor));
    let mut lines = vec![
        connect::fit_line(&info.header_line(&marker, width), width),
        "─".repeat(width.min(110)),
    ];
    lines.extend(connect::connect_lines_for_size(
        info,
        width,
        height,
        app.show_key,
    ));
    let available = height.saturating_sub(lines.len());
    lines.extend(connect::connect_app_lines_with(
        info,
        app.connect_app,
        width,
        available,
        app.show_key,
        |candidate| app.connect_app_status(candidate),
    ));
    lines.truncate(height);
    lines
}

fn render_detail_overlay(frame: &mut Frame<'_>, area: Rect, app: &mut App) {
    let lines = detail_lines(app);
    if lines.is_empty() {
        return;
    }
    let width = area.width.saturating_sub(4).clamp(1, 100).min(area.width);
    let desired_height = (lines.len() + 2).min(u16::MAX as usize) as u16;
    let height = area.height.min(desired_height.max(4)).max(1);
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    let overlay = Rect {
        x,
        y,
        width,
        height,
    };
    let inner_height = usize::from(height.saturating_sub(2)).max(1);
    let max_scroll = lines.len().saturating_sub(inner_height);
    app.detail_scroll = app.detail_scroll.min(max_scroll);
    app.detail_scroll_max = max_scroll;
    app.detail_page = inner_height;
    let palette = app.palette();

    frame.render_widget(Clear, overlay);
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Detail ")
        .style(palette.base)
        .border_style(palette.muted);
    let inner = block.inner(overlay);
    frame.render_widget(block, overlay);
    let end = (app.detail_scroll + inner_height).min(lines.len());
    if app.detail_scroll < end {
        let visible = &lines[app.detail_scroll..end];
        let styled: Vec<Line<'static>> = visible
            .iter()
            .map(|line| Line::from(Span::styled(line.clone(), line_style(line, &palette))))
            .collect();
        frame.render_widget(
            Paragraph::new(Text::from(styled)).style(palette.base),
            inner,
        );
    }
}

fn serving_device_detail_lines(app: &App) -> Vec<String> {
    let Some(device) = serving_devices(app).and_then(|devices| devices.get(app.selected)) else {
        return Vec::new();
    };
    device_detail_lines(app, device)
}

fn serving_request_detail_lines(app: &App) -> Vec<String> {
    let Some(row) = serving_live_requests(app).get(app.selected).copied() else {
        return Vec::new();
    };
    active_request_detail_lines(row, sampled_at(app))
}

fn slot_detail_lines(app: &App) -> Vec<String> {
    let Some(slot) = serving_slots(app).and_then(|slots| slots.get(app.selected)) else {
        return Vec::new();
    };
    let context = serving_payload(app).and_then(|payload| payload.context);
    vec![
        "SLOT DETAIL  (read only)".to_string(),
        format!(
            "Slot {}   Group {}   Replica {}",
            slot.slot
                .map(|value| value.to_string())
                .unwrap_or_else(|| "--".to_string()),
            slot.group
                .map(|value| value.to_string())
                .unwrap_or_else(|| "--".to_string()),
            slot.replica
                .map(|value| value.to_string())
                .unwrap_or_else(|| "--".to_string()),
        ),
        format!(
            "State {}   Request {}",
            slot.state.as_deref().unwrap_or("--"),
            slot.request_id.as_deref().unwrap_or("--")
        ),
        format!(
            "Held {} / Context {}",
            tokens_or_none(slot.held_tokens),
            tokens_or_none(context)
        ),
        format!(
            "Prompt {}   Prompt read {}   Generated {}",
            tokens_or_none(slot.prompt_tokens),
            tokens_or_none(slot.prompt_read),
            tokens_or_none(slot.generated)
        ),
        format!(
            "Elapsed {}   Rate {}",
            num_or_none(slot.elapsed_s, "s", 1),
            num_or_none(slot.tok_s, " tok/s", 1)
        ),
    ]
}

fn log_detail_lines(app: &App) -> Vec<String> {
    let Some(ViewPayload::Logs(payload)) = app.view_model.payload(View::Logs) else {
        return Vec::new();
    };
    let events = payload.matching_events(&app.filter_text);
    let Some(event) = events.get(app.selected) else {
        return Vec::new();
    };
    let mut lines = vec![
        "LOG EVENT DETAIL  (read only)".to_string(),
        format!(
            "Seq {}   Event {}",
            event
                .seq
                .map(|seq| seq.to_string())
                .unwrap_or_else(|| "--".to_string()),
            event.event.as_deref().unwrap_or("--")
        ),
        format!(
            "Time {}   Outcome {}",
            format_optional_time(event.at),
            event.outcome.as_deref().unwrap_or("--")
        ),
        format!(
            "Request {}   Position {} of {}",
            event.request_id.as_deref().unwrap_or("--"),
            app.selected + 1,
            events.len()
        ),
        format!(
            "Server source {}   Retained {} events   Last seq {}",
            payload.source.as_deref().unwrap_or("--"),
            payload.events.len(),
            payload
                .last_seq
                .map(|seq| seq.to_string())
                .unwrap_or_else(|| "--".to_string())
        ),
        format!(
            "Continuity {}",
            payload.continuity.as_deref().unwrap_or("No gap reported")
        ),
    ];
    if !app.filter_text.is_empty() {
        lines.push(format!("Active filter: {} (Esc clears)", app.filter_text));
    }
    lines.push("Use Up/Down or PgUp/PgDn to scroll; Enter or Esc closes.".to_string());
    lines
}

fn device_detail_lines(app: &App, device: &DeviceRow) -> Vec<String> {
    let link = match (device.pcie_gen.or(device.pcie_gen_max), device.pcie_width) {
        (Some(generation), Some(width)) => format!(
            "Gen{} x{} (max Gen{} x{})",
            num_or_none(Some(generation), "", 0),
            num_or_none(Some(width), "", 0),
            num_or_none(device.pcie_gen_max, "", 0),
            num_or_none(device.pcie_width_max, "", 0),
        ),
        _ => "--".to_string(),
    };
    vec![
        "DEVICE DETAIL  (read only)".to_string(),
        format!(
            "GPU {}   {}",
            device
                .index
                .map(|index| index.to_string())
                .unwrap_or_else(|| "--".to_string()),
            device.name.as_deref().unwrap_or("--")
        ),
        format!(
            "Util {}   Temp {}   Power {} of {}",
            num_or_none(device.util, "%", 0),
            num_or_none(device.temp, "C", 0),
            num_or_none(device.power, "W", 0),
            num_or_none(device.power_limit, "W", 0),
        ),
        format!(
            "VRAM {} / {} GiB   Link {}",
            monitor::format_gib(device.mem_used_bytes),
            monitor::format_gib(device.mem_total_bytes),
            link
        ),
        device_stage_text(app, device.index),
        "Use Up/Down or PgUp/PgDn to scroll; Enter or Esc closes.".to_string(),
    ]
}

fn device_stage_text(app: &App, device_index: Option<u32>) -> String {
    let Some(index) = device_index.map(f64::from) else {
        return "Stage/layer mapping unavailable".to_string();
    };
    let Some(ViewPayload::Engine(engine)) = app.view_model.payload(View::Engine) else {
        return "Stage/layer mapping unavailable".to_string();
    };
    if !engine.replica_stages.is_empty() {
        let parts: Vec<String> = engine
            .replica_stages
            .iter()
            .filter_map(|replica| {
                let ranges: Vec<String> = replica
                    .stages
                    .iter()
                    .filter(|stage| stage.device_index == Some(index))
                    .map(|stage| {
                        format!(
                            "{}:{}-{}",
                            num_or_none(stage.stage, "", 0),
                            num_or_none(stage.layer_start, "", 0),
                            num_or_none(stage.layer_end, "", 0)
                        )
                    })
                    .collect();
                (!ranges.is_empty()).then(|| {
                    format!(
                        "Replica R{} stage/layers {} [engine log]",
                        replica
                            .replica
                            .map(|value| value.to_string())
                            .unwrap_or_else(|| "--".to_string()),
                        ranges.join(", ")
                    )
                })
            })
            .collect();
        return if parts.is_empty() {
            "Replica card assignment unavailable".to_string()
        } else {
            parts.join("; ")
        };
    }
    if engine.stages.is_empty() {
        return "Stage/layer mapping unavailable".to_string();
    }
    let ranges: Vec<String> = engine
        .stages
        .iter()
        .filter(|stage| stage.device_index == Some(index))
        .map(|stage| {
            format!(
                "{}:{}-{}",
                num_or_none(stage.stage, "", 0),
                num_or_none(stage.layer_start, "", 0),
                num_or_none(stage.layer_end, "", 0)
            )
        })
        .collect();
    if ranges.is_empty() {
        "Selected card is not an engine stage".to_string()
    } else {
        format!("Stage/layers {} [engine log]", ranges.join(", "))
    }
}

fn active_request_detail_lines(row: &ActiveRequestRow, sampled_at: Option<f64>) -> Vec<String> {
    let prompt = if row.state.as_deref() == Some("reading") {
        format!(
            "{} / {}",
            tokens_or_none(row.prompt_read),
            tokens_or_none(row.prompt_tokens)
        )
    } else {
        tokens_or_none(row.prompt_tokens)
    };
    vec![
        "REQUEST DETAIL  (live, read only)".to_string(),
        format!(
            "ID {}   State {}",
            row.id.as_deref().unwrap_or("--"),
            row.state.as_deref().unwrap_or("--")
        ),
        format!(
            "Route {}   Group {}   Slot {}   Replica {}",
            request_route(row),
            num_or_none(row.group.map(|g| g as f64), "", 0),
            num_or_none(row.slot.map(|s| s as f64), "", 0),
            num_or_none(row.replica.map(|r| r as f64), "", 0)
        ),
        format!(
            "Prompt {}   Generated {}   Rate {}",
            prompt,
            tokens_or_none(row.generated),
            num_or_none(row.tok_s, " tok/s", 1)
        ),
        format!(
            "Queue wait {}   First engine token {}",
            num_or_none(queue_wait(row, sampled_at), "s", 1),
            num_or_none(row.first_engine_token_s, "s", 2)
        ),
        format!(
            "Queued at {}   Admitted at {}",
            format_optional_time(row.queued_at),
            format_optional_time(row.admitted_at)
        ),
    ]
}

fn detail_lines(app: &App) -> Vec<String> {
    let mut lines = match app.shell.view() {
        View::Requests => request_detail_lines(app),
        View::Hardware => hardware_detail_lines(app),
        View::Serving => match app.serving_pane {
            ServingPane::Devices => serving_device_detail_lines(app),
            ServingPane::Requests => serving_request_detail_lines(app),
            ServingPane::Groups => slot_detail_lines(app),
        },
        View::Logs => log_detail_lines(app),
        _ => Vec::new(),
    };
    if !lines.is_empty() {
        let age = sampled_age(app);
        let source = app.view_model.source.as_deref().unwrap_or("--");
        lines.push(format!(
            "Sample age {}   Source {source}",
            age.map(|value| format!("{value:.1} s"))
                .unwrap_or_else(|| "--".to_string())
        ));
    }
    lines
}

fn sampled_age(app: &App) -> Option<f64> {
    let sampled = app.view_model.sampled_at?;
    let now = app.overview_options.now.or_else(|| {
        app.live.then(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_secs_f64())
                .unwrap_or(sampled)
        })
    })?;
    Some((now - sampled).max(0.0))
}

fn request_detail_lines(app: &App) -> Vec<String> {
    let Some((active, recent)) = request_lists(app) else {
        return Vec::new();
    };
    if app.selected < active.len() {
        return active_request_detail_lines(active[app.selected], sampled_at(app));
    }
    let Some(row) = recent.get(app.selected.saturating_sub(active.len())) else {
        return Vec::new();
    };
    vec![
        "RECENT REQUEST DETAIL  (read only)".to_string(),
        format!(
            "ID {}   Finish {}",
            row.id.as_deref().unwrap_or("--"),
            row.finish
                .as_deref()
                .or(row.state.as_deref())
                .unwrap_or("--")
        ),
        format!(
            "State {}   Error {}",
            row.state.as_deref().unwrap_or("--"),
            if row.error { "yes" } else { "no" }
        ),
        format!(
            "Prompt {}   Cached {}   Output {} tokens",
            tokens_or_none(row.prompt_tokens),
            tokens_or_none(row.reused),
            tokens_or_none(row.output_tokens)
        ),
        format!(
            "Duration {}   Decode {}   Rate {}",
            num_or_none(row.duration_s, "s", 2),
            num_or_none(row.decode_ms, " ms", 1),
            num_or_none(row.tps, " tok/s", 1)
        ),
        format!(
            "First engine token {}   Completed at {}",
            num_or_none(row.first_engine_token_s, "s", 3),
            format_optional_time(row.time)
        ),
    ]
}

fn hardware_detail_lines(app: &App) -> Vec<String> {
    let Some(device) = hardware_devices(app).and_then(|devices| devices.get(app.selected)) else {
        return Vec::new();
    };
    device_detail_lines(app, device)
}

fn sampled_at(app: &App) -> Option<f64> {
    match app.view_model.payload(View::Requests) {
        Some(ViewPayload::Requests(payload)) => payload.sampled_at,
        _ => app.view_model.sampled_at,
    }
}

fn format_optional_time(value: Option<f64>) -> String {
    value
        .map(|value| monitor::format_time_hms(Some(value)))
        .unwrap_or_else(|| "--:--:--".to_string())
}

const HELP_ITEMS: &[&str] = &[
    "1-7/Left/Right views",
    "Tab pane",
    "Up/Down/PgUp/PgDn/Home/End rows",
    "Enter detail",
    "Esc back/clear",
    "/ filter requests and logs",
    "Space freeze",
    "r refresh",
    "f Logs follow",
    "b browser",
    "t cycle theme (terminal, dark, light)",
    "? help (auto-dismisses after 15s)",
    "q quit",
];

fn help_wrapped(width: usize) -> Vec<String> {
    let room = width.saturating_sub(2).max(20);
    let mut lines: Vec<String> = Vec::new();
    for item in HELP_ITEMS {
        if let Some(last) = lines.last_mut() {
            if last.chars().count() + 2 + item.chars().count() <= room {
                last.push_str("  ");
                last.push_str(item);
                continue;
            }
        }
        lines.push((*item).to_string());
    }
    lines
}

fn render_help_overlay(frame: &mut Frame<'_>, area: Rect, app: &App) {
    let width = area.width.saturating_sub(4).clamp(1, 88).min(area.width);
    let lines: Vec<String> = help_wrapped(usize::from(width))
        .into_iter()
        .map(|line| connect::fit_line(&line, width.saturating_sub(2) as usize))
        .collect();
    let height = area
        .height
        .min((lines.len() + 2).min(u16::MAX as usize) as u16)
        .max(1);
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    let overlay = Rect {
        x,
        y,
        width,
        height,
    };
    let palette = app.palette();
    frame.render_widget(Clear, overlay);
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Help (? / F1 closes) ")
        .style(palette.base)
        .border_style(palette.accent);
    let inner = block.inner(overlay);
    frame.render_widget(block, overlay);
    let styled: Vec<Line<'static>> = lines
        .into_iter()
        .map(|line| Line::from(Span::styled(line, palette.base)))
        .collect();
    frame.render_widget(Paragraph::new(Text::from(styled)), inner);
}

fn render_footer(frame: &mut Frame<'_>, area: Rect, app: &App) {
    let tabs_area = Rect {
        x: area.x,
        y: area.y,
        width: area.width,
        height: 1,
    };
    let tab_accent = if app.color && app.theme != ThemeChoice::Terminal {
        Some(match app.theme {
            ThemeChoice::Light => Color::Rgb(12, 138, 96),
            _ => Color::Rgb(52, 211, 153),
        })
    } else {
        None
    };
    frame.render_widget(
        Paragraph::new(shell::tab_line(
            app.shell.view(),
            area.width,
            app.shell.connect_enabled(),
            tab_accent,
        )),
        tabs_area,
    );
    if area.height > 1 {
        let base = match app.shell.view() {
            View::Connect => format!(
                "{} views  Up/Down app  c copy  w write  h check  k key  Esc back  Space freeze  b browser  C color  q quit",
                app.shell.keys_hint()
            ),
            View::Serving => format!(
                "{} views  Tab pane  Up/Down select  Enter detail  / filter  Space freeze  b browser  t theme  C color  ? help  q quit",
                app.shell.keys_hint()
            ),
            View::Requests | View::Hardware => format!(
                "{} views  Left/Right cycle  Up/Down select  Enter detail  / filter  Space freeze  b browser  t theme  C color  ? help  q quit",
                app.shell.keys_hint()
            ),
            View::Logs => format!(
                "{} views  Up/Down select  PgUp/PgDn page  f follow  Enter detail  / filter  Space freeze  b browser  ? help  q quit",
                app.shell.keys_hint()
            ),
            _ => format!(
                "{} views  Left/Right cycle  / filter  Space freeze  b browser  ? help  t theme  C color  q quit",
                app.shell.keys_hint()
            ),
        };
        let error = app.error_text();
        let mut hint = if let Some(error) = error.as_deref() {
            if app.has_data {
                format!("telemetry error: {error}  (showing last sample; retrying every 2s)")
            } else {
                format!("telemetry error: {error}  (retrying every 2s)")
            }
        } else if app.live && !app.has_data {
            format!(
                "connecting to {}  refresh every 2s  {base}",
                app.overview_options.connection
            )
        } else if app.live {
            format!(
                "live {}  refresh every 2s  {base}",
                app.overview_options.connection
            )
        } else {
            base
        };
        let mut prefix = String::new();
        if app.frozen && error.is_none() {
            prefix.push_str("Frozen display; collection continues  |  ");
        }
        if let Some(input) = app.filter_input.as_deref() {
            prefix.push_str(&format!("Filter: {input}_  Enter apply  Esc cancel  |  "));
        } else if !app.filter_text.is_empty() {
            prefix.push_str(&format!(
                "Filter: {}  (Esc clears)  |  ",
                connect::fit_line(&app.filter_text, 24)
            ));
        }
        if app.detail {
            prefix.push_str(&format!(
                "Detail scroll {}  Up/Down PgUp/PgDn  Enter/Esc close  |  ",
                app.detail_scroll + 1,
            ));
        } else if let Some(notice) = app.selection_notice.as_deref() {
            if error.is_none() && app.filter_input.is_none() {
                prefix.push_str(&format!("{notice}  |  "));
            }
        } else if app.last_run_is_open(Instant::now())
            && error.is_none()
            && app.filter_input.is_none()
        {
            if let Some(message) = app.last_run.as_deref() {
                prefix.push_str(message);
                prefix.push_str("  |  ");
            }
        }
        hint = format!("{prefix}{hint}");
        let hint = connect::fit_line(&hint, usize::from(area.width));
        let hint_style = if error.is_some() {
            app.palette().error
        } else {
            app.palette().muted
        };
        let hints_area = Rect {
            x: area.x,
            y: area.y + 1,
            width: area.width,
            height: 1,
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(hint, hint_style))).style(app.palette().base),
            hints_area,
        );
    }
}

fn request_route(row: &ActiveRequestRow) -> String {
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

fn queue_wait(row: &ActiveRequestRow, sampled_at: Option<f64>) -> Option<f64> {
    let queued = row.queued_at.filter(|value| value.is_finite())?;
    let end = row
        .admitted_at
        .filter(|value| value.is_finite())
        .or(sampled_at)?;
    Some((end - queued).max(0.0))
}

fn num_or_none(value: Option<f64>, unit: &str, digits: usize) -> String {
    monitor::format_number(value, unit, digits)
}

fn tokens_or_none(value: Option<f64>) -> String {
    monitor::format_tokens(value)
}

// ---------------------------------------------------------------------------
// /metrics -> MonitorSnapshot

fn first_value<'a>(object: &'a Map<String, Value>, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().find_map(|key| object.get(*key))
}

fn value_f64(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite())
}

fn value_u64(value: Option<&Value>) -> Option<u64> {
    let value = value?;
    if let Some(value) = value.as_u64() {
        return Some(value);
    }
    let value = value.as_f64()?;
    (value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value <= u64::MAX as f64)
        .then_some(value as u64)
}

fn value_text(value: Option<&Value>) -> Option<String> {
    value.and_then(Value::as_str).map(str::to_string)
}

fn value_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(value)) => *value,
        Some(Value::Number(value)) => value.as_f64().is_none_or(|value| value != 0.0),
        Some(Value::String(value)) => !value.is_empty(),
        Some(Value::Array(value)) => !value.is_empty(),
        Some(Value::Object(value)) => !value.is_empty(),
    }
}

fn last_number(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_array)
        .and_then(|values| values.iter().rev().find_map(|value| value_f64(Some(value))))
}

fn monitor_snapshot_from_metrics(metrics: &Value) -> MonitorSnapshot {
    let root = metrics.as_object();
    let live = root
        .and_then(|root| root.get("live"))
        .and_then(Value::as_object);
    let engine = root
        .and_then(|root| root.get("engine"))
        .and_then(Value::as_object);
    let hardware = root
        .and_then(|root| root.get("hardware"))
        .and_then(Value::as_object);
    let hardware_static = root
        .and_then(|root| root.get("hardware_static"))
        .and_then(Value::as_object);
    let rates = root
        .and_then(|root| root.get("rates"))
        .and_then(Value::as_object);
    let history = root
        .and_then(|root| root.get("history"))
        .and_then(Value::as_object);
    let empty = Map::new();

    let mut devices = Vec::new();
    let device_values = hardware
        .and_then(|hardware| hardware.get("devices").or_else(|| hardware.get("gpus")))
        .and_then(Value::as_array);
    if let Some(values) = device_values {
        for (index, value) in values.iter().enumerate() {
            if let Some(object) = value.as_object() {
                devices.push(device_from_object(object, Some(index as u32), None));
            }
        }
    } else if hardware.is_some_and(|hardware| {
        [
            "gpu_util",
            "util",
            "gpu_mem_used",
            "mem_used",
            "gpu_mem_total",
            "mem_total",
            "gpu_temp",
            "temp",
            "gpu_power",
            "power",
        ]
        .iter()
        .any(|key| hardware.contains_key(*key))
    }) || hardware_static.is_some_and(|hardware_static| {
        hardware_static.contains_key("gpu_name") || hardware_static.contains_key("gpu_count")
    }) {
        let object = hardware.unwrap_or(&empty);
        devices.push(device_from_object(object, Some(0), hardware_static));
    }

    let experts = ExpertsSnapshot {
        slots: engine.and_then(|engine| value_f64(engine.get("expert_slots"))),
        total: engine.and_then(|engine| value_f64(engine.get("experts"))),
        cache_gb: engine
            .and_then(|engine| value_f64(engine.get("expert_cache_mib")))
            .map(|mib| mib / 1024.0),
    };
    let live_map = live.unwrap_or(&empty);
    let rates_snapshot = RateSnapshot {
        aggregate_output_tok_s: rates
            .and_then(|rates| value_f64(rates.get("aggregate_output_tok_s")))
            .or_else(|| last_number(history.and_then(|history| history.get("tok_s"))))
            .or_else(|| value_f64(live_map.get("tok_s"))),
        prefill_tok_s: rates
            .and_then(|rates| value_f64(rates.get("prefill_tok_s")))
            .or_else(|| value_f64(live_map.get("prefill_tok_s_mean"))),
        answer_tok_s: rates
            .and_then(|rates| value_f64(rates.get("answer_tok_s")))
            .or_else(|| value_f64(live_map.get("tok_s"))),
    };
    let recent = root
        .and_then(|root| root.get("requests"))
        .and_then(Value::as_array)
        .map(|requests| {
            requests
                .iter()
                .filter_map(Value::as_object)
                .map(recent_from_object)
                .collect()
        })
        .unwrap_or_default();

    MonitorSnapshot {
        connection_state: Some("connected".to_string()),
        telemetry: Some("ok".to_string()),
        model: engine
            .and_then(|engine| engine.get("model"))
            .and_then(Value::as_str)
            .map(str::to_string),
        sampled_at: root
            .and_then(|root| root.get("time"))
            .and_then(Value::as_f64),
        devices,
        experts,
        rates: rates_snapshot,
        recent,
    }
}

fn device_from_object(
    object: &Map<String, Value>,
    fallback_index: Option<u32>,
    hardware_static: Option<&Map<String, Value>>,
) -> GpuSnapshot {
    let index = value_u64(object.get("index"))
        .and_then(|index| u32::try_from(index).ok())
        .or(fallback_index);
    let name = first_value(object, &["name", "gpu_name"])
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| {
            hardware_static
                .and_then(|hardware_static| hardware_static.get("gpu_name"))
                .and_then(Value::as_str)
                .map(str::to_string)
        });
    let mem_total_bytes = value_f64(first_value(
        object,
        &["mem_total_bytes", "mem_total", "gpu_mem_total"],
    ))
    .or_else(|| {
        hardware_static
            .and_then(|hardware_static| hardware_static.get("gpu_vram_total_mib"))
            .and_then(Value::as_f64)
            .map(|mib| mib * 1024.0 * 1024.0)
    });
    GpuSnapshot {
        index,
        name,
        util: value_f64(first_value(object, &["util", "gpu_util", "util_pct"])),
        mem_used_bytes: value_f64(first_value(
            object,
            &["mem_used_bytes", "mem_used", "gpu_mem_used"],
        )),
        mem_total_bytes,
        temp: value_f64(first_value(object, &["temp", "gpu_temp"])),
        power: value_f64(first_value(object, &["power", "gpu_power"])),
        power_limit: value_f64(first_value(object, &["power_limit", "gpu_power_limit"])),
    }
}

fn recent_from_object(object: &Map<String, Value>) -> RecentRequestSnapshot {
    let finish = value_text(first_value(object, &["finish_reason", "finish"]));
    let state = value_text(object.get("state"));
    let finish_lower = finish.as_deref().map(str::to_ascii_lowercase);
    let error = value_truthy(object.get("error"))
        || state.as_deref() == Some("Error")
        || matches!(finish_lower.as_deref(), Some("error") | Some("failed"));
    RecentRequestSnapshot {
        time: value_f64(object.get("time")),
        state,
        finish,
        error,
        prompt: value_u64(object.get("prompt_tokens")).or_else(|| value_u64(object.get("prompt"))),
        reused: value_u64(object.get("reused")),
        output: value_u64(object.get("output_tokens")).or_else(|| value_u64(object.get("output"))),
        tps: value_f64(object.get("tps")).or_else(|| value_f64(object.get("decode_tok_s"))),
        decode_ms: value_f64(object.get("decode_ms")),
        duration: value_f64(object.get("duration_s")).or_else(|| value_f64(object.get("duration"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn demo_app() -> App {
        let metrics: Value = serde_json::from_str(DEMO_METRICS).expect("valid demo metrics");
        App::from_metrics(&metrics, true).expect("demo metrics build an app")
    }

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn render_text(app: &mut App, width: u16, height: u16) -> Vec<String> {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        terminal
            .draw(|frame| render_app(frame, app))
            .expect("frame draws");
        let buffer = terminal.backend().buffer();
        (0..height)
            .map(|y| {
                (0..width)
                    .map(|x| buffer[(x, y)].symbol().to_string())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect()
    }

    fn contains_line(lines: &[String], needle: &str) -> bool {
        lines.iter().any(|line| line.contains(needle))
    }

    /// Live snapshots are aged against the wall clock, so fixture timestamps
    /// in these tests must be current to render as LIVE rather than STALE.
    fn now_unix() -> f64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs_f64())
            .unwrap_or(0.0)
    }

    #[test]
    fn parser_accepts_demo_metrics_and_reports_errors() {
        assert_eq!(parse_args(["--demo"]), Ok(ParsedArgs::Run(Source::Demo)));
        assert_eq!(
            parse_args(["--metrics", "metrics.json"]),
            Ok(ParsedArgs::Run(Source::Metrics(PathBuf::from(
                "metrics.json"
            ))))
        );
        assert_eq!(
            parse_args(["--metrics=metrics.json"]),
            Ok(ParsedArgs::Run(Source::Metrics(PathBuf::from(
                "metrics.json"
            ))))
        );
        assert_eq!(parse_args(["--help"]), Ok(ParsedArgs::Help));
        assert_eq!(parse_args(["-h"]), Ok(ParsedArgs::Help));

        assert!(parse_args(Vec::<&str>::new()).is_err());
        assert!(parse_args(["--metrics"]).is_err());
        assert!(parse_args(["--metrics", "--demo"]).is_err());
        assert!(parse_args(["--metrics="]).is_err());
        assert!(parse_args(["--demo", "--metrics", "metrics.json"]).is_err());
        assert!(parse_args(["--unknown"]).is_err());
    }

    #[test]
    fn test_backend_renders_overview_monitor_and_connect_deterministically() {
        let mut app = demo_app();

        let overview = render_text(&mut app, 100, 30);
        assert_eq!(overview, render_text(&mut app, 100, 30));
        assert!(contains_line(
            &overview,
            &format!("{}  Overview", shell::BRAND)
        ));
        assert!(contains_line(&overview, "Model state"));
        assert!(contains_line(&overview, "[Reading]"));
        assert!(contains_line(&overview, "35,610 / 36,742 tokens"));
        assert!(contains_line(&overview, "RTX 5070"));
        assert!(contains_line(&overview, "11.2 / 12 GB"));
        assert!(contains_line(&overview, "[1 Overview]"));
        assert!(contains_line(&overview, "7 Connect"));
        assert!(contains_line(&overview, "1-7 views"));
        assert!(overview[overview.len() - 2].contains("[1 Overview]"));

        assert!(!handle_key(&mut app, press(KeyCode::Char('2'))));
        assert_eq!(app.shell.view(), View::Serving);
        let monitor = render_text(&mut app, 100, 30);
        assert_eq!(monitor, render_text(&mut app, 100, 30));
        assert!(contains_line(
            &monitor,
            &format!("{}  Serving", shell::BRAND)
        ));
        assert!(contains_line(
            &monitor,
            "ALL OUTPUT 42.5 tok/s   ANSWER 50.4 tok/s   PROMPT 820.0 tok/s"
        ));
        assert!(contains_line(&monitor, "GPU 0  RTX 5070"));
        assert!(contains_line(&monitor, "Pane: Devices"));
        assert!(contains_line(&monitor, "Devices 1-1 of 1"));
        assert!(contains_line(&monitor, "[2 Serving]"));

        assert!(!handle_key(&mut app, press(KeyCode::Char('3'))));
        assert_eq!(app.shell.view(), View::Requests);
        let requests_placeholder = render_text(&mut app, 100, 30);
        assert!(contains_line(
            &requests_placeholder,
            &format!("{}  Requests", shell::BRAND)
        ));
        assert!(contains_line(&requests_placeholder, "Requests 1-2 of 2"));
        assert!(contains_line(&requests_placeholder, "> DONE  a"));
        assert!(contains_line(&requests_placeholder, "DONE  b"));
        assert!(!contains_line(&requests_placeholder, "placeholder view"));

        assert!(!handle_key(&mut app, press(KeyCode::Char('4'))));
        assert_eq!(app.shell.view(), View::Engine);
        assert!(!handle_key(&mut app, press(KeyCode::Right)));
        assert_eq!(app.shell.view(), View::Hardware);
        assert!(!handle_key(&mut app, press(KeyCode::Right)));
        assert_eq!(app.shell.view(), View::Logs);
        assert!(!handle_key(&mut app, press(KeyCode::Left)));
        assert_eq!(app.shell.view(), View::Hardware);

        // Connect renders through the ported connect helpers from the same
        // metrics file's model and context values.
        assert!(!handle_key(&mut app, press(KeyCode::Char('1'))));
        assert_eq!(app.shell.view(), View::Overview);
        assert!(!handle_key(&mut app, press(KeyCode::Char('7'))));
        assert_eq!(app.shell.view(), View::Connect);
        let connect = render_text(&mut app, 100, 30);
        assert!(contains_line(
            &connect,
            &format!("{}  Connect", shell::BRAND)
        ));
        assert!(contains_line(&connect, "Connect an app"));
        assert!(contains_line(&connect, "http://127.0.0.1:8080/v1"));
        assert!(contains_line(&connect, "model IQ3_S"));
        assert!(contains_line(&connect, "key off"));

        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert_eq!(app.shell.view(), View::Overview);

        assert_eq!(app.monitor.model.as_deref(), Some("IQ3_S"));
        assert_eq!(app.monitor.devices.len(), 1);
        assert_eq!(app.monitor.devices[0].name.as_deref(), Some("RTX 5070"));
        assert_eq!(app.monitor.devices[0].util, Some(88.0));
        assert_eq!(app.monitor.experts.slots, Some(1644.0));
        assert_eq!(app.monitor.rates.aggregate_output_tok_s, Some(42.5));
        assert_eq!(app.monitor.rates.prefill_tok_s, Some(820.0));
        assert_eq!(app.monitor.recent.len(), 2);
    }

    #[test]
    fn parser_accepts_url_mode_and_rejects_bad_endpoints() {
        assert_eq!(
            parse_args(["--url", "http://127.0.0.1:8080"]),
            Ok(ParsedArgs::Run(Source::Url(PollEndpoint::loopback(8080))))
        );
        assert_eq!(
            parse_args(["--url=http://127.0.0.1:9090/"]),
            Ok(ParsedArgs::Run(Source::Url(PollEndpoint::loopback(9090))))
        );
        assert_eq!(
            parse_args(["--url", "http://localhost:8080"]),
            Ok(ParsedArgs::Run(Source::Url(
                PollEndpoint::parse("http://localhost:8080").expect("valid endpoint")
            )))
        );

        assert!(parse_args(["--url"]).is_err());
        assert!(parse_args(["--url", "--demo"]).is_err());
        assert!(parse_args(["--url="]).is_err());
        assert!(parse_args(["--url", "https://127.0.0.1:8080"]).is_err());
        assert!(parse_args(["--url", "http://example.com:8080"]).is_err());
        assert!(parse_args(["--url", "http://127.0.0.1:0"]).is_err());
        assert!(parse_args(["--url", "http://127.0.0.1:8080/extra"]).is_err());
        assert!(parse_args(["--url", "http://127.0.0.1:8080", "--demo"]).is_err());
        assert!(parse_args(["--demo", "--url=http://127.0.0.1:8080"]).is_err());
    }

    #[test]
    fn status_model_fallback_prefers_model_then_engine() {
        assert_eq!(
            status_model(&json!({"model": "m", "engine": "e"})).as_deref(),
            Some("m")
        );
        assert_eq!(
            status_model(&json!({"model": "", "engine": {"model": "engine-model"}})).as_deref(),
            Some("engine-model")
        );
        assert_eq!(
            status_model(&json!({"engine": "vllm"})).as_deref(),
            Some("vllm")
        );
        assert_eq!(status_model(&json!({"engine": {"model": ""}})), None);
        assert_eq!(status_model(&json!("not an object")), None);
    }

    #[test]
    fn live_snapshot_maps_status_fallback_and_metrics_into_all_views() {
        let mut app = App::connecting(PollEndpoint::loopback(8080));
        assert_eq!(
            app.overview_options.connection_state,
            ConnectionState::Connecting
        );
        assert_eq!(app.monitor.connection_state.as_deref(), Some("connecting"));
        let waiting = render_text(&mut app, 120, 28);
        assert!(contains_line(&waiting, "[CONNECTING]"));
        assert!(contains_line(
            &waiting,
            "connecting to http://127.0.0.1:8080  refresh every 2s"
        ));

        let status = json!({"service": "bitinf", "model": "status-model", "engine": "stub"});
        let metrics = json!({
            "time": now_unix(),
            "live": {"state": "idle"}
        });
        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            status, metrics,
        )));
        assert_eq!(app.overview.model.as_deref(), Some("status-model"));
        assert_eq!(app.monitor.model.as_deref(), Some("status-model"));
        assert!(app.connect.model.as_deref() == Some("status-model"));
        assert_eq!(
            app.overview_options.connection_state,
            ConnectionState::Connected
        );
        assert_eq!(app.monitor.connection_state.as_deref(), Some("connected"));
        assert!(app.has_data);
        assert_eq!(app.error_text(), None);
        assert_eq!(app.poll.successes(), 1);
        let overview = render_text(&mut app, 120, 28);
        assert!(contains_line(&overview, "[LIVE]"));
        assert!(contains_line(&overview, "status-model"));
        assert!(contains_line(
            &overview,
            "live http://127.0.0.1:8080  refresh every 2s"
        ));

        assert!(!handle_key(&mut app, press(KeyCode::Char('2'))));
        let monitor = render_text(&mut app, 120, 28);
        assert!(contains_line(&monitor, "LIVE"));
        assert!(contains_line(&monitor, "status-model"));

        assert!(!handle_key(&mut app, press(KeyCode::Char('7'))));
        let connect = render_text(&mut app, 120, 28);
        assert!(contains_line(&connect, "http://127.0.0.1:8080/v1"));
        assert!(contains_line(&connect, "model status-model"));
    }

    #[test]
    fn poll_failures_keep_last_snapshot_show_error_and_recover() {
        use bitinf_tui::poll::{PollError, PollSnapshot};

        let mut app = App::connecting(PollEndpoint::loopback(8080));
        app.apply_poll_outcome(PollOutcome::Failure(PollError::ConnectionRefused));
        assert!(!app.has_data);
        assert_eq!(
            app.overview_options.connection_state,
            ConnectionState::Disconnected
        );
        assert_eq!(
            app.monitor.connection_state.as_deref(),
            Some("disconnected")
        );
        assert_eq!(
            app.error_text().as_deref(),
            Some("telemetry connection refused")
        );
        let failed = render_text(&mut app, 120, 28);
        assert!(contains_line(
            &failed,
            "telemetry error: telemetry connection refused  (retrying every 2s)"
        ));

        let reading = json!({
            "time": now_unix(),
            "engine": {"model": "live-model", "max_context": 65536},
            "live": {
                "state": "reading",
                "prompt_read": 10,
                "prompt_total": 100,
                "prompt_tokens": 10,
                "generated": 0,
                "max_tokens": 50
            }
        });
        app.apply_poll_outcome(PollOutcome::Success(PollSnapshot::new(
            json!({"model": "live-model"}),
            reading,
        )));
        assert_eq!(app.error_text(), None);
        assert_eq!(
            app.overview_options.connection_state,
            ConnectionState::Connected
        );
        assert_eq!(app.overview.progress_done, Some(10.0));
        assert_eq!(app.overview.progress_total, Some(100.0));
        assert_eq!(app.overview.context_max, Some(65536.0));
        assert_eq!(app.connect.context, Some(65536));

        // A later transport failure shows STALE and keeps the last good data.
        app.apply_poll_outcome(PollOutcome::Failure(PollError::Timeout));
        assert_eq!(
            app.overview_options.connection_state,
            ConnectionState::Stale
        );
        assert_eq!(app.monitor.connection_state.as_deref(), Some("stale"));
        assert_eq!(app.overview.progress_done, Some(10.0));
        assert_eq!(app.overview.context_max, Some(65536.0));
        let stale = render_text(&mut app, 120, 28);
        assert!(contains_line(&stale, "[STALE]"));
        assert!(contains_line(
            &stale,
            "telemetry error: telemetry request timed out  (showing last sample; retrying every 2s)"
        ));
        assert!(contains_line(&stale, "Reading prompt"));
        assert!(!handle_key(&mut app, press(KeyCode::Char('2'))));
        let stale_monitor = render_text(&mut app, 120, 28);
        assert!(contains_line(&stale_monitor, "STALE"));
        assert!(contains_line(&stale_monitor, "live-model"));

        // A fetched but unusable /metrics body is reported without panicking
        // and is treated as stale rather than replacing the good snapshot.
        app.apply_poll_outcome(PollOutcome::Success(PollSnapshot::new(
            json!({"model": "next-model"}),
            json!({"live": [], "engine": {"model": "next-model"}}),
        )));
        assert!(app.poll.error().is_none());
        assert_eq!(
            app.map_error.as_deref(),
            Some("metrics JSON must be an object with a `live` object")
        );
        assert_eq!(app.overview.model.as_deref(), Some("live-model"));
        assert_eq!(
            app.overview_options.connection_state,
            ConnectionState::Stale
        );
        let bad = render_text(&mut app, 120, 28);
        assert!(contains_line(
            &bad,
            "telemetry error: metrics JSON must be an object with a `live` object"
        ));

        // The next good snapshot replaces the data and clears both error paths.
        let generated = json!({
            "time": now_unix(),
            "engine": {"model": "next-model", "max_context": 4096},
            "live": {
                "state": "generating",
                "generated": 7,
                "max_tokens": 20,
                "prompt_tokens": 3
            }
        });
        app.apply_poll_outcome(PollOutcome::Success(PollSnapshot::new(
            json!({"model": "next-model"}),
            generated,
        )));
        assert_eq!(app.error_text(), None);
        assert_eq!(app.map_error, None);
        assert_eq!(
            app.overview_options.connection_state,
            ConnectionState::Connected
        );
        assert_eq!(app.overview.model.as_deref(), Some("next-model"));
        assert_eq!(app.overview.progress_done, Some(7.0));
        assert_eq!(app.overview.context_max, Some(4096.0));
        assert_eq!(app.poll.consecutive_failures(), 0);
        assert!(!handle_key(&mut app, press(KeyCode::Char('1'))));
        let recovered = render_text(&mut app, 120, 28);
        assert!(contains_line(&recovered, "[LIVE]"));
        assert!(contains_line(&recovered, "next-model"));

        // An unusable first snapshot leaves the UI DISCONNECTED with an error.
        let mut empty = App::connecting(PollEndpoint::loopback(8080));
        empty.apply_poll_outcome(PollOutcome::Success(PollSnapshot::new(
            json!({}),
            json!({"live": 1}),
        )));
        assert!(!empty.has_data);
        assert_eq!(
            empty.overview_options.connection_state,
            ConnectionState::Disconnected
        );
        let never = render_text(&mut empty, 120, 28);
        assert!(contains_line(
            &never,
            "telemetry error: metrics JSON must be an object with a `live` object"
        ));
    }

    #[test]
    fn live_poll_end_to_end_uses_poll_client_against_loopback_fixture() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback stub");
        let port = listener.local_addr().expect("stub address").port();
        let handle = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept poll request");
                let mut request = Vec::new();
                let mut buffer = [0u8; 1024];
                while !request.windows(4).any(|window| window == b"\r\n\r\n") {
                    let read = stream.read(&mut buffer).expect("read poll request");
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&buffer[..read]);
                }
                let request_line = String::from_utf8_lossy(&request);
                let body = if request_line.starts_with("GET /v1/status ") {
                    r#"{"service":"bitinf","model":"stub-status-model","engine":"stub-engine","uptime_s":12}"#
                        .to_string()
                } else if request_line.starts_with("GET /metrics ") {
                    format!(
                        r#"{{"time":{},"engine":{{"model":"IQ4","max_context":65536,"expert_slots":10,"experts":20,"expert_cache_mib":1024}},"live":{{"state":"generating","queued":0,"prompt_tokens":100,"generated":5,"max_tokens":100,"tok_s":12.5,"prefill_tok_s_mean":300.0}},"hardware":{{"gpu_util":50,"gpu_mem_used":1073741824,"gpu_mem_total":2147483648,"gpu_temp":60,"gpu_power":100,"gpu_power_limit":200,"ram_used":2147483648,"ram_total":4294967296}},"hardware_static":{{"gpu_name":"Stub GPU","gpu_count":1}},"rates":{{"aggregate_output_tok_s":12.5,"prefill_tok_s":300.0,"answer_tok_s":12.5}},"requests":[]}}"#,
                        now_unix()
                    )
                } else {
                    String::new()
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                stream
                    .write_all(response.as_bytes())
                    .expect("write poll response");
            }
        });

        let endpoint = PollEndpoint::loopback(port);
        let client = PollClient::from_endpoint(endpoint).with_timeout(Duration::from_secs(2));
        let outcome = client.poll();
        handle.join().expect("stub thread finishes");
        assert!(outcome.is_success(), "poll outcome: {outcome:?}");

        let mut app = App::connecting(endpoint);
        app.apply_poll_outcome(outcome);
        assert_eq!(app.error_text(), None);
        assert_eq!(app.poll.successes(), 1);
        assert_eq!(app.overview.model.as_deref(), Some("IQ4"));
        assert_eq!(app.monitor.model.as_deref(), Some("IQ4"));
        assert_eq!(app.monitor.devices.len(), 1);
        assert_eq!(app.monitor.devices[0].name.as_deref(), Some("Stub GPU"));
        assert_eq!(app.monitor.devices[0].util, Some(50.0));
        assert_eq!(
            app.overview.state,
            bitinf_tui::overview::OverviewState::Generating
        );
        assert_eq!(app.overview.progress_done, Some(5.0));
        assert_eq!(app.overview.context_max, Some(65536.0));
        assert_eq!(
            app.overview_options.connection_state,
            ConnectionState::Connected
        );
        assert_eq!(app.connect.url, format!("http://127.0.0.1:{port}"));
        let text = render_text(&mut app, 120, 32);
        assert!(contains_line(&text, "[LIVE]"));
        assert!(contains_line(&text, "IQ4"));
        assert!(contains_line(
            &text,
            &format!("live http://127.0.0.1:{port}  refresh every 2s")
        ));
        assert!(contains_line(&text, "Stub GPU"));
    }

    #[test]
    fn keyboard_navigation_uses_shell_and_q_quits() {
        let mut app = demo_app();
        assert_eq!(app.shell.view(), View::Overview);

        for (key, expected) in [
            ('2', View::Serving),
            ('3', View::Requests),
            ('4', View::Engine),
            ('5', View::Hardware),
            ('6', View::Logs),
            ('7', View::Connect),
        ] {
            assert!(!handle_key(&mut app, press(KeyCode::Char(key))));
            assert_eq!(app.shell.view(), expected);
        }

        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert_eq!(app.shell.view(), View::Logs);
        assert!(!handle_key(&mut app, press(KeyCode::Char('1'))));
        assert_eq!(app.shell.view(), View::Overview);
        assert!(!handle_key(&mut app, press(KeyCode::Left)));
        assert_eq!(app.shell.view(), View::Connect);
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert_eq!(app.shell.view(), View::Overview);

        assert!(!handle_key(&mut app, press(KeyCode::Char('7'))));
        assert_eq!(app.shell.view(), View::Connect);
        assert!(!app.show_key);
        assert!(!handle_key(&mut app, press(KeyCode::Char('k'))));
        assert!(app.show_key);

        assert!(handle_key(&mut app, press(KeyCode::Char('q'))));
        assert!(handle_key(
            &mut app,
            KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
        ));
    }
    fn active_and_recent_metrics() -> Value {
        json!({
            "time": DEMO_NOW,
            "engine": {"model": "filter-model", "max_context": 4096},
            "live": {
                "state": "generating",
                "requests": [
                    {"id": "live-alpha", "state": "generating", "slot": 0, "group": 0,
                     "prompt_tokens": 100, "generated": 5, "tok_s": 10.0,
                     "queued_at": DEMO_NOW - 2.0, "admitted_at": DEMO_NOW - 1.5,
                     "first_engine_token_s": 0.2},
                    {"id": "live-beta", "state": "reading", "slot": 1, "group": 1,
                     "prompt_tokens": 50, "prompt_read": 10}
                ]
            },
            "requests": [
                {"id": "done-alpha", "time": DEMO_NOW - 1.0, "finish": "stop",
                 "prompt_tokens": 20, "output_tokens": 5, "duration_s": 1.0},
                {"id": "done-beta", "time": DEMO_NOW - 2.0, "finish": "error", "error": true,
                 "prompt_tokens": 10, "output_tokens": 0, "duration_s": 0.5}
            ]
        })
    }

    fn activity_metrics(count: usize) -> Value {
        let events: Vec<Value> = (0..count)
            .map(|index| {
                let finished = index % 2 == 1;
                json!({
                    "seq": index + 1,
                    "at": DEMO_NOW + index as f64,
                    "request_id": format!("req-{:02}", index % 4),
                    "event": if finished { "finished" } else { "queued" },
                    "outcome": if finished { json!("stop") } else { Value::Null }
                })
            })
            .collect();
        json!({
            "time": DEMO_NOW,
            "engine": {"model": "log-model"},
            "live": {"state": "idle"},
            "activity": {"last_seq": count, "events": events}
        })
    }

    fn connect_metrics() -> Value {
        let mut metrics: Value = serde_json::from_str(DEMO_METRICS).expect("valid demo metrics");
        metrics["connect"] = json!({
            "url": "http://127.0.0.1:9000",
            "urls": ["http://127.0.0.1:9000", "http://192.168.1.5:9000"],
            "lan_url": "http://192.168.1.5:9000",
            "key": "sk-bitinf-abcdefghijklmnop",
            "model": "qwen3-connect",
            "context": 32768
        });
        metrics
    }

    fn render_buffer(app: &mut App, width: u16, height: u16) -> ratatui::buffer::Buffer {
        let backend = TestBackend::new(width, height);
        let mut terminal = Terminal::new(backend).expect("test terminal");
        terminal
            .draw(|frame| render_app(frame, app))
            .expect("frame draws");
        terminal.backend().buffer().clone()
    }

    #[test]
    fn request_filter_selection_and_detail_scroll_keys() {
        let metrics = active_and_recent_metrics();
        let mut app = App::from_metrics(&metrics, true).expect("fixture app");
        assert!(!handle_key(&mut app, press(KeyCode::Char('3'))));
        assert_eq!(app.shell.view(), View::Requests);

        let rendered = render_text(&mut app, 110, 20);
        assert!(contains_line(&rendered, "> LIVE  live-alpha"));
        assert!(contains_line(&rendered, "LIVE  live-beta"));
        assert!(contains_line(&rendered, "DONE  done-alpha"));
        assert!(contains_line(&rendered, "DONE  done-beta"));
        assert!(contains_line(&rendered, "Requests 1-4 of 4"));

        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.selected, 1);
        assert_eq!(app.selected_identity.as_deref(), Some("live:live-beta"));
        assert!(contains_line(
            &render_text(&mut app, 110, 20),
            "> LIVE  live-beta"
        ));

        // Detail is a scrollable modal pane. The short terminal makes the six
        // detail rows taller than the inner area, so Down/PgDn must move it.
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        assert!(app.detail);
        let detail_render = render_text(&mut app, 110, 7);
        assert!(contains_line(
            &detail_render,
            "REQUEST DETAIL  (live, read only)"
        ));
        assert!(contains_line(&detail_render, "ID live-beta"));
        assert!(app.detail_scroll_max >= 1, "detail should overflow");
        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.detail_scroll, 1);
        assert!(contains_line(
            &render_text(&mut app, 110, 7),
            "Detail scroll 2"
        ));
        assert!(!handle_key(&mut app, press(KeyCode::PageDown)));
        assert!(app.detail_scroll >= 1);
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        assert!(!app.detail);
        assert_eq!(app.detail_scroll, 0);

        // `/` captures every printable key, including q, until Enter.
        assert!(!handle_key(&mut app, press(KeyCode::Char('/'))));
        assert!(app.filter_input.is_some());
        for ch in "beta".chars() {
            assert!(!handle_key(&mut app, press(KeyCode::Char(ch))));
        }
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        assert_eq!(app.filter_text, "beta");
        assert_eq!(app.selected, 0);
        let filtered = render_text(&mut app, 110, 20);
        assert!(contains_line(&filtered, "> LIVE  live-beta"));
        assert!(contains_line(&filtered, "DONE  done-beta"));
        assert!(!contains_line(&filtered, "live-alpha"));
        assert!(!contains_line(&filtered, "done-alpha"));
        assert!(contains_line(&filtered, "Filter: beta"));
        assert!(contains_line(&filtered, "Requests 1-2 of 2"));

        // Esc clears the applied filter and returns the full request list.
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert!(app.filter_text.is_empty());
        assert_eq!(app.selected, 0);
        assert!(contains_line(
            &render_text(&mut app, 110, 20),
            "> LIVE  live-alpha"
        ));

        // A filter that matches nothing names the filter instead of an empty screen.
        assert!(!handle_key(&mut app, press(KeyCode::Char('/'))));
        for ch in "zzz".chars() {
            assert!(!handle_key(&mut app, press(KeyCode::Char(ch))));
        }
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        assert_eq!(app.filter_text, "zzz");
        let empty = render_text(&mut app, 110, 20);
        assert!(contains_line(&empty, "No requests match this filter (zzz)"));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert!(app.filter_text.is_empty());

        // While the filter editor is open, q is text rather than quit.
        assert!(!handle_key(&mut app, press(KeyCode::Char('/'))));
        assert!(!handle_key(&mut app, press(KeyCode::Char('q'))));
        assert_eq!(app.filter_input.as_deref(), Some("q"));
        assert!(!handle_key(&mut app, press(KeyCode::Backspace)));
        assert_eq!(app.filter_input.as_deref(), Some(""));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert!(app.filter_input.is_none());
    }

    #[test]
    fn logs_follow_paging_survives_live_events_and_filters() {
        let mut app = App::from_metrics(&activity_metrics(25), true).expect("activity app");
        assert!(!handle_key(&mut app, press(KeyCode::Char('6'))));
        assert_eq!(app.shell.view(), View::Logs);
        assert!(app.logs_follow);

        let latest = render_text(&mut app, 110, 20);
        assert!(contains_line(&latest, "#25"));
        assert!(contains_line(
            &latest,
            "Logs 16-25 of 25  page 1/3  [FOLLOW]"
        ));
        assert!(contains_line(&latest, "f follow  End latest"));

        assert!(!handle_key(&mut app, press(KeyCode::PageUp)));
        assert_eq!(app.logs_page, 1);
        assert!(!app.logs_follow);
        let older = render_text(&mut app, 110, 20);
        assert!(contains_line(&older, "Logs 6-15 of 25  page 2/3  [PAUSED]"));
        assert!(!contains_line(&older, "#25"));

        // New events arrive while paused: the page stays paused, not forced to latest.
        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            activity_metrics(27),
        )));
        assert_eq!(app.logs_page, 1);
        assert!(!app.logs_follow);
        let still_paused = render_text(&mut app, 110, 20);
        assert!(contains_line(
            &still_paused,
            "Logs 8-17 of 27  page 2/3  [PAUSED]"
        ));
        assert!(!contains_line(&still_paused, "#27"));

        assert!(!handle_key(&mut app, press(KeyCode::End)));
        assert_eq!(app.logs_page, 0);
        assert!(app.logs_follow);
        assert!(contains_line(&render_text(&mut app, 110, 20), "#27"));

        // While following, a live poll jumps back to the newest page.
        assert!(!handle_key(&mut app, press(KeyCode::PageUp)));
        assert!(!app.logs_follow);
        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            activity_metrics(28),
        )));
        assert_eq!(app.logs_page, 1);
        assert!(!handle_key(&mut app, press(KeyCode::End)));
        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            activity_metrics(29),
        )));
        assert_eq!(app.logs_page, 0);
        assert!(app.logs_follow);
        assert!(contains_line(&render_text(&mut app, 110, 20), "#29"));

        assert!(!handle_key(&mut app, press(KeyCode::Char('/'))));
        for ch in "finished".chars() {
            assert!(!handle_key(&mut app, press(KeyCode::Char(ch))));
        }
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let filtered = render_text(&mut app, 110, 20);
        assert!(contains_line(&filtered, "Filter: finished"));
        assert!(contains_line(&filtered, "#28"));
        assert!(!filtered.iter().any(|line| line.contains("queued")));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert!(app.filter_text.is_empty());
        assert!(!handle_key(&mut app, press(KeyCode::Char('f'))));
        assert!(!app.logs_follow);
        assert!(!handle_key(&mut app, press(KeyCode::Char('f'))));
        assert!(app.logs_follow);
        assert_eq!(app.logs_page, 0);
    }

    #[test]
    fn connect_app_selection_preview_and_key_reveal() {
        let metrics = connect_metrics();
        let mut app = App::from_metrics(&metrics, true).expect("connect app");
        assert_eq!(app.connect.url, "http://127.0.0.1:9000");
        assert!(!handle_key(&mut app, press(KeyCode::Char('7'))));
        assert_eq!(app.shell.view(), View::Connect);
        assert_eq!(app.connect_app, 0);

        let first = render_text(&mut app, 110, 32);
        assert!(contains_line(&first, "> OpenCode"));
        assert!(contains_line(
            &first,
            "OpenCode setup   ~/.config/opencode/opencode.json"
        ));
        assert!(contains_line(
            &first,
            "\"baseURL\": \"http://127.0.0.1:9000/v1\""
        ));
        assert!(contains_line(&first, "sk-bitinf-••••"));
        assert!(!contains_line(&first, "sk-bitinf-abcdefghijklmnop"));
        assert!(contains_line(&first, "http://192.168.1.5:9000/v1"));

        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.connect_app, 1);
        let codex = render_text(&mut app, 110, 32);
        assert!(contains_line(&codex, "> Codex CLI"));
        assert!(contains_line(
            &codex,
            "base_url = \"http://127.0.0.1:9000/v1\""
        ));
        assert!(!contains_line(&codex, "sk-bitinf-abcdefghijklmnop"));

        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.connect_app, 2);
        let claude = render_text(&mut app, 110, 32);
        assert!(contains_line(&claude, "> Claude Code"));
        assert!(contains_line(
            &claude,
            "\"ANTHROPIC_BASE_URL\": \"http://127.0.0.1:9000\""
        ));
        assert!(contains_line(
            &claude,
            "\"ANTHROPIC_MODEL\": \"qwen3-connect\""
        ));
        assert!(!contains_line(&claude, "sk-bitinf-abcdefghijklmnop"));

        assert!(!handle_key(&mut app, press(KeyCode::Char('k'))));
        assert!(app.show_key);
        let revealed = render_text(&mut app, 110, 32);
        assert!(contains_line(
            &revealed,
            "\"ANTHROPIC_AUTH_TOKEN\": \"sk-bitinf-abcdefghijklmnop\""
        ));
        assert!(contains_line(&revealed, "key sk-bitinf-abcdefghijklmnop"));

        assert!(!handle_key(&mut app, press(KeyCode::End)));
        assert_eq!(app.connect_app, connect::connect_app_count() - 1);
        let built_in = render_text(&mut app, 110, 32);
        assert!(contains_line(&built_in, "> DeepSeek Harness"));
        assert!(contains_line(
            &built_in,
            "Built into DeepSeek Harness; nothing to write."
        ));

        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert_eq!(app.shell.view(), View::Overview);
        assert!(!app.show_key);
    }

    #[test]
    fn help_theme_and_colour_toggles_change_the_frame() {
        let mut app = demo_app();
        app.color = true;
        app.theme = ThemeChoice::Terminal;
        let terminal = render_buffer(&mut app, 80, 24);
        assert!(matches!(
            terminal[(0, 0)].style().bg,
            None | Some(Color::Reset)
        ));
        assert!(matches!(
            terminal[(0, 0)].style().fg,
            None | Some(Color::Reset)
        ));

        assert!(!handle_key(&mut app, press(KeyCode::Char('t'))));
        assert_eq!(app.theme, ThemeChoice::Dark);
        let dark = render_buffer(&mut app, 80, 24);
        assert_eq!(
            dark[(0, 0)].style().bg,
            Some(Color::Rgb(14, 17, 19)),
            "dark theme paints the frame background"
        );

        assert!(!handle_key(&mut app, press(KeyCode::Char('c'))));
        assert!(!app.color);
        let mono = render_buffer(&mut app, 80, 24);
        assert!(matches!(mono[(0, 0)].style().bg, None | Some(Color::Reset)));
        assert!(matches!(mono[(0, 0)].style().fg, None | Some(Color::Reset)));

        assert!(!handle_key(&mut app, press(KeyCode::Char('c'))));
        assert!(app.color);
        assert!(!handle_key(&mut app, press(KeyCode::Char('t'))));
        assert_eq!(app.theme, ThemeChoice::Light);
        let light = render_buffer(&mut app, 80, 24);
        assert_eq!(light[(0, 0)].style().bg, Some(Color::Rgb(249, 250, 251)));
        assert!(!handle_key(&mut app, press(KeyCode::Char('t'))));
        assert_eq!(app.theme, ThemeChoice::Terminal);

        assert!(!handle_key(&mut app, press(KeyCode::Char('?'))));
        assert!(app.help_is_open(Instant::now()));
        let help = render_text(&mut app, 100, 30);
        assert!(contains_line(&help, "Help (? / F1 closes)"));
        assert!(contains_line(&help, "cycle theme (terminal, dark, light)"));
        assert!(contains_line(&help, "filter requests and logs"));
        assert!(!handle_key(&mut app, press(KeyCode::F(1))));
        assert!(!app.help_is_open(Instant::now()));
        assert!(!handle_key(&mut app, press(KeyCode::F(1))));
        assert!(app.help_is_open(Instant::now()));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert!(!app.help_is_open(Instant::now()));

        // The 15-second help timer auto-dismisses without a key.
        assert!(!handle_key(&mut app, press(KeyCode::Char('?'))));
        app.help_until = Some(Instant::now() - Duration::from_secs(1));
        let expired = render_text(&mut app, 100, 30);
        assert!(!contains_line(&expired, "Help (? / F1 closes)"));
        assert!(!app.help_is_open(Instant::now()));
    }

    #[test]
    fn test_backend_snapshot_covers_all_seven_bound_views() {
        let mut app = demo_app();
        let expectations = [
            ('1', View::Overview, "Overview"),
            ('2', View::Serving, "Serving"),
            ('3', View::Requests, "Requests"),
            ('4', View::Engine, "Engine"),
            ('5', View::Hardware, "Hardware"),
            ('6', View::Logs, "Logs"),
            ('7', View::Connect, "Connect"),
        ];
        for (key, view, title) in expectations {
            let header = format!("{}  {title}", shell::BRAND);
            assert!(!handle_key(&mut app, press(KeyCode::Char(key))));
            assert_eq!(app.shell.view(), view);
            let first = render_text(&mut app, 100, 30);
            let second = render_text(&mut app, 100, 30);
            assert_eq!(first, second, "{view:?} rendering must be deterministic");
            assert_eq!(first.len(), 30);
            assert!(first.iter().all(|line| line.chars().count() <= 100));
            assert!(contains_line(&first, &header), "{view:?} header missing");
            assert!(
                app.view_model.payload(view).is_some(),
                "{view:?} must bind through the shared ViewModel"
            );
        }
        assert!(!handle_key(&mut app, press(KeyCode::Char('3'))));
        assert!(contains_line(&render_text(&mut app, 100, 30), "> DONE  a"));
        assert!(!handle_key(&mut app, press(KeyCode::Char('5'))));
        assert!(contains_line(
            &render_text(&mut app, 100, 30),
            "> GPU 0  RTX 5070"
        ));
        assert!(!handle_key(&mut app, press(KeyCode::Char('7'))));
        let connect = render_text(&mut app, 100, 30);
        assert!(contains_line(&connect, "Connect an app"));
        assert!(contains_line(&connect, "> OpenCode"));
    }

    #[test]
    fn refresh_key_requests_a_live_poll_and_reports_fixture_mode() {
        let mut live = App::connecting(PollEndpoint::loopback(8080));
        assert!(!handle_key(&mut live, press(KeyCode::Char('r'))));
        assert!(live.take_refresh_request());
        assert!(!live.take_refresh_request());

        let mut fixture = demo_app();
        assert!(!handle_key(&mut fixture, press(KeyCode::Char('r'))));
        assert!(!fixture.take_refresh_request());
        assert_eq!(
            fixture.selection_notice.as_deref(),
            Some("Refresh is available in --url mode")
        );
    }

    #[test]
    fn live_poll_restores_request_selection_from_live_to_recent() {
        let first = json!({
            "time": DEMO_NOW,
            "engine": {"model": "identity-model"},
            "live": {"state": "generating", "requests": [
                {"id": "tracked-1", "state": "generating", "slot": 0, "group": 0,
                 "prompt_tokens": 10, "generated": 2}
            ]},
            "requests": []
        });
        let second = json!({
            "time": DEMO_NOW + 2.0,
            "engine": {"model": "identity-model"},
            "live": {"state": "idle", "requests": []},
            "requests": [
                {"id": "tracked-1", "time": DEMO_NOW + 1.0, "finish": "stop",
                 "prompt_tokens": 10, "output_tokens": 5, "duration_s": 1.0}
            ]
        });
        let mut app = App::from_metrics(&first, true).expect("initial app");
        assert!(!handle_key(&mut app, press(KeyCode::Char('3'))));
        assert!(contains_line(
            &render_text(&mut app, 100, 20),
            "> LIVE  tracked-1"
        ));
        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.selected_identity.as_deref(), Some("live:tracked-1"));

        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            second,
        )));
        assert_eq!(app.selected_identity.as_deref(), Some("recent:tracked-1"));
        assert_eq!(app.selected, 0);
        assert!(contains_line(
            &render_text(&mut app, 100, 20),
            "> DONE  tracked-1"
        ));
        assert_eq!(app.selection_notice, None);

        // A row that disappeared closes detail and reports the loss rather than
        // pointing at an unrelated row.
        let third = json!({
            "time": DEMO_NOW + 4.0,
            "engine": {"model": "identity-model"},
            "live": {"state": "idle", "requests": []},
            "requests": [
                {"id": "other-1", "time": DEMO_NOW + 3.0, "finish": "stop",
                 "prompt_tokens": 1, "output_tokens": 1, "duration_s": 0.1}
            ]
        });
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        assert!(app.detail);
        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            third,
        )));
        assert!(!app.detail);
        assert_eq!(
            app.selection_notice.as_deref(),
            Some("No longer retained; select another row")
        );
        assert_eq!(app.selected_identity, None);
    }
    fn serving_metrics() -> Value {
        let mut metrics = active_and_recent_metrics();
        metrics["live"]["parallel"] = json!(2);
        metrics["live"]["slots"] = json!([
            {"slot": 0, "group": 0, "state": "decoding", "request_id": "live-alpha",
             "prompt_tokens": 100, "prompt_read": 100, "generated": 10,
             "held_tokens": 110, "elapsed_s": 2.0, "tok_s": 12.5},
            {"slot": 1, "group": 1, "state": "reading", "request_id": "live-beta",
             "prompt_tokens": 50, "prompt_read": 20, "generated": 0,
             "held_tokens": 20, "elapsed_s": 0.5}
        ]);
        metrics["hardware"] = json!({
            "cpu_pct": 12,
            "ram_used": 4.0 * 1024.0 * 1024.0 * 1024.0,
            "ram_total": 16.0 * 1024.0 * 1024.0 * 1024.0,
            "gpus": [
                {"index": 0, "name": "RTX Fixture A", "mem_used": 4.0 * 1024.0 * 1024.0 * 1024.0,
                 "mem_total": 8.0 * 1024.0 * 1024.0 * 1024.0, "util": 60.0, "temp": 61.0,
                 "power": 180.0, "power_limit": 250.0, "pcie_gen": 4, "pcie_width": 16},
                {"index": 1, "name": "RTX Fixture B", "mem_used": 2.0 * 1024.0 * 1024.0 * 1024.0,
                 "mem_total": 8.0 * 1024.0 * 1024.0 * 1024.0, "util": 25.0, "temp": 55.0,
                 "power": 90.0, "power_limit": 250.0, "pcie_gen": 4, "pcie_width": 8}
            ]
        });
        metrics["hardware_static"] = json!({
            "gpu_name": "RTX Fixture", "gpu_count": 2, "cores": 8, "threads": 16
        });
        metrics["topology"] = json!({
            "mode": "split", "resolved": true, "selected_devices": [0, 1],
            "stages": [
                {"stage": 0, "device_index": 0, "layer_start": 0, "layer_end": 15},
                {"stage": 1, "device_index": 1, "layer_start": 16, "layer_end": 31}
            ]
        });
        metrics
    }

    fn fresh_temp_home(label: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "bitinf-tui-bin-{label}-{}-{stamp}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("temp home");
        path
    }

    fn serve_check_fixture() -> (String, thread::JoinHandle<()>) {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind check stub");
        let port = listener.local_addr().expect("stub address").port();
        let handle = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().expect("accept check request");
                let mut request = Vec::new();
                let mut buffer = [0u8; 2048];
                loop {
                    let read = stream.read(&mut buffer).expect("read check request");
                    if read == 0 {
                        break;
                    }
                    request.extend_from_slice(&buffer[..read]);
                    if let Some(header_end) =
                        request.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        let headers = String::from_utf8_lossy(&request[..header_end]);
                        let content_length = headers
                            .lines()
                            .find_map(|line| {
                                let (name, value) = line.split_once(':')?;
                                name.eq_ignore_ascii_case("content-length")
                                    .then(|| value.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        if request.len() >= header_end + 4 + content_length {
                            break;
                        }
                    }
                }
                let header_end = request
                    .windows(4)
                    .position(|window| window == b"\r\n\r\n")
                    .expect("request headers");
                let body = String::from_utf8_lossy(&request[header_end + 4..]);
                let response_body = if body.contains("get_weather") {
                    json!({"choices": [{"message": {"content": null, "tool_calls": [{
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}
                    }]}}]})
                } else {
                    json!({"choices": [{"message": {"content": "pong"}}]})
                };
                let payload = response_body.to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    payload.len(),
                    payload
                );
                stream
                    .write_all(response.as_bytes())
                    .expect("write check response");
            }
        });
        (format!("http://127.0.0.1:{port}"), handle)
    }

    #[test]
    fn serving_tabs_select_rows_and_open_pane_details() {
        let metrics = serving_metrics();
        let mut app = App::from_metrics(&metrics, true).expect("serving app");
        assert!(!handle_key(&mut app, press(KeyCode::Char('2'))));
        assert_eq!(app.shell.view(), View::Serving);
        assert_eq!(app.serving_pane, ServingPane::Devices);

        let devices = render_text(&mut app, 110, 24);
        assert!(contains_line(&devices, "Pane: Devices"));
        assert!(contains_line(&devices, "Devices 1-2 of 2"));
        assert!(contains_line(&devices, "> GPU 0  RTX Fixture A"));
        assert!(contains_line(&devices, "GPU 1  RTX Fixture B"));

        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.selected_identity.as_deref(), Some("serving-device:1"));
        assert!(contains_line(
            &render_text(&mut app, 110, 24),
            "> GPU 1  RTX Fixture B"
        ));
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let device_detail = render_text(&mut app, 110, 10);
        assert!(contains_line(&device_detail, "DEVICE DETAIL  (read only)"));
        assert!(contains_line(&device_detail, "GPU 1   RTX Fixture B"));
        assert!(contains_line(
            &device_detail,
            "Stage/layers 1:16-31 [engine log]"
        ));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert!(!app.detail);

        // Tab moves to the live request pane, with requests selected there.
        assert!(!handle_key(&mut app, press(KeyCode::Tab)));
        assert_eq!(app.serving_pane, ServingPane::Requests);
        assert_eq!(app.selected, 0);
        let requests = render_text(&mut app, 110, 24);
        assert!(contains_line(&requests, "Pane: Requests"));
        assert!(contains_line(&requests, "Requests 1-2 of 2"));
        assert!(contains_line(&requests, "> live-alpha"));
        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.selected_identity.as_deref(), Some("live:live-beta"));
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let request_detail = render_text(&mut app, 110, 10);
        assert!(contains_line(
            &request_detail,
            "REQUEST DETAIL  (live, read only)"
        ));
        assert!(contains_line(&request_detail, "ID live-beta"));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));

        // The Serving request pane shares the request filter.
        assert!(!handle_key(&mut app, press(KeyCode::Char('/'))));
        for ch in "beta".chars() {
            assert!(!handle_key(&mut app, press(KeyCode::Char(ch))));
        }
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let filtered = render_text(&mut app, 110, 24);
        assert!(contains_line(&filtered, "Pane: Requests"));
        assert!(contains_line(&filtered, "Requests 1-1 of 1"));
        assert!(contains_line(&filtered, "> live-beta"));
        assert!(!contains_line(&filtered, "live-alpha"));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));

        // Tab again reaches the slot groups pane and Enter shows slot details.
        assert!(!handle_key(&mut app, press(KeyCode::Tab)));
        assert_eq!(app.serving_pane, ServingPane::Groups);
        let groups = render_text(&mut app, 110, 24);
        assert!(contains_line(&groups, "Pane: Groups"));
        assert!(contains_line(&groups, "SLOT  STATE"));
        assert!(contains_line(&groups, "> S0"));
        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.selected_identity.as_deref(), Some("slot:1"));
        assert!(contains_line(&render_text(&mut app, 110, 24), "> S1"));
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let slot_detail = render_text(&mut app, 110, 10);
        assert!(contains_line(&slot_detail, "SLOT DETAIL  (read only)"));
        assert!(contains_line(&slot_detail, "Slot 1   Group 1"));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));

        // Live snapshots restore the slot selection by identity.
        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            serving_metrics(),
        )));
        assert_eq!(app.selected_identity.as_deref(), Some("slot:1"));
        assert_eq!(app.selected, 1);

        assert!(!handle_key(
            &mut app,
            KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT)
        ));
        assert_eq!(app.serving_pane, ServingPane::Requests);
    }

    #[test]
    fn logs_selection_detail_and_live_identity_restore() {
        let mut app = App::from_metrics(&activity_metrics(25), true).expect("logs app");
        assert!(!handle_key(&mut app, press(KeyCode::Char('6'))));
        assert!(app.logs_follow);
        assert_eq!(app.selected_identity.as_deref(), Some("log:25"));
        let latest = render_text(&mut app, 110, 20);
        assert!(contains_line(&latest, "> #25"));
        assert!(contains_line(
            &latest,
            "Logs 16-25 of 25  page 1/3  [FOLLOW]"
        ));

        assert!(!handle_key(&mut app, press(KeyCode::Up)));
        assert_eq!(app.selected_identity.as_deref(), Some("log:24"));
        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.selected_identity.as_deref(), Some("log:25"));

        // PgUp pauses on the previous page and keeps selection on that page.
        assert!(!handle_key(&mut app, press(KeyCode::PageUp)));
        assert_eq!(app.logs_page, 1);
        assert!(!app.logs_follow);
        assert_eq!(app.selected_identity.as_deref(), Some("log:15"));
        let older = render_text(&mut app, 110, 20);
        assert!(contains_line(&older, "> #15"));
        assert!(contains_line(&older, "Logs 6-15 of 25  page 2/3  [PAUSED]"));

        // The selected sequence survives new events while paused.
        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            activity_metrics(27),
        )));
        assert_eq!(app.selected_identity.as_deref(), Some("log:15"));
        assert_eq!(app.logs_page, 1);
        let paused = render_text(&mut app, 110, 20);
        assert!(contains_line(&paused, "> #15"));
        assert!(contains_line(
            &paused,
            "Logs 8-17 of 27  page 2/3  [PAUSED]"
        ));

        // Enter opens the complete event detail as a scrollable pane.
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let detail = render_text(&mut app, 110, 9);
        assert!(contains_line(&detail, "LOG EVENT DETAIL  (read only)"));
        assert!(contains_line(&detail, "Seq 15   Event queued"));
        assert!(contains_line(&detail, "Request req-02"));
        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert!(app.detail_scroll > 0 || app.detail_scroll_max == 0);
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));
        assert!(!app.detail);

        assert!(!handle_key(&mut app, press(KeyCode::Home)));
        assert!(!app.logs_follow);
        assert_eq!(app.selected_identity.as_deref(), Some("log:1"));
        let oldest = render_text(&mut app, 110, 20);
        assert!(contains_line(&oldest, "> #1"));
        assert!(contains_line(&oldest, "[PAUSED]"));

        assert!(!handle_key(&mut app, press(KeyCode::End)));
        assert!(app.logs_follow);
        assert_eq!(app.logs_page, 0);
        assert_eq!(app.selected_identity.as_deref(), Some("log:27"));
        assert!(contains_line(&render_text(&mut app, 110, 20), "> #27"));

        // Filtering resets to the newest matching event while following.
        assert!(!handle_key(&mut app, press(KeyCode::Char('/'))));
        for ch in "finished".chars() {
            assert!(!handle_key(&mut app, press(KeyCode::Char(ch))));
        }
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let filtered = render_text(&mut app, 110, 20);
        assert!(contains_line(&filtered, "Filter: finished"));
        assert!(contains_line(&filtered, "> #26"));
        assert!(!contains_line(&filtered, "#27"));
    }

    #[test]
    fn connect_copy_write_and_check_actions_work_from_keys() {
        let (url, handle) = serve_check_fixture();
        let mut metrics = connect_metrics();
        metrics["connect"]["url"] = Value::String(url);
        metrics["connect"]["urls"] = json!([]);
        metrics["connect"]["lan_url"] = Value::Null;
        let mut app = App::from_metrics(&metrics, true).expect("connect app");
        let home = fresh_temp_home("connect-actions");
        app.home_dir = home.clone();
        app.clipboard_terminal = false;
        assert!(!handle_key(&mut app, press(KeyCode::Char('7'))));

        // c copies the full OpenCode config, including the real key, via OSC 52.
        assert!(!handle_key(&mut app, press(KeyCode::Char('c'))));
        let copied = app.last_clipboard.as_deref().expect("clipboard payload");
        assert!(copied.contains("\"baseURL\": \"http://127.0.0.1:"));
        assert!(copied.contains("sk-bitinf-abcdefghijklmnop"));
        assert!(app
            .selection_notice
            .as_deref()
            .unwrap()
            .starts_with("Copied"));

        // w writes under the selected home directory; a second write is a no-op.
        assert!(!handle_key(&mut app, press(KeyCode::Char('w'))));
        let written = home.join(".config/opencode/opencode.json");
        assert!(written.is_file());
        let value: Value =
            serde_json::from_str(&std::fs::read_to_string(&written).unwrap()).unwrap();
        assert_eq!(
            value
                .pointer("/providers/bitinf/settings/apiKey")
                .and_then(Value::as_str),
            Some("sk-bitinf-abcdefghijklmnop")
        );
        assert_eq!(app.last_write.len(), 1);
        assert_eq!(app.last_write[0].action, "created");
        assert!(app.selection_notice.as_deref().unwrap().contains("created"));

        assert!(!handle_key(&mut app, press(KeyCode::Char('w'))));
        assert_eq!(app.last_write.len(), 1);
        assert_eq!(app.last_write[0].action, "unchanged");
        assert!(app
            .selection_notice
            .as_deref()
            .unwrap()
            .contains("unchanged"));

        // h runs the background prompt/tool check and the row reports Passed.
        assert!(!handle_key(&mut app, press(KeyCode::Char('h'))));
        assert_eq!(app.check_running.as_deref(), Some("opencode"));
        assert_eq!(
            app.connect_app_status(connect::connect_app(0)).0,
            "Checking..."
        );
        for _ in 0..200 {
            app.drain_checks();
            if app.check_rx.is_none() && app.check_running.is_none() {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        handle.join().expect("check stub finishes");
        let results = app.check_results.get("opencode").expect("check results");
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|result| result.ok), "{results:?}");
        assert_eq!(
            app.connect_app_status(connect::connect_app(0)).0,
            "Passed (2/2)"
        );
        let rendered = render_text(&mut app, 110, 32);
        assert!(contains_line(&rendered, "Passed (2/2)"));
        assert!(app
            .selection_notice
            .as_deref()
            .unwrap()
            .contains("2 of 2 checks passed"));

        // C keeps the colour toggle available on Connect.
        app.color = true;
        app.overview_options.color = true;
        assert!(!handle_key(&mut app, press(KeyCode::Char('C'))));
        assert!(!app.color);
        let _ = std::fs::remove_dir_all(&home);
    }
    #[test]
    fn freeze_keeps_the_display_and_unfreeze_applies_the_latest_poll() {
        let first = json!({
            "time": 1700000000.0,
            "engine": {"model": "frozen-first", "max_context": 4096},
            "live": {"state": "idle"},
            "requests": [{"id": "frozen-request-1", "time": 1699999999.0,
                          "finish": "stop", "prompt_tokens": 1, "output_tokens": 1,
                          "duration_s": 0.1}]
        });
        let second = json!({
            "time": 1700000002.0,
            "engine": {"model": "fresh-second", "max_context": 8192},
            "live": {"state": "idle"},
            "requests": [{"id": "fresh-request-2", "time": 1700000001.0,
                          "finish": "stop", "prompt_tokens": 2, "output_tokens": 2,
                          "duration_s": 0.2}]
        });
        let mut app = App::connecting(PollEndpoint::loopback(8080));
        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            first,
        )));
        assert!(contains_line(
            &render_text(&mut app, 110, 28),
            "frozen-first"
        ));

        assert!(!handle_key(&mut app, press(KeyCode::Char(' '))));
        assert!(app.frozen);
        let frozen = render_text(&mut app, 110, 28);
        assert!(contains_line(&frozen, "FROZEN"));
        assert!(contains_line(
            &frozen,
            "Frozen display; collection continues"
        ));
        assert!(contains_line(&frozen, "frozen-first"));
        assert!(!handle_key(&mut app, press(KeyCode::Char('3'))));
        assert!(contains_line(
            &render_text(&mut app, 110, 28),
            "frozen-request-1"
        ));

        app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
            json!({}),
            second.clone(),
        )));
        assert_eq!(app.overview.model.as_deref(), Some("frozen-first"));
        let still_frozen = render_text(&mut app, 110, 28);
        assert!(contains_line(&still_frozen, "frozen-request-1"));
        assert!(!contains_line(&still_frozen, "fresh-request-2"));
        assert!(app.poll.latest().is_some());

        assert!(!handle_key(&mut app, press(KeyCode::Char('1'))));
        assert!(!handle_key(&mut app, press(KeyCode::Char(' '))));
        assert!(!app.frozen);
        assert_eq!(app.overview.model.as_deref(), Some("fresh-second"));
        let resumed = render_text(&mut app, 110, 28);
        assert!(contains_line(&resumed, "fresh-second"));
        assert!(!contains_line(
            &resumed,
            "Frozen display; collection continues"
        ));
        assert!(!handle_key(&mut app, press(KeyCode::Char('3'))));
        assert!(contains_line(
            &render_text(&mut app, 110, 28),
            "fresh-request-2"
        ));

        app.browser_launcher = false;
        assert!(!handle_key(&mut app, press(KeyCode::Char('b'))));
        assert_eq!(
            app.selection_notice.as_deref(),
            Some("Open http://127.0.0.1:8080 in a browser (none could be started here)")
        );
    }

    #[test]
    fn detail_is_inline_at_standard_size_and_modal_on_compact_terminals() {
        let mut app = App::from_metrics(&active_and_recent_metrics(), true).expect("detail app");
        assert!(!handle_key(&mut app, press(KeyCode::Char('3'))));
        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        assert!(app.detail);

        let inline = render_text(&mut app, 100, 30);
        let text = inline.join("\n");
        assert!(text.contains("REQUEST DETAIL  (live, read only)"));
        assert!(text.contains("ID live-beta"));
        assert!(text.contains("Sample age"));
        assert!(text.contains("> LIVE  live-beta"));
        assert!(text.contains("Source legacy-metrics"));
        assert!(
            !inline.iter().any(|line| line.starts_with('┌')),
            "standard-size detail must be inline, not a modal: {text}"
        );

        let compact = render_text(&mut app, 100, 10);
        assert!(
            compact.iter().any(|line| line.contains("┌ Detail")),
            "compact terminals keep the scrollable modal: {}",
            compact.join("\n")
        );
        assert!(contains_line(&compact, "REQUEST DETAIL  (live, read only)"));
        assert!(app.detail);
    }

    #[test]
    fn display_cli_options_parse_apply_and_reject_bad_values() {
        let parsed = parse_args([
            "--demo",
            "--theme",
            "dark",
            "--color=never",
            "--glyphs",
            "ascii",
        ])
        .expect("display options parse");
        assert_eq!(
            parsed,
            ParsedArgs::RunWith {
                source: Source::Demo,
                display: DisplayOptions {
                    theme: Some(ThemeChoice::Dark),
                    color: ColorChoice::Never,
                    glyphs: GlyphChoice::Ascii,
                },
            }
        );
        assert!(parse_args(["--demo", "--theme", "neon"]).is_err());
        assert!(parse_args(["--demo", "--color", "sometimes"]).is_err());
        assert!(parse_args(["--demo", "--glyphs", "emoji"]).is_err());
        assert!(parse_args(["--demo", "--theme"]).is_err());
        assert_eq!(parse_theme("auto"), Ok(ThemeChoice::Terminal));
        assert_eq!(parse_glyphs("braille"), Ok(GlyphChoice::Braille));

        let mut app = demo_app();
        app.apply_display_options(&DisplayOptions {
            theme: Some(ThemeChoice::Dark),
            color: ColorChoice::Never,
            glyphs: GlyphChoice::Ascii,
        });
        assert_eq!(app.theme, ThemeChoice::Dark);
        assert!(!app.color);
        assert!(!app.overview_options.color);
        assert!(matches!(
            app.overview_options.glyphs,
            bitinf_tui::overview::Glyphs::Ascii
        ));
        app.apply_display_options(&DisplayOptions {
            theme: None,
            color: ColorChoice::Auto,
            glyphs: GlyphChoice::Braille,
        });
        assert_eq!(app.spark_glyphs(), SparkGlyphs::Braille);
        assert_eq!(
            parse_args(["--demo"]),
            Ok(ParsedArgs::Run(Source::Demo)),
            "no display options keeps the existing parser representation"
        );
    }

    #[test]
    fn help_wraps_at_key_boundaries_and_fits_narrow_terminals() {
        let mut app = demo_app();
        assert!(!handle_key(&mut app, press(KeyCode::Char('?'))));
        let rendered = render_text(&mut app, 60, 16);
        assert!(rendered.iter().all(|line| line.chars().count() <= 60));
        for item in HELP_ITEMS {
            assert!(
                rendered.iter().any(|line| line.contains(item)),
                "help item missing at 60x16: {item:?}\n{}",
                rendered.join("\n")
            );
        }
        let wrapped = help_wrapped(60);
        assert!(wrapped.len() > 1, "narrow help should wrap");
        assert!(wrapped.iter().all(|line| line.chars().count() <= 58));
    }
    fn wide_metrics(step: u32) -> Value {
        let step_f = f64::from(step);
        let gib = 1024.0 * 1024.0 * 1024.0;
        json!({
            "time": DEMO_NOW + step_f,
            "instance": {"id": "wide-instance"},
            "engine": {"model": "wide-model", "max_context": 8192, "batch_groups": 2},
            "live": {
                "state": "generating", "running": 2, "queued": 1, "waiting": 0,
                "parallel": 2, "tok_s": 40.0 + step_f * 5.0
            },
            "work": {
                "active": 2, "occupied_slots": 2, "slots_effective": 2,
                "groups": 2, "queued": 1, "waiting": 0, "oldest_queue_s": 1.5,
                "effective_rows_window": 32.0 + step_f * 4.0,
                "batch_active_rows_window": 16.0 + step_f * 2.0,
                "batch_sample_windows": 3, "batch_sample_span_s": 1.0,
                "batch_sample_age_s": 0.2,
                "stage_in_flight": [
                    {"stage": 0, "percent": 75.0},
                    {"stage": 1, "percent": 50.0}
                ],
                "stage_sample_span_s": 1.0, "stage_sample_age_s": 0.2,
                "replica_batches": [
                    {"replica": 0, "effective_rows_window": 20.0 + step_f * 4.0,
                     "batch_active_rows_window": 10.0 + step_f,
                     "batch_sample_age_s": 0.2},
                    {"replica": 1, "effective_rows_window": 12.0 + step_f * 2.0,
                     "batch_active_rows_window": 6.0 + step_f,
                     "batch_sample_age_s": 0.2}
                ],
                "slots": [
                    {"slot": 0, "group": 0, "replica": 0, "state": "decoding",
                     "request_id": "wide-live-1", "prompt_tokens": 100,
                     "prompt_read": 100, "generated": 20, "held_tokens": 120,
                     "elapsed_s": 2.0, "tok_s": 30.0},
                    {"slot": 1, "group": 1, "replica": 1, "state": "reading",
                     "request_id": "wide-live-2", "prompt_tokens": 200,
                     "prompt_read": 50, "generated": 0, "held_tokens": 50}
                ],
                "requests": [
                    {"id": "wide-live-1", "state": "decoding", "slot": 0, "group": 0,
                     "replica": 0, "prompt_tokens": 100, "prompt_read": 100,
                     "generated": 20, "tok_s": 30.0,
                     "queued_at": DEMO_NOW + step_f - 1.0,
                     "admitted_at": DEMO_NOW + step_f - 0.5,
                     "first_engine_token_s": 0.2},
                    {"id": "wide-live-2", "state": "reading", "slot": 1, "group": 1,
                     "replica": 1, "prompt_tokens": 200, "prompt_read": 50}
                ]
            },
            "rates": {
                "aggregate_output_tok_s": 40.0 + step_f * 5.0,
                "prefill_tok_s": 500.0 + step_f * 10.0,
                "answer_tok_s": 35.0 + step_f * 4.0
            },
            "topology": {
                "mode": "replicas", "resolved": true, "selected_devices": [0, 1],
                "stages": [
                    {"stage": 0, "device_index": 0, "layer_start": 0, "layer_end": 9},
                    {"stage": 1, "device_index": 1, "layer_start": 10, "layer_end": 19}
                ]
            },
            "activity": {
                "last_seq": 4,
                "events": [
                    {"seq": 1, "at": DEMO_NOW + step_f - 2.0,
                     "request_id": "wide-live-1", "event": "queued"},
                    {"seq": 2, "at": DEMO_NOW + step_f - 1.0,
                     "request_id": "wide-live-1", "event": "reading"},
                    {"seq": 3, "at": DEMO_NOW + step_f - 0.5,
                     "request_id": "wide-live-2", "event": "queued"},
                    {"seq": 4, "at": DEMO_NOW + step_f,
                     "request_id": "wide-done-0", "event": "finished", "outcome": "stop"}
                ]
            },
            "hardware": {
                "cpu_pct": 12,
                "ram_used": 4.0 * gib, "ram_total": 16.0 * gib,
                "gpus": [
                    {"index": 0, "name": "GPU Wide A", "mem_used": 4.0 * gib,
                     "mem_total": 8.0 * gib, "util": 50.0 + step_f * 5.0,
                     "temp": 55.0 + step_f, "power": 180.0 + step_f,
                     "power_limit": 250.0, "pcie_gen": 4, "pcie_width": 16},
                    {"index": 1, "name": "GPU Wide B", "mem_used": 2.0 * gib,
                     "mem_total": 8.0 * gib, "util": 30.0 + step_f * 3.0,
                     "temp": 50.0 + step_f, "power": 90.0 + step_f,
                     "power_limit": 250.0, "pcie_gen": 4, "pcie_width": 8}
                ]
            },
            "hardware_static": {
                "gpu_name": "GPU Wide", "gpu_count": 2, "cores": 8, "threads": 16
            },
            "requests": [
                {"id": format!("wide-done-{step}"), "time": DEMO_NOW + step_f,
                 "finish": "stop", "prompt_tokens": 50 + step,
                 "reused": 10, "output_tokens": 5 + step,
                 "duration_s": 1.2, "first_engine_token_s": 0.3}
            ]
        })
    }

    fn wide_app_with_history() -> App {
        let mut app = App::from_metrics(&wide_metrics(0), true).expect("wide app");
        for step in 1..=4 {
            app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
                json!({}),
                wide_metrics(step),
            )));
        }
        app
    }

    #[test]
    fn wide_requests_page_renders_tables_and_expanded_selected_detail() {
        let mut app = wide_app_with_history();
        assert!(!handle_key(&mut app, press(KeyCode::Char('3'))));
        let collapsed = render_text(&mut app, 140, 40);
        let text = collapsed.join("\n");
        assert!(collapsed.iter().any(|line| line.starts_with('╭')));
        assert!(collapsed.iter().any(|line| line.starts_with('╰')));
        assert!(contains_line(&collapsed, "REQUESTS / CONCURRENCY"));
        assert!(contains_line(&collapsed, "LATENCY / CONTEXT"));
        assert!(contains_line(&collapsed, "IN FLIGHT · 2"));
        assert!(text.contains("wide-live-1"));
        assert!(text.contains("wide-live-2"));
        assert!(contains_line(&collapsed, "RECENTLY FINISHED · 1"));
        assert!(text.contains("wide-done-4"));
        assert!(contains_line(&collapsed, "SELECTED REQUEST"));
        assert!(text.contains("Enter expands the selected row"));
        assert!(collapsed.iter().all(|line| line.chars().count() <= 140));

        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let expanded = render_text(&mut app, 140, 40);
        let expanded_text = expanded.join("\n");
        assert!(expanded_text.contains("REQUEST DETAIL  (live, read only)"));
        assert!(expanded_text.contains("ID wide-live-1"));
        assert!(!expanded_text.contains("Enter expands the selected row"));
    }

    #[test]
    fn wide_engine_page_renders_stages_batch_window_and_slot_contexts() {
        let mut app = wide_app_with_history();
        assert!(!handle_key(&mut app, press(KeyCode::Char('4'))));
        let rendered = render_text(&mut app, 140, 40);
        let text = rendered.join("\n");
        assert!(contains_line(&rendered, "ENGINE / TOPOLOGY"));
        assert!(contains_line(&rendered, "ENGINE / PERFORMANCE"));
        assert!(contains_line(&rendered, "STAGES / HOST SPAN"));
        assert!(text.contains("S0  GPU 0  LAYERS 0-9"));
        assert!(text.contains("75%"));
        assert!(contains_line(&rendered, "BATCH WINDOW"));
        assert!(text.contains("R0  36.0 processed / 14.0 active"));
        assert!(text.contains("R1  20.0 processed / 10.0 active"));
        assert!(contains_line(&rendered, "SLOT CONTEXTS"));
        assert!(text.contains("wide-live-1"));
        assert!(contains_line(&rendered, "READING THE NUMBERS"));
        assert!(rendered.iter().all(|line| line.chars().count() <= 140));
    }

    #[test]
    fn wide_hardware_page_renders_cards_sensor_history_and_selected_device() {
        let mut app = wide_app_with_history();
        assert!(!handle_key(&mut app, press(KeyCode::Char('5'))));
        let rendered = render_text(&mut app, 140, 40);
        let text = rendered.join("\n");
        assert!(contains_line(&rendered, "HARDWARE / GPU FLEET"));
        assert!(text.contains("2 GPU DEVICES"));
        assert!(text.contains("278 W TOTAL BOARD POWER"));
        assert!(contains_line(&rendered, "HOST MEMORY / NAVIGATION"));
        assert!(contains_line(&rendered, "GPU CARDS / A"));
        assert!(contains_line(&rendered, "GPU CARDS / B"));
        assert!(text.contains("GPU 0  GPU Wide A  load 70%"));
        assert!(text.contains("power 184W of 250W"));
        assert!(contains_line(&rendered, "SENSOR HISTORY"));
        assert!(contains_line(&rendered, "SELECTED DEVICE"));
        assert!(text.contains("Enter expands selection; Tab changes Serving pane."));
        assert!(!text.contains("DEVICE DETAIL  (read only)"));

        assert!(!handle_key(&mut app, press(KeyCode::Down)));
        assert_eq!(app.selected_identity.as_deref(), Some("device:1"));
        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let expanded = render_text(&mut app, 140, 40);
        let expanded_text = expanded.join("\n");
        assert!(expanded_text.contains("DEVICE DETAIL  (read only)"));
        assert!(expanded_text.contains("GPU 1   GPU Wide B"));
        assert!(expanded_text.contains("Stage/layers 1:10-19 [engine log]"));
    }

    #[test]
    fn wide_logs_page_renders_timeline_lifecycles_and_privacy_panel() {
        let mut app = wide_app_with_history();
        assert!(!handle_key(&mut app, press(KeyCode::Char('6'))));
        let rendered = render_text(&mut app, 140, 40);
        let text = rendered.join("\n");
        assert!(contains_line(&rendered, "LOGS / REQUEST ACTIVITY"));
        assert!(text.contains("4 VISIBLE EVENTS"));
        assert!(contains_line(&rendered, "CONTINUITY / SOURCE"));
        assert!(contains_line(&rendered, "RECENT EVENT TIMELINE"));
        assert!(text.contains("> #4"));
        assert!(text.contains("wide-done-0"));
        assert!(text.contains("wide-live-1"));
        assert!(contains_line(&rendered, "REQUEST LIFECYCLES"));
        assert!(text.contains("queued → reading"));
        assert!(contains_line(&rendered, "WHAT THIS VIEW CONTAINS"));
        assert!(text.contains("PRIVACY / RETENTION"));
        assert!(rendered.iter().all(|line| line.chars().count() <= 140));

        assert!(!handle_key(&mut app, press(KeyCode::Enter)));
        let detail = render_text(&mut app, 140, 40);
        let detail_text = detail.join("\n");
        assert!(contains_line(&detail, "SELECTED EVENT"));
        assert!(detail_text.contains("LOG EVENT DETAIL  (read only)"));
        assert!(detail_text.contains("Seq 4   Event finished"));
    }

    #[test]
    fn wide_overview_renders_history_sparklines_gpu_power_and_request_history() {
        let mut app = App::from_metrics(&wide_metrics(0), true).expect("wide app");
        for step in 1..=4 {
            app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
                json!({}),
                wide_metrics(step),
            )));
        }
        assert_eq!(app.history.output_rate.len(), 5);
        assert_eq!(app.history.batch_rows.len(), 5);
        assert_eq!(app.history.replica_batch_rows.len(), 2);
        assert_eq!(app.history.device_util.len(), 2);
        assert_eq!(app.history.request_history.len(), 5);
        assert_eq!(
            app.history
                .request_history
                .front()
                .and_then(|row| row.id.as_deref()),
            Some("wide-done-4")
        );

        assert!(!handle_key(&mut app, press(KeyCode::Char('1'))));
        let rendered = render_text(&mut app, 140, 40);
        let text = rendered.join("\n");
        assert!(contains_line(&rendered, "THROUGHPUT"));
        assert!(text.contains("Output trend"));
        assert!(text.contains("tok/s"));
        assert!(text.contains('█') || text.contains('▇') || text.contains('▆'));
        assert!(contains_line(&rendered, "GPUS · 2 reported"));
        assert!(text.contains("GPU 0  GPU Wide A  load 70%"));
        assert!(text.contains("power 184W"));
        assert!(text.contains("VRAM"));
        assert!(contains_line(&rendered, "CONTEXT / BATCHING"));
        assert!(text.contains("R0 rows/window"));
        assert!(text.contains("R1 rows/window"));
        assert!(text.contains("Rows trend"));
        assert!(text.contains("Pre-admit"));
        assert!(contains_line(&rendered, "PARALLEL SLOTS"));
        assert!(text.contains("wide-live-1"));
        assert!(contains_line(&rendered, "REQUEST HISTORY"));
        assert!(text.contains("wide-done-3"));
        assert!(text.contains("wide-done-4"));
        assert_eq!(rendered.len(), 40);
        assert!(rendered.iter().all(|line| line.chars().count() <= 140));
        for row in big_rate_lines(Some(60.0), true) {
            assert!(
                rendered.iter().any(|line| line.contains(&row)),
                "big-digit rate row missing: {row:?}"
            );
        }

        app.apply_display_options(&DisplayOptions {
            theme: None,
            color: ColorChoice::Auto,
            glyphs: GlyphChoice::Braille,
        });
        let braille_render = render_text(&mut app, 140, 40);
        assert!(
            braille_render.iter().any(|line| {
                line.chars()
                    .any(|character| ('\u{2801}'..='\u{28ff}').contains(&character))
            }),
            "braille glyph choice must emit real braille cells"
        );
    }

    #[test]
    fn big_rate_art_has_five_rows_and_ascii_falls_back_to_text() {
        let rows = big_rate_lines(Some(42.5), true);
        assert_eq!(rows.len(), 5);
        assert!(rows.iter().all(|row| row.contains('█')));
        assert!(rows[0].contains("███"));
        assert_eq!(big_rate_lines(Some(42.5), false), vec!["42.5 tok/s"]);
        assert_eq!(
            big_rate_lines(Some(123_456_789.0), true),
            vec!["123,456,789.0 tok/s"]
        );
        let missing = big_rate_lines(None, true);
        assert_eq!(missing.len(), 5);
        assert!(missing[2].contains("█████"));
    }

    #[test]
    fn wide_panels_use_muted_borders_and_accent_titles() {
        let mut app = wide_app_with_history();
        app.color = true;
        app.theme = ThemeChoice::Dark;
        app.overview_options.color = true;
        assert!(!handle_key(&mut app, press(KeyCode::Char('1'))));
        let buffer = render_buffer(&mut app, 140, 40);
        assert_eq!(buffer[(0, 1)].symbol(), "╭");
        assert_eq!(
            buffer[(0, 1)].style().fg,
            Some(Color::Rgb(142, 151, 159)),
            "panel border should be muted"
        );
        assert_eq!(buffer[(2, 1)].symbol(), "T");
        assert_eq!(
            buffer[(2, 1)].style().fg,
            Some(Color::Rgb(52, 211, 153)),
            "panel title should use the accent colour"
        );
    }

    #[test]
    fn wide_serving_renders_batch_windows_slot_table_and_gpu_fleet() {
        let mut app = App::from_metrics(&wide_metrics(0), true).expect("wide app");
        for step in 1..=4 {
            app.apply_poll_outcome(PollOutcome::Success(bitinf_tui::poll::PollSnapshot::new(
                json!({}),
                wide_metrics(step),
            )));
        }
        assert!(!handle_key(&mut app, press(KeyCode::Char('2'))));
        assert_eq!(app.shell.view(), View::Serving);
        let rendered = render_text(&mut app, 140, 40);
        let text = rendered.join("\n");
        assert!(contains_line(&rendered, "SERVING / REQUEST PRESSURE"));
        assert!(contains_line(&rendered, "BATCHING / ADMISSION"));
        assert!(text.contains("Rows/window 48.0 processed / 24.0 active"));
        assert!(text.contains("R0 rows/window"));
        assert!(text.contains("R1 rows/window"));
        assert!(text.contains("Rows trend"));
        assert!(text.contains("Pre-admit"));
        assert!(contains_line(&rendered, "REQUEST FLOW · 2 visible"));
        assert!(text.contains("wide-live-1"));
        assert!(text.contains("wide-live-2"));
        assert!(contains_line(&rendered, "QUEUE / SLOT PHASES"));
        assert!(text.contains("PREFILL"));
        assert!(text.contains("DECODE"));
        assert!(contains_line(&rendered, "ENGINE SLOTS / CONTEXT"));
        assert!(text.contains("S0"));
        assert!(text.contains("wide-live-1"));
        assert!(contains_line(&rendered, "GPU FLEET / POWER"));
        assert!(text.contains("GPU 0  GPU Wide A  load 70%"));
        assert!(text.contains("power 184W"));
        assert!(text.contains("VRAM"));
        assert_eq!(rendered.len(), 40);
        assert!(rendered.iter().all(|line| line.chars().count() <= 140));
    }
    #[test]
    fn last_run_paragraph_is_shown_hidden_by_help_key_and_expires() {
        let mut metrics = connect_metrics();
        metrics["connect"]["last_run"] =
            Value::String("The previous engine run stopped before READY.".to_string());
        let mut app = App::from_metrics(&metrics, true).expect("last-run app");
        let shown = render_text(&mut app, 120, 28);
        assert!(contains_line(
            &shown,
            "The previous engine run stopped before READY."
        ));
        assert!(app.last_run_is_open(Instant::now()));

        // `?` dismisses the last-run paragraph instead of opening help first.
        assert!(!handle_key(&mut app, press(KeyCode::Char('?'))));
        assert!(!app.last_run_is_open(Instant::now()));
        let hidden = render_text(&mut app, 120, 28);
        assert!(!contains_line(
            &hidden,
            "The previous engine run stopped before READY."
        ));
        assert!(!contains_line(&hidden, "Help (? / F1 closes)"));

        assert!(!handle_key(&mut app, press(KeyCode::Char('?'))));
        assert!(app.help_is_open(Instant::now()));
        assert!(contains_line(
            &render_text(&mut app, 120, 28),
            "Help (? / F1 closes)"
        ));
        assert!(!handle_key(&mut app, press(KeyCode::Esc)));

        app.last_run_until = Some(Instant::now() - Duration::from_secs(1));
        let expired = render_text(&mut app, 120, 28);
        assert!(!contains_line(
            &expired,
            "The previous engine run stopped before READY."
        ));
        assert!(!app.last_run_is_open(Instant::now()));
    }
}
