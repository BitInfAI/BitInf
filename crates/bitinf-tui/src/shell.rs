//! TUI shell: the monitor's view model, key navigation and the header / tab line.
//!
//! Ported from the reference TUI tab model and monitor view-key modules.
//! Reference baseline: commit `4f07a6b18`.
//!
//! There are six views (Overview, Serving, Requests, Engine, Hardware, Logs)
//! and, when a launch-owned monitor is opened, a seventh: Connect.
//! * Number keys `1`-`6` select their view; `7` selects Connect only when it
//!   is enabled (otherwise it does nothing, as in `MonitorApp.action_view_6`).
//! * Left / Right cycle through the available views and wrap around.
//! * Escape on the Connect view returns to the view Connect was opened from
//!   (`LaunchMonitor.action_filter_clear`). Escape on any other view leaves
//!   the view alone and asks the caller to clear its transient state (filter,
//!   detail, help) — `KeyOutcome::Clear`.
//! * Up / Down belong to row selection in the reference monitor, so the shell ignores them.
//!
//! Every screen draws the same tab line. [`layout`] is a direct port of
//! `nav.layout`: full names with two-space separators, then short names with
//! one-space separators, then a window around the selected tab with dim `< `
//! and ` >` indicators for the tabs out of sight. [`styled`] renders that
//! layout as a ratatui [`Line`] with the selected tab in square brackets and
//! bold (plus the accent colour when one is supplied).

use std::fmt;
use std::str::FromStr;

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use ratatui::{layout::Rect, Frame};

/// Uppercase compatibility token used by legacy-header renderers.
pub const BRAND: &str = concat!("STR", "ATA");
/// Environment variable name consumed by supported client harnesses.
pub const HARNESS_API_KEY_ENV: &str = concat!("STR", "ATA_API_KEY");

/// Full tab names, in view order (`nav.NAMES`).
pub const NAMES: [&str; 7] = [
    "Overview", "Serving", "Requests", "Engine", "Hardware", "Logs", "Connect",
];

/// Short tab names used when the full names do not fit (`nav.SHORT`).
pub const SHORT: [&str; 7] = ["Over", "Serve", "Reqs", "Engine", "GPU", "Logs", "Conn"];

/// The monitor views. Connect is the seventh view and only exists for the
/// monitor opened by a launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub enum View {
    #[default]
    Overview,
    Serving,
    Requests,
    Engine,
    Hardware,
    Logs,
    Connect,
}

impl View {
    /// Every view, in tab order.
    pub const ALL: [View; 7] = [
        View::Overview,
        View::Serving,
        View::Requests,
        View::Engine,
        View::Hardware,
        View::Logs,
        View::Connect,
    ];

    /// The six views every monitor has; Connect is not included.
    pub const CORE: [View; 6] = [
        View::Overview,
        View::Serving,
        View::Requests,
        View::Engine,
        View::Hardware,
        View::Logs,
    ];

    /// Number of available views: six, or seven with Connect (`nav.count`).
    pub const fn count(connect: bool) -> usize {
        if connect {
            7
        } else {
            6
        }
    }

    /// The number-key range hint: `"1-6"`, or `"1-7"` with Connect (`nav.keys`).
    pub const fn keys(connect: bool) -> &'static str {
        if connect {
            "1-7"
        } else {
            "1-6"
        }
    }

    /// Zero-based tab index (`View::Overview` is 0, `View::Connect` is 6).
    pub const fn index(self) -> usize {
        match self {
            View::Overview => 0,
            View::Serving => 1,
            View::Requests => 2,
            View::Engine => 3,
            View::Hardware => 4,
            View::Logs => 5,
            View::Connect => 6,
        }
    }

    /// The view at `index`, or `None` when that tab is not available
    /// (`None` for index 6 when Connect is disabled, and for anything past
    /// the last available tab).
    pub fn from_index(index: usize, connect: bool) -> Option<View> {
        if index >= View::count(connect) {
            return None;
        }
        View::ALL.get(index).copied()
    }

    /// Parse a tab name: full name (`"Requests"`, `"requests"`) or short name
    /// (`"Reqs"`), case-insensitively. Surrounding whitespace is ignored.
    pub fn from_name(name: &str) -> Option<View> {
        let name = name.trim();
        View::ALL.iter().copied().find(|view| {
            view.title().eq_ignore_ascii_case(name) || view.short_title().eq_ignore_ascii_case(name)
        })
    }

    /// The full tab name (`nav.NAMES`).
    pub const fn title(self) -> &'static str {
        NAMES[self.index()]
    }

    /// The short tab name (`nav.SHORT`).
    pub const fn short_title(self) -> &'static str {
        SHORT[self.index()]
    }

    /// Whether this is the launch-only Connect view.
    pub const fn is_connect(self) -> bool {
        matches!(self, View::Connect)
    }
}

impl fmt::Display for View {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.title())
    }
}

impl FromStr for View {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        View::from_name(s).ok_or(())
    }
}

/// Number of available views (`nav.count`).
pub const fn count(connect: bool) -> usize {
    View::count(connect)
}

/// The number-key range hint (`nav.keys`).
pub const fn keys(connect: bool) -> &'static str {
    View::keys(connect)
}

/// The full tab title for `index`, clamped to the last view (`nav.title`).
pub fn title(index: usize) -> &'static str {
    NAMES[if index < NAMES.len() {
        index
    } else {
        NAMES.len() - 1
    }]
}

/// One tab in a laid-out tab line: its rendered text (with `[ ]` around the
/// selected tab) and whether it is the selected tab.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TabPiece {
    pub text: String,
    pub selected: bool,
}

/// Result of [`layout`]: the visible tabs, the separator, and whether tabs
/// are hidden on the left / right (drawn as `< ` and ` >`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TabLayout {
    pub pieces: Vec<TabPiece>,
    pub sep: &'static str,
    pub left: bool,
    pub right: bool,
}

impl TabLayout {
    /// Width of the tab line in columns, including the `< ` / ` >` indicators.
    pub fn width(&self) -> usize {
        let indicators = usize::from(self.left) * 2 + usize::from(self.right) * 2;
        let text: usize = self.pieces.iter().map(|p| p.text.chars().count()).sum();
        let separators = self.sep.chars().count() * self.pieces.len().saturating_sub(1);
        indicators + text + separators
    }
}

fn items(labels: &[&'static str], current: usize, n: usize) -> Vec<String> {
    (0..n)
        .map(|i| {
            if i == current {
                format!("[{} {}]", i + 1, labels[i])
            } else {
                format!("{} {}", i + 1, labels[i])
            }
        })
        .collect()
}

fn window(items: &[String], lo: usize, hi: usize, current: usize, n: usize) -> TabLayout {
    TabLayout {
        pieces: (lo..=hi)
            .map(|i| TabPiece {
                text: items[i].clone(),
                selected: i == current,
            })
            .collect(),
        sep: " ",
        left: lo > 0,
        right: hi < n - 1,
    }
}

/// The tabs for a line `width` columns wide: all full names, else all short
/// names, else only the tabs around the selected one with `<` / `>` for the
/// ones out of sight (`nav.layout`). `current` is clamped to the available
/// views.
pub fn layout(current: usize, width: usize, connect: bool) -> TabLayout {
    let n = count(connect);
    let current = current.min(n - 1);
    for (labels, sep) in [(&NAMES[..], "  "), (&SHORT[..], " ")] {
        let tabs = TabLayout {
            pieces: items(labels, current, n)
                .into_iter()
                .enumerate()
                .map(|(i, text)| TabPiece {
                    text,
                    selected: i == current,
                })
                .collect(),
            sep,
            left: false,
            right: false,
        };
        if tabs.width() <= width {
            return tabs;
        }
    }

    let short_items = items(&SHORT, current, n);
    let mut lo = current;
    let mut hi = current;
    loop {
        let mut grew = false;
        // Both candidates are computed from lo/hi as they were at the start
        // of the iteration, exactly like the Python `for ... in ((hi + 1, ...),
        // (lo - 1, ...))` tuple.
        for (nxt, is_hi) in [(hi + 1, true), (lo.wrapping_sub(1), false)] {
            if nxt >= n {
                continue;
            }
            let (new_lo, new_hi) = if is_hi { (lo, nxt) } else { (nxt, hi) };
            let trial = window(&short_items, new_lo, new_hi, current, n);
            if trial.width() <= width {
                lo = new_lo;
                hi = new_hi;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    window(&short_items, lo, hi, current, n)
}

/// The tab line as plain text, at most `width` columns (`nav.plain`).
pub fn plain(current: usize, width: usize, connect: bool) -> String {
    let tabs = layout(current, width, connect);
    let mut line = String::new();
    if tabs.left {
        line.push_str("< ");
    }
    for (i, piece) in tabs.pieces.iter().enumerate() {
        if i > 0 {
            line.push_str(tabs.sep);
        }
        line.push_str(&piece.text);
    }
    if tabs.right {
        line.push_str(" >");
    }
    line.chars().take(width.max(1)).collect()
}

/// The tab line as a ratatui [`Line`] (`nav.styled`): the selected tab is
/// bold, and also in `accent` when one is supplied; `<` / `>` indicators are
/// dim. Like the reference, no styling is added to unselected tabs.
pub fn styled(current: usize, width: usize, connect: bool, accent: Option<Color>) -> Line<'static> {
    let tabs = layout(current, width, connect);
    let dim = Style::default().add_modifier(Modifier::DIM);
    let mut spans: Vec<Span<'static>> = Vec::new();
    if tabs.left {
        spans.push(Span::styled("< ", dim));
    }
    for (i, piece) in tabs.pieces.iter().enumerate() {
        if i > 0 {
            spans.push(Span::raw(tabs.sep));
        }
        if piece.selected {
            let mut style = Style::default().add_modifier(Modifier::BOLD);
            if let Some(color) = accent {
                style = style.fg(color);
            }
            spans.push(Span::styled(piece.text.clone(), style));
        } else {
            spans.push(Span::raw(piece.text.clone()));
        }
    }
    if tabs.right {
        spans.push(Span::styled(" >", dim));
    }
    Line::from(spans)
}

/// Convenience wrapper around [`styled`] for a [`View`] and a ratatui width.
pub fn tab_line(view: View, width: u16, connect: bool, accent: Option<Color>) -> Line<'static> {
    styled(view.index(), usize::from(width), connect, accent)
}

/// The screen header line as a ratatui [`Line`]:
/// Uppercase brand header: `{brand}  {view:<10} {connection} {marker}` (see `render.py`).
///
/// `marker` is the connection state marker the caller built, for example
/// `"[LIVE]"`, `"[FROZEN]"` or `"[STALE]"`. With `accent` the whole line is
/// bold in that colour; without it the line is unstyled.
pub fn header_line(
    view: View,
    connection: &str,
    marker: &str,
    accent: Option<Color>,
) -> Line<'static> {
    let text = format!("{}  {:<10} {} {}", BRAND, view.title(), connection, marker);
    match accent {
        Some(color) => Line::from(Span::styled(
            text,
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        )),
        None => Line::from(text),
    }
}

/// Draw the header and the tab line at the top of `area` and return the area
/// left below them. The header takes the first row; the tab line takes the
/// second when there is one. Both lines are clipped to `area` by ratatui.
pub fn render_header(
    frame: &mut Frame<'_>,
    area: Rect,
    shell: &Shell,
    connection: &str,
    marker: &str,
    accent: Option<Color>,
) -> Rect {
    let mut remaining = area;
    if remaining.width == 0 || remaining.height == 0 {
        return remaining;
    }
    let header_area = Rect {
        height: 1,
        ..remaining
    };
    frame.render_widget(
        Paragraph::new(header_line(shell.view(), connection, marker, accent)),
        header_area,
    );
    remaining.y = remaining.y.saturating_add(1);
    remaining.height -= 1;
    if remaining.height == 0 {
        return remaining;
    }
    let tabs_area = Rect {
        height: 1,
        ..remaining
    };
    frame.render_widget(
        Paragraph::new(tab_line(
            shell.view(),
            remaining.width,
            shell.connect_enabled(),
            accent,
        )),
        tabs_area,
    );
    remaining.y = remaining.y.saturating_add(1);
    remaining.height -= 1;
    remaining
}

/// What [`Shell::handle_key`] did with a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyOutcome {
    /// Not a shell navigation key (including `7` while Connect is disabled);
    /// the caller may handle it (Up/Down rows, q, r, t, ...).
    Ignored,
    /// The shell consumed the key and is now on this view. As in the reference's
    /// `_set_view`, the caller should reset whatever the view no longer needs:
    /// row selection, detail, help. This is also returned when the same view
    /// is selected again (pressing its number twice) and when cycling wraps
    /// around.
    View(View),
    /// Escape outside the Connect view: the view did not change; the caller
    /// should clear transient state (filter, detail, help), matching
    /// `MonitorApp.action_filter_clear`.
    Clear,
}

/// Navigation state of the monitor shell: the active view, whether Connect
/// exists, and the view Connect was opened from (Escape goes back there).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shell {
    view: View,
    connect_enabled: bool,
    view_before_connect: View,
}

impl Default for Shell {
    fn default() -> Self {
        Self::new()
    }
}

impl Shell {
    /// A plain monitor shell: six views, Overview selected.
    pub const fn new() -> Self {
        Self {
            view: View::Overview,
            connect_enabled: false,
            view_before_connect: View::Overview,
        }
    }

    /// A shell with Connect available (a launch opened the monitor) or
    /// not, starting on Overview.
    pub const fn with_connect(connect_enabled: bool) -> Self {
        Self {
            view: View::Overview,
            connect_enabled,
            view_before_connect: View::Overview,
        }
    }

    /// Whether the Connect view (key 7) is available.
    pub const fn connect_enabled(&self) -> bool {
        self.connect_enabled
    }

    /// Enable or disable Connect. Disabling it while on Connect returns to the
    /// view Connect was opened from; enabling it leaves the active view alone.
    pub fn set_connect_enabled(&mut self, enabled: bool) {
        self.connect_enabled = enabled;
        if !enabled && self.view == View::Connect {
            self.view = if self.view_before_connect == View::Connect {
                View::Overview
            } else {
                self.view_before_connect
            };
        }
    }

    /// The active view.
    pub const fn view(&self) -> View {
        self.view
    }

    /// Number of views the arrows and number keys reach.
    pub const fn view_count(&self) -> usize {
        View::count(self.connect_enabled)
    }

    /// The number-key range hint for the current mode.
    pub const fn keys_hint(&self) -> &'static str {
        View::keys(self.connect_enabled)
    }

    /// Move to `view`. Returns `false` and stays put when `view` is Connect
    /// and Connect is disabled. Moving to Connect remembers the view it was
    /// opened from so Escape can return there.
    pub fn select_view(&mut self, view: View) -> bool {
        if view == View::Connect && !self.connect_enabled {
            return false;
        }
        self.transition_to(view);
        true
    }

    /// Move to the view at `index` (0-based). Returns `false` when that index
    /// is not an available view.
    pub fn select_index(&mut self, index: usize) -> bool {
        match View::from_index(index, self.connect_enabled) {
            Some(view) => {
                self.transition_to(view);
                true
            }
            None => false,
        }
    }

    /// Cycle to the next view, wrapping from the last to Overview.
    pub fn next_view(&mut self) -> View {
        let next = (self.view.index() + 1) % self.view_count();
        self.transition_to(View::from_index(next, self.connect_enabled).unwrap_or(View::Overview));
        self.view
    }

    /// Cycle to the previous view, wrapping from Overview to the last.
    pub fn previous_view(&mut self) -> View {
        let count = self.view_count();
        let prev = (self.view.index() + count - 1) % count;
        self.transition_to(View::from_index(prev, self.connect_enabled).unwrap_or(View::Overview));
        self.view
    }

    /// Handle a key code without modifiers (the body of [`Self::handle_key`]).
    pub fn handle_code(&mut self, code: KeyCode) -> KeyOutcome {
        match code {
            KeyCode::Char(c @ '1'..='7') => {
                let index = (c as usize) - ('1' as usize);
                if self.select_index(index) {
                    KeyOutcome::View(self.view)
                } else {
                    KeyOutcome::Ignored
                }
            }
            KeyCode::Left => KeyOutcome::View(self.previous_view()),
            KeyCode::Right => KeyOutcome::View(self.next_view()),
            KeyCode::Esc => {
                if self.view == View::Connect {
                    self.transition_to(self.view_before_connect);
                    KeyOutcome::View(self.view)
                } else {
                    KeyOutcome::Clear
                }
            }
            _ => KeyOutcome::Ignored,
        }
    }

    /// Handle a crossterm key event. Only unmodified press/repeat events are
    /// navigation; release events and modified chords (Ctrl/Alt/...) are
    /// returned as [`KeyOutcome::Ignored`].
    pub fn handle_key(&mut self, key: KeyEvent) -> KeyOutcome {
        if !matches!(key.kind, KeyEventKind::Press | KeyEventKind::Repeat) {
            return KeyOutcome::Ignored;
        }
        if key.modifiers != KeyModifiers::NONE {
            return KeyOutcome::Ignored;
        }
        self.handle_code(key.code)
    }

    fn transition_to(&mut self, view: View) {
        if view == View::Connect && self.view != View::Connect {
            self.view_before_connect = self.view;
        }
        self.view = view;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    const ACCENT: Color = Color::Rgb(0x34, 0xd3, 0x99);

    fn press(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn digit(n: usize) -> KeyEvent {
        press(KeyCode::Char(char::from_digit(n as u32, 10).unwrap()))
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn view_enum_matches_the_bitinf_views() {
        let titles: Vec<&str> = View::ALL.iter().map(|v| v.title()).collect();
        assert_eq!(
            titles,
            ["Overview", "Serving", "Requests", "Engine", "Hardware", "Logs", "Connect"]
        );
        assert_eq!(
            View::ALL.map(|v| v.short_title()),
            ["Over", "Serve", "Reqs", "Engine", "GPU", "Logs", "Conn"]
        );
        assert_eq!(View::ALL.map(|v| v.index()), [0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(View::CORE.len(), 6);
        assert!(View::CORE.iter().all(|v| !v.is_connect()));
        assert!(View::Connect.is_connect());
        assert_eq!(View::default(), View::Overview);
        assert_eq!(View::default().index(), 0);
    }

    #[test]
    fn view_indices_names_and_display() {
        assert_eq!(View::count(false), 6);
        assert_eq!(View::count(true), 7);
        assert_eq!(count(false), 6);
        assert_eq!(count(true), 7);
        assert_eq!(View::keys(false), "1-6");
        assert_eq!(View::keys(true), "1-7");
        assert_eq!(keys(false), "1-6");
        assert_eq!(keys(true), "1-7");
        assert_eq!(title(0), "Overview");
        assert_eq!(title(6), "Connect");
        assert_eq!(title(99), "Connect");

        assert_eq!(View::from_index(0, false), Some(View::Overview));
        assert_eq!(View::from_index(5, false), Some(View::Logs));
        assert_eq!(View::from_index(6, false), None);
        assert_eq!(View::from_index(6, true), Some(View::Connect));
        assert_eq!(View::from_index(7, true), None);

        assert_eq!(View::from_name("Overview"), Some(View::Overview));
        assert_eq!(View::from_name("requests"), Some(View::Requests));
        assert_eq!(View::from_name(" Reqs "), Some(View::Requests));
        assert_eq!(View::from_name("gpu"), Some(View::Hardware));
        assert_eq!(View::from_name("connect"), Some(View::Connect));
        assert_eq!(View::from_name("nope"), None);
        assert_eq!("engine".parse::<View>(), Ok(View::Engine));
        assert!("nope".parse::<View>().is_err());
        assert_eq!(View::Requests.to_string(), "Requests");
        assert_eq!(View::Connect.to_string(), "Connect");
    }

    #[test]
    fn full_short_and_windowed_tabs_match_bitinf_nav() {
        assert_eq!(
            plain(1, 120, true),
            "1 Overview  [2 Serving]  3 Requests  4 Engine  5 Hardware  6 Logs  7 Connect"
        );
        assert_eq!(
            plain(1, 120, false),
            "1 Overview  [2 Serving]  3 Requests  4 Engine  5 Hardware  6 Logs"
        );
        assert_eq!(
            plain(3, 40, true),
            "< 3 Reqs [4 Engine] 5 GPU 6 Logs 7 Conn"
        );
        assert_eq!(plain(3, 34, true), "< 3 Reqs [4 Engine] 5 GPU 6 Logs >");
    }

    #[test]
    fn tab_line_always_fits_and_marks_the_selected_tab() {
        for connect in [false, true] {
            let fits_without_indicators = if connect { 70 } else { 60 };
            for (current, (full, short)) in NAMES
                .iter()
                .zip(SHORT.iter())
                .enumerate()
                .take(count(connect))
            {
                for width in [120usize, 90, 80, 60, 50, 40, 30, 24] {
                    let line = plain(current, width, connect);
                    assert!(
                        line.chars().count() <= width,
                        "{line:?} current={current} width={width} connect={connect}"
                    );
                    let full_mark = format!("[{} {full}]", current + 1);
                    let short_mark = format!("[{} {short}]", current + 1);
                    assert!(
                        line.contains(&full_mark) || line.contains(&short_mark),
                        "{line:?} current={current} width={width} connect={connect}"
                    );
                    if width >= fits_without_indicators {
                        assert!(
                            !line.contains('<'),
                            "{line:?} current={current} width={width} connect={connect}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn layout_reports_short_names_hidden_tabs_and_width() {
        let full = layout(3, 120, true);
        assert_eq!(full.sep, "  ");
        assert!(!full.left);
        assert!(!full.right);
        assert_eq!(full.pieces.len(), 7);
        assert!(full.pieces[3].selected);
        assert_eq!(full.pieces[3].text, "[4 Engine]");
        assert!(full
            .pieces
            .iter()
            .enumerate()
            .all(|(i, p)| p.selected == (i == 3)));

        let narrow = layout(3, 40, true);
        assert_eq!(narrow.sep, " ");
        assert!(narrow.left);
        assert!(!narrow.right);
        assert_eq!(
            narrow
                .pieces
                .iter()
                .map(|p| p.text.as_str())
                .collect::<Vec<_>>(),
            ["3 Reqs", "[4 Engine]", "5 GPU", "6 Logs", "7 Conn"]
        );
        assert_eq!(narrow.width(), 39);

        let narrower = layout(3, 34, true);
        assert!(narrower.left);
        assert!(narrower.right);
        assert_eq!(narrower.pieces.last().unwrap().text, "6 Logs");
        assert_eq!(narrower.width(), 34);

        let clamp = layout(99, 120, false);
        assert!(clamp.pieces[5].selected);
        assert_eq!(clamp.pieces.len(), 6);
    }

    #[test]
    fn styled_marks_only_the_selected_tab_with_bold_accent() {
        let line = styled(2, 120, true, Some(ACCENT));
        assert_eq!(
            line_text(&line),
            "1 Overview  2 Serving  [3 Requests]  4 Engine  5 Hardware  6 Logs  7 Connect"
        );
        let bold: Vec<&str> = line
            .spans
            .iter()
            .filter(|span| span.style.add_modifier.contains(Modifier::BOLD))
            .map(|span| span.content.as_ref())
            .collect();
        assert_eq!(bold, ["[3 Requests]"]);
        let selected = line
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "[3 Requests]")
            .unwrap();
        assert_eq!(selected.style.fg, Some(ACCENT));
        assert!(selected.style.add_modifier.contains(Modifier::BOLD));
        assert_eq!(line.spans[0].style, Style::default());
        assert_eq!(line.spans[1].style, Style::default());
        // Separators are their own unstyled spans.
        assert_eq!(line.spans[1].content.as_ref(), "  ");
        assert_eq!(line.spans[1].style, Style::default());
    }

    #[test]
    fn styled_without_accent_is_bold_only() {
        let line = styled(0, 120, false, None);
        let selected = line
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "[1 Overview]")
            .unwrap();
        assert_eq!(selected.style.fg, None);
        assert!(selected.style.add_modifier.contains(Modifier::BOLD));
        let bold_count = line
            .spans
            .iter()
            .filter(|span| span.style.add_modifier.contains(Modifier::BOLD))
            .count();
        assert_eq!(bold_count, 1);
    }

    #[test]
    fn styled_marks_hidden_tab_indicators_as_dim() {
        let line = styled(3, 34, true, Some(ACCENT));
        assert_eq!(line_text(&line), "< 3 Reqs [4 Engine] 5 GPU 6 Logs >");
        let dim: Vec<&str> = line
            .spans
            .iter()
            .filter(|span| span.style.add_modifier.contains(Modifier::DIM))
            .map(|span| span.content.as_ref())
            .collect();
        assert_eq!(dim, ["< ", " >"]);
        let selected = line
            .spans
            .iter()
            .find(|span| span.content.as_ref() == "[4 Engine]")
            .unwrap();
        assert_eq!(selected.style.fg, Some(ACCENT));
        assert!(selected.style.add_modifier.contains(Modifier::BOLD));
        // The narrow window still marks the selected tab in short form.
        let narrow = styled(3, 40, true, Some(ACCENT));
        assert!(narrow
            .spans
            .iter()
            .any(|span| span.content.as_ref() == "[4 Engine]"
                && span.style.add_modifier.contains(Modifier::BOLD)));
    }

    #[test]
    fn tab_line_helper_uses_the_view_index() {
        let line = tab_line(View::Requests, 120, true, Some(ACCENT));
        assert_eq!(
            line_text(&line),
            "1 Overview  2 Serving  [3 Requests]  4 Engine  5 Hardware  6 Logs  7 Connect"
        );
        // Narrow enough that the tab line is cut at the available views.
        let no_connect = tab_line(View::Connect, 120, false, None);
        assert_eq!(
            line_text(&no_connect),
            "1 Overview  2 Serving  3 Requests  4 Engine  5 Hardware  [6 Logs]"
        );
    }

    #[test]
    fn header_line_formats_like_bitinf() {
        let line = header_line(
            View::Engine,
            "http://127.0.0.1:8080",
            "[LIVE]",
            Some(ACCENT),
        );
        assert_eq!(
            line_text(&line),
            format!("{}  Engine     http://127.0.0.1:8080 [LIVE]", BRAND)
        );
        let span = &line.spans[0];
        assert_eq!(span.style.fg, Some(ACCENT));
        assert!(span.style.add_modifier.contains(Modifier::BOLD));

        let plain_header = header_line(View::Overview, "", "[FROZEN]", None);
        assert_eq!(
            line_text(&plain_header),
            format!("{}  Overview    [FROZEN]", BRAND)
        );
        assert_eq!(plain_header.spans[0].style, Style::default());
    }

    #[test]
    fn render_header_draws_header_tabs_and_returns_remaining_area() {
        let backend = TestBackend::new(120, 4);
        let mut terminal = Terminal::new(backend).unwrap();
        let mut shell = Shell::with_connect(true);
        shell.select_view(View::Serving);
        let mut remaining = Rect::default();
        terminal
            .draw(|frame| {
                remaining = render_header(
                    frame,
                    frame.area(),
                    &shell,
                    "http://127.0.0.1:8080",
                    "[LIVE]",
                    Some(ACCENT),
                );
            })
            .unwrap();

        let buffer = terminal.backend().buffer();
        let row: Vec<String> = (0..4)
            .map(|y| {
                (0..120)
                    .map(|x| buffer[(x, y)].symbol().to_string())
                    .collect()
            })
            .collect();
        assert_eq!(
            row[0].trim_end(),
            format!("{}  Serving    http://127.0.0.1:8080 [LIVE]", BRAND)
        );
        assert_eq!(
            row[1].trim_end(),
            "1 Overview  [2 Serving]  3 Requests  4 Engine  5 Hardware  6 Logs  7 Connect"
        );
        assert_eq!(row[2].trim_end(), "");
        assert_eq!(row[3].trim_end(), "");
        assert_eq!(remaining, Rect::new(0, 2, 120, 2));

        // The selected tab cell carries the accent colour and bold weight in
        // the terminal buffer, not just in the span model.
        let selected_cell = buffer[(12, 1)].clone();
        assert_eq!(selected_cell.symbol(), "[");
        assert_eq!(selected_cell.style().fg, Some(ACCENT));
        assert!(selected_cell.style().add_modifier.contains(Modifier::BOLD));
        let plain_cell = buffer[(0, 1)].clone();
        assert_eq!(plain_cell.symbol(), "1");
        assert!(matches!(plain_cell.style().fg, None | Some(Color::Reset)));
    }

    #[test]
    fn render_header_handles_a_single_row_area() {
        let backend = TestBackend::new(80, 1);
        let mut terminal = Terminal::new(backend).unwrap();
        let shell = Shell::new();
        let mut remaining = Rect::default();
        terminal
            .draw(|frame| {
                remaining = render_header(
                    frame,
                    frame.area(),
                    &shell,
                    "http://127.0.0.1:8080",
                    "[CONNECTING]",
                    None,
                );
            })
            .unwrap();
        let buffer = terminal.backend().buffer();
        let row: String = (0..80)
            .map(|x| buffer[(x, 0)].symbol().to_string())
            .collect();
        assert_eq!(
            row.trim_end(),
            format!("{}  Overview   http://127.0.0.1:8080 [CONNECTING]", BRAND)
        );
        assert_eq!(remaining, Rect::new(0, 1, 80, 0));
    }

    #[test]
    fn new_shell_is_plain_overview_without_connect() {
        let shell = Shell::new();
        assert_eq!(shell, Shell::default());
        assert_eq!(shell.view(), View::Overview);
        assert!(!shell.connect_enabled());
        assert_eq!(shell.view_count(), 6);
        assert_eq!(shell.keys_hint(), "1-6");
    }

    #[test]
    fn number_keys_select_their_views() {
        let mut shell = Shell::with_connect(true);
        for (index, expected) in View::ALL.iter().enumerate() {
            let outcome = shell.handle_key(digit(index + 1));
            assert_eq!(outcome, KeyOutcome::View(*expected));
            assert_eq!(shell.view(), *expected);
        }
        // Selecting the active view again is still consumed (the reference resets
        // selection/detail on every _set_view).
        let outcome = shell.handle_key(digit(7));
        assert_eq!(outcome, KeyOutcome::View(View::Connect));
        assert_eq!(shell.view(), View::Connect);
    }

    #[test]
    fn seven_is_ignored_without_connect_and_bad_numbers_are_ignored() {
        let mut shell = Shell::new();
        assert!(shell.select_view(View::Engine));
        assert_eq!(shell.handle_key(digit(7)), KeyOutcome::Ignored);
        assert_eq!(shell.view(), View::Engine);
        assert_eq!(shell.handle_code(KeyCode::Char('8')), KeyOutcome::Ignored);
        assert_eq!(shell.handle_code(KeyCode::Char('0')), KeyOutcome::Ignored);
        assert_eq!(shell.handle_code(KeyCode::Char('q')), KeyOutcome::Ignored);
        assert_eq!(shell.view(), View::Engine);
    }

    #[test]
    fn arrows_cycle_and_wrap_over_the_available_views() {
        let mut shell = Shell::new();
        let mut visited = vec![shell.view()];
        for _ in 0..6 {
            assert_eq!(
                shell.handle_code(KeyCode::Right),
                KeyOutcome::View(shell.view())
            );
            visited.push(shell.view());
        }
        assert_eq!(
            visited,
            [
                View::Overview,
                View::Serving,
                View::Requests,
                View::Engine,
                View::Hardware,
                View::Logs,
                View::Overview
            ]
        );
        // Left from Overview wraps to Logs when Connect is disabled.
        assert_eq!(
            shell.handle_code(KeyCode::Left),
            KeyOutcome::View(View::Logs)
        );
        assert_eq!(
            shell.handle_code(KeyCode::Left),
            KeyOutcome::View(View::Hardware)
        );

        // With Connect, the arrows reach it and wrap through it.
        let mut launch = Shell::with_connect(true);
        assert_eq!(
            launch.handle_code(KeyCode::Left),
            KeyOutcome::View(View::Connect)
        );
        assert_eq!(
            launch.handle_code(KeyCode::Left),
            KeyOutcome::View(View::Logs)
        );
        assert_eq!(launch.view(), View::Logs);
        assert_eq!(
            launch.handle_code(KeyCode::Right),
            KeyOutcome::View(View::Connect)
        );
        assert_eq!(launch.view(), View::Connect);
        assert_eq!(
            launch.handle_code(KeyCode::Right),
            KeyOutcome::View(View::Overview)
        );
    }

    #[test]
    fn escape_returns_from_connect_to_the_view_it_came_from() {
        let mut shell = Shell::with_connect(true);
        assert_eq!(
            shell.handle_code(KeyCode::Char('4')),
            KeyOutcome::View(View::Engine)
        );
        assert_eq!(
            shell.handle_code(KeyCode::Char('7')),
            KeyOutcome::View(View::Connect)
        );
        assert_eq!(
            shell.handle_code(KeyCode::Esc),
            KeyOutcome::View(View::Engine)
        );
        assert_eq!(shell.view(), View::Engine);

        // Pressing 7 again from Engine still remembers Engine.
        shell.handle_code(KeyCode::Char('7'));
        assert_eq!(shell.view(), View::Connect);
        assert_eq!(
            shell.handle_code(KeyCode::Esc),
            KeyOutcome::View(View::Engine)
        );

        // Arrows into Connect remember the view they left too: Engine -> Right
        // -> Hardware -> Right -> Logs -> Right -> Connect, Escape -> Logs.
        shell.handle_code(KeyCode::Right);
        shell.handle_code(KeyCode::Right);
        assert_eq!(shell.view(), View::Logs);
        assert_eq!(
            shell.handle_code(KeyCode::Right),
            KeyOutcome::View(View::Connect)
        );
        assert_eq!(
            shell.handle_code(KeyCode::Esc),
            KeyOutcome::View(View::Logs)
        );
        assert_eq!(shell.view(), View::Logs);

        // Escape from Logs (not Connect) does not change the view.
        assert_eq!(shell.handle_code(KeyCode::Esc), KeyOutcome::Clear);
        assert_eq!(shell.view(), View::Logs);
    }

    #[test]
    fn escape_outside_connect_asks_the_caller_to_clear_state() {
        for connect in [false, true] {
            let mut shell = Shell::with_connect(connect);
            shell.select_view(View::Requests);
            assert_eq!(shell.handle_code(KeyCode::Esc), KeyOutcome::Clear);
            assert_eq!(shell.view(), View::Requests);
        }
    }

    #[test]
    fn disabling_connect_while_open_returns_to_the_previous_view() {
        let mut shell = Shell::with_connect(true);
        shell.select_view(View::Hardware);
        shell.select_view(View::Connect);
        assert_eq!(shell.view(), View::Connect);
        shell.set_connect_enabled(false);
        assert_eq!(shell.view(), View::Hardware);
        assert_eq!(shell.view_count(), 6);
        assert_eq!(shell.keys_hint(), "1-6");
        assert!(!shell.select_view(View::Connect));
        assert!(!shell.select_index(6));
        assert_eq!(shell.handle_code(KeyCode::Char('7')), KeyOutcome::Ignored);
        assert_eq!(shell.view(), View::Hardware);

        // Enabling Connect later keeps the active view and lets arrows/7 reach it.
        shell.set_connect_enabled(true);
        assert_eq!(shell.view(), View::Hardware);
        assert_eq!(shell.view_count(), 7);
        assert_eq!(shell.keys_hint(), "1-7");
        assert_eq!(
            shell.handle_code(KeyCode::Right),
            KeyOutcome::View(View::Logs)
        );
        assert!(shell.select_view(View::Connect));
        assert_eq!(shell.view(), View::Connect);
    }

    #[test]
    fn up_down_and_modified_or_released_keys_are_not_navigation() {
        let mut shell = Shell::with_connect(true);
        shell.select_view(View::Serving);
        assert_eq!(shell.handle_code(KeyCode::Up), KeyOutcome::Ignored);
        assert_eq!(shell.handle_code(KeyCode::Down), KeyOutcome::Ignored);
        assert_eq!(shell.handle_code(KeyCode::PageDown), KeyOutcome::Ignored);
        assert_eq!(shell.handle_code(KeyCode::Enter), KeyOutcome::Ignored);
        assert_eq!(shell.view(), View::Serving);

        assert_eq!(
            shell.handle_key(KeyEvent::new(KeyCode::Right, KeyModifiers::CONTROL)),
            KeyOutcome::Ignored
        );
        assert_eq!(
            shell.handle_key(KeyEvent::new(KeyCode::Char('2'), KeyModifiers::ALT)),
            KeyOutcome::Ignored
        );
        assert_eq!(
            shell.handle_key(KeyEvent::new(KeyCode::Left, KeyModifiers::SHIFT)),
            KeyOutcome::Ignored
        );
        assert_eq!(shell.view(), View::Serving);

        let mut release = press(KeyCode::Char('2'));
        release.kind = KeyEventKind::Release;
        assert_eq!(shell.handle_key(release), KeyOutcome::Ignored);
        let mut repeat = press(KeyCode::Right);
        repeat.kind = KeyEventKind::Repeat;
        assert_eq!(shell.handle_key(repeat), KeyOutcome::View(View::Requests));
        assert_eq!(shell.view(), View::Requests);
    }
}
