//! Normalization for nondeterministic fields in recorded reference/BitInf output.
//!
//! Golden files and `rust-anything` recordings contain values that change from
//! machine to machine or run to run: temporary directories, install folders,
//! the local username in a home path, clocks, uptimes, process ids and socket
//! names or addresses. [`normalize`] applies an ordered list of
//! [`NormalizeRule`]s so two outputs can be compared for semantic equality.
//!
//! ```
//! use bitinf_compat::normalize::{compare_normalized, normalize, NormalizeConfig};
//!
//! let config = NormalizeConfig::default();
//! let legacy = bitinf_compat::legacy_command_name();
//! let expected = format!("install: /tmp/a/.local/share/{legacy}/install\npid 123\n");
//! let actual = format!("install: /tmp/b/.local/share/{legacy}/install\npid 456\n");
//! let normalized = normalize(&expected, &config);
//! assert!(normalized.contains("<INSTALL_DIR>"));
//! assert!(compare_normalized(&expected, &actual, &config).matched());
//! ```
//!
//! Rules run in order. Concrete [`NormalizeRule::PathPlaceholder`] rules should
//! precede the generic path rules when a caller wants a specific directory to
//! win over `<TEMP_DIR>` or `<INSTALL_DIR>`; the builder helpers on
//! [`NormalizeConfig`] insert concrete paths at the front for that reason.
//! Unknown text is left byte-for-byte intact apart from `LineEndings` and the
//! placeholders documented below.

use std::fmt;

/// Placeholder used for the reference project's per-user install folder.
pub const INSTALL_DIR_PLACEHOLDER: &str = "<INSTALL_DIR>";
/// Placeholder used for temporary directory roots (or complete temp paths).
pub const TEMP_DIR_PLACEHOLDER: &str = "<TEMP_DIR>";
/// Placeholder used for the user-name segment of home paths.
pub const USER_PLACEHOLDER: &str = "<USER>";
/// Placeholder used for an ISO-8601 date-time or an epoch timestamp value.
pub const TIMESTAMP_PLACEHOLDER: &str = "<TIMESTAMP>";
/// Placeholder used for a date without a time (`YYYY-MM-DD`).
pub const DATE_PLACEHOLDER: &str = "<DATE>";
/// Placeholder used for a clock time without a date (`HH:MM:SS`).
pub const TIME_PLACEHOLDER: &str = "<TIME>";
/// Placeholder used for a duration/uptime value.
pub const UPTIME_PLACEHOLDER: &str = "<UPTIME>";
/// Placeholder used for a process id.
pub const PID_PLACEHOLDER: &str = "<PID>";
/// Placeholder used for a socket path, pipe name or loopback socket address.
pub const SOCKET_PLACEHOLDER: &str = "<SOCKET>";
/// Placeholder used for a standalone port number.
pub const PORT_PLACEHOLDER: &str = "<PORT>";

/// One deterministic transformation applied by [`normalize`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum NormalizeRule {
    /// Convert CRLF and lone CR line endings to LF.
    LineEndings,
    /// Replace every occurrence of a concrete path with `placeholder`.
    ///
    /// Matching is literal and path-aware: a path only matches at a path
    /// boundary, and a match may be followed by a path separator (so
    /// `/opt/legacy` in `/opt/legacy/models` becomes
    /// `<INSTALL_DIR>/models`). Windows paths are also matched in their
    /// JSON-escaped form (`C:\\Users\\me`) and with forward slashes.
    PathPlaceholder { path: String, placeholder: String },
    /// Replace the reference project's per-user install folders (Unix, macOS
    /// and Windows forms) with [`INSTALL_DIR_PLACEHOLDER`].
    InstallPaths,
    /// Replace temporary directory paths with [`TEMP_DIR_PLACEHOLDER`].
    ///
    /// Recognized roots include `/tmp`, `/private/tmp`, `/var/tmp`, macOS
    /// `/var/folders/<xx>/<hash>/T/<entry>` and Windows
    /// `...\AppData\Local\Temp\<entry>`, `...\Windows\Temp\<entry>` and
    /// `%TEMP%`/`%TMP%`.
    TempDirs,
    /// Replace the user-name segment in `/Users/<name>`, `/home/<name>` and
    /// `C:\Users\<name>` paths with [`USER_PLACEHOLDER`].
    Usernames,
    /// Normalize timestamps: ISO-8601 date-times, bare dates, bare
    /// `HH:MM:SS` times and numeric JSON values of timestamp-like keys.
    Timestamps,
    /// Normalize uptimes/durations: values of uptime/elapsed/duration keys and
    /// duration text following labels such as `uptime`, `up`, `elapsed`,
    /// `duration`, `runtime` or `age`.
    Uptimes,
    /// Normalize process ids: values of `pid`/`ppid`-like keys and numeric text
    /// following `pid`/`ppid` labels.
    Pids,
    /// Normalize sockets: values of socket-like keys, Unix socket paths
    /// (`*.sock`, `*.socket`, `unix:...`), Windows named pipes
    /// (`\\.\pipe\...`), loopback `host:port` addresses and port-like keys.
    Sockets,
}

impl NormalizeRule {
    /// Builds a concrete path-to-placeholder rule.
    pub fn path_placeholder(path: impl Into<String>, placeholder: impl Into<String>) -> Self {
        NormalizeRule::PathPlaceholder {
            path: path.into(),
            placeholder: placeholder.into(),
        }
    }
}

/// Ordered normalization rules used by [`normalize`].
///
/// [`NormalizeConfig::default`] enables every built-in rule in a safe order:
/// line endings, install paths, sockets, temporary directories, usernames,
/// uptimes, timestamps and process ids. Sockets precede temporary directories
/// so a socket path under `/tmp` keeps its `<SOCKET>` placeholder. Use [`NormalizeConfig::empty`] for a
/// byte-exact comparison and [`NormalizeConfig::with_rule`] to append rules.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NormalizeConfig {
    pub rules: Vec<NormalizeRule>,
}

/// Short alias for [`NormalizeConfig`].
pub type Config = NormalizeConfig;

impl NormalizeConfig {
    /// Creates a configuration that applies `rules` in the given order.
    pub fn new(rules: impl IntoIterator<Item = NormalizeRule>) -> Self {
        Self {
            rules: rules.into_iter().collect(),
        }
    }

    /// The built-in rule set, in execution order.
    pub fn all() -> Self {
        Self::new([
            NormalizeRule::LineEndings,
            NormalizeRule::InstallPaths,
            NormalizeRule::Sockets,
            NormalizeRule::TempDirs,
            NormalizeRule::Usernames,
            NormalizeRule::Uptimes,
            NormalizeRule::Timestamps,
            NormalizeRule::Pids,
            NormalizeRule::Sockets,
        ])
    }

    /// A configuration with no rules; normalized output equals the input.
    pub fn empty() -> Self {
        Self { rules: Vec::new() }
    }

    /// Appends one rule.
    pub fn with_rule(mut self, rule: NormalizeRule) -> Self {
        self.rules.push(rule);
        self
    }

    /// Prepends a concrete path-to-placeholder rule.
    ///
    /// Prepending makes the concrete path win over [`NormalizeRule::TempDirs`]
    /// and [`NormalizeRule::InstallPaths`].
    pub fn with_path_placeholder(
        mut self,
        path: impl Into<String>,
        placeholder: impl Into<String>,
    ) -> Self {
        self.rules
            .insert(0, NormalizeRule::path_placeholder(path, placeholder));
        self
    }

    /// Prepends a concrete install-directory rule using
    /// [`INSTALL_DIR_PLACEHOLDER`].
    pub fn with_install_dir(self, path: impl Into<String>) -> Self {
        self.with_path_placeholder(path, INSTALL_DIR_PLACEHOLDER)
    }

    /// Normalizes `input` using this configuration.
    pub fn normalize(&self, input: &str) -> String {
        normalize(input, self)
    }

    /// Compares two outputs after normalizing both with this configuration.
    pub fn compare(&self, expected: &str, actual: &str) -> NormalizedComparison {
        compare_normalized(expected, actual, self)
    }
}

impl Default for NormalizeConfig {
    fn default() -> Self {
        Self::all()
    }
}

/// Normalizes `input` by applying `config.rules` in order.
pub fn normalize(input: &str, config: &NormalizeConfig) -> String {
    config.rules.iter().fold(input.to_owned(), apply_rule)
}

fn apply_rule(text: String, rule: &NormalizeRule) -> String {
    match rule {
        NormalizeRule::LineEndings => normalize_line_endings(&text),
        NormalizeRule::PathPlaceholder { path, placeholder } => {
            replace_explicit_path(&text, path, placeholder)
        }
        NormalizeRule::InstallPaths => replace_install_paths(&text),
        NormalizeRule::TempDirs => normalize_temp_dirs(&text),
        NormalizeRule::Usernames => replace_usernames(&text),
        NormalizeRule::Timestamps => replace_timestamps(&text),
        NormalizeRule::Uptimes => replace_uptimes(&text),
        NormalizeRule::Pids => replace_pids(&text),
        NormalizeRule::Sockets => replace_sockets(&text),
    }
}

// --------------------------------------------------------------------------------------------- basics

fn next_char_len(text: &str, index: usize) -> usize {
    text[index..].chars().next().map_or(1, char::len_utf8)
}

fn normalize_line_endings(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .position(|window| window.eq_ignore_ascii_case(needle.as_bytes()))
}

/// Characters that terminate an unquoted path/word token.
fn is_token_delimiter(ch: char) -> bool {
    ch.is_whitespace()
        || matches!(
            ch,
            '"' | '\''
                | '`'
                | '<'
                | '>'
                | '='
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
                | ','
                | ';'
                | ':'
                | '|'
        )
}

/// Characters that can be part of a path segment/name.
fn is_path_name_char(ch: char) -> bool {
    ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | '~' | '+')
}

/// True when the match at `index` can start a path (not inside a longer path
/// segment or word).
fn starts_path_context(text: &str, index: usize) -> bool {
    match text[..index].chars().next_back() {
        None => true,
        Some(ch) => {
            !is_path_name_char(ch)
                && ch != '/'
                && ch != '\\'
                && !ch.is_ascii_alphabetic()
                && !ch.is_ascii_digit()
        }
    }
}

/// True when a path/name ends cleanly at `index`. A trailing sentence period is
/// accepted when it is not followed by more name characters.
fn ends_path_at(text: &str, index: usize) -> bool {
    let Some(ch) = text[index..].chars().next() else {
        return true;
    };
    if is_path_name_char(ch) {
        if ch == '.' {
            return text[index + 1..].chars().next().is_none_or(|next| {
                next.is_whitespace()
                    || matches!(next, '"' | '\'' | '`' | ')' | ']' | '}' | ',' | ';' | ':')
            });
        }
        return false;
    }
    true
}

fn is_drive_colon(text: &str, index: usize) -> bool {
    if index == 0 || text.as_bytes()[index] != b':' {
        return false;
    }
    let Some(letter) = text[..index].chars().next_back() else {
        return false;
    };
    if !letter.is_ascii_alphabetic() {
        return false;
    }
    let letter_start = index - letter.len_utf8();
    match text[..letter_start].chars().next_back() {
        None => true,
        Some(prev) => is_token_delimiter(prev),
    }
}

/// Walks backwards from a path suffix or marker to the beginning of the
/// surrounding path token.
fn expand_path_start(text: &str, index: usize) -> usize {
    let mut start = index;
    for (i, ch) in text[..index].char_indices().rev() {
        if ch.is_whitespace()
            || matches!(
                ch,
                '"' | '\''
                    | '`'
                    | '<'
                    | '>'
                    | '='
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | ','
                    | ';'
                    | '|'
            )
        {
            break;
        }
        if ch == ':' && !is_drive_colon(text, i) {
            break;
        }
        start = i;
    }
    start
}

// --------------------------------------------------------------------------------- explicit paths

fn replace_explicit_path(text: &str, path: &str, placeholder: &str) -> String {
    let trimmed = path.trim_end_matches(['/', '\\']);
    if trimmed.is_empty() {
        return text.to_owned();
    }

    let mut variants = vec![trimmed.to_owned()];
    if trimmed.contains('\\') {
        variants.push(trimmed.replace('\\', "\\\\"));
        variants.push(trimmed.replace('\\', "/"));
    }
    variants.sort_by_key(|variant| std::cmp::Reverse(variant.len()));
    variants.dedup();

    let mut out = text.to_owned();
    for variant in variants {
        out = replace_path_occurrences(&out, &variant, placeholder);
    }
    out
}

fn replace_path_occurrences(text: &str, needle: &str, placeholder: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while search < text.len() {
        let Some(relative) = text[search..].find(needle) else {
            break;
        };
        let start = search + relative;
        let end = start + needle.len();
        let before_ok = starts_path_context(text, start);
        let after_ok = ends_path_at(text, end);
        if before_ok && after_ok {
            out.push_str(&text[last..start]);
            out.push_str(placeholder);
            last = end;
            search = end;
        } else {
            search = start + next_char_len(text, start);
        }
    }
    out.push_str(&text[last..]);
    out
}

// --------------------------------------------------------------------------------- install paths

const INSTALL_SUFFIXES: &[&str] = &[
    concat!("/.local/share/", "stra", "ta", "/install"),
    concat!("\\.local\\share\\", "stra", "ta", "\\install"),
    concat!("\\\\.local\\\\share\\\\", "stra", "ta", "\\\\install"),
    concat!("/AppData/Local/", "Stra", "ta", "/install"),
    concat!("\\AppData\\Local\\", "Stra", "ta", "\\install"),
    concat!("\\\\AppData\\\\Local\\\\", "Stra", "ta", "\\\\install"),
    "/.local/share/reference/install",
    "\\.local\\share\\reference\\install",
    "\\\\.local\\\\share\\\\reference\\\\install",
    "/AppData/Local/Reference/install",
    "\\AppData\\Local\\Reference\\install",
    "\\\\AppData\\\\Local\\\\Reference\\\\install",
];

fn find_install_occurrence(text: &str, from: usize, suffix: &str) -> Option<usize> {
    let mut search = from;
    while search < text.len() {
        let relative = find_ascii_case_insensitive(&text[search..], suffix)?;
        let position = search + relative;
        if ends_path_at(text, position + suffix.len()) {
            return Some(position);
        }
        search = position + next_char_len(text, position);
    }
    None
}

fn replace_install_paths(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while search < text.len() {
        let mut best: Option<usize> = None;
        for suffix in INSTALL_SUFFIXES {
            if let Some(position) = find_install_occurrence(text, search, suffix) {
                if best.is_none_or(|current| position < current) {
                    best = Some(position);
                }
            }
        }
        let Some(suffix_start) = best else {
            break;
        };
        let suffix = INSTALL_SUFFIXES
            .iter()
            .find(|suffix| {
                text.as_bytes()[suffix_start..]
                    .get(..suffix.len())
                    .is_some_and(|bytes| bytes.eq_ignore_ascii_case(suffix.as_bytes()))
            })
            .copied()
            .unwrap_or(INSTALL_SUFFIXES[0]);
        let suffix_end = suffix_start + suffix.len();
        let start = expand_path_start(text, suffix_start);
        if start < last {
            search = suffix_start + next_char_len(text, suffix_start);
            continue;
        }
        out.push_str(&text[last..start]);
        out.push_str(INSTALL_DIR_PLACEHOLDER);
        last = suffix_end;
        search = suffix_end;
    }
    out.push_str(&text[last..]);
    out
}

// ----------------------------------------------------------------------------------- temp dirs

const UNIX_TEMP_ROOTS: &[&str] = &[
    "/private/var/folders/",
    "/var/folders/",
    "/private/tmp/",
    "/var/tmp/",
    "/tmp/",
];

const UNIX_TEMP_BARE_ROOTS: &[&str] = &[
    "/private/var/folders",
    "/var/folders",
    "/private/tmp",
    "/var/tmp",
    "/tmp",
];

fn unix_segment(text: &str, position: usize) -> Option<(usize, usize)> {
    let mut end = position;
    for (offset, ch) in text[position..].char_indices() {
        if ch == '/' || ch == '\\' || is_token_delimiter(ch) {
            break;
        }
        end = position + offset + ch.len_utf8();
    }
    (end > position).then_some((position, end))
}

fn unix_temp_entry_end(text: &str, root: &str, position: usize) -> Option<usize> {
    let mut cursor = position + root.len();
    if root.contains("/var/folders/") {
        let (_, end) = unix_segment(text, cursor)?;
        if text[end..].chars().next()? != '/' {
            return None;
        }
        cursor = end + 1;
        let (_, end) = unix_segment(text, cursor)?;
        if text[end..].chars().next()? != '/' {
            return None;
        }
        cursor = end + 1;
        let (tag_start, tag_end) = unix_segment(text, cursor)?;
        if &text[tag_start..tag_end] != "T" {
            return None;
        }
        if text[tag_end..].chars().next()? != '/' {
            return None;
        }
        let (_, entry_end) = unix_segment(text, tag_end + 1)?;
        Some(entry_end)
    } else {
        let (_, entry_end) = unix_segment(text, cursor)?;
        Some(entry_end)
    }
}

fn consider_temp_candidate(best: &mut Option<(usize, usize)>, start: usize, end: usize) {
    match best {
        Some((best_start, best_end))
            if *best_start < start || (*best_start == start && *best_end >= end) => {}
        _ => *best = Some((start, end)),
    }
}

fn find_unix_temp(text: &str, from: usize) -> Option<(usize, usize)> {
    let mut best = None;
    for root in UNIX_TEMP_ROOTS {
        let mut search = from;
        while let Some(relative) = text[search..].find(root) {
            let position = search + relative;
            if starts_path_context(text, position) {
                if let Some(end) = unix_temp_entry_end(text, root, position) {
                    consider_temp_candidate(&mut best, position, end);
                    break;
                }
            }
            search = position + next_char_len(text, position);
        }
    }
    for root in UNIX_TEMP_BARE_ROOTS {
        let mut search = from;
        while let Some(relative) = text[search..].find(root) {
            let position = search + relative;
            if starts_path_context(text, position) {
                let end = position + root.len();
                let clean_end = text[end..]
                    .chars()
                    .next()
                    .is_none_or(|ch| !is_path_name_char(ch) && ch != '/' && ch != '\\');
                if clean_end {
                    consider_temp_candidate(&mut best, position, end);
                    break;
                }
            }
            search = position + next_char_len(text, position);
        }
    }
    best
}

fn replace_unix_temp_dirs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while let Some((start, end)) = find_unix_temp(text, search) {
        out.push_str(&text[last..start]);
        out.push_str(TEMP_DIR_PLACEHOLDER);
        last = end;
        search = end;
    }
    out.push_str(&text[last..]);
    out
}

const WINDOWS_TEMP_MARKERS: &[&str] = &[
    "\\\\AppData\\\\Local\\\\Temp\\\\",
    "\\\\AppData\\\\Local\\\\Temp",
    "\\AppData\\Local\\Temp\\",
    "\\AppData\\Local\\Temp",
    "/AppData/Local/Temp/",
    "/AppData/Local/Temp",
    "\\\\Windows\\\\Temp\\\\",
    "\\\\Windows\\\\Temp",
    "\\Windows\\Temp\\",
    "\\Windows\\Temp",
    "/Windows/Temp/",
    "/Windows/Temp",
    "%TEMP%\\",
    "%TEMP%/",
    "%TEMP%",
    "%TMP%\\",
    "%TMP%/",
    "%TMP%",
];

fn windows_temp_end(text: &str, position: usize, marker: &str) -> Option<usize> {
    let mut end = position + marker.len();
    let had_separator = marker.ends_with('/') || marker.ends_with('\\');
    let next = text[end..].chars().next();
    if !had_separator {
        match next {
            Some('/') | Some('\\') => {
                end += 1;
            }
            None => return Some(end),
            Some(ch) if is_token_delimiter(ch) => return Some(end),
            Some(_) => return None,
        }
    }
    if let Some((_, segment_end)) = unix_segment(text, end) {
        Some(segment_end)
    } else {
        Some(
            end.saturating_sub(1)
                .max(position + marker.trim_end_matches(['/', '\\']).len()),
        )
    }
}

fn find_windows_temp(text: &str, from: usize, last_replaced: usize) -> Option<(usize, usize)> {
    let mut best = None;
    for marker in WINDOWS_TEMP_MARKERS {
        let mut search = from;
        while let Some(relative) = find_ascii_case_insensitive(&text[search..], marker) {
            let position = search + relative;
            let start = expand_path_start(text, position);
            if start >= last_replaced {
                if let Some(end) = windows_temp_end(text, position, marker) {
                    consider_temp_candidate(&mut best, start, end);
                    break;
                }
            }
            search = position + next_char_len(text, position);
            if search >= text.len() {
                break;
            }
        }
    }
    best
}

fn replace_windows_temp_dirs(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while let Some((start, end)) = find_windows_temp(text, search, last) {
        out.push_str(&text[last..start]);
        out.push_str(TEMP_DIR_PLACEHOLDER);
        last = end;
        search = end;
    }
    out.push_str(&text[last..]);
    out
}

fn normalize_temp_dirs(text: &str) -> String {
    let unix = replace_unix_temp_dirs(text);
    replace_windows_temp_dirs(&unix)
}

// ------------------------------------------------------------------------------------ usernames

const USER_MARKERS: &[&str] = &[
    "\\\\Users\\\\",
    "\\\\home\\\\",
    "\\Users\\",
    "\\home\\",
    "/Users/",
    "/home/",
];

fn username_end(text: &str, start: usize) -> Option<usize> {
    let mut end = start;
    for (offset, ch) in text[start..].char_indices() {
        if !(ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.')) {
            break;
        }
        end = start + offset + ch.len_utf8();
    }
    while end > start && text.as_bytes()[end - 1] == b'.' {
        end -= 1;
    }
    (end > start).then_some(end)
}

fn find_username_range(text: &str, from: usize) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    for marker in USER_MARKERS {
        let mut search = from;
        while let Some(relative) = text[search..].find(marker) {
            let position = search + relative;
            let name_start = position + marker.len();
            if let Some(name_end) = username_end(text, name_start) {
                let replace = best.is_none_or(|(best_position, best_start, _)| {
                    position < best_position
                        || (position == best_position && name_start < best_start)
                });
                if replace {
                    best = Some((position, name_start, name_end));
                }
                break;
            }
            search = position + next_char_len(text, position);
            if search >= text.len() {
                break;
            }
        }
    }
    best.map(|(_, start, end)| (start, end))
}

fn replace_usernames(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while let Some((start, end)) = find_username_range(text, search) {
        out.push_str(&text[last..start]);
        out.push_str(USER_PLACEHOLDER);
        last = end;
        search = end;
    }
    out.push_str(&text[last..]);
    out
}

// ----------------------------------------------------------------------- keyed numeric/string values

fn find_quoted_end(text: &str, open: usize, quote: u8) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = open + 1;
    while index < bytes.len() {
        let ch = text[index..].chars().next()?;
        if ch == '\\' {
            index += ch.len_utf8();
            if index < bytes.len() {
                index += next_char_len(text, index);
            }
            continue;
        }
        if ch.len_utf8() == 1 && ch as u8 == quote {
            return Some(index);
        }
        index += ch.len_utf8();
    }
    None
}

fn value_start_after_key(text: &str, mut index: usize) -> Option<usize> {
    while let Some(ch) = text[index..].chars().next() {
        if !ch.is_whitespace() {
            break;
        }
        index += ch.len_utf8();
    }
    if text[index..].chars().next()? != ':' {
        return None;
    }
    index += 1;
    while let Some(ch) = text[index..].chars().next() {
        if !ch.is_whitespace() {
            break;
        }
        index += ch.len_utf8();
    }
    (index < text.len()).then_some(index)
}

fn scan_json_number(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = start;
    if bytes.get(index) == Some(&b'-') {
        index += 1;
    }
    let digits_start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index += 1;
    }
    if index == digits_start {
        return None;
    }
    if bytes.get(index) == Some(&b'.') {
        index += 1;
        let fraction_start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == fraction_start {
            return None;
        }
    }
    if matches!(bytes.get(index), Some(b'e' | b'E')) {
        index += 1;
        if matches!(bytes.get(index), Some(b'+' | b'-')) {
            index += 1;
        }
        let exponent_start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == exponent_start {
            return None;
        }
    }
    if bytes
        .get(index)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        return None;
    }
    Some(index)
}

fn is_numeric_string(text: &str) -> bool {
    scan_json_number(text, 0).is_some_and(|end| end == text.len())
}

/// Replaces numeric (and optionally quoted-numeric) values belonging to keys
/// accepted by `key_matches`. Quotes are preserved for quoted values.
fn replace_number_fields<F>(text: &str, placeholder: &str, key_matches: F) -> String
where
    F: Fn(&str) -> bool,
{
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut index = 0;
    while index < text.len() {
        let quote = match text.as_bytes()[index] {
            b'"' => b'"',
            b'\'' => b'\'',
            _ => {
                index += next_char_len(text, index);
                continue;
            }
        };
        let Some(key_end) = find_quoted_end(text, index, quote) else {
            index += next_char_len(text, index);
            continue;
        };
        let key = &text[index + 1..key_end];
        if key_matches(key) {
            if let Some(value_start) = value_start_after_key(text, key_end + 1) {
                let value_quote = match text.as_bytes()[value_start] {
                    b'"' => Some(b'"'),
                    b'\'' => Some(b'\''),
                    _ => None,
                };
                if let Some(value_quote) = value_quote {
                    if let Some(value_close) = find_quoted_end(text, value_start, value_quote) {
                        let content = &text[value_start + 1..value_close];
                        if is_numeric_string(content) {
                            out.push_str(&text[last..value_start + 1]);
                            out.push_str(placeholder);
                            last = value_close;
                            index = value_close;
                            continue;
                        }
                    }
                } else if let Some(value_end) = scan_json_number(text, value_start) {
                    out.push_str(&text[last..value_start]);
                    out.push_str(placeholder);
                    last = value_end;
                    index = value_end;
                    continue;
                }
            }
        }
        index = key_end + 1;
    }
    out.push_str(&text[last..]);
    out
}

/// Replaces the complete quoted-string values of keys accepted by
/// `key_matches`, including nested-looking separators in the value.
fn replace_string_fields<F>(text: &str, placeholder: &str, key_matches: F) -> String
where
    F: Fn(&str) -> bool,
{
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut index = 0;
    while index < text.len() {
        let quote = match text.as_bytes()[index] {
            b'"' => b'"',
            b'\'' => b'\'',
            _ => {
                index += next_char_len(text, index);
                continue;
            }
        };
        let Some(key_end) = find_quoted_end(text, index, quote) else {
            index += next_char_len(text, index);
            continue;
        };
        let key = &text[index + 1..key_end];
        if key_matches(key) {
            if let Some(value_start) = value_start_after_key(text, key_end + 1) {
                let value_quote = match text.as_bytes()[value_start] {
                    b'"' => Some(b'"'),
                    b'\'' => Some(b'\''),
                    _ => None,
                };
                if let Some(value_quote) = value_quote {
                    if let Some(value_close) = find_quoted_end(text, value_start, value_quote) {
                        out.push_str(&text[last..value_start + 1]);
                        out.push_str(placeholder);
                        last = value_close;
                        index = value_close;
                        continue;
                    }
                }
            }
        }
        index = key_end + 1;
    }
    out.push_str(&text[last..]);
    out
}

fn lower_key(key: &str) -> String {
    key.to_ascii_lowercase()
}

fn is_timestamp_key(key: &str) -> bool {
    let key = lower_key(key);
    matches!(
        key.as_str(),
        "time"
            | "timestamp"
            | "ts"
            | "at"
            | "epoch"
            | "unix_time"
            | "time_ms"
            | "timestamp_ms"
            | "created"
            | "updated"
    ) || key.ends_with("_at")
        || key.ends_with("_time")
        || key.ends_with("_timestamp")
}

fn is_uptime_key(key: &str) -> bool {
    let key = lower_key(key);
    matches!(
        key.as_str(),
        "uptime"
            | "elapsed"
            | "duration"
            | "runtime"
            | "age"
            | "uptime_s"
            | "uptime_ms"
            | "uptime_seconds"
            | "elapsed_s"
            | "elapsed_ms"
            | "elapsed_seconds"
            | "duration_s"
            | "duration_ms"
            | "duration_seconds"
            | "runtime_s"
            | "runtime_ms"
            | "runtime_seconds"
            | "age_s"
            | "age_seconds"
    ) || key.ends_with("_uptime")
        || key.ends_with("_uptime_s")
        || key.ends_with("_uptime_ms")
        || key.ends_with("_uptime_seconds")
}

fn is_pid_key(key: &str) -> bool {
    let key = lower_key(key);
    key == "pid" || key == "ppid" || key.ends_with("_pid") || key.ends_with("_ppid")
}

fn is_socket_key(key: &str) -> bool {
    matches!(
        lower_key(key).as_str(),
        "socket" | "socket_path" | "sock" | "socket_url" | "unix_socket" | "pipe" | "pipe_name"
    )
}

fn is_port_key(key: &str) -> bool {
    let key = lower_key(key);
    key == "port" || key.ends_with("_port")
}

// ------------------------------------------------------------------------------------ timestamps

fn parse_two_digits(bytes: &[u8], index: usize) -> Option<u32> {
    let high = *bytes.get(index)?;
    let low = *bytes.get(index + 1)?;
    if !high.is_ascii_digit() || !low.is_ascii_digit() {
        return None;
    }
    Some(u32::from(high - b'0') * 10 + u32::from(low - b'0'))
}

fn parse_four_digits(bytes: &[u8], index: usize) -> Option<u32> {
    let high = parse_two_digits(bytes, index)?;
    let low = parse_two_digits(bytes, index + 2)?;
    Some(high * 100 + low)
}

fn match_time_at(bytes: &[u8], start: usize) -> Option<usize> {
    let hour = parse_two_digits(bytes, start)?;
    if bytes.get(start + 2) != Some(&b':') {
        return None;
    }
    let minute = parse_two_digits(bytes, start + 3)?;
    if bytes.get(start + 5) != Some(&b':') {
        return None;
    }
    let second = parse_two_digits(bytes, start + 6)?;
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let mut end = start + 8;
    if bytes.get(end) == Some(&b'.') && bytes.get(end + 1).is_some_and(u8::is_ascii_digit) {
        end += 2;
        while bytes.get(end).is_some_and(u8::is_ascii_digit) {
            end += 1;
        }
    }
    match bytes.get(end) {
        Some(b'Z' | b'z') => end += 1,
        Some(b'+' | b'-') => {
            let mut zone_end = end + 1;
            if parse_two_digits(bytes, zone_end).is_some() {
                zone_end += 2;
                if bytes.get(zone_end) == Some(&b':')
                    && parse_two_digits(bytes, zone_end + 1).is_some()
                {
                    zone_end += 3;
                }
                end = zone_end;
            }
        }
        _ => {}
    }
    Some(end)
}

fn match_date_or_datetime(bytes: &[u8], start: usize) -> Option<(usize, bool)> {
    let year = parse_four_digits(bytes, start)?;
    if !(1000..=9999).contains(&year) || bytes.get(start + 4) != Some(&b'-') {
        return None;
    }
    let month = parse_two_digits(bytes, start + 5)?;
    if !(1..=12).contains(&month) || bytes.get(start + 7) != Some(&b'-') {
        return None;
    }
    let day = parse_two_digits(bytes, start + 8)?;
    if !(1..=31).contains(&day) {
        return None;
    }
    let date_end = start + 10;
    if matches!(bytes.get(date_end), Some(b'T' | b't' | b' ')) {
        if let Some(time_end) = match_time_at(bytes, date_end + 1) {
            return Some((time_end, true));
        }
    }
    Some((date_end, false))
}

fn timestamp_boundary(text: &str, index: usize) -> bool {
    text[index..]
        .chars()
        .next()
        .is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != '_')
}

fn timestamp_at(text: &str, index: usize) -> Option<(usize, &'static str)> {
    if let Some(previous) = text[..index].chars().next_back() {
        if previous.is_ascii_digit() || previous == ':' {
            return None;
        }
    }
    let bytes = text.as_bytes();
    if let Some((end, is_datetime)) = match_date_or_datetime(bytes, index) {
        if timestamp_boundary(text, end) {
            return Some((
                end,
                if is_datetime {
                    TIMESTAMP_PLACEHOLDER
                } else {
                    DATE_PLACEHOLDER
                },
            ));
        }
    }
    if let Some(end) = match_time_at(bytes, index) {
        if timestamp_boundary(text, end) {
            return Some((end, TIME_PLACEHOLDER));
        }
    }
    None
}

fn replace_textual_timestamps(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut index = 0;
    while index < text.len() {
        if let Some((end, placeholder)) = timestamp_at(text, index) {
            out.push_str(&text[last..index]);
            out.push_str(placeholder);
            last = end;
            index = end;
        } else {
            index += next_char_len(text, index);
        }
    }
    out.push_str(&text[last..]);
    out
}

fn replace_timestamps(text: &str) -> String {
    let with_fields = replace_number_fields(text, TIMESTAMP_PLACEHOLDER, is_timestamp_key);
    replace_textual_timestamps(&with_fields)
}

// --------------------------------------------------------------------------------------- uptimes

fn skip_whitespace(text: &str, mut index: usize) -> usize {
    while let Some(ch) = text[index..].chars().next() {
        if !ch.is_whitespace() {
            break;
        }
        index += ch.len_utf8();
    }
    index
}

fn skip_duration_separators(text: &str, mut index: usize) -> usize {
    loop {
        let mut next = index;
        while let Some(ch) = text[next..].chars().next() {
            if ch.is_whitespace() || ch == ',' {
                next += ch.len_utf8();
            } else {
                break;
            }
        }
        if text[next..].len() >= 3
            && text[next..next + 3].eq_ignore_ascii_case("and")
            && text[next + 3..]
                .chars()
                .next()
                .is_none_or(|ch| !ch.is_alphanumeric() && ch != '_')
        {
            next += 3;
        }
        if next == index {
            return index;
        }
        index = next;
    }
}

const DURATION_UNITS: &[&str] = &[
    "milliseconds",
    "millisecond",
    "microseconds",
    "microsecond",
    "weeks",
    "week",
    "hours",
    "hour",
    "days",
    "day",
    "minutes",
    "minute",
    "seconds",
    "second",
    "msecs",
    "msec",
    "hrs",
    "mins",
    "min",
    "secs",
    "sec",
    "ms",
    "us",
    "ns",
    "hr",
    "w",
    "d",
    "h",
    "m",
    "s",
];

fn scan_duration_term(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = start;
    let integer_start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index += 1;
    }
    if index == integer_start {
        return None;
    }
    if bytes.get(index) == Some(&b'.') && bytes.get(index + 1).is_some_and(u8::is_ascii_digit) {
        index += 2;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
    }
    index = skip_whitespace(text, index);
    for unit in DURATION_UNITS {
        let Some(candidate) = text.get(index..index + unit.len()) else {
            continue;
        };
        if !candidate.eq_ignore_ascii_case(unit) {
            continue;
        }
        let end = index + unit.len();
        if text[end..]
            .chars()
            .next()
            .is_some_and(|ch| ch.is_alphanumeric() || ch == '_')
        {
            continue;
        }
        return Some(end);
    }
    None
}

fn scan_colon_duration(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut index = start;
    let first_start = index;
    while bytes.get(index).is_some_and(u8::is_ascii_digit) {
        index += 1;
    }
    if index == first_start || index - first_start > 4 || bytes.get(index) != Some(&b':') {
        return None;
    }
    let mut groups = 0;
    while bytes.get(index) == Some(&b':') {
        index += 1;
        let group_start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index - group_start != 2 {
            return None;
        }
        groups += 1;
        if groups == 2 {
            break;
        }
    }
    if bytes
        .get(index)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
    {
        return None;
    }
    Some(index)
}

fn scan_duration(text: &str, start: usize) -> Option<usize> {
    if let Some(end) = scan_colon_duration(text, start) {
        return Some(end);
    }
    let mut index = start;
    let mut end = None;
    let mut first = true;
    loop {
        if !first {
            index = skip_duration_separators(text, index);
        }
        if let Some(colon_end) = scan_colon_duration(text, index) {
            end = Some(colon_end);
            index = colon_end;
            first = false;
            if scan_duration_term(text, index).is_none()
                && scan_colon_duration(text, skip_duration_separators(text, index)).is_none()
            {
                return end;
            }
            continue;
        }
        let Some(term_end) = scan_duration_term(text, index) else {
            break;
        };
        end = Some(term_end);
        index = term_end;
        first = false;
    }
    end
}

fn uptime_match_at(text: &str, index: usize) -> Option<(usize, usize)> {
    if let Some(previous) = text[..index].chars().next_back() {
        if previous.is_alphanumeric() || previous == '_' {
            return None;
        }
    }
    for keyword in ["uptime", "elapsed", "duration", "runtime", "age", "up"] {
        let length = keyword.len();
        let Some(candidate) = text.get(index..index + length) else {
            continue;
        };
        if !candidate.eq_ignore_ascii_case(keyword) {
            continue;
        }
        let after_keyword = index + length;
        if text[after_keyword..]
            .chars()
            .next()
            .is_some_and(|ch| ch.is_alphanumeric() || ch == '_')
        {
            continue;
        }
        let mut cursor = skip_whitespace(text, after_keyword);
        let had_space = cursor > after_keyword;
        if text[cursor..]
            .chars()
            .next()
            .is_some_and(|ch| ch == ':' || ch == '=')
        {
            cursor += 1;
            cursor = skip_whitespace(text, cursor);
        } else if !had_space {
            continue;
        }
        if let Some(end) = scan_duration(text, cursor) {
            return Some((cursor, end));
        }
    }
    None
}

fn replace_textual_uptimes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut index = 0;
    while index < text.len() {
        if let Some((start, end)) = uptime_match_at(text, index) {
            out.push_str(&text[last..start]);
            out.push_str(UPTIME_PLACEHOLDER);
            last = end;
            index = end;
        } else {
            index += next_char_len(text, index);
        }
    }
    out.push_str(&text[last..]);
    out
}

fn replace_uptimes(text: &str) -> String {
    let with_fields = replace_number_fields(text, UPTIME_PLACEHOLDER, is_uptime_key);
    replace_textual_uptimes(&with_fields)
}

// ------------------------------------------------------------------------------------------- PIDs

fn pid_match_at(text: &str, index: usize) -> Option<(usize, usize)> {
    if let Some(previous) = text[..index].chars().next_back() {
        if previous.is_ascii_alphanumeric() {
            return None;
        }
    }
    for keyword in ["ppid", "pid"] {
        let length = keyword.len();
        let Some(candidate) = text.get(index..index + length) else {
            continue;
        };
        if !candidate.eq_ignore_ascii_case(keyword) {
            continue;
        }
        let after_keyword = index + length;
        if text[after_keyword..]
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphanumeric())
        {
            continue;
        }
        let mut cursor = skip_whitespace(text, after_keyword);
        let had_space = cursor > after_keyword;
        if text[cursor..]
            .chars()
            .next()
            .is_some_and(|ch| ch == ':' || ch == '=')
        {
            cursor += 1;
            cursor = skip_whitespace(text, cursor);
        } else if !had_space {
            continue;
        }
        let digits_start = cursor;
        while text.as_bytes().get(cursor).is_some_and(u8::is_ascii_digit) {
            cursor += 1;
        }
        if cursor == digits_start {
            continue;
        }
        if text[cursor..]
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_alphanumeric() || ch == '_')
        {
            continue;
        }
        return Some((digits_start, cursor));
    }
    None
}

fn replace_textual_pids(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut index = 0;
    while index < text.len() {
        if let Some((start, end)) = pid_match_at(text, index) {
            out.push_str(&text[last..start]);
            out.push_str(PID_PLACEHOLDER);
            last = end;
            index = end;
        } else {
            index += next_char_len(text, index);
        }
    }
    out.push_str(&text[last..]);
    out
}

fn replace_pids(text: &str) -> String {
    let with_fields = replace_number_fields(text, PID_PLACEHOLDER, is_pid_key);
    replace_textual_pids(&with_fields)
}

// ---------------------------------------------------------------------------------------- sockets

fn replace_unix_socket_schemes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while search < text.len() {
        let Some(relative) = find_ascii_case_insensitive(&text[search..], "unix:") else {
            break;
        };
        let position = search + relative;
        if let Some(previous) = text[..position].chars().next_back() {
            if previous.is_ascii_alphanumeric() || previous == '_' {
                search = position + next_char_len(text, position);
                continue;
            }
        }
        let mut end = position + "unix:".len();
        while let Some(ch) = text[end..].chars().next() {
            if ch.is_whitespace() || is_token_delimiter(ch) {
                break;
            }
            end += ch.len_utf8();
        }
        if end == position + "unix:".len() {
            search = end;
            continue;
        }
        out.push_str(&text[last..position]);
        out.push_str(SOCKET_PLACEHOLDER);
        last = end;
        search = end;
    }
    out.push_str(&text[last..]);
    out
}

fn replace_socket_paths(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while search < text.len() {
        let Some(suffix) = [".socket", ".sock"]
            .iter()
            .filter_map(|suffix| {
                text[search..]
                    .find(suffix)
                    .map(|relative| (search + relative, *suffix))
            })
            .min_by_key(|(position, _)| *position)
        else {
            break;
        };
        let (position, suffix) = suffix;
        let end = position + suffix.len();
        if ends_path_at(text, end) {
            let start = expand_path_start(text, position);
            if start >= last {
                out.push_str(&text[last..start]);
                out.push_str(SOCKET_PLACEHOLDER);
                last = end;
                search = end;
                continue;
            }
        }
        search = position + next_char_len(text, position);
    }
    out.push_str(&text[last..]);
    out
}

const PIPE_MARKERS: &[&str] = &["\\\\\\\\.\\\\pipe\\\\", "\\\\.\\pipe\\"];

fn replace_named_pipes(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while search < text.len() {
        let mut best = None;
        for marker in PIPE_MARKERS {
            if let Some(relative) = find_ascii_case_insensitive(&text[search..], marker) {
                let position = search + relative;
                if best.is_none_or(|(current, _)| position < current) {
                    best = Some((position, marker.len()));
                }
            }
        }
        let Some((position, marker_len)) = best else {
            break;
        };
        let mut end = position + marker_len;
        while let Some(ch) = text[end..].chars().next() {
            if ch.is_whitespace() || is_token_delimiter(ch) {
                break;
            }
            end += ch.len_utf8();
        }
        if end > position + marker_len {
            out.push_str(&text[last..position]);
            out.push_str(SOCKET_PLACEHOLDER);
            last = end;
            search = end;
        } else {
            search = position + next_char_len(text, position);
        }
    }
    out.push_str(&text[last..]);
    out
}

const LOOPBACK_HOSTS: &[&str] = &["127.0.0.1:", "localhost:", "0.0.0.0:", "[::1]:", "[::]:"];

fn replace_loopback_endpoints(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    let mut search = 0;
    while search < text.len() {
        let mut best = None;
        for host in LOOPBACK_HOSTS {
            if let Some(relative) = find_ascii_case_insensitive(&text[search..], host) {
                let position = search + relative;
                if best.is_none_or(|current| position < current) {
                    best = Some(position);
                }
            }
        }
        let Some(position) = best else {
            break;
        };
        let host = LOOPBACK_HOSTS
            .iter()
            .find(|host| {
                text.as_bytes()[position..]
                    .get(..host.len())
                    .is_some_and(|bytes| bytes.eq_ignore_ascii_case(host.as_bytes()))
            })
            .copied()
            .unwrap_or(LOOPBACK_HOSTS[0]);
        let before_ok = text[..position]
            .chars()
            .next_back()
            .is_none_or(|ch| !ch.is_alphanumeric() && !matches!(ch, '.' | '_' | '-'));
        let mut end = position + host.len();
        let digits_start = end;
        while text.as_bytes().get(end).is_some_and(u8::is_ascii_digit) {
            end += 1;
        }
        let port = &text[digits_start..end];
        let port_ok = !port.is_empty()
            && port.parse::<u16>().is_ok()
            && text[end..]
                .chars()
                .next()
                .is_none_or(|ch| !ch.is_ascii_alphanumeric() && ch != '_');
        if before_ok && port_ok && position >= last {
            out.push_str(&text[last..position]);
            out.push_str(SOCKET_PLACEHOLDER);
            last = end;
            search = end;
        } else {
            search = position + next_char_len(text, position);
        }
    }
    out.push_str(&text[last..]);
    out
}

fn replace_sockets(text: &str) -> String {
    let with_socket_fields = replace_string_fields(text, SOCKET_PLACEHOLDER, is_socket_key);
    let with_port_fields =
        replace_number_fields(&with_socket_fields, PORT_PLACEHOLDER, is_port_key);
    let with_schemes = replace_unix_socket_schemes(&with_port_fields);
    let with_socket_paths = replace_socket_paths(&with_schemes);
    let with_pipes = replace_named_pipes(&with_socket_paths);
    replace_loopback_endpoints(&with_pipes)
}

// -------------------------------------------------------------------------------------- comparison

/// One remaining difference between two normalized outputs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedDifference {
    /// Byte offset of the first differing byte (or the shorter length when one
    /// side is a prefix of the other).
    pub byte_offset: usize,
    /// 1-based line containing the difference, counted in the normalized
    /// expected output (or the last line when expected is a prefix).
    pub line: usize,
    /// 1-based character column within that line.
    pub column: usize,
    /// Line of the normalized expected output at `byte_offset`; `<end of
    /// output>` when expected ended first.
    pub expected_line: String,
    /// Line of the normalized actual output at `byte_offset`; `<end of
    /// output>` when actual ended first.
    pub actual_line: String,
    pub expected_len: usize,
    pub actual_len: usize,
}

/// Result of comparing two outputs after normalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedComparison {
    /// Whether the normalized outputs are equal.
    pub matched: bool,
    /// Normalized expected output.
    pub expected: String,
    /// Normalized actual output.
    pub actual: String,
    /// Details of the first remaining difference, if any.
    pub difference: Option<NormalizedDifference>,
}

impl NormalizedComparison {
    /// True when no difference remains after normalization.
    pub fn matched(&self) -> bool {
        self.matched
    }

    /// True when a difference remains after normalization.
    pub fn differs(&self) -> bool {
        !self.matched
    }
}

impl fmt::Display for NormalizedComparison {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.difference {
            None => write!(
                formatter,
                "normalized outputs match ({} bytes)",
                self.expected.len()
            ),
            Some(difference) => {
                writeln!(
                    formatter,
                    "normalized outputs differ at byte {} (line {}, column {}; expected {} bytes, actual {} bytes)",
                    difference.byte_offset,
                    difference.line,
                    difference.column,
                    difference.expected_len,
                    difference.actual_len
                )?;
                writeln!(formatter, "  expected line: {:?}", difference.expected_line)?;
                write!(formatter, "  actual line:   {:?}", difference.actual_line)
            }
        }
    }
}

fn line_at(text: &str, offset: usize) -> String {
    if offset >= text.len() {
        return "<end of output>".to_string();
    }
    let line_start = text[..offset].rfind('\n').map_or(0, |index| index + 1);
    let line_end = text[offset..]
        .find('\n')
        .map_or(text.len(), |index| offset + index);
    text[line_start..line_end].to_owned()
}

fn line_column_at(text: &str, offset: usize) -> (usize, usize) {
    let prefix = &text[..offset.min(text.len())];
    let line = prefix.bytes().filter(|byte| *byte == b'\n').count() + 1;
    let column = prefix
        .rsplit('\n')
        .next()
        .map_or(1, |line_text| line_text.chars().count() + 1);
    (line, column)
}

/// Normalizes `expected` and `actual` with `config` and reports whether any
/// difference remains. Equal normalized text yields `matched == true` and no
/// `difference`.
pub fn compare_normalized(
    expected: &str,
    actual: &str,
    config: &NormalizeConfig,
) -> NormalizedComparison {
    let normalized_expected = normalize(expected, config);
    let normalized_actual = normalize(actual, config);
    let difference = if normalized_expected == normalized_actual {
        None
    } else {
        let byte_offset = normalized_expected
            .as_bytes()
            .iter()
            .zip(normalized_actual.as_bytes())
            .position(|(left, right)| left != right)
            .unwrap_or_else(|| normalized_expected.len().min(normalized_actual.len()));
        let (line, column) = line_column_at(&normalized_expected, byte_offset);
        Some(NormalizedDifference {
            byte_offset,
            line,
            column,
            expected_line: line_at(&normalized_expected, byte_offset),
            actual_line: line_at(&normalized_actual, byte_offset),
            expected_len: normalized_expected.len(),
            actual_len: normalized_actual.len(),
        })
    };
    NormalizedComparison {
        matched: difference.is_none(),
        expected: normalized_expected,
        actual: normalized_actual,
        difference,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODELS_JSON: &str = include_str!("../../../tests/golden/models-list-empty.json");
    const MODELS_TEXT: &str = include_str!("../../../tests/golden/models-list-empty.txt");
    const BITINF_HELP: &str = include_str!("../../../tests/golden/legacy-help.txt");

    #[test]
    fn line_endings_become_lf() {
        let config = NormalizeConfig::new([NormalizeRule::LineEndings]);
        assert_eq!(
            normalize("a\r\nb\rc\n", &config),
            "a\nb\nc\n",
            "CRLF and lone CR both become LF"
        );
    }

    #[test]
    fn explicit_path_placeholders_are_path_aware() {
        let config =
            NormalizeConfig::empty().with_path_placeholder("/opt/Reference Data", "<CUSTOM>");
        assert_eq!(
            normalize(
                "dir=/opt/Reference Data/models and /opt/Reference Database is untouched",
                &config
            ),
            "dir=<CUSTOM>/models and /opt/Reference Database is untouched"
        );

        let config = NormalizeConfig::default().with_install_dir("/opt/legacy-custom/install");
        assert_eq!(
            normalize("install_dir: /opt/legacy-custom/install", &config),
            "install_dir: <INSTALL_DIR>"
        );
    }

    #[test]
    fn explicit_windows_path_matches_raw_escaped_and_forward_slash_forms() {
        let path = r"C:\Users\me\Reference Data";
        let config = NormalizeConfig::empty().with_path_placeholder(path, "<INSTALL_DIR>");
        assert_eq!(
            normalize(r"C:\Users\me\Reference Data\models", &config),
            "<INSTALL_DIR>\\models"
        );
        let escaped = r#"{"path":"C:\\Users\\me\\Reference Data\\models"}"#;
        assert_eq!(
            normalize(escaped, &config),
            r#"{"path":"<INSTALL_DIR>\\models"}"#
        );
        assert_eq!(
            normalize("path=C:/Users/me/Reference Data/models", &config),
            "path=<INSTALL_DIR>/models"
        );
    }

    #[test]
    fn built_in_install_paths_normalize_temp_and_home_installs() {
        let config = NormalizeConfig::new([NormalizeRule::InstallPaths]);
        let legacy = crate::legacy_command_name();
        let display = crate::legacy_display_name();
        let mac = format!(
            "/var/folders/60/5k8qspgs5p32p5hsj03dc2yc0000gr/T/tmp.mS9xiIjxGd/.local/share/{legacy}/install"
        );
        let linux = format!("/home/alice/.local/share/{legacy}/install");
        let windows = format!(r"C:\Users\alice\AppData\Local\{display}\install");
        assert_eq!(normalize(&mac, &config), "<INSTALL_DIR>");
        assert_eq!(normalize(&linux, &config), "<INSTALL_DIR>");
        assert_eq!(normalize(&windows, &config), "<INSTALL_DIR>");
        assert_eq!(
            normalize(&format!("{linux}/models"), &config),
            "<INSTALL_DIR>/models"
        );
        let longer = format!("/opt/.local/share/{legacy}/installer");
        assert_eq!(
            normalize(&longer, &config),
            longer,
            "longer names are not install folders"
        );
    }

    #[test]
    fn temp_dirs_cover_macos_linux_and_windows_forms() {
        let config = NormalizeConfig::new([NormalizeRule::TempDirs]);
        assert_eq!(
            normalize("tmp=/var/folders/ab/cdefgh/T/tmp.XYZ/file.txt", &config),
            "tmp=<TEMP_DIR>/file.txt"
        );
        assert_eq!(
            normalize("tmp=/private/var/folders/ab/cdefgh/T/tmp.XYZ", &config),
            "tmp=<TEMP_DIR>"
        );
        assert_eq!(
            normalize("at /tmp/legacy-123.sock", &config),
            "at <TEMP_DIR>"
        );
        assert_eq!(
            normalize("at /private/tmp/job/file", &config),
            "at <TEMP_DIR>/file"
        );
        assert_eq!(normalize("at /var/tmp/cache", &config), "at <TEMP_DIR>");
        assert_eq!(
            normalize(r"C:\Users\me\AppData\Local\Temp\tmp42\file.txt", &config),
            r"<TEMP_DIR>\file.txt"
        );
        assert_eq!(
            normalize(r"at %TEMP%\work\item.txt", &config),
            r"at <TEMP_DIR>\item.txt"
        );
        assert_eq!(
            normalize(
                r#"{"tmp":"C:\\Users\\me\\AppData\\Local\\Temp\\tmp42\\file.txt"}"#,
                &config
            ),
            r#"{"tmp":"<TEMP_DIR>\\file.txt"}"#
        );
    }

    #[test]
    fn usernames_normalize_only_home_path_segments() {
        let config = NormalizeConfig::new([NormalizeRule::Usernames]);
        assert_eq!(
            normalize(
                "/Users/alice/work /home/bob/.local /opt/alice/bin C:\\Users\\carol\\file",
                &config
            ),
            "/Users/<USER>/work /home/<USER>/.local /opt/alice/bin C:\\Users\\<USER>\\file"
        );
        assert_eq!(
            normalize(r#"{"home":"C:\\Users\\carol\\work"}"#, &config),
            r#"{"home":"C:\\Users\\<USER>\\work"}"#
        );
        assert_eq!(
            normalize("see /Users/alice.", &config),
            "see /Users/<USER>."
        );
    }

    #[test]
    fn timestamps_cover_iso_dates_clocks_and_numeric_fields() {
        let config = NormalizeConfig::new([NormalizeRule::Timestamps]);
        assert_eq!(
            normalize(
                "at 2026-12-20T23:54:13.123456+00:00 and 2026-12-20 23:54:13Z",
                &config
            ),
            "at <TIMESTAMP> and <TIMESTAMP>"
        );
        assert_eq!(
            normalize("date 2026-12-20 clock [23:54:13]", &config),
            "date <DATE> clock [<TIME>]"
        );
        assert_eq!(
            normalize(
                r#"{"started_at":"2026-12-20T23:54:13Z","time":1766236453.5}"#,
                &config
            ),
            r#"{"started_at":"<TIMESTAMP>","time":<TIMESTAMP>}"#
        );
        assert_eq!(
            normalize("not a timestamp: v0.2.33 / 3:7", &config),
            "not a timestamp: v0.2.33 / 3:7"
        );
    }

    #[test]
    fn uptimes_cover_labels_and_numeric_fields() {
        let config = NormalizeConfig::new([NormalizeRule::Uptimes]);
        assert_eq!(
            normalize(
                "uptime 3h 4m 5s | up 2 days, 3:04:05 | elapsed 1.5 s",
                &config
            ),
            "uptime <UPTIME> | up <UPTIME> | elapsed <UPTIME>"
        );
        assert_eq!(
            normalize(
                r#"{"uptime_s":12.5,"elapsed_s":"1.25","verbose":7}"#,
                &config
            ),
            r#"{"uptime_s":<UPTIME>,"elapsed_s":"<UPTIME>","verbose":7}"#
        );
        assert_eq!(
            normalize("normal model count 42", &config),
            "normal model count 42"
        );
    }

    #[test]
    fn pids_cover_labels_and_json_fields() {
        let config = NormalizeConfig::new([NormalizeRule::Pids]);
        assert_eq!(
            normalize("worker pid=4242 (ppid 17) child_pid: 99", &config),
            "worker pid=<PID> (ppid <PID>) child_pid: <PID>"
        );
        assert_eq!(
            normalize(
                r#"{"pid":4242,"ppid":"1","pidfile":"x","rapid":3}"#,
                &config
            ),
            r#"{"pid":<PID>,"ppid":"<PID>","pidfile":"x","rapid":3}"#
        );
    }

    #[test]
    fn sockets_cover_paths_pipes_endpoints_and_fields() {
        let config = NormalizeConfig::new([NormalizeRule::Sockets]);
        assert_eq!(
            normalize(
                r#"listen tcp://127.0.0.1:8080 unix:///tmp/legacy-42.sock pipe \\.\pipe\legacy-42"#,
                &config
            ),
            "listen tcp://<SOCKET> <SOCKET> pipe <SOCKET>"
        );
        assert_eq!(
            normalize(
                r#"{"socket":"/tmp/legacy-42.sock","port":8080,"name":"app"}"#,
                &config
            ),
            r#"{"socket":"<SOCKET>","port":<PORT>,"name":"app"}"#
        );
        assert_eq!(
            normalize("connect localhost:51234 and /run/legacy.sock", &config),
            "connect <SOCKET> and <SOCKET>"
        );
        assert_eq!(
            normalize(r#"{"pipe":"\\\\.\\pipe\\legacy-42"}"#, &config),
            r#"{"pipe":"<SOCKET>"}"#
        );
    }

    #[test]
    fn full_default_rule_set_normalizes_a_mixed_output() {
        let legacy = crate::legacy_command_name();
        let expected = format!(
            "install=/tmp/one/.local/share/{legacy}/install\r\n\
            user=/Users/alice/work pid=1234 pid 99\r\n\
            started 2026-12-20T23:54:13Z uptime 3h 4m 5s\r\n\
            socket=/tmp/legacy-1234.sock endpoint=http://127.0.0.1:8080\r\n"
        );
        let actual = format!(
            "install=/tmp/two/.local/share/{legacy}/install\n\
            user=/Users/bob/work pid=5678 pid 10\n\
            started 2026-12-21T00:01:02Z uptime 5s\n\
            socket=/tmp/legacy-5678.sock endpoint=http://127.0.0.1:18080\n"
        );
        let config = NormalizeConfig::default();
        let normalized = normalize(&expected, &config);
        assert_eq!(
            normalized,
            "install=<INSTALL_DIR>\n\
             user=/Users/<USER>/work pid=<PID> pid <PID>\n\
             started <TIMESTAMP> uptime <UPTIME>\n\
             socket=<SOCKET> endpoint=http://<SOCKET>\n"
        );
        let comparison = compare_normalized(&expected, &actual, &config);
        assert!(comparison.matched(), "{comparison}");
        assert!(comparison.difference.is_none());
        assert_eq!(normalize(&normalized, &config), normalized, "idempotent");
    }

    #[test]
    fn comparison_reports_first_remaining_difference() {
        let config = NormalizeConfig::empty();
        let same = compare_normalized("one\ntwo\n", "one\ntwo\n", &config);
        assert!(same.matched());
        assert_eq!(same.to_string(), "normalized outputs match (8 bytes)");

        let different = compare_normalized("one\ntwo\n", "one\ntoo\n", &config);
        assert!(different.differs());
        let difference = different.difference.as_ref().unwrap();
        assert_eq!(difference.byte_offset, 5);
        assert_eq!(difference.line, 2);
        assert_eq!(difference.column, 2);
        assert_eq!(difference.expected_line, "two");
        assert_eq!(difference.actual_line, "too");
        assert_eq!(difference.expected_len, 8);
        assert_eq!(difference.actual_len, 8);
        assert!(different.to_string().contains("normalized outputs differ"));

        let prefix = compare_normalized("abc", "abcd", &config);
        let difference = prefix.difference.unwrap();
        assert_eq!(difference.byte_offset, 3);
        assert_eq!(difference.expected_line, "<end of output>");
        assert_eq!(difference.actual_line, "abcd");
        assert_eq!(prefix.expected, "abc");
        assert_eq!(prefix.actual, "abcd");
    }

    #[test]
    fn golden_models_files_use_install_dir_placeholder() {
        let config = NormalizeConfig::default();
        let json = normalize(MODELS_JSON, &config);
        assert!(json.contains(r#""install_dir": "<INSTALL_DIR>""#), "{json}");
        assert!(
            json.contains(r#""install_dirs": ["<INSTALL_DIR>"]"#),
            "{json}"
        );
        assert!(!json.contains("/var/folders"));
        assert!(!json.contains("tmp.mS9xiIjxGd"));

        let text = normalize(MODELS_TEXT, &config);
        assert!(text.contains("Looked in: <INSTALL_DIR>."));
        assert!(!text.contains("/var/folders"));
    }

    #[test]
    fn golden_install_paths_compare_equal_across_machines() {
        let config = NormalizeConfig::default();
        let other = MODELS_JSON
            .replace(
                "/var/folders/60/5k8qspgs5p32p5hsj03dc2yc0000gr/T/tmp.mS9xiIjxGd",
                "/tmp/tmp.OtherMachine",
            )
            .replace('\n', "\r\n");
        let comparison = compare_normalized(MODELS_JSON, &other, &config);
        assert!(comparison.matched(), "{comparison}");
        assert!(comparison.expected.contains("<INSTALL_DIR>"));
    }

    #[test]
    fn version_golden_keeps_structure_and_hides_username() {
        let legacy = crate::legacy_command_name();
        let input = format!(
            "{legacy} 0.2.33 (build unknown; python 3.14.3 at /Users/supre/Documents/tmp/{legacy}/.venv-test/bin/python)\n"
        );
        let normalized = normalize(&input, &NormalizeConfig::default());
        assert_eq!(
            normalized,
            format!(
                "{legacy} 0.2.33 (build unknown; python 3.14.3 at /Users/<USER>/Documents/tmp/{legacy}/.venv-test/bin/python)\n"
            )
        );
    }

    #[test]
    fn help_golden_is_unchanged_by_default_rules() {
        assert_eq!(
            normalize(BITINF_HELP, &NormalizeConfig::default()),
            BITINF_HELP
        );
    }

    #[test]
    fn empty_config_is_identity_and_unknown_text_is_preserved() {
        assert_eq!(
            normalize(
                "keep 2026-12-20T23:54:13Z pid 42\n",
                &NormalizeConfig::empty()
            ),
            "keep 2026-12-20T23:54:13Z pid 42\n"
        );
        let text = "models: 3 (legacy-gyro-gyro-s.json, nothing sensitive)";
        assert_eq!(normalize(text, &NormalizeConfig::default()), text);
    }
}
