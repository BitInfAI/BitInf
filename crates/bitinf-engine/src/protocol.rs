//! Engine wire protocol: parse the line-oriented stdout/stderr of the reference
//! `--serve` engine into typed events.
//!
//! Reference shapes (baseline `4f07a6b18`):
//!
//! * `terminal/serve/server.py`, engine initialization: the engine writes its
//!   startup facts on stdout as `INFO key=value ...` lines, then
//!   `READY <context> [stop] [hold] [holdb]` (`max_context`, `can_stop`,
//!   `can_hold`, `can_hold_batch`).
//! * `terminal/serve/server.py`, `_update_info`: INFO values are integers when
//!   `v.lstrip("-").isdigit()`, otherwise strings.
//! * `terminal/serve/server.py`, `_control` / `generate`: a generated token is
//!   `T <id>`; an engine refusal is `ERR <reason>`; a request ends with `DONE`.
//! * `terminal/serve/server.py`, `_parse_done`: `DONE <generated>
//!   <prompt_tokens> <prompt_ms> <decode_ms> <finish>` plus optional positional
//!   groups (draft counters, cache hits, expert tiers, `prompt_read`,
//!   `offloaded`) and trailing `chunk=` / `experts_streamed=` key=value pairs.
//! * `terminal/serve/server_parts/core.py`, `request_timings`: the `timings`
//!   shape derived from a DONE record (llama.cpp field names).
//!
//! The engine's stderr is diagnostics only (`stderr=self.log` at spawn), so
//! stderr lines always become [`Event::Log`]. Protocol lines this slice does
//! not type (for example `PP`, `RESUME`, `STAT`, `BADM`, `BDONE`, `BT`) also
//! surface as [`Event::Log`] on stdout rather than being dropped, and a
//! malformed line never aborts a stream.
//!
//! Pure functions ([`parse_line`], [`parse_stream_line`]) parse one complete
//! line. [`ProtocolParser`] keeps the incomplete tail of each stream across
//! arbitrary byte chunks (including a UTF-8 sequence split between chunks) and
//! returns events as soon as a line ends.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Which pipe a line came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Stream {
    Stdout,
    Stderr,
}

/// A value on an `INFO` line: an integer when the reference's
/// `v.lstrip("-").isdigit()` test holds, otherwise the original string.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum InfoValue {
    Int(i64),
    Text(String),
}

impl InfoValue {
    /// The integer value, when this field was numeric.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            InfoValue::Int(value) => Some(*value),
            InfoValue::Text(_) => None,
        }
    }

    /// The string value, when this field was not numeric.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            InfoValue::Int(_) => None,
            InfoValue::Text(value) => Some(value),
        }
    }
}

/// Facts collected from one `INFO` line. A repeated key keeps the last value,
/// as the reference's dict update does.
pub type Info = BTreeMap<String, InfoValue>;

/// The engine's startup answer: `READY <context> [flags...]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ready {
    /// The engine's `max_context` (`READY`'s second field).
    pub context: u32,
    /// `READY ... stop`: the engine honors STOP mid-request.
    pub can_stop: bool,
    /// `READY ... hold`: the engine takes `GEN hold=N:ID`.
    pub can_hold: bool,
    /// `READY ... holdb`: batch slots also end at the hold.
    pub can_hold_batch: bool,
    /// Flags after the three known ones, in line order.
    pub extra_flags: Vec<String>,
}

/// A parsed `DONE` record. Fields that the engine did not send (or sent in a
/// form this parser could not read) stay `None`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Done {
    pub generated: u64,
    pub prompt_tokens: u64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
    pub drafts_accepted: Option<u64>,
    pub drafts_offered: Option<u64>,
    pub reused: Option<u64>,
    pub hits: Option<u64>,
    pub lookups: Option<u64>,
    pub ram_blobs: Option<u64>,
    pub file_blobs: Option<u64>,
    pub file_mb: Option<f64>,
    pub prompt_read: Option<u64>,
    pub offloaded: Option<u64>,
    pub chunk: Option<u64>,
    pub experts_streamed: Option<u64>,
}

/// One request's timings, in the field names of the reference's `request_timings`
/// (the llama.cpp names exposed by `/v1/chat/completions`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Timings {
    pub cache_n: u64,
    pub prompt_n: u64,
    pub prompt_ms: f64,
    pub prompt_per_token_ms: Option<f64>,
    pub prompt_per_second: Option<f64>,
    pub predicted_n: u64,
    pub predicted_ms: Option<f64>,
    pub predicted_per_token_ms: Option<f64>,
    pub predicted_per_second: Option<f64>,
    pub draft_n: Option<u64>,
    pub draft_n_accepted: Option<u64>,
}

/// Round the way Python's `round(value, digits)` does for the engine's numbers:
/// decimal formatting with ties to even.
fn round_to(value: f64, digits: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.digits$}").parse::<f64>().unwrap_or(value)
}

impl Done {
    /// Build the `timings` record exactly like the reference's `request_timings`.
    ///
    /// `prompt_tokens` and `generated` are the caller's totals when they differ
    /// from the DONE record (the API layer can wrap or continue a native turn);
    /// [`Done::own_timings`] uses the record's own fields.
    pub fn timings(&self, prompt_tokens: u64, generated: u64) -> Timings {
        let mut cache_n = self.reused.unwrap_or(0);
        if let Some(prompt_read) = self.prompt_read {
            if self.finish != "cancel" {
                // #1870: a slot's own session may have held the rest, so the
                // prompt rate is not made of tokens the engine never read.
                cache_n = cache_n.max(prompt_tokens.saturating_sub(prompt_read));
            }
        }
        let prompt_n = prompt_tokens.saturating_sub(cache_n);
        let prompt_ms = round_to(self.prompt_ms, 1);
        let decode_ms = self.decode_ms;
        let (draft_n, draft_n_accepted) = match (self.drafts_offered, self.drafts_accepted) {
            (Some(offered), Some(accepted)) => (Some(offered), Some(accepted)),
            _ => (None, None),
        };
        Timings {
            cache_n,
            prompt_n,
            prompt_ms,
            prompt_per_token_ms: (prompt_n != 0)
                .then(|| round_to(self.prompt_ms / prompt_n as f64, 3)),
            prompt_per_second: (prompt_n != 0 && self.prompt_ms > 0.0)
                .then(|| round_to(prompt_n as f64 / (self.prompt_ms / 1000.0), 1)),
            predicted_n: generated,
            predicted_ms: Some(round_to(decode_ms, 1)),
            predicted_per_token_ms: (generated != 0)
                .then(|| round_to(decode_ms / generated as f64, 3)),
            predicted_per_second: (generated != 0 && decode_ms > 0.0)
                .then(|| round_to(generated as f64 / (decode_ms / 1000.0), 1)),
            draft_n,
            draft_n_accepted,
        }
    }

    /// [`Done::timings`] with the DONE record's own prompt and generated counts.
    pub fn own_timings(&self) -> Timings {
        self.timings(self.prompt_tokens, self.generated)
    }
}

/// A typed engine event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Event {
    /// The engine's startup answer (`READY ...`).
    Ready(Ready),
    /// One `INFO key=value ...` line.
    Info(Info),
    /// A generated token (`T <id>`). The value is the engine's raw token id.
    Token(i64),
    /// Timings derived from the preceding [`Event::Done`].
    Timings(Timings),
    /// The end of a request (`DONE ...`).
    Done(Done),
    /// An engine refusal (`ERR <reason>`); the reason has its leading `ERR`
    /// and surrounding whitespace removed, interior spacing preserved.
    Error(String),
    /// Diagnostics, unknown protocol lines, malformed lines, or blank-free
    /// stderr output. `line` is the line without its line terminator.
    Log { source: Stream, line: String },
}

fn stdout_log(line: &str) -> Vec<Event> {
    vec![Event::Log {
        source: Stream::Stdout,
        line: line.to_string(),
    }]
}

fn parse_done(line: &str) -> Option<Done> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.first() != Some(&"DONE") || fields.len() < 6 {
        return None;
    }
    let generated = fields[1].parse().ok()?;
    let prompt_tokens = fields[2].parse().ok()?;
    let prompt_ms = fields[3].parse().ok()?;
    let decode_ms = fields[4].parse().ok()?;
    let finish = fields[5].to_string();

    let opt_u64 = |index: usize| fields.get(index).and_then(|v| v.parse::<u64>().ok());
    let opt_f64 = |index: usize| fields.get(index).and_then(|v| v.parse::<f64>().ok());

    let mut done = Done {
        generated,
        prompt_tokens,
        prompt_ms,
        decode_ms,
        finish,
        drafts_accepted: None,
        drafts_offered: None,
        reused: None,
        hits: None,
        lookups: None,
        ram_blobs: None,
        file_blobs: None,
        file_mb: None,
        prompt_read: None,
        offloaded: None,
        chunk: None,
        experts_streamed: None,
    };

    // Positional groups exactly as `_parse_done` gates them on field count.
    if fields.len() >= 9 {
        done.drafts_accepted = opt_u64(6);
        done.drafts_offered = opt_u64(7);
        done.reused = opt_u64(8);
    }
    if fields.len() >= 11 {
        done.hits = opt_u64(9);
        done.lookups = opt_u64(10);
    }
    if fields.len() >= 14 {
        done.ram_blobs = opt_u64(11);
        done.file_blobs = opt_u64(12);
        done.file_mb = opt_f64(13);
    }
    if fields.len() >= 15 {
        done.prompt_read = opt_u64(14);
    }
    if fields.len() >= 16 {
        done.offloaded = opt_u64(15);
    }
    for token in fields.iter().skip(16) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        let parsed = value.parse::<u64>().ok();
        match key {
            "chunk" => done.chunk = parsed,
            "experts_streamed" => done.experts_streamed = parsed,
            _ => {}
        }
    }
    Some(done)
}

fn parse_info_value(value: &str) -> InfoValue {
    let digits = value.strip_prefix('-').unwrap_or(value);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(number) = value.parse::<i64>() {
            return InfoValue::Int(number);
        }
    }
    InfoValue::Text(value.to_string())
}

fn parse_ready(line: &str) -> Option<Ready> {
    let mut fields = line.split_whitespace();
    if fields.next() != Some("READY") {
        return None;
    }
    let context = fields.next()?.parse::<u32>().ok()?;
    let mut ready = Ready {
        context,
        can_stop: false,
        can_hold: false,
        can_hold_batch: false,
        extra_flags: Vec::new(),
    };
    for flag in fields {
        match flag {
            "stop" => ready.can_stop = true,
            "hold" => ready.can_hold = true,
            "holdb" => ready.can_hold_batch = true,
            other => ready.extra_flags.push(other.to_string()),
        }
    }
    Some(ready)
}

fn parse_info(line: &str) -> Option<Info> {
    let mut fields = line.split_whitespace();
    if fields.next() != Some("INFO") {
        return None;
    }
    let mut info = Info::new();
    for token in fields {
        let (key, value) = token.split_once('=').unwrap_or((token, ""));
        info.insert(key.to_string(), parse_info_value(value));
    }
    Some(info)
}

/// Parse one complete stdout line into events.
///
/// A line terminator (`\n` / `\r\n`) is optional. Blank lines produce no
/// events. A `DONE` line produces [`Event::Done`] followed by
/// [`Event::Timings`]. Unknown or malformed lines produce a stdout
/// [`Event::Log`].
pub fn parse_line(line: &str) -> Vec<Event> {
    let line = line.trim_end_matches(['\n', '\r']);
    if line.trim().is_empty() {
        return Vec::new();
    }

    if let Some(rest) = line.strip_prefix("T ") {
        return match rest.trim().parse::<i64>() {
            Ok(token) => vec![Event::Token(token)],
            Err(_) => stdout_log(line),
        };
    }

    if let Some(rest) = line.strip_prefix("ERR") {
        let boundary = rest.chars().next().is_none_or(char::is_whitespace);
        if boundary {
            return vec![Event::Error(rest.trim().to_string())];
        }
    }

    if line == "READY" || line.starts_with("READY ") || line.starts_with("READY\t") {
        return match parse_ready(line) {
            Some(ready) => vec![Event::Ready(ready)],
            None => stdout_log(line),
        };
    }

    if line == "INFO" || line.starts_with("INFO ") || line.starts_with("INFO\t") {
        return match parse_info(line) {
            Some(info) => vec![Event::Info(info)],
            None => stdout_log(line),
        };
    }

    if line == "DONE" || line.starts_with("DONE ") || line.starts_with("DONE\t") {
        return match parse_done(line) {
            Some(done) => {
                let timings = done.own_timings();
                vec![Event::Done(done), Event::Timings(timings)]
            }
            None => stdout_log(line),
        };
    }

    stdout_log(line)
}

/// Parse one complete line from either pipe. Stdout lines go through
/// [`parse_line`]; every non-blank stderr line is an [`Event::Log`].
pub fn parse_stream_line(stream: Stream, line: &str) -> Vec<Event> {
    match stream {
        Stream::Stdout => parse_line(line),
        Stream::Stderr => {
            let line = line.trim_end_matches(['\n', '\r']);
            if line.trim().is_empty() {
                Vec::new()
            } else {
                vec![Event::Log {
                    source: Stream::Stderr,
                    line: line.to_string(),
                }]
            }
        }
    }
}

/// Incremental line parser for one engine's stdout and stderr pipes.
///
/// Each stream has its own byte buffer, so a supervisor can call [`feed`] and
/// [`feed_stderr`] from independent tasks without mixing partial lines. Feed
/// arbitrary read chunks; complete lines are returned as events immediately,
/// and the unfinished tail is kept for the next call. Call [`finish`] /
/// [`finish_stderr`] at EOF to parse a final line that had no newline.
///
/// [`feed`]: ProtocolParser::feed
/// [`feed_stderr`]: ProtocolParser::feed_stderr
/// [`finish`]: ProtocolParser::finish
/// [`finish_stderr`]: ProtocolParser::finish_stderr
#[derive(Debug, Clone, Default)]
pub struct ProtocolParser {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

impl ProtocolParser {
    /// A parser with empty buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add stdout bytes and return events for every line they completed.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<Event> {
        let mut events = Vec::new();
        Self::feed_buffer(&mut self.stdout, Stream::Stdout, chunk, &mut events);
        events
    }

    /// Add stderr bytes and return [`Event::Log`] events for every line they
    /// completed.
    pub fn feed_stderr(&mut self, chunk: &[u8]) -> Vec<Event> {
        let mut events = Vec::new();
        Self::feed_buffer(&mut self.stderr, Stream::Stderr, chunk, &mut events);
        events
    }

    /// Parse the remaining stdout bytes as a final line, if any, and clear the
    /// stdout buffer.
    pub fn finish(&mut self) -> Vec<Event> {
        Self::flush_buffer(&mut self.stdout, Stream::Stdout)
    }

    /// Parse the remaining stderr bytes as a final log line, if any, and clear
    /// the stderr buffer.
    pub fn finish_stderr(&mut self) -> Vec<Event> {
        Self::flush_buffer(&mut self.stderr, Stream::Stderr)
    }

    /// Bytes buffered for a line that has not ended yet, per stream.
    pub fn pending_stdout(&self) -> usize {
        self.stdout.len()
    }

    /// Bytes buffered for an stderr line that has not ended yet.
    pub fn pending_stderr(&self) -> usize {
        self.stderr.len()
    }

    fn feed_buffer(buffer: &mut Vec<u8>, stream: Stream, chunk: &[u8], events: &mut Vec<Event>) {
        buffer.extend_from_slice(chunk);
        let mut start = 0usize;
        for newline in 0..buffer.len() {
            if buffer[newline] != b'\n' {
                continue;
            }
            let mut end = newline;
            if end > start && buffer[end - 1] == b'\r' {
                end -= 1;
            }
            let text = String::from_utf8_lossy(&buffer[start..end]);
            events.extend(parse_stream_line(stream, &text));
            start = newline + 1;
        }
        if start > 0 {
            buffer.drain(..start);
        }
    }

    fn flush_buffer(buffer: &mut Vec<u8>, stream: Stream) -> Vec<Event> {
        if buffer.is_empty() {
            return Vec::new();
        }
        let mut end = buffer.len();
        if buffer[end - 1] == b'\r' {
            end -= 1;
        }
        let text = String::from_utf8_lossy(&buffer[..end]);
        let events = parse_stream_line(stream, &text);
        buffer.clear();
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(value: &str) -> InfoValue {
        InfoValue::Text(value.to_string())
    }

    fn log_stdout(line: &str) -> Event {
        Event::Log {
            source: Stream::Stdout,
            line: line.to_string(),
        }
    }

    #[test]
    fn ready_line_carries_context_and_capability_flags() {
        assert_eq!(
            parse_line("READY 32768 stop hold holdb"),
            vec![Event::Ready(Ready {
                context: 32768,
                can_stop: true,
                can_hold: true,
                can_hold_batch: true,
                extra_flags: Vec::new(),
            })]
        );
        assert_eq!(
            parse_line("READY 4096"),
            vec![Event::Ready(Ready {
                context: 4096,
                can_stop: false,
                can_hold: false,
                can_hold_batch: false,
                extra_flags: Vec::new(),
            })]
        );
        assert_eq!(
            parse_line("READY 8192 stop future-flag"),
            vec![Event::Ready(Ready {
                context: 8192,
                can_stop: true,
                can_hold: false,
                can_hold_batch: false,
                extra_flags: vec!["future-flag".to_string()],
            })]
        );
    }

    #[test]
    fn malformed_ready_line_is_a_log_event() {
        assert_eq!(parse_line("READY"), vec![log_stdout("READY")]);
        assert_eq!(
            parse_line("READY nope stop"),
            vec![log_stdout("READY nope stop")]
        );
        assert_eq!(parse_line("READY -1"), vec![log_stdout("READY -1")]);
    }

    #[test]
    fn info_values_follow_the_reference_integer_test() {
        let events = parse_line(
            "INFO engine=0.1.39 batch_slots=2 layers=-3 model=foo=bar empty= flag text=007 ratio=1.5",
        );
        assert_eq!(events.len(), 1);
        let Event::Info(info) = &events[0] else {
            panic!("expected Info, got {events:?}");
        };
        assert_eq!(info.get("engine"), Some(&text("0.1.39")));
        assert_eq!(info.get("batch_slots"), Some(&InfoValue::Int(2)));
        assert_eq!(info.get("layers"), Some(&InfoValue::Int(-3)));
        assert_eq!(info.get("model"), Some(&text("foo=bar")));
        assert_eq!(info.get("empty"), Some(&text("")));
        assert_eq!(info.get("flag"), Some(&text("")));
        assert_eq!(info.get("text"), Some(&InfoValue::Int(7)));
        assert_eq!(info.get("ratio"), Some(&text("1.5")));
    }

    #[test]
    fn repeated_info_keys_keep_the_last_value() {
        let events = parse_line("INFO engine=old engine=new batch_slots=1 batch_slots=4");
        let Event::Info(info) = &events[0] else {
            panic!("expected Info, got {events:?}");
        };
        assert_eq!(info.get("engine"), Some(&text("new")));
        assert_eq!(info.get("batch_slots"), Some(&InfoValue::Int(4)));
    }

    #[test]
    fn info_accessors_expose_typed_values() {
        let info = parse_info("INFO engine=0.1.39 batch_slots=2").unwrap();
        assert_eq!(info["engine"].as_str(), Some("0.1.39"));
        assert_eq!(info["engine"].as_i64(), None);
        assert_eq!(info["batch_slots"].as_i64(), Some(2));
        assert_eq!(info["batch_slots"].as_str(), None);
    }

    #[test]
    fn token_and_error_lines_are_typed() {
        assert_eq!(parse_line("T 12345"), vec![Event::Token(12345)]);
        assert_eq!(parse_line("T 0"), vec![Event::Token(0)]);
        assert_eq!(
            parse_line("ERR prompt exceeds context (4 of 4)"),
            vec![Event::Error("prompt exceeds context (4 of 4)".to_string())]
        );
        assert_eq!(parse_line("ERR"), vec![Event::Error(String::new())]);
        assert_eq!(
            parse_line("ERR   spaced  reason  "),
            vec![Event::Error("spaced  reason".to_string())]
        );
        assert_eq!(
            parse_line("ERROR not a protocol error"),
            vec![log_stdout("ERROR not a protocol error")]
        );
        assert_eq!(parse_line("T nope"), vec![log_stdout("T nope")]);
    }

    #[test]
    fn full_done_line_matches_parse_done_and_request_timings() {
        let line = "DONE 10 100 20.0 200.0 stop 4 6 5 2 8 1 2 3.5 95 7 chunk=3 experts_streamed=4";
        let events = parse_line(line);
        assert_eq!(events.len(), 2, "{events:?}");
        assert_eq!(
            events[0],
            Event::Done(Done {
                generated: 10,
                prompt_tokens: 100,
                prompt_ms: 20.0,
                decode_ms: 200.0,
                finish: "stop".to_string(),
                drafts_accepted: Some(4),
                drafts_offered: Some(6),
                reused: Some(5),
                hits: Some(2),
                lookups: Some(8),
                ram_blobs: Some(1),
                file_blobs: Some(2),
                file_mb: Some(3.5),
                prompt_read: Some(95),
                offloaded: Some(7),
                chunk: Some(3),
                experts_streamed: Some(4),
            })
        );
        assert_eq!(
            events[1],
            Event::Timings(Timings {
                cache_n: 5,
                prompt_n: 95,
                prompt_ms: 20.0,
                prompt_per_token_ms: Some(0.211),
                prompt_per_second: Some(4750.0),
                predicted_n: 10,
                predicted_ms: Some(200.0),
                predicted_per_token_ms: Some(20.0),
                predicted_per_second: Some(50.0),
                draft_n: Some(6),
                draft_n_accepted: Some(4),
            })
        );
    }

    #[test]
    fn short_done_line_leaves_absent_groups_unset() {
        let events = parse_line("DONE 1 4 2.0 4.0 length");
        assert_eq!(
            events[0],
            Event::Done(Done {
                generated: 1,
                prompt_tokens: 4,
                prompt_ms: 2.0,
                decode_ms: 4.0,
                finish: "length".to_string(),
                drafts_accepted: None,
                drafts_offered: None,
                reused: None,
                hits: None,
                lookups: None,
                ram_blobs: None,
                file_blobs: None,
                file_mb: None,
                prompt_read: None,
                offloaded: None,
                chunk: None,
                experts_streamed: None,
            })
        );
        let Event::Timings(timings) = &events[1] else {
            panic!("expected Timings, got {events:?}");
        };
        assert_eq!(timings.cache_n, 0);
        assert_eq!(timings.prompt_n, 4);
        assert_eq!(timings.prompt_per_token_ms, Some(0.5));
        assert_eq!(timings.prompt_per_second, Some(2000.0));
        assert_eq!(timings.draft_n, None);
        assert_eq!(timings.draft_n_accepted, None);
    }

    #[test]
    fn cancel_keeps_reused_cache_instead_of_prompt_read() {
        let events = parse_line("DONE 0 100 5.0 0.0 cancel 0 0 3 0 0 0 0 0.0 1");
        let Event::Done(done) = &events[0] else {
            panic!("expected Done, got {events:?}");
        };
        assert_eq!(done.prompt_read, Some(1));
        assert_eq!(done.offloaded, None);
        let Event::Timings(timings) = &events[1] else {
            panic!("expected Timings, got {events:?}");
        };
        // Reference: prompt_read is only trusted when finish != "cancel".
        assert_eq!(timings.cache_n, 3);
        assert_eq!(timings.prompt_n, 97);
        assert_eq!(timings.prompt_ms, 5.0);
        assert_eq!(timings.prompt_per_token_ms, Some(0.052));
        assert_eq!(timings.prompt_per_second, Some(19400.0));
        assert_eq!(timings.predicted_n, 0);
        assert_eq!(timings.predicted_ms, Some(0.0));
        assert_eq!(timings.predicted_per_token_ms, None);
        assert_eq!(timings.predicted_per_second, None);
        assert_eq!(timings.draft_n, Some(0));
        assert_eq!(timings.draft_n_accepted, Some(0));
    }

    #[test]
    fn non_cancel_done_uses_prompt_read_to_raise_cache_n() {
        // Like a slot session: prompt_tokens 40, prompt_read 30, reused 4.
        let events = parse_line("DONE 5 40 10.0 20.0 stop 1 2 4 0 0 0 0 0.0 30");
        let Event::Timings(timings) = &events[1] else {
            panic!("expected Timings, got {events:?}");
        };
        assert_eq!(timings.cache_n, 10);
        assert_eq!(timings.prompt_n, 30);
        assert_eq!(timings.prompt_ms, 10.0);
        assert_eq!(timings.prompt_per_second, Some(3000.0));
    }

    #[test]
    fn timings_accept_api_totals_different_from_the_done_record() {
        let Event::Done(done) = &parse_line("DONE 10 100 20.0 200.0 stop 4 6 5")[0] else {
            panic!("expected Done");
        };
        let timings = done.timings(120, 25);
        assert_eq!(timings.prompt_n, 115);
        assert_eq!(timings.predicted_n, 25);
        assert_eq!(timings.predicted_per_second, Some(125.0));
        assert_eq!(timings.draft_n, Some(6));
        assert_eq!(timings.draft_n_accepted, Some(4));
    }

    #[test]
    fn malformed_optional_done_fields_stay_none_without_dropping_the_record() {
        let events = parse_line("DONE 2 10 1.0 2.0 length 0 0 x 0 0 0 0 0.0 bad off chunk=x");
        let Event::Done(done) = &events[0] else {
            panic!("expected Done, got {events:?}");
        };
        assert_eq!(done.reused, None);
        assert_eq!(done.drafts_accepted, Some(0));
        assert_eq!(done.drafts_offered, Some(0));
        assert_eq!(done.prompt_read, None);
        assert_eq!(done.offloaded, None);
        assert_eq!(done.chunk, None);
        let Event::Timings(timings) = &events[1] else {
            panic!("expected Timings");
        };
        assert_eq!(timings.cache_n, 0);
        assert_eq!(timings.prompt_n, 10);
        // Both draft counters are required for the pair, as in request_timings.
        assert_eq!(timings.draft_n, Some(0));
        assert_eq!(timings.draft_n_accepted, Some(0));
    }

    #[test]
    fn malformed_done_line_is_a_log_event() {
        for line in [
            "DONE",
            "DONE 1 2 3.0 4.0",       // finish missing
            "DONE x 2 3.0 4.0 stop",  // generated not numeric
            "DONE 1 2 nan? 4.0 stop", // prompt_ms not numeric
        ] {
            assert_eq!(parse_line(line), vec![log_stdout(line)], "{line}");
        }
    }

    #[test]
    fn unknown_protocol_lines_and_blank_lines_are_tolerated() {
        assert_eq!(
            parse_line("PP 512 4096 10 1000.0"),
            vec![log_stdout("PP 512 4096 10 1000.0")]
        );
        assert_eq!(
            parse_line("STAT decode_tps=50.0"),
            vec![log_stdout("STAT decode_tps=50.0")]
        );
        assert_eq!(parse_line("RESUME 12"), vec![log_stdout("RESUME 12")]);
        assert_eq!(
            parse_line("BSTAT 1 2 2 20"),
            vec![log_stdout("BSTAT 1 2 2 20")]
        );
        assert_eq!(
            parse_line("totally unknown"),
            vec![log_stdout("totally unknown")]
        );
        assert!(parse_line("").is_empty());
        assert!(parse_line("\r\n").is_empty());
        assert!(parse_line("   \t ").is_empty());
    }

    #[test]
    fn crlf_and_embedded_terminators_are_accepted() {
        assert_eq!(parse_line("READY 4096 stop\r\n").len(), 1);
        assert_eq!(parse_line("T 5\r").len(), 1);
        assert_eq!(parse_line("INFO engine=0.1.39\n").len(), 1);
    }

    #[test]
    fn stderr_lines_are_always_logs() {
        assert_eq!(
            parse_stream_line(Stream::Stderr, "T 5"),
            vec![Event::Log {
                source: Stream::Stderr,
                line: "T 5".to_string(),
            }]
        );
        assert_eq!(
            parse_stream_line(Stream::Stderr, "  warning: kept spaces  "),
            vec![Event::Log {
                source: Stream::Stderr,
                line: "  warning: kept spaces  ".to_string(),
            }]
        );
        assert!(parse_stream_line(Stream::Stderr, "").is_empty());
        assert!(parse_stream_line(Stream::Stderr, "   ").is_empty());
    }

    #[test]
    fn streaming_parser_handles_partial_lines_across_chunks() {
        let mut parser = ProtocolParser::new();
        assert!(parser.feed(b"READY 4096 st").is_empty());
        assert_eq!(parser.pending_stdout(), 13);

        let events = parser.feed(b"op holdb\nT 12");
        assert_eq!(
            events,
            vec![Event::Ready(Ready {
                context: 4096,
                can_stop: true,
                can_hold: false,
                can_hold_batch: true,
                extra_flags: Vec::new(),
            })]
        );
        assert_eq!(parser.pending_stdout(), 4);

        let events = parser.feed(b"3\nINFO engine=0.1.39 batch_slots=2\n");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], Event::Token(123));
        let Event::Info(info) = &events[1] else {
            panic!("expected Info, got {events:?}");
        };
        assert_eq!(info.get("batch_slots"), Some(&InfoValue::Int(2)));
        assert_eq!(parser.pending_stdout(), 0);

        let events = parser.feed(b"DONE 1 20 1.0 2.0 stop 0 0 0\nERR tail\n");
        assert_eq!(events.len(), 3);
        assert!(matches!(events[0], Event::Done(_)));
        assert!(matches!(events[1], Event::Timings(_)));
        assert_eq!(events[2], Event::Error("tail".to_string()));
        assert_eq!(parser.pending_stdout(), 0);

        assert!(parser.finish().is_empty());
    }

    #[test]
    fn streaming_parser_splits_multiple_lines_and_crlf() {
        let mut parser = ProtocolParser::new();
        let events = parser.feed(b"INFO a=1\r\nT 5\r\nT 6\n\nREADY 2048 stop\r\n");
        assert_eq!(
            events,
            vec![
                Event::Info(BTreeMap::from([("a".to_string(), InfoValue::Int(1))])),
                Event::Token(5),
                Event::Token(6),
                Event::Ready(Ready {
                    context: 2048,
                    can_stop: true,
                    can_hold: false,
                    can_hold_batch: false,
                    extra_flags: Vec::new(),
                }),
            ]
        );
        assert_eq!(parser.pending_stdout(), 0);
    }

    #[test]
    fn streaming_parser_feeds_stdout_and_stderr_independently() {
        let mut parser = ProtocolParser::new();
        assert!(parser.feed(b"T 4").is_empty());
        assert!(parser.feed_stderr(b"stderr-warn").is_empty());

        let stdout = parser.feed(b"1\n");
        assert_eq!(stdout, vec![Event::Token(41)]);
        let stderr = parser.feed_stderr(b"-continued\nT 9\n");
        assert_eq!(
            stderr,
            vec![
                Event::Log {
                    source: Stream::Stderr,
                    line: "stderr-warn-continued".to_string(),
                },
                Event::Log {
                    source: Stream::Stderr,
                    line: "T 9".to_string(),
                },
            ]
        );
        assert_eq!(parser.pending_stdout(), 0);
        assert_eq!(parser.pending_stderr(), 0);
    }

    #[test]
    fn streaming_parser_finish_flushes_unterminated_tail() {
        let mut parser = ProtocolParser::new();
        assert!(parser.feed(b"T 42").is_empty());
        assert!(parser.feed_stderr(b"last warning").is_empty());

        assert_eq!(parser.finish(), vec![Event::Token(42)]);
        assert_eq!(
            parser.finish_stderr(),
            vec![Event::Log {
                source: Stream::Stderr,
                line: "last warning".to_string(),
            }]
        );
        assert!(parser.finish().is_empty());
        assert!(parser.finish_stderr().is_empty());
        assert_eq!(parser.pending_stdout(), 0);
        assert_eq!(parser.pending_stderr(), 0);
    }

    #[test]
    fn invalid_utf8_is_replaced_and_does_not_stop_the_stream() {
        let mut parser = ProtocolParser::new();
        let events = parser.feed(&[
            b'T', b' ', b'7', b'\n', 0xff, 0xfe, b'\n', b'T', b' ', b'8', b'\n',
        ]);
        assert_eq!(events.len(), 3, "{events:?}");
        assert_eq!(events[0], Event::Token(7));
        assert!(matches!(
            &events[1],
            Event::Log {
                source: Stream::Stdout,
                line
            } if line == "\u{fffd}\u{fffd}"
        ));
        assert_eq!(events[2], Event::Token(8));
        assert_eq!(parser.pending_stdout(), 0);
    }

    #[test]
    fn split_multibyte_utf8_crosses_chunks_intact() {
        let mut parser = ProtocolParser::new();
        // "INFO model=模型\n" with the UTF-8 bytes split between chunks.
        let line = "INFO model=模型\n".as_bytes();
        let split = line.len() - 5;
        assert!(parser.feed(&line[..split]).is_empty());
        let events = parser.feed(&line[split..]);
        let Event::Info(info) = &events[0] else {
            panic!("expected Info, got {events:?}");
        };
        assert_eq!(info.get("model"), Some(&text("模型")));
    }

    #[test]
    fn events_json_round_trip_through_serde() {
        let events = parse_line("DONE 1 4 2.0 4.0 stop 1 2 0");
        let json = serde_json::to_string(&events).unwrap();
        let decoded: Vec<Event> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, events);
        assert!(json.contains("\"done\""));
        assert!(json.contains("\"timings\""));
    }
}
