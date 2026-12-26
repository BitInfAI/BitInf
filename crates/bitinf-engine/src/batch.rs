//! Batch / slot protocol handling for the reference line protocol (`--serve` with
//! `--batch N`).
//!
//! Reference behavior is baseline `4f07a6b18`: `terminal/serve/server.py`
//! (`_pump`, `_control`, `_apply_bdone`, `generate_batched`,
//! `pick_slot`, slot tables), `terminal/serve/server_parts/engines.py`
//! (`parse_batch_window_sample`, `parse_stage_in_flight_sample`, the
//! `--batch` / `--slots` / `--parallel` argument readers), and
//! `docs/BATCHING.md`.
//!
//! # Frames typed here
//!
//! * `PP <processed> <total> [ms] [tok/s]` — prompt progress.
//! * `RESUME <reused>` — prefix reused by an admission.
//! * `STAT key=value ...` — Ling-3.2-Air per-request statistics (`STAT_KEYS`).
//! * `BSTAT <windows> <rows> <active> <elapsed_ms>` — opt-in batch window
//!   sample, validated exactly like `parse_batch_window_sample`.
//! * `PSTAT <stages> <elapsed_us> <in_flight_us>...` — opt-in host stage
//!   sample, validated exactly like `parse_stage_in_flight_sample`.
//! * `BT <slot> <token>` — a decoding slot's token.
//! * `BDONE <slot> <generated> <finish> <ms> [read=<ms>] [drafts=<a>:<b>]...`
//!   — a slot is free again.
//! * `BADM <slot> <1|0>` — the admission's `DONE` was followed by "continues
//!   in the slot" (1) or "ended" (0).
//!
//! `T <id>`, `DONE ...` and `ERR ...` are delegated to [`crate::protocol`] so
//! there is one parser for the shared control lines. Unknown lines, malformed
//! known frames, and non-batch protocol lines surface as [`BatchEvent::Log`].
//!
//! ## `B^`
//!
//! The task list mentions `B^`. It is not in the baseline sources: the engine
//! protocol in `docs/BATCHING.md` and the engines (`q36_engine.cu`,
//! `ink_serve.h`, `q4_serve_batch.hpp`, `sfnx.cpp`) emit `BDONE`, `BT`, `BADM`,
//! `BCOK`, `YIELDED`, but no `B^`. No schema is invented here; a `B^` line
//! falls through to [`BatchEvent::Log`]. The same is true of `BCOK` and
//! `YIELDED`, which are also not typed by this slice.
//!
//! # Routed state
//!
//! [`BatchRouter`] is a pure (no threads, timers, or I/O) state machine for the
//! server-side tables: which request owns which slot, which request owns the
//! control lines, slot phase (`Reading` / `Decoding` / `Releasing` / `Idle`),
//! the waiting queue, stale slot frames, and the per-slot held token stream used
//! by conversation-sticky slot choice. It maps parsed events or raw lines to
//! the owning request id.
//!
//! The caller still owns pipe I/O and command writing. Not ported here:
//!
//! * command generation (`GEN` / `BGEN` / `BSTOP` / `BYIELD` / `STOP` / `BCO`),
//!   `BCOK` / `YIELDED` frame handling, and the coalesced-prefill (`BCO`)
//!   exchange;
//! * timers and timeouts (drain / quarantine / orphan-slot reaping, park-and-
//!   retry after `ERR BGEN: ...`, queue wait deadlines and `queue_wait_s`);
//! * full `pick_slot`: the turn-id checkpoint, branch-boundary and Inkling
//!   prompt-end paths, the Inkling slot-0 drafter preference, and the solo
//!   promotion/demotion transitions;
//! * logprob `LP` lines, metrics views and request timing accumulation.
//!
//! The conversation-sticky part that is ported uses the whole held stream
//! (`held.len() < prompt.len() && prompt starts with held`), not the engine's
//! turn-checkpoint heuristics.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::protocol::{self, Info, InfoValue};

/// Slot index as the engine numbers it (`INFO batch_slots=K` -> `0..K`).
pub type SlotId = usize;

/// Caller-assigned request id. The reference server uses a 12-hex-character string
/// (`uuid.uuid4().hex[:12]`); the boundary maps it to this id.
pub type RequestId = u64;

/// `STAT` keys the reference keeps (`ling32_kind.STAT_KEYS`).
pub const STAT_KEYS: [&str; 8] = [
    "prefetch_hit",
    "h2d_mb_per_tok",
    "ssd_mb_per_tok",
    "decode_tps",
    "prefill_tps",
    "spec_accept",
    "tok_per_verify",
    "spec_k",
];

/// `SLOT_PREFIX_MIN`: a held prefix below this does not unbalance pipelined
/// groups. (`server.py`, `SLOT_PREFIX_MIN`.)
pub const SLOT_PREFIX_MIN: usize = 512;
/// Conversations at least this long are protected from tiny side requests.
pub const SIDE_REQUEST_MIN: usize = 2048;

// ---------------------------------------------------------------------------
// Typed frames
// ---------------------------------------------------------------------------

/// `PP <processed> <total> [ms] [tok/s]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptProgress {
    pub processed: u64,
    pub total: u64,
    /// Third field; `0.0` when absent (the reference default).
    pub ms: f64,
    /// Fourth field (`prefill_tok_s_mean`); `None` when absent or unparsable.
    pub tok_per_s: Option<f64>,
}

/// `RESUME <reused>`: prompt tokens served from the slot / prefix cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Resume {
    pub reused: u64,
}

/// `STAT key=value ...`: known keys with numeric values, as float. Unknown
/// keys and non-numeric values are omitted, matching `ling32_kind.parse_stat`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stat {
    pub fields: BTreeMap<String, f64>,
}

/// `BSTAT` sample (`parse_batch_window_sample`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchWindowSample {
    pub windows: u64,
    pub processed_rows: u64,
    pub active_rows: u64,
    pub elapsed_ms: u64,
}

/// `PSTAT` sample (`parse_stage_in_flight_sample`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageInFlightSample {
    pub elapsed_us: u64,
    pub in_flight_us: Vec<u64>,
}

/// `BT <slot> <id>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotToken {
    pub slot: SlotId,
    pub token: i64,
}

/// `BDONE <slot> <generated> <finish> <ms>` plus trailing fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BatchDone {
    pub slot: SlotId,
    pub generated: u64,
    /// `stop`, `length`, `cancel`, `nonfinite`, ...
    pub finish: String,
    /// Slot decode milliseconds (`f[4]`); the admission's clock is added by
    /// the caller (`_apply_bdone`).
    pub ms: f64,
    /// `read=<ms>` (slot-read turns).
    pub read_ms: Option<f64>,
    /// `drafts=<offered>:<accepted>` (slot draft counters).
    pub drafts_offered: Option<u64>,
    pub drafts_accepted: Option<u64>,
    /// Trailing tokens that were not valid `read=` / `drafts=` fields (for
    /// example the split engine's extra positional fields). Ignored by the
    /// reference `_apply_bdone`.
    pub extra: Vec<String>,
}

/// `BADM <slot> <1|0>`: the admission's `DONE` is followed by this verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionDone {
    pub slot: SlotId,
    pub continues: bool,
}

/// One typed batch-protocol event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchEvent {
    PromptProgress(PromptProgress),
    Stat(Stat),
    Resume(Resume),
    BatchWindowSample(BatchWindowSample),
    StageInFlightSample(StageInFlightSample),
    /// `BT <slot> <id>`: token of a decoding slot.
    BatchToken(SlotToken),
    /// `BDONE ...`: the slot is free.
    BatchDone(BatchDone),
    /// `BADM ...`: admission verdict.
    Admission(AdmissionDone),
    /// Control-line token `T <id>` (solo request or admission's first token).
    Token(i64),
    /// Control-line completion `DONE ...`.
    Done(protocol::Done),
    /// `ERR <reason>` (for example a refused `BGEN` slot).
    Error(String),
    /// Diagnostics, unknown lines, malformed known frames, or non-batch
    /// protocol lines. `line` is without its terminator.
    Log {
        line: String,
    },
}

fn log(line: &str) -> BatchEvent {
    BatchEvent::Log {
        line: line.to_string(),
    }
}

fn trim_terminator(line: &str) -> &str {
    line.trim_end_matches(['\r', '\n'])
}

fn parse_positive_digits(text: &str, max_digits: usize) -> Option<u64> {
    let bytes = text.as_bytes();
    if bytes.is_empty() || bytes.len() > max_digits || bytes[0] == b'0' {
        return None;
    }
    if !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    text.parse().ok()
}

fn parse_zero_or_positive_digits(text: &str, max_digits: usize) -> Option<u64> {
    if text == "0" {
        Some(0)
    } else {
        parse_positive_digits(text, max_digits)
    }
}

/// `server_parts/engines.py::parse_batch_window_sample`.
fn parse_bstat(line: &str) -> Option<BatchWindowSample> {
    if line.len() > 80 {
        return None;
    }
    let fields: Vec<&str> = line.split(' ').collect();
    if fields.len() != 5 || fields[0] != "BSTAT" {
        return None;
    }
    let windows = parse_positive_digits(fields[1], 9)?;
    let processed_rows = parse_positive_digits(fields[2], 10)?;
    let active_rows = parse_positive_digits(fields[3], 10)?;
    let elapsed_ms = parse_positive_digits(fields[4], 10)?;
    if processed_rows > windows.checked_mul(8)?
        || active_rows > processed_rows
        || elapsed_ms > 86_400_000
    {
        return None;
    }
    Some(BatchWindowSample {
        windows,
        processed_rows,
        active_rows,
        elapsed_ms,
    })
}

/// `server_parts/engines.py::parse_stage_in_flight_sample`.
fn parse_pstat(line: &str) -> Option<StageInFlightSample> {
    if line.len() > 256 {
        return None;
    }
    let fields: Vec<&str> = line.split(' ').collect();
    if fields.len() < 5 || fields[0] != "PSTAT" {
        return None;
    }
    let stages = parse_positive_digits(fields[1], 2)?;
    if !(2..=16).contains(&stages) {
        return None;
    }
    let elapsed_us = parse_positive_digits(fields[2], 11)?;
    let mut in_flight_us = Vec::with_capacity(fields.len() - 3);
    for field in &fields[3..] {
        in_flight_us.push(parse_zero_or_positive_digits(field, 11)?);
    }
    if in_flight_us.len() != stages as usize {
        return None;
    }
    if elapsed_us > 86_400_000_000 || in_flight_us.iter().any(|&value| value > elapsed_us) {
        return None;
    }
    Some(StageInFlightSample {
        elapsed_us,
        in_flight_us,
    })
}

fn parse_pp(line: &str) -> Option<PromptProgress> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 3 || fields[0] != "PP" {
        return None;
    }
    let processed = fields[1].parse::<u64>().ok()?;
    let total = fields[2].parse::<u64>().ok()?;
    let ms = fields
        .get(3)
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.0);
    let tok_per_s = fields.get(4).and_then(|value| value.parse::<f64>().ok());
    Some(PromptProgress {
        processed,
        total,
        ms,
        tok_per_s,
    })
}

fn parse_resume(line: &str) -> Option<Resume> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 2 || fields[0] != "RESUME" {
        return None;
    }
    Some(Resume {
        reused: fields[1].parse().ok()?,
    })
}

fn parse_stat(line: &str) -> Option<Stat> {
    if !line.starts_with("STAT ") {
        return None;
    }
    let mut fields = BTreeMap::new();
    for token in line.split_whitespace().skip(1) {
        let Some((key, value)) = token.split_once('=') else {
            continue;
        };
        if !STAT_KEYS.contains(&key) {
            continue;
        }
        if let Ok(value) = value.parse::<f64>() {
            fields.insert(key.to_string(), value);
        }
    }
    Some(Stat { fields })
}

fn parse_bt(line: &str) -> Option<SlotToken> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 3 || fields[0] != "BT" {
        return None;
    }
    Some(SlotToken {
        slot: fields[1].parse().ok()?,
        token: fields[2].parse().ok()?,
    })
}

fn parse_badm(line: &str) -> Option<AdmissionDone> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 2 || fields[0] != "BADM" {
        return None;
    }
    Some(AdmissionDone {
        slot: fields[1].parse().ok()?,
        // `line.split()[2:3] == ["1"]`: anything else, including a missing
        // field, means "does not continue".
        continues: fields.get(2).is_some_and(|value| *value == "1"),
    })
}

fn parse_bdone(line: &str) -> Option<BatchDone> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 5 || fields[0] != "BDONE" {
        return None;
    }
    let slot = fields[1].parse::<usize>().ok()?;
    let generated = fields[2].parse::<u64>().ok()?;
    let finish = fields[3].to_string();
    let ms = fields[4].parse::<f64>().ok()?;
    let mut read_ms = None;
    let mut drafts_offered = None;
    let mut drafts_accepted = None;
    let mut extra = Vec::new();
    for token in &fields[5..] {
        if let Some((key, value)) = token.split_once('=') {
            match key {
                "read" => {
                    if let Ok(value) = value.parse::<f64>() {
                        read_ms = Some(value);
                        continue;
                    }
                }
                "drafts" => {
                    if let Some((offered, accepted)) = value.split_once(':') {
                        if let (Ok(offered), Ok(accepted)) =
                            (offered.parse::<u64>(), accepted.parse::<u64>())
                        {
                            drafts_offered = Some(offered);
                            drafts_accepted = Some(accepted);
                            continue;
                        }
                    }
                }
                _ => {}
            }
        }
        extra.push(token.to_string());
    }
    Some(BatchDone {
        slot,
        generated,
        finish,
        ms,
        read_ms,
        drafts_offered,
        drafts_accepted,
        extra,
    })
}

/// Try the batch-only frames. Returns `Some(Log)` for a known frame that does
/// not parse, `None` when the line is not one of these frames.
fn parse_batch_frame(line: &str) -> Option<BatchEvent> {
    let known_log = |parsed: Option<BatchEvent>| Some(parsed.unwrap_or_else(|| log(line)));

    if line == "BSTAT" || line.starts_with("BSTAT ") || line.starts_with("BSTAT\t") {
        return known_log(parse_bstat(line).map(BatchEvent::BatchWindowSample));
    }
    if line == "PSTAT" || line.starts_with("PSTAT ") || line.starts_with("PSTAT\t") {
        return known_log(parse_pstat(line).map(BatchEvent::StageInFlightSample));
    }
    if line.starts_with("BDONE ") {
        return known_log(parse_bdone(line).map(BatchEvent::BatchDone));
    }
    if line.starts_with("BT ") {
        return known_log(parse_bt(line).map(BatchEvent::BatchToken));
    }
    if line.starts_with("BADM ") {
        return known_log(parse_badm(line).map(BatchEvent::Admission));
    }
    if line.starts_with("PP ") {
        return known_log(parse_pp(line).map(BatchEvent::PromptProgress));
    }
    if line.starts_with("RESUME ") {
        return known_log(parse_resume(line).map(BatchEvent::Resume));
    }
    if line == "STAT" || line.starts_with("STAT ") || line.starts_with("STAT\t") {
        return known_log(parse_stat(line).map(BatchEvent::Stat));
    }
    // `B^` (and BCOK / YIELDED) have no schema in the baseline sources.
    None
}

/// Parse one complete line into batch events. A line terminator is optional;
/// blank lines produce no events.
///
/// Batch-specific frames are parsed above. `T <id>`, `DONE ...` and `ERR ...`
/// are parsed by [`crate::protocol::parse_line`] and mapped to
/// [`BatchEvent::Token`], [`BatchEvent::Done`] and [`BatchEvent::Error`].
/// Everything else (including `INFO`, `READY`, `LP`, `B^`, `BCOK`, `YIELDED`
/// and malformed frames) becomes [`BatchEvent::Log`].
pub fn parse_batch_line(line: &str) -> Vec<BatchEvent> {
    let line = trim_terminator(line);
    if line.trim().is_empty() {
        return Vec::new();
    }
    if let Some(event) = parse_batch_frame(line) {
        return vec![event];
    }
    let mut events = Vec::new();
    for event in protocol::parse_line(line) {
        match event {
            protocol::Event::Token(token) => events.push(BatchEvent::Token(token)),
            protocol::Event::Done(done) => events.push(BatchEvent::Done(done)),
            protocol::Event::Error(reason) => events.push(BatchEvent::Error(reason)),
            // Timings are a derived companion of DONE, not a line of their own.
            protocol::Event::Timings(_) => {}
            protocol::Event::Ready(_) | protocol::Event::Info(_) | protocol::Event::Log { .. } => {
                events.push(log(line));
            }
        }
    }
    events
}

/// Parse a block of complete lines (for example captured mock-engine output).
pub fn parse_batch_stream(text: &str) -> Vec<BatchEvent> {
    let mut events = Vec::new();
    for line in text.split('\n') {
        events.extend(parse_batch_line(line));
    }
    events
}

// ---------------------------------------------------------------------------
// Arguments and slot layout
// ---------------------------------------------------------------------------

/// `--batch-groups` argument shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchGroups {
    /// No flag: the engine's default (on a layer split this is the auto plan).
    Default,
    /// `--batch-groups auto`.
    Auto,
    /// `--batch-groups N`.
    Count(usize),
}

/// Engine facts from the startup `INFO` lines used for slot layout
/// (`batch_slots`, `batch_groups`, `slot_read`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngineBatchFacts {
    /// `INFO batch_slots=K`: the slots the engine actually runs (0 = none).
    pub batch_slots: usize,
    /// `INFO batch_groups=G`, when the engine reports it.
    pub batch_groups: Option<usize>,
    /// `INFO slot_read=1`: the engine reads a continuation in its slot.
    pub slot_read: bool,
}

impl EngineBatchFacts {
    /// Read the facts from already parsed `INFO key=value` fields.
    pub fn from_info(info: &Info) -> Self {
        let batch_slots = info
            .get("batch_slots")
            .and_then(InfoValue::as_i64)
            .unwrap_or(0)
            .max(0) as usize;
        let batch_groups = info
            .get("batch_groups")
            .and_then(InfoValue::as_i64)
            .filter(|value| *value > 0)
            .map(|value| value as usize);
        let slot_read = info.get("slot_read").is_some_and(info_truthy);
        Self {
            batch_slots,
            batch_groups,
            slot_read,
        }
    }
}

fn info_truthy(value: &InfoValue) -> bool {
    match value {
        InfoValue::Int(number) => *number != 0,
        InfoValue::Text(text) => !text.is_empty(),
    }
}

/// Slots requested by engine arguments.
///
/// The baseline engine initialization checks `--batch`, then `--slots`, then
/// `--parallel` (first flag present wins regardless of argument order).
/// `--batch-slots` is accepted here as an additional compatibility alias; the
/// baseline passes the count to the engine as `--batch` and reports the actual
/// count as `INFO batch_slots`.
pub fn requested_batch_slots(args: &[String]) -> usize {
    for flag in ["--batch", "--slots", "--parallel", "--batch-slots"] {
        if let Some(index) = args.iter().position(|arg| arg == flag) {
            return args
                .get(index + 1)
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(0);
        }
    }
    0
}

/// Read `--batch-groups`: `auto`, a count, or absent (`Default`).
pub fn batch_groups_arg(args: &[String]) -> BatchGroups {
    let Some(index) = args.iter().position(|arg| arg == "--batch-groups") else {
        return BatchGroups::Default;
    };
    match args.get(index + 1).map(String::as_str) {
        Some("auto") => BatchGroups::Auto,
        Some(value) => value
            .parse::<usize>()
            .map(BatchGroups::Count)
            .unwrap_or(BatchGroups::Default),
        None => BatchGroups::Default,
    }
}

/// Slot count, pipeline groups, spreading order and per-slot group.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchLayout {
    /// What the engine arguments asked for (`0` = not requested).
    pub requested: usize,
    /// `INFO batch_slots`: the slots the engine actually runs.
    pub slots: usize,
    /// Effective pipeline group count (1 unless it divides `slots`).
    pub groups: usize,
    /// Slots per group.
    pub slots_per_group: usize,
    /// Request-spreading order: `g * gs + t` for `t in 0..gs`, `g in 0..groups`.
    pub slot_order: Vec<SlotId>,
    /// Pipeline group of each slot.
    pub slot_group: Vec<usize>,
    /// Pipelined group width (`pick_slot` uses this for hole filling); 0 when
    /// pipelined groups do not apply.
    pub slot_gs: usize,
}

impl BatchLayout {
    /// One group with `slots` slots and no pipelining.
    pub fn simple(slots: usize) -> Self {
        Self {
            requested: slots,
            slots,
            groups: 1,
            slots_per_group: slots,
            slot_order: (0..slots).collect(),
            slot_group: vec![0; slots],
            slot_gs: 0,
        }
    }

    /// Reproduce the layout computation in the engine initialization.
    pub fn from_engine(args: &[String], facts: EngineBatchFacts) -> Self {
        let requested = requested_batch_slots(args);
        let slots = facts.batch_slots;
        let wanted_groups = match batch_groups_arg(args) {
            BatchGroups::Default | BatchGroups::Auto => facts.batch_groups.unwrap_or(1),
            BatchGroups::Count(count) => count,
        };
        let groups = if slots > 0 && wanted_groups > 0 && slots.is_multiple_of(wanted_groups) {
            wanted_groups
        } else {
            1
        };
        let slots_per_group = if slots > 0 { slots / groups } else { 0 };
        let mut slot_order = Vec::with_capacity(slots);
        for t in 0..slots_per_group {
            for g in 0..groups {
                slot_order.push(g * slots_per_group + t);
            }
        }
        let slot_group = (0..slots)
            .map(|slot| slot.checked_div(slots_per_group).unwrap_or(0))
            .collect();
        let groups_run = facts.batch_groups.unwrap_or(groups);
        let slot_gs = if groups > 1 && groups_run > 1 && !facts.slot_read {
            slots_per_group
        } else {
            0
        };
        Self {
            requested,
            slots,
            groups,
            slots_per_group,
            slot_order,
            slot_group,
            slot_gs,
        }
    }

    /// The engine asked for slots but reported a different count.
    pub fn engine_reduced(&self) -> bool {
        self.requested > 0 && self.slots != self.requested
    }
}

// ---------------------------------------------------------------------------
// Pure router
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SlotPhase {
    /// No request owns the slot; `held` may still hold a conversation.
    Idle,
    /// Claimed for `BGEN`; the admission read runs on the control lines.
    Reading,
    /// Admitted and decoding (`BT` lines arrive).
    Decoding,
    /// The consumer left (`BSTOP` was implied); the slot stays busy until its
    /// `BDONE`, but its frames are no longer delivered to a request.
    Releasing,
}

/// One slot's server-side state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotState {
    pub slot: SlotId,
    pub phase: SlotPhase,
    pub request: Option<RequestId>,
    /// Prompt + all fed tokens but the last, after a completed turn. Used for
    /// the conversation-sticky slot choice.
    pub held: Vec<i64>,
    /// Logical release timestamp for least-recently-used tie breaking.
    pub last_used: u64,
}

impl SlotState {
    fn is_free(&self) -> bool {
        self.phase == SlotPhase::Idle
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveRequest {
    slot: SlotId,
    prompt: Vec<i64>,
    generated: Vec<i64>,
    /// `T` tokens seen during this admission (before `BADM`).
    admission_tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct QueuedRequest {
    request: RequestId,
    prompt: Vec<i64>,
}

/// Result of trying to give a request a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Assignment {
    /// The request owns this slot (and now holds the control lines).
    Assigned(SlotId),
    /// Every slot is busy; the request waits in the queue.
    Queued,
}

/// A queued request admitted after a slot became free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admitted {
    pub request: RequestId,
    pub slot: SlotId,
}

/// Where a line / event routed.
#[derive(Debug, Clone, PartialEq)]
pub enum Routed {
    /// Control-line event (`T`, `DONE`, `ERR`, `PP`, `RESUME`, `STAT`) for
    /// this request.
    Control {
        request: RequestId,
        event: BatchEvent,
    },
    /// `BT` for the request decoding in `slot`.
    Token {
        slot: SlotId,
        request: RequestId,
        token: i64,
    },
    /// `BADM` for the request admitted in `slot`. The router has applied
    /// continue/free and released the control lines.
    Admission {
        slot: SlotId,
        request: RequestId,
        continues: bool,
    },
    /// `BDONE` for the request in `slot`; the slot is idle again.
    Done {
        slot: SlotId,
        request: RequestId,
        done: BatchDone,
    },
    /// `BT` from a slot whose consumer left; it is drained, not delivered.
    DrainingToken { slot: SlotId, token: i64 },
    /// `BDONE` that confirms a `Releasing` slot; the slot is idle again.
    Drained { slot: SlotId, done: BatchDone },
    /// `BADM` from a `Releasing` slot (an abandoned admission); the slot is
    /// idle again and no request receives the verdict.
    DrainedAdmission { slot: SlotId, continues: bool },
    /// `BSTAT` / `PSTAT`: engine-global telemetry, not a request's token.
    Telemetry(BatchEvent),
    /// A slot frame for an idle / unknown slot, or a control line with no
    /// control owner. Slot frames increment `stale_frames` (reference
    /// `_pump` drops them before a request can read them).
    Stale {
        slot: Option<SlotId>,
        event: BatchEvent,
    },
    /// A line that is not a typed frame.
    Log { line: String },
}

/// Pure batch/slot routing state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchRouter {
    layout: BatchLayout,
    slots: Vec<SlotState>,
    active: BTreeMap<RequestId, ActiveRequest>,
    queue: VecDeque<QueuedRequest>,
    control: Option<RequestId>,
    clock: u64,
    queued_total: u64,
    stale_frames: u64,
}

impl BatchRouter {
    /// A router with one group and `slot_count` slots.
    pub fn new(slot_count: usize) -> Self {
        Self::with_layout(BatchLayout::simple(slot_count))
    }

    /// A router using the layout produced from args + engine `INFO`.
    pub fn with_layout(layout: BatchLayout) -> Self {
        let slots = (0..layout.slots)
            .map(|slot| SlotState {
                slot,
                phase: SlotPhase::Idle,
                request: None,
                held: Vec::new(),
                last_used: 0,
            })
            .collect();
        Self {
            layout,
            slots,
            active: BTreeMap::new(),
            queue: VecDeque::new(),
            control: None,
            clock: 0,
            queued_total: 0,
            stale_frames: 0,
        }
    }

    pub fn layout(&self) -> &BatchLayout {
        &self.layout
    }

    pub fn slots(&self) -> &[SlotState] {
        &self.slots
    }

    pub fn queue_len(&self) -> usize {
        self.queue.len()
    }

    /// Requests waiting for a free slot without the control lines
    /// (`self.admitting` in the reference).
    pub fn admitting(&self) -> usize {
        self.queue.len()
    }

    /// How many requests entered the waiting queue (reference
    /// `par_counters["queued"]`).
    pub fn queued_total(&self) -> u64 {
        self.queued_total
    }

    /// Slot frames (`BT` / `BDONE`) dropped for an unclaimed slot (reference
    /// `self.stale_frames`).
    pub fn stale_frames(&self) -> u64 {
        self.stale_frames
    }

    pub fn active_requests(&self) -> usize {
        self.active.len()
    }

    pub fn control_owner(&self) -> Option<RequestId> {
        self.control
    }

    /// The request takes the control lines (a solo request, or an admission
    /// before its `BGEN`).
    pub fn take_control(&mut self, request: RequestId) {
        self.control = Some(request);
    }

    /// The request gives the control lines back.
    pub fn release_control(&mut self) -> Option<RequestId> {
        self.control.take()
    }

    /// Give `request` a free slot, or queue it when every slot is busy.
    ///
    /// A request already in a slot keeps that slot; the same request queued
    /// twice is queued once. A free slot makes the request the control owner,
    /// like the admission that sends `BGEN` while holding the control lines.
    pub fn submit(&mut self, request: RequestId, prompt: &[i64]) -> Assignment {
        if let Some(active) = self.active.get(&request) {
            return Assignment::Assigned(active.slot);
        }
        if self.queue.iter().any(|queued| queued.request == request) {
            return Assignment::Queued;
        }
        match self.pick_slot(prompt) {
            Some(slot) => {
                self.assign(request, slot, prompt);
                Assignment::Assigned(slot)
            }
            None => {
                self.queue.push_back(QueuedRequest {
                    request,
                    prompt: prompt.to_vec(),
                });
                self.queued_total += 1;
                Assignment::Queued
            }
        }
    }

    /// Admit the next queued request when a slot is free.
    pub fn admit_next(&mut self) -> Option<Admitted> {
        let front = self.queue.front()?.clone();
        let slot = self.pick_slot(&front.prompt)?;
        self.queue.pop_front();
        self.assign(front.request, slot, &front.prompt);
        Some(Admitted {
            request: front.request,
            slot,
        })
    }

    fn assign(&mut self, request: RequestId, slot: SlotId, prompt: &[i64]) {
        self.clock = self.clock.saturating_add(1);
        self.slots[slot].phase = SlotPhase::Reading;
        self.slots[slot].request = Some(request);
        self.slots[slot].held.clear();
        self.active.insert(
            request,
            ActiveRequest {
                slot,
                prompt: prompt.to_vec(),
                generated: Vec::new(),
                admission_tokens: 0,
            },
        );
        self.control = Some(request);
    }

    fn free_slot(&mut self, slot: SlotId, held: Vec<i64>) {
        self.clock = self.clock.saturating_add(1);
        let state = &mut self.slots[slot];
        state.phase = SlotPhase::Idle;
        state.request = None;
        state.held = held;
        state.last_used = self.clock;
    }

    /// The reference `pick_slot`, without the turn-id / Inkling branches.
    /// Returns `None` when every slot is busy.
    fn pick_slot(&self, prompt: &[i64]) -> Option<SlotId> {
        let free: Vec<SlotId> = self
            .layout
            .slot_order
            .iter()
            .copied()
            .filter(|&slot| self.slots.get(slot).is_some_and(SlotState::is_free))
            .collect();
        let first = *free.first()?;

        if self.layout.slot_gs > 1 {
            let gs = self.layout.slot_gs;
            let fills_hole = |slot: SlotId| {
                let group_start = slot - slot % gs;
                ((slot + 1)..(group_start + gs).min(self.slots.len()))
                    .any(|other| !self.slots[other].is_free())
            };
            return free.into_iter().min_by_key(|&slot| {
                let order_index = self
                    .layout
                    .slot_order
                    .iter()
                    .position(|&candidate| candidate == slot)
                    .unwrap_or(usize::MAX);
                (!fills_hole(slot), order_index)
            });
        }

        let held_prefix = |slot: SlotId| -> usize {
            let held = &self.slots[slot].held;
            if !held.is_empty() && held.len() < prompt.len() && prompt[..held.len()] == held[..] {
                held.len()
            } else {
                0
            }
        };
        let mut best = first;
        let mut best_prefix = held_prefix(first);
        for &slot in &free[1..] {
            let prefix = held_prefix(slot);
            if prefix > best_prefix {
                best = slot;
                best_prefix = prefix;
            }
        }
        if best_prefix
            >= if self.layout.groups > 1 {
                SLOT_PREFIX_MIN
            } else {
                1
            }
        {
            return Some(best);
        }

        let busy_in = |group: usize| {
            self.slots
                .iter()
                .filter(|state| !state.is_free() && self.layout.slot_group[state.slot] == group)
                .count()
        };
        free.into_iter().min_by_key(|&slot| {
            let state = &self.slots[slot];
            let group_load = if self.layout.groups > 1 {
                busy_in(self.layout.slot_group[slot])
            } else {
                0
            };
            (
                group_load,
                !state.held.is_empty(),
                state.held.len() >= SIDE_REQUEST_MIN,
                state.last_used,
            )
        })
    }

    /// A consumer left / failed. The slot enters `Releasing` until its
    /// `BDONE` confirms the engine is in step, mirroring `_release_slot_when_done`.
    /// A queued request is simply removed. Returns the releasing slot, if any.
    pub fn abandon(&mut self, request: RequestId) -> Option<SlotId> {
        if let Some(active) = self.active.remove(&request) {
            let slot = active.slot;
            if let Some(state) = self.slots.get_mut(slot) {
                if state.request == Some(request) {
                    state.phase = SlotPhase::Releasing;
                    self.clock = self.clock.saturating_add(1);
                    state.last_used = self.clock;
                }
            }
            if self.control == Some(request) {
                self.control = None;
            }
            return Some(slot);
        }
        if let Some(index) = self
            .queue
            .iter()
            .position(|queued| queued.request == request)
        {
            self.queue.remove(index);
        }
        if self.control == Some(request) {
            self.control = None;
        }
        None
    }

    fn route_control(&mut self, event: BatchEvent) -> Routed {
        match self.control {
            Some(request) => Routed::Control { request, event },
            None => Routed::Stale { slot: None, event },
        }
    }

    fn stale(&mut self, slot: Option<SlotId>, event: BatchEvent) -> Routed {
        if slot.is_some() {
            self.stale_frames = self.stale_frames.saturating_add(1);
        }
        Routed::Stale { slot, event }
    }

    /// Route one typed event to its slot / request.
    pub fn route(&mut self, event: BatchEvent) -> Routed {
        match event {
            BatchEvent::Log { line } => Routed::Log { line },
            BatchEvent::BatchWindowSample(_) | BatchEvent::StageInFlightSample(_) => {
                Routed::Telemetry(event)
            }
            BatchEvent::PromptProgress(_) | BatchEvent::Stat(_) | BatchEvent::Resume(_) => {
                self.route_control(event)
            }
            BatchEvent::Token(token) => {
                let Some(request) = self.control else {
                    return self.stale(None, BatchEvent::Token(token));
                };
                if let Some(active) = self.active.get_mut(&request) {
                    active.admission_tokens += 1;
                    active.generated.push(token);
                }
                Routed::Control {
                    request,
                    event: BatchEvent::Token(token),
                }
            }
            BatchEvent::Done(done) => self.route_control(BatchEvent::Done(done)),
            BatchEvent::Error(reason) => self.route_control(BatchEvent::Error(reason)),
            BatchEvent::BatchToken(SlotToken { slot, token }) => {
                let Some(state) = self.slots.get(slot) else {
                    return self.stale(
                        Some(slot),
                        BatchEvent::BatchToken(SlotToken { slot, token }),
                    );
                };
                match state.phase {
                    SlotPhase::Idle => self.stale(
                        Some(slot),
                        BatchEvent::BatchToken(SlotToken { slot, token }),
                    ),
                    SlotPhase::Releasing => Routed::DrainingToken { slot, token },
                    SlotPhase::Reading | SlotPhase::Decoding => {
                        let Some(request) = state.request else {
                            return self.stale(
                                Some(slot),
                                BatchEvent::BatchToken(SlotToken { slot, token }),
                            );
                        };
                        self.slots[slot].phase = SlotPhase::Decoding;
                        if let Some(active) = self.active.get_mut(&request) {
                            active.generated.push(token);
                        }
                        Routed::Token {
                            slot,
                            request,
                            token,
                        }
                    }
                }
            }
            BatchEvent::Admission(AdmissionDone { slot, continues }) => {
                let Some(state) = self.slots.get(slot) else {
                    return self.stale(
                        Some(slot),
                        BatchEvent::Admission(AdmissionDone { slot, continues }),
                    );
                };
                match state.phase {
                    SlotPhase::Idle => self.stale(
                        Some(slot),
                        BatchEvent::Admission(AdmissionDone { slot, continues }),
                    ),
                    SlotPhase::Releasing => {
                        self.free_slot(slot, Vec::new());
                        Routed::DrainedAdmission { slot, continues }
                    }
                    SlotPhase::Reading | SlotPhase::Decoding => {
                        let Some(request) = state.request else {
                            return self.stale(
                                Some(slot),
                                BatchEvent::Admission(AdmissionDone { slot, continues }),
                            );
                        };
                        if self.control == Some(request) {
                            self.control = None;
                        }
                        if continues {
                            if self.slots[slot].phase == SlotPhase::Reading {
                                let admission_tokens = self
                                    .active
                                    .get(&request)
                                    .map(|active| active.admission_tokens)
                                    .unwrap_or(0);
                                self.slots[slot].phase = if admission_tokens > 0 {
                                    SlotPhase::Decoding
                                } else {
                                    SlotPhase::Reading
                                };
                            }
                        } else {
                            self.active.remove(&request);
                            self.free_slot(slot, Vec::new());
                        }
                        Routed::Admission {
                            slot,
                            request,
                            continues,
                        }
                    }
                }
            }
            BatchEvent::BatchDone(done) => {
                let slot = done.slot;
                let Some(state) = self.slots.get(slot) else {
                    let event = BatchEvent::BatchDone(done);
                    return self.stale(Some(slot), event);
                };
                match state.phase {
                    SlotPhase::Idle => self.stale(Some(slot), BatchEvent::BatchDone(done)),
                    SlotPhase::Releasing => {
                        self.free_slot(slot, Vec::new());
                        Routed::Drained { slot, done }
                    }
                    SlotPhase::Reading | SlotPhase::Decoding => {
                        let Some(request) = state.request else {
                            return self.stale(Some(slot), BatchEvent::BatchDone(done));
                        };
                        let held = match self.active.remove(&request) {
                            Some(active) if !active.generated.is_empty() => {
                                let mut held = active.prompt;
                                held.extend_from_slice(
                                    &active.generated[..active.generated.len() - 1],
                                );
                                held
                            }
                            _ => Vec::new(),
                        };
                        self.free_slot(slot, held);
                        if self.control == Some(request) {
                            self.control = None;
                        }
                        Routed::Done {
                            slot,
                            request,
                            done,
                        }
                    }
                }
            }
        }
    }

    /// Parse and route one complete line.
    pub fn route_line(&mut self, line: &str) -> Vec<Routed> {
        let events = parse_batch_line(line);
        let mut routed = Vec::with_capacity(events.len());
        for event in events {
            routed.push(self.route(event));
        }
        routed
    }

    /// Parse and route a block of complete lines.
    pub fn route_stream(&mut self, text: &str) -> Vec<Routed> {
        let mut routed = Vec::new();
        for line in text.split('\n') {
            routed.extend(self.route_line(line));
        }
        routed
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn text(value: &str) -> InfoValue {
        InfoValue::Text(value.to_string())
    }

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn prompt_progress_and_resume_are_typed() {
        assert_eq!(
            parse_batch_line("PP 32 128 12.5 2560.0\n"),
            vec![BatchEvent::PromptProgress(PromptProgress {
                processed: 32,
                total: 128,
                ms: 12.5,
                tok_per_s: Some(2560.0),
            })]
        );
        assert_eq!(
            parse_batch_line("PP 32 128"),
            vec![BatchEvent::PromptProgress(PromptProgress {
                processed: 32,
                total: 128,
                ms: 0.0,
                tok_per_s: None,
            })]
        );
        assert_eq!(
            parse_batch_line("RESUME 100\n"),
            vec![BatchEvent::Resume(Resume { reused: 100 })]
        );
        assert_eq!(parse_batch_line("PP 1 nope"), vec![log("PP 1 nope")]);
        assert_eq!(parse_batch_line("RESUME x"), vec![log("RESUME x")]);
    }

    #[test]
    fn stat_keeps_known_numeric_fields_only() {
        let events = parse_batch_line(
            "STAT prefetch_hit=0.31 h2d_mb_per_tok=212 ssd_mb_per_tok=0 decode_tps=12.5 \
             unknown=1 spec_accept=oops spec_k=4",
        );
        let BatchEvent::Stat(stat) = &events[0] else {
            panic!("expected Stat, got {events:?}");
        };
        assert_eq!(stat.fields.len(), 5);
        assert_eq!(stat.fields["prefetch_hit"], 0.31);
        assert_eq!(stat.fields["h2d_mb_per_tok"], 212.0);
        assert_eq!(stat.fields["ssd_mb_per_tok"], 0.0);
        assert_eq!(stat.fields["decode_tps"], 12.5);
        assert_eq!(stat.fields["spec_k"], 4.0);
        assert!(!stat.fields.contains_key("unknown"));
        assert!(!stat.fields.contains_key("spec_accept"));
    }

    #[test]
    fn bstat_accepts_only_valid_samples() {
        assert_eq!(
            parse_batch_line("BSTAT 3 18 9 1000\n"),
            vec![BatchEvent::BatchWindowSample(BatchWindowSample {
                windows: 3,
                processed_rows: 18,
                active_rows: 9,
                elapsed_ms: 1000,
            })]
        );
        for invalid in [
            "BSTAT 0 2 1 100",
            "BSTAT 1 9 1 100",
            "BSTAT 1 4 5 100",
            "BSTAT 2 2 0 100",
            "BSTAT 1 1 1 0",
            "BSTAT 1 1 1 extra",
        ] {
            assert_eq!(parse_batch_line(invalid), vec![log(invalid)], "{invalid}");
        }
        let long = format!("BSTAT {}", "9".repeat(100));
        assert_eq!(parse_batch_line(&long), vec![log(&long)]);
    }

    #[test]
    fn pstat_accepts_only_valid_samples() {
        assert_eq!(
            parse_batch_line("PSTAT 4 20000 16000 14000 12000 10000\n"),
            vec![BatchEvent::StageInFlightSample(StageInFlightSample {
                elapsed_us: 20000,
                in_flight_us: vec![16000, 14000, 12000, 10000],
            })]
        );
        for invalid in [
            "PSTAT 1 20000 10000",
            "PSTAT 4 20000 16000 14000 12000",
            "PSTAT 4 20000 16000 14000 12000 21000",
            "PSTAT 2 0 0 0",
            "PSTAT 2 100 1 -1",
            "PSTAT 2 100 1 1 extra",
        ] {
            assert_eq!(parse_batch_line(invalid), vec![log(invalid)], "{invalid}");
        }
    }

    #[test]
    fn bdone_bt_and_badm_are_typed() {
        assert_eq!(
            parse_batch_line("BT 2 41\n"),
            vec![BatchEvent::BatchToken(SlotToken { slot: 2, token: 41 })]
        );
        assert_eq!(
            parse_batch_line("BADM 1 1"),
            vec![BatchEvent::Admission(AdmissionDone {
                slot: 1,
                continues: true
            })]
        );
        assert_eq!(
            parse_batch_line("BADM 1 0"),
            vec![BatchEvent::Admission(AdmissionDone {
                slot: 1,
                continues: false
            })]
        );
        assert_eq!(
            parse_batch_line("BADM 1"),
            vec![BatchEvent::Admission(AdmissionDone {
                slot: 1,
                continues: false
            })]
        );
        let done = BatchDone {
            slot: 2,
            generated: 17,
            finish: "stop".to_string(),
            ms: 123.5,
            read_ms: Some(3.0),
            drafts_offered: Some(34),
            drafts_accepted: Some(17),
            extra: vec!["tail=1".to_string()],
        };
        assert_eq!(
            parse_batch_line("BDONE 2 17 stop 123.5 read=3.0 drafts=34:17 tail=1\n"),
            vec![BatchEvent::BatchDone(done)]
        );
        // Bare stop / length / cancel / nonfinite finish words are strings.
        for finish in ["stop", "length", "cancel", "nonfinite"] {
            let line = format!("BDONE 0 1 {finish} 0.0");
            let BatchEvent::BatchDone(done) = &parse_batch_line(&line)[0] else {
                panic!("expected BatchDone");
            };
            assert_eq!(done.finish, finish);
            assert_eq!(done.generated, 1);
            assert_eq!(done.ms, 0.0);
            assert!(done.read_ms.is_none());
        }
    }

    #[test]
    fn unknown_and_b_caret_lines_surface_as_logs() {
        for line in [
            "B^ 1",
            "B^",
            "BCOK 0 32",
            "YIELDED 0 32",
            "INFO batch_slots=2",
            "READY 4096 stop",
            "garbage !!!",
            "BT",
            "BADM",
            "BDONE 1 2 stop",
            "BT x 1",
            "BDONE 0 nope stop 1.0",
        ] {
            assert_eq!(parse_batch_line(line), vec![log(line)], "{line}");
        }
        assert!(parse_batch_line("").is_empty());
        assert!(parse_batch_line("\r\n").is_empty());
    }

    #[test]
    fn control_lines_delegate_to_protocol_parser() {
        assert_eq!(parse_batch_line("T 42\n"), vec![BatchEvent::Token(42)]);
        let BatchEvent::Done(done) = &parse_batch_line("DONE 1 4 2.0 4.0 stop 1 2 0")[0] else {
            panic!("expected Done");
        };
        assert_eq!(done.generated, 1);
        assert_eq!(done.prompt_tokens, 4);
        assert_eq!(done.finish, "stop");
        assert_eq!(
            parse_batch_line("ERR BGEN: no such free slot"),
            vec![BatchEvent::Error("BGEN: no such free slot".to_string())]
        );
    }

    #[test]
    fn stream_parser_handles_crlf_and_multiple_frames() {
        let events = parse_batch_stream(
            "PP 32 64 4.0 1000.0\r\nBT 0 5\r\n\r\nBADM 0 0\r\nBDONE 0 2 stop 10.0\r\n",
        );
        assert_eq!(events.len(), 4);
        assert!(matches!(events[0], BatchEvent::PromptProgress(_)));
        assert!(matches!(events[1], BatchEvent::BatchToken(_)));
        assert!(matches!(events[2], BatchEvent::Admission(_)));
        assert!(matches!(events[3], BatchEvent::BatchDone(_)));
    }

    #[test]
    fn events_round_trip_through_serde() {
        let events = parse_batch_stream(
            "PP 1 2 3.0 4.0\nSTAT decode_tps=2.5\nRESUME 7\nBSTAT 1 1 1 20\n\
             PSTAT 2 100 50 40\nBT 0 9\nBADM 0 1\nBDONE 0 2 stop 1.0 read=3.0 drafts=2:1\n",
        );
        let json = serde_json::to_string(&events).unwrap();
        let decoded: Vec<BatchEvent> = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, events);
    }

    #[test]
    fn requested_slots_follow_reference_flag_order() {
        assert_eq!(
            requested_batch_slots(&args(&["--slots", "3", "--batch", "2"])),
            2
        );
        assert_eq!(requested_batch_slots(&args(&["--parallel", "4"])), 4);
        assert_eq!(requested_batch_slots(&args(&["--batch-slots", "5"])), 5);
        assert_eq!(requested_batch_slots(&args(&["--batch"])), 0);
        assert_eq!(requested_batch_slots(&args(&["--batch", "nope"])), 0);
        assert_eq!(requested_batch_slots(&[]), 0);
        assert_eq!(
            batch_groups_arg(&args(&["--batch-groups", "auto"])),
            BatchGroups::Auto
        );
        assert_eq!(
            batch_groups_arg(&args(&["--batch-groups", "4"])),
            BatchGroups::Count(4)
        );
        assert_eq!(batch_groups_arg(&[]), BatchGroups::Default);
    }

    #[test]
    fn layout_spreads_slots_over_groups() {
        let facts = EngineBatchFacts {
            batch_slots: 8,
            batch_groups: Some(4),
            slot_read: false,
        };
        let layout = BatchLayout::from_engine(&args(&["--batch", "8"]), facts);
        assert_eq!(layout.requested, 8);
        assert_eq!(layout.slots, 8);
        assert_eq!(layout.groups, 4);
        assert_eq!(layout.slots_per_group, 2);
        assert_eq!(layout.slot_order, vec![0, 2, 4, 6, 1, 3, 5, 7]);
        assert_eq!(layout.slot_group, vec![0, 0, 1, 1, 2, 2, 3, 3]);
        assert_eq!(layout.slot_gs, 2);
        assert!(!layout.engine_reduced());

        let slot_read = BatchLayout::from_engine(
            &args(&["--batch", "8"]),
            EngineBatchFacts {
                slot_read: true,
                ..facts
            },
        );
        assert_eq!(slot_read.slot_gs, 0);

        let not_divisible = BatchLayout::from_engine(
            &args(&["--batch", "8"]),
            EngineBatchFacts {
                batch_slots: 8,
                batch_groups: Some(3),
                slot_read: false,
            },
        );
        assert_eq!(not_divisible.groups, 1);
        assert_eq!(not_divisible.slot_order, (0..8).collect::<Vec<_>>());
        assert_eq!(not_divisible.slot_gs, 0);
    }

    #[test]
    fn layout_uses_actual_engine_slots_and_info_facts() {
        let info = Info::from([
            ("batch_slots".to_string(), InfoValue::Int(4)),
            ("batch_groups".to_string(), InfoValue::Int(2)),
            ("slot_read".to_string(), InfoValue::Int(1)),
        ]);
        let facts = EngineBatchFacts::from_info(&info);
        assert_eq!(
            facts,
            EngineBatchFacts {
                batch_slots: 4,
                batch_groups: Some(2),
                slot_read: true
            }
        );
        let layout = BatchLayout::from_engine(&args(&["--batch", "8"]), facts);
        assert_eq!(layout.requested, 8);
        assert_eq!(layout.slots, 4);
        assert!(layout.engine_reduced());
        assert_eq!(layout.slot_order, vec![0, 2, 1, 3]);
        assert_eq!(layout.slot_gs, 0);

        let mut no_info = Info::new();
        no_info.insert("batch_slots".to_string(), text("bogus"));
        assert_eq!(EngineBatchFacts::from_info(&no_info).batch_slots, 0);
    }

    #[test]
    fn router_routes_slot_tokens_and_done_to_requests() {
        let mut router = BatchRouter::new(2);
        assert_eq!(router.submit(10, &[1, 2, 3]), Assignment::Assigned(0));
        assert_eq!(router.submit(20, &[4, 5]), Assignment::Assigned(1));
        assert_eq!(router.control_owner(), Some(20));

        assert_eq!(
            router.route_line("BT 0 101"),
            vec![Routed::Token {
                slot: 0,
                request: 10,
                token: 101
            }]
        );
        assert_eq!(
            router.route_line("BT 1 202"),
            vec![Routed::Token {
                slot: 1,
                request: 20,
                token: 202
            }]
        );
        assert_eq!(
            router.route_line("BDONE 0 1 length 5.0"),
            vec![Routed::Done {
                slot: 0,
                request: 10,
                done: BatchDone {
                    slot: 0,
                    generated: 1,
                    finish: "length".to_string(),
                    ms: 5.0,
                    read_ms: None,
                    drafts_offered: None,
                    drafts_accepted: None,
                    extra: Vec::new(),
                }
            }]
        );
        assert_eq!(router.slots()[0].phase, SlotPhase::Idle);
        assert!(router.slots()[0].request.is_none());
        assert_eq!(router.slots()[1].phase, SlotPhase::Decoding);
        assert_eq!(router.active_requests(), 1);
        // The prompt and every generated token but the last are held.
        assert_eq!(router.slots()[0].held, vec![1, 2, 3]);
    }

    #[test]
    fn stale_slot_frames_are_counted_and_not_delivered() {
        let mut router = BatchRouter::new(1);
        assert_eq!(
            router.route_line("BT 0 7"),
            vec![Routed::Stale {
                slot: Some(0),
                event: BatchEvent::BatchToken(SlotToken { slot: 0, token: 7 })
            }]
        );
        assert_eq!(router.stale_frames(), 1);
        assert_eq!(
            router.route_line("BDONE 0 1 stop 1.0"),
            vec![Routed::Stale {
                slot: Some(0),
                event: BatchEvent::BatchDone(BatchDone {
                    slot: 0,
                    generated: 1,
                    finish: "stop".to_string(),
                    ms: 1.0,
                    read_ms: None,
                    drafts_offered: None,
                    drafts_accepted: None,
                    extra: Vec::new(),
                })
            }]
        );
        assert_eq!(router.stale_frames(), 2);
        assert_eq!(
            router.route_line("BT 9 7"),
            vec![Routed::Stale {
                slot: Some(9),
                event: BatchEvent::BatchToken(SlotToken { slot: 9, token: 7 })
            }]
        );
        assert_eq!(router.stale_frames(), 3);
    }

    #[test]
    fn queue_waits_for_a_slot_and_admits_fifo() {
        let mut router = BatchRouter::new(2);
        assert_eq!(router.submit(1, &[1]), Assignment::Assigned(0));
        assert_eq!(router.submit(2, &[2]), Assignment::Assigned(1));
        assert_eq!(router.submit(3, &[3]), Assignment::Queued);
        assert_eq!(router.submit(4, &[4]), Assignment::Queued);
        assert_eq!(router.submit(3, &[3]), Assignment::Queued);
        assert_eq!(router.queue_len(), 2);
        assert_eq!(router.admitting(), 2);
        assert_eq!(router.queued_total(), 2);
        assert!(router.admit_next().is_none());

        assert_eq!(
            router.route_line("BDONE 0 0 stop 1.0"),
            vec![Routed::Done {
                slot: 0,
                request: 1,
                done: BatchDone {
                    slot: 0,
                    generated: 0,
                    finish: "stop".to_string(),
                    ms: 1.0,
                    read_ms: None,
                    drafts_offered: None,
                    drafts_accepted: None,
                    extra: Vec::new(),
                }
            }]
        );
        assert_eq!(
            router.admit_next(),
            Some(Admitted {
                request: 3,
                slot: 0
            })
        );
        assert_eq!(router.queue_len(), 1);
        assert_eq!(router.control_owner(), Some(3));
        assert_eq!(router.slots()[0].phase, SlotPhase::Reading);
        assert_eq!(router.slots()[0].request, Some(3));
    }

    #[test]
    fn admission_continues_then_done_finishes_and_holds_tokens() {
        let mut router = BatchRouter::new(1);
        assert_eq!(router.submit(7, &[1, 2, 3]), Assignment::Assigned(0));
        assert!(matches!(
            router.route_line("PP 2 3 1.0 2000.0")[0],
            Routed::Control {
                request: 7,
                event: BatchEvent::PromptProgress(_)
            }
        ));
        assert!(matches!(
            router.route_line("T 10")[0],
            Routed::Control {
                request: 7,
                event: BatchEvent::Token(10)
            }
        ));
        assert!(matches!(
            router.route_line("DONE 1 3 1.0 1.0 length 0 0 0")[0],
            Routed::Control {
                request: 7,
                event: BatchEvent::Done(_)
            }
        ));
        assert_eq!(
            router.route_line("BADM 0 1"),
            vec![Routed::Admission {
                slot: 0,
                request: 7,
                continues: true
            }]
        );
        assert_eq!(router.slots()[0].phase, SlotPhase::Decoding);
        assert_eq!(router.control_owner(), None);

        assert_eq!(
            router.route_line("BT 0 11"),
            vec![Routed::Token {
                slot: 0,
                request: 7,
                token: 11
            }]
        );
        let routed = router.route_line("BDONE 0 2 stop 5.0");
        let Routed::Done { request, .. } = &routed[0] else {
            panic!("expected Done, got {routed:?}");
        };
        assert_eq!(*request, 7);
        assert_eq!(router.slots()[0].held, vec![1, 2, 3, 10]);
        assert_eq!(router.slots()[0].phase, SlotPhase::Idle);
    }

    #[test]
    fn admission_that_does_not_continue_frees_its_slot() {
        let mut router = BatchRouter::new(1);
        assert_eq!(router.submit(5, &[9]), Assignment::Assigned(0));
        assert_eq!(router.submit(6, &[10]), Assignment::Queued);
        assert_eq!(
            router.route_line("BADM 0 0"),
            vec![Routed::Admission {
                slot: 0,
                request: 5,
                continues: false
            }]
        );
        assert_eq!(router.slots()[0].phase, SlotPhase::Idle);
        assert_eq!(router.control_owner(), None);
        assert_eq!(router.active_requests(), 0);
        assert_eq!(
            router.admit_next(),
            Some(Admitted {
                request: 6,
                slot: 0
            })
        );
    }

    #[test]
    fn controls_go_to_the_control_owner_and_telemetry_is_global() {
        let mut router = BatchRouter::new(1);
        router.take_control(99);
        for line in [
            "PP 1 2 1.0 2.0",
            "RESUME 4",
            "STAT decode_tps=1.5",
            "T 8",
            "DONE 1 2 1.0 1.0 stop 0 0 0",
            "ERR refused: images are not enabled",
        ] {
            let routed = router.route_line(line);
            assert!(
                matches!(routed.as_slice(), [Routed::Control { request: 99, .. }]),
                "{line}: {routed:?}"
            );
        }
        assert_eq!(
            router.route_line("BSTAT 1 2 2 20"),
            vec![Routed::Telemetry(BatchEvent::BatchWindowSample(
                BatchWindowSample {
                    windows: 1,
                    processed_rows: 2,
                    active_rows: 2,
                    elapsed_ms: 20
                }
            ))]
        );
        assert_eq!(
            router.route_line("PSTAT 2 100 40 30"),
            vec![Routed::Telemetry(BatchEvent::StageInFlightSample(
                StageInFlightSample {
                    elapsed_us: 100,
                    in_flight_us: vec![40, 30]
                }
            ))]
        );
        assert_eq!(
            router.route_line("unrecognized line"),
            vec![Routed::Log {
                line: "unrecognized line".to_string()
            }]
        );
        router.release_control();
        assert_eq!(
            router.route_line("T 1"),
            vec![Routed::Stale {
                slot: None,
                event: BatchEvent::Token(1)
            }]
        );
    }

    #[test]
    fn held_stream_makes_the_next_turn_choose_that_slot() {
        let mut router = BatchRouter::new(2);
        assert_eq!(router.submit(1, &[1, 2, 3]), Assignment::Assigned(0));
        router.route_line("BT 0 10");
        router.route_line("BT 0 11");
        router.route_line("BDONE 0 2 stop 1.0");
        assert_eq!(router.slots()[0].held, vec![1, 2, 3, 10]);

        // Slot 1 is free too, but slot 0 holds the start of this prompt.
        assert_eq!(
            router.submit(2, &[1, 2, 3, 10, 99]),
            Assignment::Assigned(0)
        );
        assert!(matches!(router.slots()[0].phase, SlotPhase::Reading));
        assert_eq!(router.slots()[1].phase, SlotPhase::Idle);
    }

    #[test]
    fn groups_spread_requests_before_least_recently_used() {
        let layout = BatchLayout::from_engine(
            &args(&["--batch", "4"]),
            EngineBatchFacts {
                batch_slots: 4,
                batch_groups: Some(2),
                slot_read: false,
            },
        );
        assert_eq!(layout.slot_order, vec![0, 2, 1, 3]);
        let mut router = BatchRouter::with_layout(layout);
        assert_eq!(router.submit(1, &[1]), Assignment::Assigned(0));
        assert_eq!(router.submit(2, &[2]), Assignment::Assigned(2));
        assert_eq!(router.submit(3, &[3]), Assignment::Assigned(1));
        assert_eq!(router.submit(4, &[4]), Assignment::Assigned(3));
        assert_eq!(router.submit(5, &[5]), Assignment::Queued);
    }

    #[test]
    fn abandoning_a_slot_releases_it_only_at_bdone() {
        let mut router = BatchRouter::new(1);
        assert_eq!(router.submit(1, &[1, 2]), Assignment::Assigned(0));
        router.route_line("BADM 0 1");
        router.route_line("BT 0 5");
        assert_eq!(router.abandon(1), Some(0));
        assert_eq!(router.slots()[0].phase, SlotPhase::Releasing);
        assert_eq!(router.slots()[0].request, Some(1));
        assert_eq!(router.control_owner(), None);
        assert_eq!(router.submit(2, &[3]), Assignment::Queued);
        assert_eq!(
            router.route_line("BT 0 6"),
            vec![Routed::DrainingToken { slot: 0, token: 6 }]
        );
        assert_eq!(
            router.route_line("BDONE 0 2 cancel 1.0"),
            vec![Routed::Drained {
                slot: 0,
                done: BatchDone {
                    slot: 0,
                    generated: 2,
                    finish: "cancel".to_string(),
                    ms: 1.0,
                    read_ms: None,
                    drafts_offered: None,
                    drafts_accepted: None,
                    extra: Vec::new(),
                }
            }]
        );
        assert_eq!(router.slots()[0].phase, SlotPhase::Idle);
        assert_eq!(
            router.admit_next(),
            Some(Admitted {
                request: 2,
                slot: 0
            })
        );
    }

    #[test]
    fn abandoning_an_admission_drains_through_badm() {
        let mut router = BatchRouter::new(1);
        assert_eq!(router.submit(1, &[1]), Assignment::Assigned(0));
        assert_eq!(router.abandon(1), Some(0));
        assert_eq!(
            router.route_line("BADM 0 1"),
            vec![Routed::DrainedAdmission {
                slot: 0,
                continues: true
            }]
        );
        assert_eq!(router.slots()[0].phase, SlotPhase::Idle);
    }

    #[test]
    fn mock_engine_output_end_to_end() {
        let mut router = BatchRouter::new(2);
        assert_eq!(router.submit(100, &[1, 2, 3, 4]), Assignment::Assigned(0));
        assert_eq!(router.submit(200, &[9, 8]), Assignment::Assigned(1));
        assert_eq!(router.submit(300, &[7]), Assignment::Queued);
        // Two requests were reserved in a row; the admission now reading on
        // the control lines is 100's (200 will be admitted by the caller once
        // the control lines are free).
        router.take_control(100);

        let routed = router.route_stream(
            "PP 2 4 1.0 2000.0\n\
             T 55\n\
             DONE 1 4 1.0 0.0 length 0 0 0\n\
             BADM 0 1\n\
             BT 0 56\n\
             BT 0 57\n\
             BDONE 0 3 stop 2.0 read=1.5 drafts=4:2\n\
             BSTAT 1 2 2 20\n\
             PSTAT 2 100 40 30\n\
             BT 1 201\n",
        );
        assert_eq!(routed.len(), 10);
        assert!(matches!(routed[0], Routed::Control { request: 100, .. }));
        assert_eq!(
            routed[1],
            Routed::Control {
                request: 100,
                event: BatchEvent::Token(55)
            }
        );
        assert!(matches!(routed[2], Routed::Control { request: 100, .. }));
        assert_eq!(
            routed[3],
            Routed::Admission {
                slot: 0,
                request: 100,
                continues: true
            }
        );
        assert_eq!(
            routed[4],
            Routed::Token {
                slot: 0,
                request: 100,
                token: 56
            }
        );
        assert_eq!(
            routed[5],
            Routed::Token {
                slot: 0,
                request: 100,
                token: 57
            }
        );
        let Routed::Done {
            slot,
            request,
            done,
        } = &routed[6]
        else {
            panic!("expected Done, got {:?}", routed[6]);
        };
        assert_eq!((*slot, *request), (0, 100));
        assert_eq!(done.generated, 3);
        assert_eq!(done.finish, "stop");
        assert_eq!(done.read_ms, Some(1.5));
        assert_eq!(done.drafts_offered, Some(4));
        assert_eq!(done.drafts_accepted, Some(2));
        assert!(matches!(routed[7], Routed::Telemetry(_)));
        assert!(matches!(routed[8], Routed::Telemetry(_)));
        assert_eq!(
            routed[9],
            Routed::Token {
                slot: 1,
                request: 200,
                token: 201
            }
        );
        assert_eq!(router.slots()[0].held, vec![1, 2, 3, 4, 55, 56]);
        assert_eq!(
            router.admit_next(),
            Some(Admitted {
                request: 300,
                slot: 0
            })
        );
    }
}
