//! Async runtime adapter between the serving bridge and a supervised engine
//! process.
//!
//! [`EngineRuntime`] owns one [`Supervisor`] at a time. [`EngineRuntime::start`]
//! resolves an [`EngineLaunch`] into a running child, the supervisor's protocol
//! [`Event`] stream is converted into [`RuntimeEvent`] values and fanned out to
//! [`RuntimeEventStream`] subscribers, and [`EngineRuntime::run`] turns one
//! [`EngineRequest`] into the [`EngineEvent`] values consumed by
//! [`crate::engine_bridge`].
//!
//! The engine protocol carries token ids (`T <id>`), not text. This crate has no
//! tokenizer yet, so prompt text cannot be converted to ids and token ids cannot
//! be converted to text without a caller-provided codec:
//!
//! * [`PromptTokenizer`] maps [`EngineRequest::prompt`] to the ids sent in
//!   `GEN`.
//! * [`Detokenizer`] maps each `T <id>` to text for [`EngineEvent::Token`].
//!
//! Both are pluggable traits, and [`EngineRuntime::with_tokenizer_fn`] /
//! [`EngineRuntime::with_detokenizer_fn`] accept closures. With no detokenizer
//! configured, [`EngineRuntime::run`] returns
//! [`RuntimeError::MissingDetokenizer`] before sending a request; there is no
//! identity or placeholder mapping. Per-token detokenization is only exact when
//! a token's text is independent of surrounding ids (for example a fake
//! fixture or a vocabulary with standalone token strings). Byte-level BPE and
//! SentencePiece tokenizers that need cross-token state require a stateful
//! decoder, which this slice does not provide yet.
//!
//! # Streaming, cancellation and concurrency
//!
//! [`EngineRuntime::run`] collects one request's bridge events.
//! [`EngineRuntime::run_streaming`] invokes a callback for every
//! [`EngineEvent`] as its engine token arrives, so a caller can forward deltas
//! before the turn ends. [`EngineRuntime::run_cancellable`] combines collection
//! with a [`CancellationToken`].
//!
//! Every `run*` call takes the runtime's request queue (an async mutex), so
//! concurrent callers are serialized and cannot interleave tokens or issue a
//! second `GEN` while a turn is in flight. A cancellable caller may cancel
//! while waiting in that queue (no `GEN` is sent) or while its turn runs. A
//! running turn is interrupted with the engine protocol's `STOP` line when
//! `READY` advertised `stop`; the adapter then drains the subscription until
//! the engine's terminal `DONE`/`ERR` record so the next queued request starts
//! on an in-step stream. Without `stop` support the adapter only drains the
//! current turn to its natural end. Cancellation returns
//! [`RuntimeError::Cancelled`] after any tokens already delivered; no synthetic
//! terminal event is emitted.
//!
//! # Sampling and protocol coverage
//!
//! The reference engine `GEN` line is
//! `GEN <max_new> [key=value ...] <ids>`. This adapter forwards
//! `max_new_tokens` (positive, or the remaining `READY` context for absent/`-1`)
//! and, when it is finite and positive, `temperature=<value>` as a sampling
//! key. `temperature=0` means greedy and is not sent, matching the reference
//! server. The protocol has no capability flag for sampling keys, so engines
//! that reject unknown `GEN` keys report their `ERR` as
//! [`EngineEvent::Error`]; do not set `temperature` for such engines. reference's
//! `sampling_keys` also spells `top_p` (< 1), `top_k` (clamped to 64), `min_p`
//! ((0, 1]), `penalty_repeat`/`penalty_freq`/`penalty_present`,
//! `penalty_last_n`, `seed`, and model-specific keys such as `hold=N:ID`; none
//! of these has a field on [`EngineRequest`] (which carries only
//! `temperature`), so this adapter neither receives nor sends them. Tool calls,
//! grammar state, reasoning-token separation and the final prompt-to-chat
//! template also stay at the bridge layer. Only the rendered prompt ids and the
//! fields above reach the engine.
//!
//! # Typed metadata, batch slots and unsupported features
//!
//! Engine lines that carry metadata or batch/slot frames (`PP`, `RESUME`,
//! `STAT`, `BT`, `BDONE`, `BADM`, `BSTAT`, `PSTAT`) are parsed with
//! [`bitinf_engine::batch::parse_batch_line`] and surfaced as
//! [`RuntimeEvent::Batch`] rather than [`RuntimeEvent::Log`]. Unknown or
//! malformed lines stay [`RuntimeEvent::Log`].
//!
//! When the engine reports `INFO batch_slots=K` with `K > 0`, a request can be
//! admitted through [`EngineRuntime::run_batch_streaming`] (or
//! [`EngineRuntime::run_batch_tokens`]). A [`bitinf_engine::batch::BatchRouter`]
//! owns slot state: at most one admission (`BGEN <slot> ...`) is on the control
//! lines at a time, each admitted request decodes in its own slot (`BT`), and
//! up to `K` requests run concurrently. Solo `run*` calls take the runtime's
//! mode write lock while batch requests take it shared, so the two protocols
//! never interleave. A request waits in the router queue when every slot is
//! busy. Cancellation sends `BSTOP <slot>` for an admitted slot and lets the
//! router free the slot at its `BDONE`; a queued request is removed without a
//! command. `BGEN` refusals (`ERR`) end that request with
//! [`EngineEvent::Error`] and release the reserved slot. Slot layout is
//! simplified to one group (`BatchRouter::new`): pipelined group ordering,
//! `BYIELD`/coalesced prefill, queue deadlines and retry/park after a refused
//! `BGEN` are not implemented. Cancelling a request whose admission is still
//! on the control lines sends `BSTOP` immediately; the router frees that slot
//! at the admission's `BADM`/`BDONE`, so a delayed `BDONE` after an abandoned
//! admission is not as fully serialized as reference's drain/park handshake.
//!
//! The protocol has no tool-call event, tool-call payload, reasoning-token
//! marker or grammar channel: it sends token ids and an opaque finish string.
//! Tool-call extraction, reasoning-token splitting and grammar enforcement
//! therefore remain unsupported by this adapter and are reported explicitly
//! through [`require_protocol_feature`] / [`RuntimeError::UnsupportedFeature`].
//! `Done.finish` (for example `tool_calls`, `length`, `cancel`) is still passed
//! through unchanged.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::{Arc, Mutex as StdMutex};

use bitinf_engine::batch::{
    parse_batch_line, Assignment, BatchDone, BatchEvent, BatchRouter, EngineBatchFacts, RequestId,
    Routed, SlotId,
};
use bitinf_engine::launch::EngineLaunch;
use bitinf_engine::protocol::{Done, Event, Info, ProtocolParser, Ready, Stream, Timings};
use bitinf_engine::supervisor::{ExitInfo, Supervisor, SupervisorError, SupervisorTimeouts};
use tokio::sync::{mpsc, watch, Mutex, RwLock};
use tokio::task::JoinHandle;

use crate::engine_bridge::{EngineEvent, EngineRequest};

/// Converts prompt text into the token ids sent on an engine `GEN` line.
///
/// The engine runtime does not ship a tokenizer. Implement this trait with the
/// model's real tokenizer, or use [`EngineRuntime::with_tokenizer_fn`] for a
/// deterministic fixture.
pub trait PromptTokenizer: Send + Sync {
    /// Tokenize one complete rendered prompt.
    fn tokenize(&self, prompt: &str) -> Result<Vec<i64>, String>;
}

impl<T: PromptTokenizer + ?Sized> PromptTokenizer for Arc<T> {
    fn tokenize(&self, prompt: &str) -> Result<Vec<i64>, String> {
        (**self).tokenize(prompt)
    }
}

/// Converts an engine token id (`T <id>`) into text.
///
/// The callback handles one id at a time. See the module-level note about
/// tokenizers whose decoding needs surrounding token context.
pub trait Detokenizer: Send + Sync {
    /// Return the text for one generated token id.
    fn detokenize(&self, token_id: i64) -> Result<String, String>;
}

impl<T: Detokenizer + ?Sized> Detokenizer for Arc<T> {
    fn detokenize(&self, token_id: i64) -> Result<String, String> {
        (**self).detokenize(token_id)
    }
}

struct PromptTokenizerFn<F>(F);

impl<F> PromptTokenizer for PromptTokenizerFn<F>
where
    F: Fn(&str) -> Result<Vec<i64>, String> + Send + Sync,
{
    fn tokenize(&self, prompt: &str) -> Result<Vec<i64>, String> {
        (self.0)(prompt)
    }
}

struct DetokenizerFn<F>(F);

impl<F> Detokenizer for DetokenizerFn<F>
where
    F: Fn(i64) -> Result<String, String> + Send + Sync,
{
    fn detokenize(&self, token_id: i64) -> Result<String, String> {
        (self.0)(token_id)
    }
}

/// A typed event from a running engine.
///
/// This is the protocol-level stream: `T <id>` stays a token id and is only
/// converted to text by [`EngineRuntime::run`]. The supervisor handshake's
/// `READY` and `INFO` events, the `DONE` record and its derived timings, engine
/// `ERR` refusals and protocol/stderr diagnostics all remain visible here.
#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeEvent {
    /// The engine's `READY <context> [flags...]` handshake.
    Ready(Ready),
    /// One `INFO key=value ...` line.
    Info(Info),
    /// One generated token id (`T <id>`).
    Token { token_id: i64 },
    /// Timings derived from the preceding `DONE`.
    Timings(Timings),
    /// The end of a request (`DONE ...`).
    Done(Done),
    /// An engine refusal (`ERR <reason>`).
    Error { message: String },
    /// A typed metadata or batch/slot frame (`PP`, `RESUME`, `STAT`, `BT`,
    /// `BDONE`, `BADM`, `BSTAT`, `PSTAT`).
    Batch(BatchEvent),
    /// Unknown/malformed protocol lines or stderr diagnostics.
    Log { source: Stream, line: String },
}

impl From<Event> for RuntimeEvent {
    fn from(event: Event) -> Self {
        match event {
            Event::Ready(ready) => Self::Ready(ready),
            Event::Info(info) => Self::Info(info),
            Event::Token(token_id) => Self::Token { token_id },
            Event::Timings(timings) => Self::Timings(timings),
            Event::Done(done) => Self::Done(done),
            Event::Error(message) => Self::Error { message },
            Event::Log {
                source: Stream::Stdout,
                line,
            } => match parse_batch_line(&line).as_slice() {
                [batch] if !matches!(batch, BatchEvent::Log { .. }) => Self::Batch(batch.clone()),
                _ => Self::Log {
                    source: Stream::Stdout,
                    line,
                },
            },
            Event::Log { source, line } => Self::Log { source, line },
        }
    }
}

/// Incremental decoder for raw engine protocol bytes.
///
/// The live path through [`Supervisor`] already parses both pipes with
/// [`ProtocolParser`], so `EngineRuntime` consumes the supervisor's typed
/// [`Event`] values directly instead of parsing each line a second time. This
/// wrapper exposes the same raw-chunk-to-[`RuntimeEvent`] conversion for tests
/// and other protocol byte sources.
#[derive(Debug, Clone, Default)]
pub struct RuntimeEventDecoder {
    parser: ProtocolParser,
}

impl RuntimeEventDecoder {
    /// Start with empty stdout and stderr buffers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed arbitrary stdout bytes and return typed events for completed lines.
    pub fn feed(&mut self, chunk: &[u8]) -> Vec<RuntimeEvent> {
        self.parser
            .feed(chunk)
            .into_iter()
            .map(RuntimeEvent::from)
            .collect()
    }

    /// Feed arbitrary stderr bytes and return typed log events for completed
    /// lines.
    pub fn feed_stderr(&mut self, chunk: &[u8]) -> Vec<RuntimeEvent> {
        self.parser
            .feed_stderr(chunk)
            .into_iter()
            .map(RuntimeEvent::from)
            .collect()
    }

    /// Parse a final stdout line that had no newline, if one is buffered.
    pub fn finish(&mut self) -> Vec<RuntimeEvent> {
        self.parser
            .finish()
            .into_iter()
            .map(RuntimeEvent::from)
            .collect()
    }

    /// Parse a final stderr line that had no newline, if one is buffered.
    pub fn finish_stderr(&mut self) -> Vec<RuntimeEvent> {
        self.parser
            .finish_stderr()
            .into_iter()
            .map(RuntimeEvent::from)
            .collect()
    }

    /// Bytes buffered for an unfinished stdout line.
    pub fn pending_stdout(&self) -> usize {
        self.parser.pending_stdout()
    }

    /// Bytes buffered for an unfinished stderr line.
    pub fn pending_stderr(&self) -> usize {
        self.parser.pending_stderr()
    }
}

/// A subscription to a runtime's typed protocol event stream.
///
/// The stream ends when the current engine stops or exits. Subscribe before
/// [`EngineRuntime::start`] to observe the startup `INFO` and `READY` events;
/// subscribers created later receive events from that point onward.
pub struct RuntimeEventStream {
    receiver: mpsc::UnboundedReceiver<RuntimeEvent>,
}

impl RuntimeEventStream {
    /// Wait for the next event, or `None` when the engine's event stream ended.
    pub async fn recv(&mut self) -> Option<RuntimeEvent> {
        self.receiver.recv().await
    }

    /// Take a ready event without waiting.
    pub fn try_recv(&mut self) -> Result<RuntimeEvent, mpsc::error::TryRecvError> {
        self.receiver.try_recv()
    }
}

#[derive(Debug, Clone, Default)]
struct SubscriberList {
    senders: Arc<StdMutex<Vec<mpsc::UnboundedSender<RuntimeEvent>>>>,
}

impl SubscriberList {
    fn add(&self, sender: mpsc::UnboundedSender<RuntimeEvent>) {
        self.lock().push(sender);
    }

    fn broadcast(&self, event: RuntimeEvent) {
        let mut senders = self.lock();
        // A closed receiver is simply an unsubscribed stream. Dropping the
        // sender must not stop the supervisor's pump, or the child could block
        // on a full stdout pipe.
        senders.retain(|sender| sender.send(event.clone()).is_ok());
    }

    fn close(&self) {
        self.lock().clear();
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<mpsc::UnboundedSender<RuntimeEvent>>> {
        self.senders
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Engine-protocol features that need a protocol channel this adapter does
/// not have. Used with [`require_protocol_feature`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProtocolFeature {
    /// Structured tool-call events/payloads (the engine only emits token ids
    /// and a finish string).
    ToolCalls,
    /// Reasoning-token separation/markers (the engine has no reasoning event
    /// or token classification flag; reasoning is model/tokenizer specific).
    ReasoningSplit,
    /// Grammar-constrained decoding (no grammar field exists on the protocol
    /// request line).
    Grammar,
    /// Per-request logprob payloads (not represented on [`EngineRequest`]).
    Logprobs,
}

impl fmt::Display for ProtocolFeature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::ToolCalls => "tool-call events/payloads",
            Self::ReasoningSplit => "reasoning-token separation",
            Self::Grammar => "grammar-constrained decoding",
            Self::Logprobs => "per-request logprob payloads",
        })
    }
}

/// Report an engine-protocol capability this adapter cannot provide.
///
/// This is the explicit typed error for callers that need a tool-call event,
/// reasoning split, grammar control or logprob payload instead of silently
/// dropping it.
pub fn require_protocol_feature(feature: ProtocolFeature) -> Result<(), RuntimeError> {
    Err(RuntimeError::UnsupportedFeature(feature))
}

/// A completed or refused batch turn's token-level outcome.
///
/// `Error` mirrors the solo path: an engine `ERR` is an engine outcome, not a
/// transport failure. Transport, cancellation, codec and lifecycle failures
/// stay `Err(RuntimeError)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BatchOutcome {
    /// The slot or admission ended with its `DONE`/`BDONE` facts.
    Done {
        finish: String,
        prompt_tokens: u64,
        completion_tokens: u64,
        cached_tokens: u64,
    },
    /// The engine refused the admission (`ERR <reason>`).
    Error { message: String },
}

/// A cloneable, race-free cancellation signal shared with one or more queued
/// or running requests.
///
/// [`cancel`](Self::cancel) is idempotent. [`cancelled`](Self::cancelled)
/// resolves immediately when the token is already cancelled and otherwise at
/// the first `cancel` call, so a cancellation cannot be lost between checking
/// [`is_cancelled`](Self::is_cancelled) and waiting.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken {
    sender: watch::Sender<bool>,
}

impl CancellationToken {
    /// Create a token that has not been cancelled.
    pub fn new() -> Self {
        let (sender, _receiver) = watch::channel(false);
        Self { sender }
    }

    /// Cancel every request holding or awaiting this token.
    pub fn cancel(&self) {
        self.sender.send_replace(true);
    }

    /// Whether [`cancel`](Self::cancel) has been called.
    pub fn is_cancelled(&self) -> bool {
        *self.sender.borrow()
    }

    /// Resolve once the token is cancelled.
    pub async fn cancelled(&self) {
        let mut receiver = self.sender.subscribe();
        while !*receiver.borrow_and_update() {
            if receiver.changed().await.is_err() {
                // `self` owns the sender, so this only happens on impossible
                // state; stay pending rather than reporting a false cancel.
                std::future::pending::<()>().await;
            }
        }
    }
}

/// Failures while configuring, starting, driving or stopping an
/// [`EngineRuntime`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeError {
    /// [`EngineRuntime::start`] was called while an engine is already running.
    AlreadyRunning,
    /// An engine operation was attempted before start or after stop.
    NotRunning,
    /// A request needs token-id-to-text mapping, but no [`Detokenizer`] was
    /// configured. No placeholder or identity mapping is substituted.
    MissingDetokenizer,
    /// A request needs prompt tokenization, but no [`PromptTokenizer`] was
    /// configured.
    MissingTokenizer,
    /// `max_new_tokens` was neither positive nor `-1` (rest of context).
    InvalidMaxNewTokens(i64),
    /// `temperature` was negative or not finite.
    InvalidTemperature(String),
    /// A cancellation token cancelled the request before or during its turn.
    Cancelled,
    /// The engine reported no `INFO batch_slots=K` batch capacity.
    BatchUnavailable,
    /// The requested engine-protocol feature has no protocol channel here.
    UnsupportedFeature(ProtocolFeature),
    /// The configured prompt tokenizer failed.
    Tokenization(String),
    /// The configured detokenizer failed for one token id.
    Detokenization { token_id: i64, message: String },
    /// The supervisor had no event receiver available after startup.
    EventStreamUnavailable,
    /// The protocol event stream ended before a `DONE` or `ERR` event.
    EventStreamClosed {
        program: String,
        exit: Option<ExitInfo>,
        stderr_tail: Vec<String>,
    },
    /// The underlying supervisor failed.
    Supervisor(SupervisorError),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AlreadyRunning => write!(f, "the engine runtime is already running"),
            Self::NotRunning => write!(f, "the engine runtime is not running"),
            Self::MissingDetokenizer => write!(
                f,
                "the engine runtime has no detokenizer; configure one with \
                 EngineRuntime::with_detokenizer or with_detokenizer_fn before running an EngineRequest"
            ),
            Self::MissingTokenizer => write!(
                f,
                "the engine runtime has no prompt tokenizer; configure one with \
                 EngineRuntime::with_tokenizer or with_tokenizer_fn before running an EngineRequest"
            ),
            Self::InvalidMaxNewTokens(value) => write!(
                f,
                "max_new_tokens must be positive or -1 (rest of context), got {value}"
            ),
            Self::InvalidTemperature(value) => write!(
                f,
                "temperature must be a finite non-negative number, got {value}"
            ),
            Self::Cancelled => write!(f, "the engine request was cancelled"),
            Self::BatchUnavailable => write!(
                f,
                "the engine did not report batch slots (INFO batch_slots=K), so batch requests are unavailable"
            ),
            Self::UnsupportedFeature(feature) => {
                write!(f, "the engine protocol adapter does not support {feature}")
            }
            Self::Tokenization(message) => write!(f, "prompt tokenization failed: {message}"),
            Self::Detokenization { token_id, message } => {
                write!(f, "detokenizer failed for token id {token_id}: {message}")
            }
            Self::EventStreamUnavailable => {
                write!(f, "the supervisor did not expose its protocol event stream")
            }
            Self::EventStreamClosed {
                program,
                exit,
                stderr_tail,
            } => {
                write!(
                    f,
                    "the protocol event stream for `{program}` closed before DONE or ERR"
                )?;
                match exit {
                    Some(exit) => write!(f, ": {}", exit.description)?,
                    None => write!(f, "; the engine is still running")?,
                }
                if !stderr_tail.is_empty() {
                    write!(f, "; stderr: {}", stderr_tail.join(" | "))?;
                }
                Ok(())
            }
            Self::Supervisor(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for RuntimeError {}

impl From<SupervisorError> for RuntimeError {
    fn from(error: SupervisorError) -> Self {
        Self::Supervisor(error)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BatchUpdate {
    Token(i64),
    Done {
        finish: String,
        prompt_tokens: u64,
        completion_tokens: u64,
        cached_tokens: u64,
    },
    Error {
        message: String,
    },
    Closed,
}

struct PendingBatchRequest {
    prompt: Vec<i64>,
    max_new: u32,
    temperature: Option<f64>,
    updates: mpsc::UnboundedSender<BatchUpdate>,
    last_done: Option<Done>,
}

struct BatchHubState {
    info: Info,
    slot_count: usize,
    router: BatchRouter,
    next_request: RequestId,
    requests: BTreeMap<RequestId, PendingBatchRequest>,
    /// Requests not yet submitted to the router because an admission holds the
    /// control lines.
    waiting_control: VecDeque<RequestId>,
}

impl Default for BatchHubState {
    fn default() -> Self {
        Self {
            info: Info::new(),
            slot_count: 0,
            router: BatchRouter::new(0),
            next_request: 0,
            requests: BTreeMap::new(),
            waiting_control: VecDeque::new(),
        }
    }
}

/// Shared batch/slot coordinator fed by the supervisor event pump.
struct BatchHub {
    state: StdMutex<BatchHubState>,
    ready: watch::Sender<bool>,
    closed: watch::Sender<bool>,
}

impl BatchHub {
    fn new() -> Self {
        let (ready, _) = watch::channel(false);
        let (closed, _) = watch::channel(false);
        Self {
            state: StdMutex::new(BatchHubState::default()),
            ready,
            closed,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BatchHubState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn reset(&self) {
        let mut state = self.lock();
        *state = BatchHubState::default();
        drop(state);
        self.ready.send_replace(false);
        self.closed.send_replace(false);
    }

    fn close(&self) {
        let mut state = self.lock();
        for (_, request) in std::mem::take(&mut state.requests) {
            let _ = request.updates.send(BatchUpdate::Closed);
        }
        state.waiting_control.clear();
        state.router = BatchRouter::new(0);
        drop(state);
        self.closed.send_replace(true);
    }

    async fn wait_startup(&self) -> Result<usize, RuntimeError> {
        let mut ready = self.ready.subscribe();
        let mut closed = self.closed.subscribe();
        loop {
            if *ready.borrow_and_update() {
                break;
            }
            if *closed.borrow_and_update() {
                return Err(RuntimeError::NotRunning);
            }
            tokio::select! {
                changed = ready.changed() => {
                    if changed.is_err() {
                        return Err(RuntimeError::NotRunning);
                    }
                }
                changed = closed.changed() => {
                    if changed.is_err() {
                        return Err(RuntimeError::NotRunning);
                    }
                }
            }
        }
        if *self.closed.borrow() {
            return Err(RuntimeError::NotRunning);
        }
        Ok(self.lock().slot_count)
    }

    fn register(
        &self,
        prompt: Vec<i64>,
        max_new: u32,
        temperature: Option<f64>,
        updates: mpsc::UnboundedSender<BatchUpdate>,
    ) -> Result<(RequestId, Vec<String>), RuntimeError> {
        let mut state = self.lock();
        if *self.closed.borrow() {
            return Err(RuntimeError::NotRunning);
        }
        if state.slot_count == 0 {
            return Err(RuntimeError::BatchUnavailable);
        }
        let id = state.next_request;
        state.next_request = state.next_request.wrapping_add(1);
        state.requests.insert(
            id,
            PendingBatchRequest {
                prompt,
                max_new,
                temperature,
                updates,
                last_done: None,
            },
        );
        let commands = submit_or_queue(&mut state, id);
        Ok((id, commands))
    }

    fn cancel(&self, id: RequestId) -> Vec<String> {
        let mut state = self.lock();
        state.requests.remove(&id);
        state.waiting_control.retain(|queued| *queued != id);
        let mut commands = Vec::new();
        if let Some(slot) = state.router.abandon(id) {
            commands.push(format!("BSTOP {slot}"));
        }
        commands.extend(schedule_batch(&mut state));
        commands
    }

    fn handle_event(&self, event: &Event) -> Vec<String> {
        let mut state = self.lock();
        match event {
            Event::Info(info) => {
                state
                    .info
                    .extend(info.iter().map(|(key, value)| (key.clone(), value.clone())));
                state.slot_count = EngineBatchFacts::from_info(&state.info).batch_slots;
                Vec::new()
            }
            Event::Ready(_) => {
                state.slot_count = EngineBatchFacts::from_info(&state.info).batch_slots;
                state.router = BatchRouter::new(state.slot_count);
                drop(state);
                self.ready.send_replace(true);
                Vec::new()
            }
            Event::Token(token_id) => handle_batch_event(&mut state, BatchEvent::Token(*token_id)),
            Event::Done(done) => handle_batch_event(&mut state, BatchEvent::Done(done.clone())),
            Event::Error(message) => {
                handle_batch_event(&mut state, BatchEvent::Error(message.clone()))
            }
            Event::Log {
                source: Stream::Stdout,
                line,
            } => {
                let mut commands = Vec::new();
                for batch in parse_batch_line(line) {
                    if matches!(batch, BatchEvent::Log { .. }) {
                        continue;
                    }
                    commands.extend(handle_batch_event(&mut state, batch));
                }
                commands
            }
            _ => Vec::new(),
        }
    }
}

fn submit_or_queue(state: &mut BatchHubState, id: RequestId) -> Vec<String> {
    if state.router.control_owner().is_some() {
        state.waiting_control.push_back(id);
        return Vec::new();
    }
    let Some((prompt, max_new, temperature)) = state
        .requests
        .get(&id)
        .map(|request| (request.prompt.clone(), request.max_new, request.temperature))
    else {
        return Vec::new();
    };
    match state.router.submit(id, &prompt) {
        Assignment::Assigned(slot) => vec![bgen_command(slot, max_new, &prompt, temperature)],
        Assignment::Queued => Vec::new(),
    }
}

/// Admit queued work whenever the control lines and a slot are available.
fn schedule_batch(state: &mut BatchHubState) -> Vec<String> {
    let mut commands = Vec::new();
    loop {
        if state.router.control_owner().is_some() {
            break;
        }
        if let Some(admitted) = state.router.admit_next() {
            let Some((prompt, max_new, temperature)) = state
                .requests
                .get(&admitted.request)
                .map(|request| (request.prompt.clone(), request.max_new, request.temperature))
            else {
                state.router.abandon(admitted.request);
                continue;
            };
            commands.push(bgen_command(admitted.slot, max_new, &prompt, temperature));
            break;
        }
        let Some(id) = state.waiting_control.pop_front() else {
            break;
        };
        let Some((prompt, max_new, temperature)) = state
            .requests
            .get(&id)
            .map(|request| (request.prompt.clone(), request.max_new, request.temperature))
        else {
            continue;
        };
        if let Assignment::Assigned(slot) = state.router.submit(id, &prompt) {
            commands.push(bgen_command(slot, max_new, &prompt, temperature));
            break;
        }
    }
    commands
}

fn handle_batch_event(state: &mut BatchHubState, event: BatchEvent) -> Vec<String> {
    match state.router.route(event) {
        Routed::Control { request, event } => match event {
            BatchEvent::Token(token) => {
                if let Some(pending) = state.requests.get(&request) {
                    let _ = pending.updates.send(BatchUpdate::Token(token));
                }
                Vec::new()
            }
            BatchEvent::Done(done) => {
                if let Some(pending) = state.requests.get_mut(&request) {
                    pending.last_done = Some(done);
                }
                Vec::new()
            }
            BatchEvent::Error(message) => {
                if let Some(pending) = state.requests.remove(&request) {
                    let _ = pending.updates.send(BatchUpdate::Error { message });
                }
                if let Some(slot) = state.router.abandon(request) {
                    // A refused admission never started its slot. Release the
                    // server-side reservation as a drained slot so capacity is
                    // not lost when no BDONE follows the ERR.
                    let _ = state.router.route(BatchEvent::BatchDone(BatchDone {
                        slot,
                        generated: 0,
                        finish: "cancel".to_string(),
                        ms: 0.0,
                        read_ms: None,
                        drafts_offered: None,
                        drafts_accepted: None,
                        extra: Vec::new(),
                    }));
                }
                schedule_batch(state)
            }
            _ => Vec::new(),
        },
        Routed::Token { request, token, .. } => {
            if let Some(pending) = state.requests.get(&request) {
                let _ = pending.updates.send(BatchUpdate::Token(token));
            }
            Vec::new()
        }
        Routed::Admission {
            request, continues, ..
        } => {
            let mut commands = Vec::new();
            if !continues {
                if let Some(pending) = state.requests.remove(&request) {
                    let update = match pending.last_done {
                        Some(done) => BatchUpdate::Done {
                            finish: done.finish,
                            prompt_tokens: done.prompt_tokens,
                            completion_tokens: done.generated,
                            cached_tokens: done.reused.unwrap_or(0),
                        },
                        None => BatchUpdate::Error {
                            message: "batch admission ended without an admission DONE".to_string(),
                        },
                    };
                    let _ = pending.updates.send(update);
                }
            }
            commands.extend(schedule_batch(state));
            commands
        }
        Routed::Done { request, done, .. } => {
            let mut commands = Vec::new();
            if let Some(pending) = state.requests.remove(&request) {
                let (prompt_tokens, cached_tokens) = pending
                    .last_done
                    .as_ref()
                    .map(|done| (done.prompt_tokens, done.reused.unwrap_or(0)))
                    .unwrap_or((0, 0));
                let _ = pending.updates.send(BatchUpdate::Done {
                    finish: done.finish,
                    prompt_tokens,
                    completion_tokens: done.generated,
                    cached_tokens,
                });
            }
            commands.extend(schedule_batch(state));
            commands
        }
        Routed::Drained { .. } | Routed::DrainedAdmission { .. } => schedule_batch(state),
        Routed::DrainingToken { .. }
        | Routed::Stale { .. }
        | Routed::Telemetry(_)
        | Routed::Log { .. } => Vec::new(),
    }
}

struct RunningEngine {
    supervisor: Arc<Supervisor>,
    pump: JoinHandle<()>,
}

/// One supervised engine process and its protocol event subscriptions.
///
/// The runtime is stopped explicitly with [`EngineRuntime::stop`]. Dropping it
/// also drops the [`Supervisor`], which kills the child as a backstop.
pub struct EngineRuntime {
    launch: EngineLaunch,
    timeouts: SupervisorTimeouts,
    tokenizer: Option<Arc<dyn PromptTokenizer>>,
    detokenizer: Option<Arc<dyn Detokenizer>>,
    running: Mutex<Option<RunningEngine>>,
    subscribers: SubscriberList,
    request_lock: Mutex<()>,
    /// Solo turns take this write lock; batch-slot requests take it shared.
    mode: RwLock<()>,
    batch: Arc<BatchHub>,
}

impl EngineRuntime {
    /// Build a runtime with the supervisor's default timeouts.
    pub fn new(launch: EngineLaunch) -> Self {
        Self::with_timeouts(launch, SupervisorTimeouts::default())
    }

    /// Build a runtime with explicit start/stop/terminate/kill timeouts.
    pub fn with_timeouts(launch: EngineLaunch, timeouts: SupervisorTimeouts) -> Self {
        Self {
            launch,
            timeouts,
            tokenizer: None,
            detokenizer: None,
            running: Mutex::new(None),
            subscribers: SubscriberList::default(),
            request_lock: Mutex::new(()),
            mode: RwLock::new(()),
            batch: Arc::new(BatchHub::new()),
        }
    }

    /// Install the prompt tokenizer used by [`EngineRuntime::run`].
    pub fn with_tokenizer<T>(mut self, tokenizer: T) -> Self
    where
        T: PromptTokenizer + 'static,
    {
        self.tokenizer = Some(Arc::new(tokenizer));
        self
    }

    /// Install a closure as the prompt tokenizer used by
    /// [`EngineRuntime::run`].
    pub fn with_tokenizer_fn<F>(mut self, tokenizer: F) -> Self
    where
        F: Fn(&str) -> Result<Vec<i64>, String> + Send + Sync + 'static,
    {
        self.tokenizer = Some(Arc::new(PromptTokenizerFn(tokenizer)));
        self
    }

    /// Install the detokenizer used by [`EngineRuntime::run`].
    pub fn with_detokenizer<D>(mut self, detokenizer: D) -> Self
    where
        D: Detokenizer + 'static,
    {
        self.detokenizer = Some(Arc::new(detokenizer));
        self
    }

    /// Install a closure as the detokenizer used by [`EngineRuntime::run`].
    pub fn with_detokenizer_fn<F>(mut self, detokenizer: F) -> Self
    where
        F: Fn(i64) -> Result<String, String> + Send + Sync + 'static,
    {
        self.detokenizer = Some(Arc::new(DetokenizerFn(detokenizer)));
        self
    }

    /// Subscribe to typed protocol events from the next/current engine.
    pub fn subscribe(&self) -> RuntimeEventStream {
        let (sender, receiver) = mpsc::unbounded_channel();
        self.subscribers.add(sender);
        RuntimeEventStream { receiver }
    }

    /// Start the configured engine through [`Supervisor`], wait for its
    /// `READY` handshake, and begin pumping protocol events.
    ///
    /// Returns the `READY` record. Calling this while an engine is running
    /// returns [`RuntimeError::AlreadyRunning`]; call [`EngineRuntime::stop`]
    /// before starting a new process.
    pub async fn start(&self) -> Result<Ready, RuntimeError> {
        let mut running = self.running.lock().await;
        if running.is_some() {
            return Err(RuntimeError::AlreadyRunning);
        }

        self.batch.reset();
        let supervisor =
            Arc::new(Supervisor::from_launch(&self.launch, self.timeouts.clone()).await?);
        let raw_events = supervisor
            .take_events()
            .ok_or(RuntimeError::EventStreamUnavailable)?;
        let pump = spawn_event_pump(
            raw_events,
            self.subscribers.clone(),
            Arc::clone(&self.batch),
            Arc::clone(&supervisor),
        );
        let ready = supervisor.ready().clone();
        *running = Some(RunningEngine { supervisor, pump });
        Ok(ready)
    }

    /// Stop the engine with the supervisor's `STOP`/`QUIT` → terminate → kill
    /// sequence.
    ///
    /// Returns the child's exit facts; inspect [`ExitInfo::success`] to
    /// distinguish a clean quit from a crash. Any subscriber to the current
    /// engine's event stream is closed.
    pub async fn stop(&self) -> Result<ExitInfo, RuntimeError> {
        let mut running = self.running.lock().await;
        let Some(engine) = running.take() else {
            return Err(RuntimeError::NotRunning);
        };

        let result = engine.supervisor.stop().await;
        engine.pump.abort();
        self.subscribers.close();
        self.batch.close();
        result.map_err(RuntimeError::from)
    }

    /// Whether a supervisor currently owns a live, unexited child.
    pub async fn is_running(&self) -> bool {
        let running = self.running.lock().await;
        running
            .as_ref()
            .is_some_and(|engine| engine.supervisor.exit_info().is_none())
    }

    /// The current supervisor's `READY` record, if the runtime was started.
    pub async fn ready(&self) -> Option<Ready> {
        let running = self.running.lock().await;
        running
            .as_ref()
            .map(|engine| engine.supervisor.ready().clone())
    }

    async fn supervisor(&self) -> Result<Arc<Supervisor>, RuntimeError> {
        let running = self.running.lock().await;
        running
            .as_ref()
            .map(|engine| engine.supervisor.clone())
            .ok_or(RuntimeError::NotRunning)
    }

    /// Write one raw command line to the engine, without the trailing newline.
    pub async fn send(&self, command: &str) -> Result<(), RuntimeError> {
        let supervisor = self.supervisor().await?;
        supervisor.send_command(command).await?;
        Ok(())
    }

    /// Send `GEN <max_new> <id>,<id>,...` to the engine.
    pub async fn generate(&self, max_new: u32, token_ids: &[i64]) -> Result<(), RuntimeError> {
        let supervisor = self.supervisor().await?;
        supervisor.generate(max_new, token_ids).await?;
        Ok(())
    }

    /// Run one [`EngineRequest`] and collect its bridge events.
    ///
    /// The rendered prompt is tokenized through the configured
    /// [`PromptTokenizer`], `GEN` uses the request's positive `max_new_tokens`
    /// (or the remaining READY context for absent/`-1`) plus a positive finite
    /// `temperature` key, and each `T <id>` is mapped through the configured
    /// [`Detokenizer`].
    ///
    /// A `DONE` record becomes [`EngineEvent::Done`] with the engine's
    /// `generated` count as `completion_tokens`, its `reused` count as
    /// `cached_tokens`, and no reasoning-token split. An engine `ERR` becomes
    /// [`EngineEvent::Error`] and ends the returned vector; transport and
    /// configuration failures are `Err`. A stream that closes without either
    /// terminal event is [`RuntimeError::EventStreamClosed`].
    ///
    /// Concurrent calls are serialized. Low-level [`EngineRuntime::generate`]
    /// calls are not tracked by this method and should not run at the same
    /// time as a request.
    pub async fn run(&self, request: &EngineRequest) -> Result<Vec<EngineEvent>, RuntimeError> {
        self.run_cancellable(request, None).await
    }

    /// Run one [`EngineRequest`] under an optional [`CancellationToken`] and
    /// collect its bridge events.
    ///
    /// Cancellation while queued returns [`RuntimeError::Cancelled`] without
    /// sending anything. Cancellation while running stops the engine when
    /// `READY` allows it, drains the interrupted turn to its terminal record,
    /// and returns [`RuntimeError::Cancelled`] after any tokens already
    /// delivered.
    pub async fn run_cancellable(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<EngineEvent>, RuntimeError> {
        let mut output = Vec::new();
        self.run_streaming(request, cancel, |event| output.push(event))
            .await?;
        Ok(output)
    }

    /// Run one [`EngineRequest`], invoking `on_event` for each
    /// [`EngineEvent`] as its engine token arrives.
    ///
    /// Events are delivered in engine order: text tokens, then either
    /// [`EngineEvent::Done`] or [`EngineEvent::Error`] as the terminal event.
    /// A cancelled request returns [`RuntimeError::Cancelled`] without a
    /// synthetic terminal event; tokens delivered before the cancellation
    /// remain delivered. A detokenizer failure also aborts an in-flight turn
    /// (with the protocol `STOP` when the engine supports it) before returning
    /// [`RuntimeError::Detokenization`], so the next queued request does not
    /// inherit leftover engine output.
    pub async fn run_streaming<F>(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
        mut on_event: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(EngineEvent),
    {
        let _mode = write_lock_cancellable(&self.mode, cancel).await?;
        let _turn = lock_cancellable(&self.request_lock, cancel).await?;
        // Configuration failures are reported even before lifecycle checks:
        // a missing codec is never replaced with an identity mapping.
        let detokenizer = self
            .detokenizer
            .as_ref()
            .ok_or(RuntimeError::MissingDetokenizer)?;
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or(RuntimeError::MissingTokenizer)?;
        let supervisor = self.supervisor().await?;

        let prompt_ids = tokenizer
            .tokenize(&request.prompt)
            .map_err(RuntimeError::Tokenization)?;
        let max_new = resolve_max_new(request, supervisor.ready(), prompt_ids.len())?;
        let temperature = resolve_temperature(request.temperature)?;

        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(RuntimeError::Cancelled);
        }

        // Subscribe before GEN so no token emitted immediately after the
        // command can be missed. The supervisor channel is unbounded.
        let mut events = self.subscribe();
        let command = gen_command(max_new, &prompt_ids, temperature);
        supervisor.send_command(&command).await?;

        let mut aborted = false;
        let result = loop {
            let event = match next_event_or_cancel(&mut events, cancel).await {
                Ok(Some(event)) => event,
                Ok(None) => {
                    break Err(RuntimeError::EventStreamClosed {
                        program: supervisor.program().to_owned(),
                        exit: supervisor.exit_info(),
                        stderr_tail: supervisor.stderr_tail(),
                    });
                }
                Err(error) => {
                    aborted = true;
                    break Err(error);
                }
            };

            match event {
                RuntimeEvent::Token { token_id } => match detokenizer.detokenize(token_id) {
                    Ok(text) => on_event(EngineEvent::Token { text }),
                    Err(message) => {
                        aborted = true;
                        break Err(RuntimeError::Detokenization { token_id, message });
                    }
                },
                RuntimeEvent::Done(done) => {
                    on_event(EngineEvent::Done {
                        finish: done.finish,
                        prompt_tokens: done.prompt_tokens,
                        completion_tokens: done.generated,
                        cached_tokens: done.reused.unwrap_or(0),
                        reasoning_tokens: 0,
                    });
                    break Ok(());
                }
                RuntimeEvent::Error { message } => {
                    on_event(EngineEvent::Error {
                        message,
                        code: None,
                    });
                    break Ok(());
                }
                RuntimeEvent::Ready(_)
                | RuntimeEvent::Info(_)
                | RuntimeEvent::Timings(_)
                | RuntimeEvent::Batch(_)
                | RuntimeEvent::Log { .. } => {}
            }
        };

        if aborted {
            // Keep the engine stream in step for the next queued request.
            abort_active_request(&supervisor, &mut events).await;
        }
        result
    }

    /// Run one request through the engine's batch slots and emit raw token ids.
    ///
    /// Requires `INFO batch_slots=K` with `K > 0`; otherwise
    /// [`RuntimeError::BatchUnavailable`]. At most one request is admitted on
    /// the control lines at a time; admitted slots decode concurrently and
    /// their `BT`/`BDONE` frames are routed by a
    /// [`bitinf_engine::batch::BatchRouter`]. Cancellation removes a queued
    /// request or sends `BSTOP <slot>` for an admitted one and returns
    /// [`RuntimeError::Cancelled`]; the slot is freed when its `BDONE` arrives,
    /// so another queued request may wait for that drain. An engine `ERR` ends
    /// the turn as [`BatchOutcome::Error`].
    pub async fn run_batch_tokens<F>(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
        mut on_token: F,
    ) -> Result<BatchOutcome, RuntimeError>
    where
        F: FnMut(i64),
    {
        self.run_batch_core(request, cancel, |token_id| {
            on_token(token_id);
            Ok(())
        })
        .await
    }

    /// Collect one batch-slot request's bridge events.
    pub async fn run_batch(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<EngineEvent>, RuntimeError> {
        let mut events = Vec::new();
        self.run_batch_streaming(request, cancel, |event| events.push(event))
            .await?;
        Ok(events)
    }

    /// Run one batch-slot request, emitting bridge events as tokens arrive.
    ///
    /// Uses the runtime's configured [`Detokenizer`]. Events from concurrent
    /// batch requests are delivered to their own callbacks in that request's
    /// token order. Requires a detokenizer and `INFO batch_slots >= 1`.
    pub async fn run_batch_streaming<F>(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
        on_event: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(EngineEvent),
    {
        let detokenizer = self
            .detokenizer
            .as_ref()
            .ok_or(RuntimeError::MissingDetokenizer)?;
        self.run_batch_streaming_with(request, cancel, detokenizer.as_ref(), on_event)
            .await
    }

    /// Run one batch-slot request with a caller-supplied [`Detokenizer`].
    ///
    /// The detokenizer is called only for this request's tokens, in order.
    /// [`EngineService::complete_batch_streaming`] uses this to give each
    /// concurrent batch request its own incremental UTF-8 decoder instead of
    /// the service's single-turn shared decoder.
    ///
    /// [`EngineService::complete_batch_streaming`]: crate::engine_service::EngineService
    pub async fn run_batch_streaming_with<D, F>(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
        detokenizer: &D,
        mut on_event: F,
    ) -> Result<(), RuntimeError>
    where
        D: Detokenizer + ?Sized,
        F: FnMut(EngineEvent),
    {
        let outcome = self
            .run_batch_core(request, cancel, |token_id| {
                let text = detokenizer
                    .detokenize(token_id)
                    .map_err(|message| RuntimeError::Detokenization { token_id, message })?;
                on_event(EngineEvent::Token { text });
                Ok(())
            })
            .await?;
        match outcome {
            BatchOutcome::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            } => on_event(EngineEvent::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                reasoning_tokens: 0,
            }),
            BatchOutcome::Error { message } => on_event(EngineEvent::Error {
                message,
                code: None,
            }),
        }
        Ok(())
    }

    async fn run_batch_core<F>(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
        mut on_token: F,
    ) -> Result<BatchOutcome, RuntimeError>
    where
        F: FnMut(i64) -> Result<(), RuntimeError>,
    {
        let _mode = read_lock_cancellable(&self.mode, cancel).await?;
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or(RuntimeError::MissingTokenizer)?;
        let supervisor = self.supervisor().await?;
        let slot_count = self.batch.wait_startup().await?;
        if slot_count == 0 {
            return Err(RuntimeError::BatchUnavailable);
        }
        let prompt_ids = tokenizer
            .tokenize(&request.prompt)
            .map_err(RuntimeError::Tokenization)?;
        let max_new = resolve_max_new(request, supervisor.ready(), prompt_ids.len())?;
        let temperature = resolve_temperature(request.temperature)?;
        if cancel.is_some_and(CancellationToken::is_cancelled) {
            return Err(RuntimeError::Cancelled);
        }

        let (updates, mut receiver) = mpsc::unbounded_channel();
        let (id, commands) = self
            .batch
            .register(prompt_ids, max_new, temperature, updates)?;
        for command in commands {
            if let Err(error) = supervisor.send_command(&command).await {
                let cancel_commands = self.batch.cancel(id);
                for command in cancel_commands {
                    let _ = supervisor.send_command(&command).await;
                }
                return Err(error.into());
            }
        }

        let result = loop {
            let update = match next_batch_update_or_cancel(&mut receiver, cancel).await {
                Ok(Some(update)) => update,
                Ok(None) => break Err(stream_closed_error(&supervisor)),
                Err(error) => break Err(error),
            };
            match update {
                BatchUpdate::Token(token_id) => {
                    if let Err(error) = on_token(token_id) {
                        break Err(error);
                    }
                }
                BatchUpdate::Done {
                    finish,
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                } => {
                    break Ok(BatchOutcome::Done {
                        finish,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                    });
                }
                BatchUpdate::Error { message } => {
                    break Ok(BatchOutcome::Error { message });
                }
                BatchUpdate::Closed => break Err(stream_closed_error(&supervisor)),
            }
        };
        if result.is_err() {
            // Cancellation, tokenizer failure or a closed stream: release this
            // request's queue entry/slot. `cancel` is a no-op when the hub has
            // already removed it (completed, refused or stream-closed).
            let commands = self.batch.cancel(id);
            for command in commands {
                let _ = supervisor.send_command(&command).await;
            }
        }
        result
    }
}

async fn lock_cancellable<'a>(
    lock: &'a Mutex<()>,
    cancel: Option<&CancellationToken>,
) -> Result<tokio::sync::MutexGuard<'a, ()>, RuntimeError> {
    match cancel {
        None => Ok(lock.lock().await),
        Some(token) => {
            if token.is_cancelled() {
                return Err(RuntimeError::Cancelled);
            }
            tokio::select! {
                biased;
                _ = token.cancelled() => Err(RuntimeError::Cancelled),
                guard = lock.lock() => Ok(guard),
            }
        }
    }
}

async fn write_lock_cancellable<'a>(
    lock: &'a RwLock<()>,
    cancel: Option<&CancellationToken>,
) -> Result<tokio::sync::RwLockWriteGuard<'a, ()>, RuntimeError> {
    match cancel {
        None => Ok(lock.write().await),
        Some(token) => {
            if token.is_cancelled() {
                return Err(RuntimeError::Cancelled);
            }
            tokio::select! {
                biased;
                _ = token.cancelled() => Err(RuntimeError::Cancelled),
                guard = lock.write() => Ok(guard),
            }
        }
    }
}

async fn read_lock_cancellable<'a>(
    lock: &'a RwLock<()>,
    cancel: Option<&CancellationToken>,
) -> Result<tokio::sync::RwLockReadGuard<'a, ()>, RuntimeError> {
    match cancel {
        None => Ok(lock.read().await),
        Some(token) => {
            if token.is_cancelled() {
                return Err(RuntimeError::Cancelled);
            }
            tokio::select! {
                biased;
                _ = token.cancelled() => Err(RuntimeError::Cancelled),
                guard = lock.read() => Ok(guard),
            }
        }
    }
}

async fn next_batch_update_or_cancel(
    updates: &mut mpsc::UnboundedReceiver<BatchUpdate>,
    cancel: Option<&CancellationToken>,
) -> Result<Option<BatchUpdate>, RuntimeError> {
    match cancel {
        None => Ok(updates.recv().await),
        Some(token) => {
            if token.is_cancelled() {
                return Err(RuntimeError::Cancelled);
            }
            tokio::select! {
                biased;
                _ = token.cancelled() => Err(RuntimeError::Cancelled),
                update = updates.recv() => Ok(update),
            }
        }
    }
}

fn stream_closed_error(supervisor: &Supervisor) -> RuntimeError {
    RuntimeError::EventStreamClosed {
        program: supervisor.program().to_owned(),
        exit: supervisor.exit_info(),
        stderr_tail: supervisor.stderr_tail(),
    }
}

async fn next_event_or_cancel(
    events: &mut RuntimeEventStream,
    cancel: Option<&CancellationToken>,
) -> Result<Option<RuntimeEvent>, RuntimeError> {
    match cancel {
        None => Ok(events.recv().await),
        Some(token) => {
            if token.is_cancelled() {
                return Err(RuntimeError::Cancelled);
            }
            tokio::select! {
                biased;
                _ = token.cancelled() => Err(RuntimeError::Cancelled),
                event = events.recv() => Ok(event),
            }
        }
    }
}

async fn abort_active_request(supervisor: &Supervisor, events: &mut RuntimeEventStream) {
    if supervisor.ready().can_stop {
        let _ = supervisor.send_stop().await;
    }
    loop {
        match events.recv().await {
            Some(RuntimeEvent::Done(_)) | Some(RuntimeEvent::Error { .. }) | None => break,
            Some(_) => {}
        }
    }
}

fn resolve_temperature(value: Option<f64>) -> Result<Option<f64>, RuntimeError> {
    match value {
        None => Ok(None),
        Some(temperature) if !temperature.is_finite() || temperature < 0.0 => {
            Err(RuntimeError::InvalidTemperature(temperature.to_string()))
        }
        // temperature=0 means greedy; the reference server does not send it.
        Some(0.0) => Ok(None),
        Some(temperature) => Ok(Some(temperature)),
    }
}

fn gen_tail(max_new: u32, token_ids: &[i64], temperature: Option<f64>) -> String {
    let ids = token_ids
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    match temperature {
        Some(temperature) => format!("{max_new} temperature={temperature:?} {ids}"),
        None => format!("{max_new} {ids}"),
    }
}

fn gen_command(max_new: u32, token_ids: &[i64], temperature: Option<f64>) -> String {
    format!("GEN {}", gen_tail(max_new, token_ids, temperature))
}

fn bgen_command(slot: SlotId, max_new: u32, token_ids: &[i64], temperature: Option<f64>) -> String {
    format!("BGEN {slot} {}", gen_tail(max_new, token_ids, temperature))
}

fn resolve_max_new(
    request: &EngineRequest,
    ready: &Ready,
    prompt_tokens: usize,
) -> Result<u32, RuntimeError> {
    match request.max_new_tokens {
        Some(value) if value > 0 => {
            u32::try_from(value).map_err(|_| RuntimeError::InvalidMaxNewTokens(value))
        }
        Some(-1) | None => {
            let prompt_tokens = u32::try_from(prompt_tokens).unwrap_or(u32::MAX);
            Ok(ready.context.saturating_sub(prompt_tokens).max(1))
        }
        Some(other) => Err(RuntimeError::InvalidMaxNewTokens(other)),
    }
}

fn spawn_event_pump(
    mut raw_events: mpsc::UnboundedReceiver<Event>,
    subscribers: SubscriberList,
    batch: Arc<BatchHub>,
    supervisor: Arc<Supervisor>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        while let Some(event) = raw_events.recv().await {
            // Batch/slot routing sees the raw supervisor event; subscribers
            // see the typed RuntimeEvent conversion.
            let commands = batch.handle_event(&event);
            subscribers.broadcast(RuntimeEvent::from(event));
            for command in commands {
                let _ = supervisor.send_command(&command).await;
            }
        }
        // stdout/stderr reached EOF and the supervisor's channel closed. Wake
        // any request, batch slot waiter or tailing subscriber instead of
        // leaving it waiting.
        batch.close();
        subscribers.close();
    })
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex as StdMutex};
    use std::time::{Duration, Instant};

    use bitinf_engine::boundary::EngineProfile;
    use bitinf_engine::protocol::InfoValue;
    use bitinf_engine::protocol::Stream;
    use bitinf_engine::supervisor::SupervisorError;
    use bitinf_engine::supervisor::SupervisorTimeouts;

    use super::*;

    const FAKE_ENGINE: &str = r#"
import sys

def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

emit("INFO model=fake depth=2")
emit("READY 4096 stop hold")
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    fields = line.split()
    command = fields[0]
    if command == "GEN":
        ids = fields[2].split(",") if len(fields) > 2 and fields[2] else []
        if "99" in ids:
            emit("ERR prompt rejected")
        else:
            emit("T 11")
            emit("T 12")
            emit("DONE 2 3 1.0 2.0 stop")
    elif command == "PING":
        emit("INFO pong=1")
    elif command == "QUIT":
        break
"#;

    const CRASH_BEFORE_READY: &str = r#"
import sys
sys.stderr.write("fake engine could not load fixture\n")
sys.stderr.flush()
sys.exit(3)
"#;

    const STREAMING_ENGINE: &str = r#"
import queue
import sys
import threading
import time

def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

emit("INFO model=fake depth=2")
emit("READY 4096 stop hold")
control = queue.Queue()
cancel = threading.Event()

def read_stdin():
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "STOP":
            cancel.set()
        else:
            control.put(line)
    control.put(None)

threading.Thread(target=read_stdin, daemon=True).start()
while True:
    line = control.get()
    if line is None:
        break
    fields = line.split()
    command = fields[0]
    if command == "QUIT":
        break
    if command == "GEN":
        ids = fields[-1].split(",") if fields[-1] else []
        cancel.clear()
        if "8" in ids:
            emit("T 12")
            emit("DONE 1 1 1.0 2.0 stop")
        else:
            made = 0
            for token in ("11", "12", "11", "12", "11"):
                if cancel.is_set():
                    break
                emit("T " + token)
                made += 1
                time.sleep(0.05)
            finish = "cancel" if cancel.is_set() else "stop"
            emit("DONE %d 5 1.0 2.0 %s" % (made, finish))
"#;

    fn fixture_launch(script: &str) -> EngineLaunch {
        EngineLaunch {
            profile: EngineProfile {
                program: "python3".into(),
                args: vec!["-u".into(), "-c".into(), script.into()],
                env: Default::default(),
                cwd: None,
                timeout: None,
            },
            tokenizer: "/unused/fake-tokenizer".into(),
        }
    }

    fn test_timeouts() -> SupervisorTimeouts {
        SupervisorTimeouts {
            start: Duration::from_secs(5),
            stop: Duration::from_secs(2),
            terminate: Duration::from_secs(1),
            kill: Duration::from_secs(2),
        }
    }

    fn fake_runtime() -> EngineRuntime {
        EngineRuntime::with_timeouts(fixture_launch(FAKE_ENGINE), test_timeouts())
    }

    fn streaming_runtime() -> EngineRuntime {
        EngineRuntime::with_timeouts(fixture_launch(STREAMING_ENGINE), test_timeouts())
            .with_tokenizer_fn(|prompt| {
                Ok::<_, String>(if prompt == "fast" {
                    vec![8]
                } else {
                    vec![1, 2]
                })
            })
            .with_detokenizer_fn(|token_id| match token_id {
                11 => Ok::<_, String>("a".into()),
                12 => Ok::<_, String>("b".into()),
                other => Err(format!("unknown token {other}")),
            })
    }

    fn batch_runtime() -> EngineRuntime {
        EngineRuntime::with_timeouts(fixture_launch(BATCH_ENGINE), test_timeouts())
            .with_tokenizer_fn(|prompt| {
                Ok::<_, String>(if prompt == "pair" {
                    vec![9]
                } else if prompt == "x" {
                    vec![8]
                } else {
                    vec![1, 2]
                })
            })
            .with_detokenizer_fn(|token_id| match token_id {
                4 => Ok::<_, String>("x".into()),
                other => Err(format!("unknown token {other}")),
            })
    }

    fn pair_request() -> EngineRequest {
        EngineRequest {
            prompt: "pair".into(),
            max_new_tokens: Some(3),
            ..EngineRequest::default()
        }
    }

    fn pair_events() -> Vec<EngineEvent> {
        vec![
            EngineEvent::Token { text: "x".into() },
            EngineEvent::Token { text: "x".into() },
            EngineEvent::Token { text: "x".into() },
            EngineEvent::Done {
                finish: "stop".into(),
                prompt_tokens: 1,
                completion_tokens: 3,
                cached_tokens: 0,
                reasoning_tokens: 0,
            },
        ]
    }

    const BATCH_ENGINE: &str = r#"
import queue
import sys
import threading

def emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()

emit("INFO model=fake depth=2 batch_slots=2")
emit("READY 4096 stop hold")
lines = queue.Queue()

def reader():
    for raw in sys.stdin:
        line = raw.strip()
        if line:
            lines.put(line)
    lines.put(None)

threading.Thread(target=reader, daemon=True).start()
active = {}
parallel = False
STEP = 0.2

def window():
    global parallel
    if len(active) >= 2:
        # Two slots decoding together is what makes this fake batch engine
        # advance; a serialized caller never gets past this point.
        parallel = True
    if not parallel:
        return
    for slot in sorted(list(active)):
        remaining, made = active[slot]
        token = remaining.pop(0)
        made += 1
        emit("BT %d %d" % (slot, token))
        if not remaining:
            emit("BDONE %d %d stop 1.0" % (slot, made))
            del active[slot]
        else:
            active[slot] = (remaining, made)

while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BSTOP "):
        slot = int(line.split()[1])
        if slot in active:
            _, made = active.pop(slot)
            emit("BDONE %d %d cancel 1.0" % (slot, made))
    elif line.startswith("BGEN "):
        fields = line.split()
        slot = int(fields[1])
        max_new = int(fields[2])
        ids = fields[-1].split(",") if fields[-1] else []
        if "9" in ids:
            tokens = [4, 4, 4]
        elif "8" in ids:
            tokens = [4]
        else:
            tokens = [0, 1, 2, 2, 3]
        tokens = tokens[:max_new]
        if not tokens:
            tokens = [0]
        emit("T %d" % tokens[0])
        emit("DONE 1 %d 1.0 2.0 length" % len(ids))
        if len(tokens) > 1:
            emit("BADM %d 1" % slot)
            active[slot] = (list(tokens[1:]), 1)
        else:
            emit("BADM %d 0" % slot)
    elif line.startswith("GEN "):
        emit("ERR solo GEN unsupported in this fixture")
    if active:
        window()
"#;

    async fn next_event(stream: &mut RuntimeEventStream) -> RuntimeEvent {
        tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("timed out waiting for a runtime event")
            .expect("runtime event stream ended unexpectedly")
    }

    #[test]
    fn decoder_converts_split_raw_protocol_chunks() {
        let mut decoder = RuntimeEventDecoder::new();

        let first = decoder.feed(b"INFO model=fake depth=2\nREADY 4096 stop\nT 1");
        assert_eq!(first.len(), 2);
        match &first[0] {
            RuntimeEvent::Info(info) => {
                assert_eq!(info.get("model"), Some(&InfoValue::Text("fake".into())));
                assert_eq!(info.get("depth"), Some(&InfoValue::Int(2)));
            }
            other => panic!("expected INFO, got {other:?}"),
        }
        assert!(matches!(
            &first[1],
            RuntimeEvent::Ready(ready) if ready.context == 4096 && ready.can_stop
        ));
        assert_eq!(decoder.pending_stdout(), 3);

        let second = decoder.feed(b"1\nDONE 2 3 1.0 2.0 stop\nERR bad request\n");
        assert_eq!(second.len(), 4);
        assert_eq!(second[0], RuntimeEvent::Token { token_id: 11 });
        assert!(matches!(
            &second[1],
            RuntimeEvent::Done(done) if done.generated == 2 && done.finish == "stop"
        ));
        assert!(matches!(&second[2], RuntimeEvent::Timings(_)));
        assert_eq!(
            second[3],
            RuntimeEvent::Error {
                message: "bad request".into()
            }
        );

        let stderr = decoder.feed_stderr(b"warning: fake\n");
        assert_eq!(
            stderr,
            vec![RuntimeEvent::Log {
                source: Stream::Stderr,
                line: "warning: fake".into()
            }]
        );
        assert!(decoder.finish().is_empty());
    }

    #[tokio::test]
    async fn lifecycle_streams_typed_events_and_stops_cleanly() {
        let runtime = fake_runtime();
        let mut events = runtime.subscribe();

        let ready = runtime.start().await.expect("fake engine starts");
        assert_eq!(ready.context, 4096);
        assert!(ready.can_stop);
        assert!(ready.can_hold);
        assert!(!ready.can_hold_batch);
        assert!(runtime.is_running().await);
        assert_eq!(runtime.ready().await.as_ref(), Some(&ready));
        assert!(matches!(
            runtime.start().await,
            Err(RuntimeError::AlreadyRunning)
        ));

        let info = next_event(&mut events).await;
        match info {
            RuntimeEvent::Info(info) => {
                assert_eq!(info.get("model"), Some(&InfoValue::Text("fake".into())));
                assert_eq!(info.get("depth"), Some(&InfoValue::Int(2)));
            }
            other => panic!("expected INFO, got {other:?}"),
        }
        assert!(matches!(
            next_event(&mut events).await,
            RuntimeEvent::Ready(ready) if ready.context == 4096
        ));

        runtime.generate(2, &[5, 6]).await.expect("GEN is written");
        assert_eq!(
            next_event(&mut events).await,
            RuntimeEvent::Token { token_id: 11 }
        );
        assert_eq!(
            next_event(&mut events).await,
            RuntimeEvent::Token { token_id: 12 }
        );
        assert!(matches!(
            &next_event(&mut events).await,
            RuntimeEvent::Done(done) if done.generated == 2 && done.finish == "stop"
        ));
        assert!(matches!(
            next_event(&mut events).await,
            RuntimeEvent::Timings(_)
        ));

        runtime.send("PING").await.expect("PING is written");
        match next_event(&mut events).await {
            RuntimeEvent::Info(info) => {
                assert_eq!(info.get("pong"), Some(&InfoValue::Int(1)));
            }
            other => panic!("expected PING INFO, got {other:?}"),
        }

        let exit = runtime.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
        assert!(!runtime.is_running().await);
        assert!(runtime.ready().await.is_none());
        assert!(matches!(
            runtime.send("PING").await,
            Err(RuntimeError::NotRunning)
        ));
        assert!(matches!(
            runtime.generate(1, &[1]).await,
            Err(RuntimeError::NotRunning)
        ));
        let ended = tokio::time::timeout(Duration::from_secs(5), events.recv())
            .await
            .expect("timed out waiting for stream close");
        assert!(ended.is_none());
    }

    #[tokio::test]
    async fn run_tokenizes_prompt_detokenizes_ids_and_collects_bridge_events() {
        let seen_prompts = Arc::new(StdMutex::new(Vec::new()));
        let tokenizer_prompts = Arc::clone(&seen_prompts);
        let runtime = fake_runtime()
            .with_tokenizer_fn(move |prompt| {
                tokenizer_prompts
                    .lock()
                    .expect("prompt log")
                    .push(prompt.to_owned());
                Ok::<_, String>(vec![7, 8])
            })
            .with_detokenizer_fn(|token_id| match token_id {
                11 => Ok::<_, String>("Hel".into()),
                12 => Ok::<_, String>("lo".into()),
                other => Err(format!("unknown token {other}")),
            });

        runtime.start().await.expect("fake engine starts");
        let request = EngineRequest {
            model: "fake".into(),
            messages: Vec::new(),
            prompt: "hello".into(),
            max_new_tokens: Some(2),
            temperature: None,
            stream: false,
            include_usage: false,
            ..EngineRequest::default()
        };
        let events = runtime.run(&request).await.expect("request completes");
        assert_eq!(
            events,
            vec![
                EngineEvent::Token { text: "Hel".into() },
                EngineEvent::Token { text: "lo".into() },
                EngineEvent::Done {
                    finish: "stop".into(),
                    prompt_tokens: 3,
                    completion_tokens: 2,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
            ]
        );
        assert_eq!(&*seen_prompts.lock().expect("prompt log"), &["hello"]);

        let exit = runtime.stop().await.expect("engine stops");
        assert!(exit.success());
    }

    #[tokio::test]
    async fn run_requires_a_detokenizer_and_never_fakes_text() {
        let runtime = fake_runtime().with_tokenizer_fn(|_| Ok::<_, String>(vec![1]));
        runtime.start().await.expect("fake engine starts");

        let request = EngineRequest {
            prompt: "hello".into(),
            max_new_tokens: Some(2),
            ..EngineRequest::default()
        };
        let error = runtime
            .run(&request)
            .await
            .expect_err("missing detokenizer is an error");
        assert_eq!(error, RuntimeError::MissingDetokenizer);
        assert!(error.to_string().contains("has no detokenizer"));
        assert!(error.to_string().contains("with_detokenizer_fn"));

        let exit = runtime.stop().await.expect("engine stops");
        assert!(exit.success());
    }

    #[tokio::test]
    async fn run_requires_a_prompt_tokenizer_and_reports_tokenizer_errors() {
        let runtime = fake_runtime().with_detokenizer_fn(|_| Ok::<_, String>("x".into()));
        runtime.start().await.expect("fake engine starts");
        let request = EngineRequest {
            prompt: "hello".into(),
            ..EngineRequest::default()
        };

        let error = runtime
            .run(&request)
            .await
            .expect_err("missing tokenizer is an error");
        assert_eq!(error, RuntimeError::MissingTokenizer);

        let runtime_with_bad_tokenizer = fake_runtime()
            .with_tokenizer_fn(|_| Err::<Vec<i64>, String>("vocab not loaded".into()))
            .with_detokenizer_fn(|_| Ok::<_, String>("x".into()));
        runtime_with_bad_tokenizer
            .start()
            .await
            .expect("fake engine starts");
        let error = runtime_with_bad_tokenizer
            .run(&request)
            .await
            .expect_err("tokenizer failure is returned");
        assert_eq!(error, RuntimeError::Tokenization("vocab not loaded".into()));
        assert!(error.to_string().contains("prompt tokenization failed"));

        runtime.stop().await.expect("engine stops");
        runtime_with_bad_tokenizer
            .stop()
            .await
            .expect("engine stops");
    }

    #[tokio::test]
    async fn run_surfaces_engine_err_as_an_error_event() {
        let runtime = fake_runtime()
            .with_tokenizer_fn(|_| Ok::<_, String>(vec![99]))
            .with_detokenizer_fn(|_| Ok::<_, String>("never".into()));
        runtime.start().await.expect("fake engine starts");

        let request = EngineRequest {
            prompt: "please fail".into(),
            max_new_tokens: Some(2),
            ..EngineRequest::default()
        };
        let events = runtime.run(&request).await.expect("ERR ends the request");
        assert_eq!(
            events,
            vec![EngineEvent::Error {
                message: "prompt rejected".into(),
                code: None,
            }]
        );

        let exit = runtime.stop().await.expect("engine stops");
        assert!(exit.success());
    }

    #[tokio::test]
    async fn run_reports_detokenizer_failure_with_the_token_id() {
        let runtime = fake_runtime()
            .with_tokenizer_fn(|_| Ok::<_, String>(vec![1, 2]))
            .with_detokenizer_fn(|token_id| match token_id {
                11 => Ok("Hel".into()),
                other => Err(format!("no text for {other}")),
            });
        runtime.start().await.expect("fake engine starts");

        let request = EngineRequest {
            prompt: "hello".into(),
            max_new_tokens: Some(2),
            ..EngineRequest::default()
        };
        let error = runtime
            .run(&request)
            .await
            .expect_err("detokenizer failure is returned");
        assert_eq!(
            error,
            RuntimeError::Detokenization {
                token_id: 12,
                message: "no text for 12".into(),
            }
        );
        assert!(error.to_string().contains("token id 12"));

        let exit = runtime.stop().await.expect("engine stops");
        assert!(exit.success());
    }

    #[tokio::test]
    async fn startup_failure_reports_the_supervisor_error() {
        let runtime =
            EngineRuntime::with_timeouts(fixture_launch(CRASH_BEFORE_READY), test_timeouts());
        let error = runtime
            .start()
            .await
            .expect_err("engine exits before READY");
        assert!(matches!(
            &error,
            RuntimeError::Supervisor(SupervisorError::ExitedBeforeReady { .. })
        ));
        let message = error.to_string();
        assert!(
            message.contains("exited before reporting READY"),
            "{message}"
        );
        assert!(message.contains("fake engine could not load fixture"));
        assert!(!runtime.is_running().await);
    }

    #[tokio::test]
    async fn run_streaming_delivers_tokens_before_the_turn_ends() {
        let runtime = streaming_runtime();
        runtime.start().await.expect("fake engine starts");

        let request = EngineRequest {
            prompt: "hello".into(),
            max_new_tokens: Some(5),
            ..EngineRequest::default()
        };
        let mut first = None;
        let mut done_at = None;
        let mut events = Vec::new();
        runtime
            .run_streaming(&request, None, |event| {
                if first.is_none() {
                    first = Some(Instant::now());
                }
                if matches!(event, EngineEvent::Done { .. }) {
                    done_at = Some(Instant::now());
                }
                events.push(event);
            })
            .await
            .expect("streaming request completes");

        assert_eq!(
            events,
            vec![
                EngineEvent::Token { text: "a".into() },
                EngineEvent::Token { text: "b".into() },
                EngineEvent::Token { text: "a".into() },
                EngineEvent::Token { text: "b".into() },
                EngineEvent::Token { text: "a".into() },
                EngineEvent::Done {
                    finish: "stop".into(),
                    prompt_tokens: 5,
                    completion_tokens: 5,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
            ]
        );
        let first = first.expect("tokens were delivered");
        let done_at = done_at.expect("done was delivered");
        assert!(
            done_at.duration_since(first) >= Duration::from_millis(100),
            "tokens should arrive across the generation, not only at DONE"
        );

        runtime.stop().await.expect("engine stops");
    }

    #[tokio::test]
    async fn cancel_while_running_stops_drains_and_keeps_engine_in_step() {
        let runtime = streaming_runtime();
        runtime.start().await.expect("fake engine starts");

        let slow = EngineRequest {
            prompt: "hello".into(),
            max_new_tokens: Some(5),
            ..EngineRequest::default()
        };
        let token = CancellationToken::new();
        let canceller = token.clone();
        let mut delivered = Vec::new();
        let (result, ()) = tokio::join!(
            runtime.run_streaming(&slow, Some(&token), |event| delivered.push(event)),
            async move {
                tokio::time::sleep(Duration::from_millis(60)).await;
                canceller.cancel();
            }
        );
        assert!(matches!(result, Err(RuntimeError::Cancelled)));
        assert!(
            !delivered.is_empty(),
            "tokens before the cancellation stay delivered"
        );
        assert!(
            !delivered
                .iter()
                .any(|event| matches!(event, EngineEvent::Done { .. })),
            "cancelled turn has no synthetic terminal event: {delivered:?}"
        );

        // The next request must not inherit the cancelled turn's leftover
        // engine output; the fast prompt uses a one-token engine answer.
        let fast = EngineRequest {
            prompt: "fast".into(),
            max_new_tokens: Some(1),
            ..EngineRequest::default()
        };
        let events = runtime.run(&fast).await.expect("next request completes");
        assert_eq!(
            events,
            vec![
                EngineEvent::Token { text: "b".into() },
                EngineEvent::Done {
                    finish: "stop".into(),
                    prompt_tokens: 1,
                    completion_tokens: 1,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
            ]
        );

        runtime.stop().await.expect("engine stops");
    }

    #[tokio::test]
    async fn cancel_while_queued_does_not_send_a_request() {
        let runtime = streaming_runtime();
        runtime.start().await.expect("fake engine starts");

        let slow = EngineRequest {
            prompt: "hello".into(),
            max_new_tokens: Some(5),
            ..EngineRequest::default()
        };
        let token = CancellationToken::new();
        let canceller = token.clone();
        let (first, queued, ()) = tokio::join!(
            runtime.run(&slow),
            runtime.run_cancellable(&slow, Some(&token)),
            async move {
                tokio::time::sleep(Duration::from_millis(40)).await;
                canceller.cancel();
            }
        );
        assert!(first.is_ok(), "the running turn completes: {first:?}");
        assert_eq!(queued, Err(RuntimeError::Cancelled));

        let fast = EngineRequest {
            prompt: "fast".into(),
            max_new_tokens: Some(1),
            ..EngineRequest::default()
        };
        let events = runtime.run(&fast).await.expect("next request completes");
        assert!(matches!(
            events.as_slice(),
            [EngineEvent::Token { text }, EngineEvent::Done { .. }] if text == "b"
        ));

        runtime.stop().await.expect("engine stops");
    }

    #[test]
    fn cancellation_token_is_idempotent_and_visible_to_late_subscribers() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime");
        runtime.block_on(async {
            let token = CancellationToken::new();
            assert!(!token.is_cancelled());
            let clone = token.clone();
            token.cancel();
            token.cancel();
            let late = clone.clone();
            assert!(late.is_cancelled());
            tokio::time::timeout(Duration::from_secs(1), late.cancelled())
                .await
                .expect("late subscriber resolves immediately");
            let timeout = tokio::time::timeout(
                Duration::from_millis(10),
                CancellationToken::new().cancelled(),
            )
            .await;
            assert!(timeout.is_err(), "uncancelled token stays pending");
        });
    }

    #[test]
    fn decoder_types_metadata_and_batch_frames() {
        let mut decoder = RuntimeEventDecoder::new();
        let events = decoder.feed(
            b"PP 1 2 3 4\nRESUME 7\nSTAT decode_tps=5.5\nBT 1 9\nBDONE 1 2 stop 1.0\nBADM 1 1\nnot a frame\n",
        );
        assert_eq!(events.len(), 7, "{events:?}");
        assert!(matches!(
            events[0],
            RuntimeEvent::Batch(BatchEvent::PromptProgress(_))
        ));
        assert!(matches!(
            events[1],
            RuntimeEvent::Batch(BatchEvent::Resume(_))
        ));
        assert!(matches!(
            events[2],
            RuntimeEvent::Batch(BatchEvent::Stat(_))
        ));
        assert!(matches!(
            events[3],
            RuntimeEvent::Batch(BatchEvent::BatchToken(_))
        ));
        assert!(matches!(
            events[4],
            RuntimeEvent::Batch(BatchEvent::BatchDone(_))
        ));
        assert!(matches!(
            events[5],
            RuntimeEvent::Batch(BatchEvent::Admission(_))
        ));
        assert!(matches!(
            &events[6],
            RuntimeEvent::Log { source: Stream::Stdout, line } if line == "not a frame"
        ));
    }

    #[test]
    fn unsupported_protocol_features_are_typed_errors() {
        for feature in [
            ProtocolFeature::ToolCalls,
            ProtocolFeature::ReasoningSplit,
            ProtocolFeature::Grammar,
            ProtocolFeature::Logprobs,
        ] {
            let error = require_protocol_feature(feature).expect_err("unsupported feature");
            assert_eq!(error, RuntimeError::UnsupportedFeature(feature));
            assert!(error.to_string().contains(&feature.to_string()));
        }
    }

    #[tokio::test]
    async fn batch_slots_run_two_requests_concurrently_via_batch_router() {
        let runtime = batch_runtime();
        runtime.start().await.expect("fake batch engine starts");
        let request = pair_request();
        let (a, b) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                runtime.run_batch(&request, None),
                runtime.run_batch(&request, None)
            )
        })
        .await
        .expect("two batch slots should admit and decode together");
        assert_eq!(a.expect("first slot request"), pair_events());
        assert_eq!(b.expect("second slot request"), pair_events());
        runtime.stop().await.expect("engine stops");
    }

    #[tokio::test]
    async fn batch_cancel_removes_a_queued_request_without_a_slot() {
        let runtime = batch_runtime();
        runtime.start().await.expect("fake batch engine starts");
        let request = pair_request();
        let token = CancellationToken::new();
        let canceller = token.clone();
        let (a, b, queued, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                runtime.run_batch(&request, None),
                runtime.run_batch(&request, None),
                runtime.run_batch(&request, Some(&token)),
                async move {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    canceller.cancel();
                }
            )
        })
        .await
        .expect("batch cancellation should not hang");
        assert_eq!(a.expect("first slot request"), pair_events());
        assert_eq!(b.expect("second slot request"), pair_events());
        assert_eq!(queued, Err(RuntimeError::Cancelled));
        runtime.stop().await.expect("engine stops");
    }

    #[tokio::test]
    async fn batch_cancel_stops_an_admitted_slot_and_admits_the_queue() {
        let runtime = batch_runtime();
        runtime.start().await.expect("fake batch engine starts");
        let request = pair_request();
        let token = CancellationToken::new();
        let canceller = token.clone();
        let (cancelled, second, third, ()) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                runtime.run_batch(&request, Some(&token)),
                runtime.run_batch(&request, None),
                runtime.run_batch(&request, None),
                async move {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    canceller.cancel();
                }
            )
        })
        .await
        .expect("batch cancellation should not hang");
        assert_eq!(cancelled, Err(RuntimeError::Cancelled));
        assert_eq!(second.expect("second slot request"), pair_events());
        assert_eq!(
            third.expect("queued request admitted after BSTOP"),
            pair_events()
        );
        runtime.stop().await.expect("engine stops");
    }

    #[tokio::test]
    async fn batch_requests_without_slots_report_a_typed_error() {
        let runtime = streaming_runtime();
        runtime.start().await.expect("fake solo engine starts");
        let request = EngineRequest {
            prompt: "fast".into(),
            max_new_tokens: Some(1),
            ..EngineRequest::default()
        };
        let error = runtime
            .run_batch(&request, None)
            .await
            .expect_err("no batch_slots INFO means no batch path");
        assert_eq!(error, RuntimeError::BatchUnavailable);
        runtime.stop().await.expect("engine stops");
    }
}
