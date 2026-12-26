//! Service layer joining one engine run config and tokenizer directory to the
//! async [`EngineRuntime`].
//!
//! [`EngineService`] resolves a reference run-config JSON document through
//! [`bitinf_engine::launch::engine_launch_from_json`], loads the tokenizer
//! directory through [`bitinf_control::tokenizer::Tokenizer`], and installs
//! tokenizer/detokenizer adapters on the [`EngineRuntime`]. It owns the
//! runtime but does not start it implicitly: call [`EngineService::start`]
//! before [`EngineService::complete`], and [`EngineService::stop`] when done.
//! Dropping the service while an engine is still running falls back to the
//! runtime's drop behavior (the supervisor kills the child).
//!
//! # Tokenization and detokenization
//!
//! The tokenizer is byte-level BPE. Its token strings use the GPT-2
//! byte-to-Unicode alphabet, so token text must never be concatenated and
//! decoded as UTF-8 directly. Text is recovered by mapping every token back to
//! raw bytes first:
//!
//! * [`TokenizerPromptAdapter`] implements [`PromptTokenizer`]. It calls
//!   [`Tokenizer::encode`] with `parse_special = true` by default, matching the
//!   reference server's chat-prompt tokenization; use
//!   [`TokenizerPromptAdapter::with_parse_special`] for ordinary text.
//! * [`ByteLevelDetokenizer`] decodes a whole id sequence with
//!   [`Tokenizer::decode`] (lossy UTF-8 like the reference), or losslessly with
//!   [`Tokenizer::decode_strict`].
//! * [`IncrementalDetokenizer`] converts one id at a time and keeps a partial
//!   UTF-8 sequence buffered until later tokens complete it. This matters for
//!   byte-level BPE: one character can span several token ids, and decoding
//!   each id independently with `String::from_utf8_lossy` would emit
//!   replacement characters instead of the character. [`IncrementalDetokenizer::flush`]
//!   resolves an incomplete tail lossily and [`IncrementalDetokenizer::reset`]
//!   discards it.
//!
//! [`EngineRuntime::run`] maps each `T <id>` through a per-id [`Detokenizer`]
//! callback. The runtime adapter therefore uses [`IncrementalDetokenizer`]
//! behind a lock: empty strings are emitted while a character is incomplete,
//! and [`EngineService::complete`] flushes the tail into a final token event
//! before the terminal `Done`/`Error` event. Because that decoder state is
//! shared, [`EngineService::complete`] serializes turns; use it instead of
//! driving the runtime's low-level `run` concurrently.
//!
//! Decoding control/user-defined tokens returns their literal bytes, as
//! [`Tokenizer::token_bytes`] defines. Malformed non-trailing bytes become
//! `U+FFFD`, and unknown ids or ids outside `u32` are errors. The
//! tokenizer's unsupported pre-tokenizers/normalizers are reported when the
//! directory is loaded. Prompt rendering (the bridge's ChatML template),
//! sampling keys, tool calls, grammar state and reasoning-token separation are
//! outside this service; only the rendered prompt ids and `max_new_tokens`
//! reach the engine.
//!
//! # Synchronous server wiring
//!
//! [`crate::server::AppState::with_engine_events`] takes a synchronous
//! `Fn(&EngineRequest) -> Vec<EngineEvent>`, while the runtime is async.
//! [`EngineService::spawn_worker`] starts a dedicated OS thread owning a
//! current-thread Tokio runtime. The engine is started before the call
//! returns; requests travel through an unbounded job channel and each job runs
//! as a task on the worker's Tokio runtime. Multiple callers may submit jobs
//! concurrently; the service's turn lock serializes engine turns. A worker
//! shutdown stops the engine, which ends in-flight turns, and joins every
//! outstanding task before replying. [`EngineWorker::complete`] is the
//! synchronous request call, [`EngineWorker::complete_streaming`] forwards
//! events as they arrive, and [`EngineWorker::complete_cancellable`] accepts a
//! [`CancellationToken`]. [`EngineWorker::engine_events_provider`] returns a
//! closure suitable for `AppState::with_engine_events`, and
//! [`EngineWorker::into_engine_events_provider`] moves the worker into that
//! closure so dropping the provider stops the engine. Transport/startup
//! failures observed through the provider become a single
//! [`EngineEvent::Error`] event because the provider signature has no error
//! channel.
//!
//! # Streaming and cancellation
//!
//! [`EngineService::complete_streaming`] calls a callback for every event as
//! the engine produces it; [`EngineService::complete_stream`] wraps that in a
//! Tokio mpsc receiver. [`EngineService::complete_cancellable`] accepts a
//! [`CancellationToken`]. Cancellation while queued returns before sending
//! `GEN`; cancellation while running sends the protocol `STOP` when the
//! engine's `READY` advertised `stop`, drains the interrupted turn to its
//! terminal record, and returns [`EngineServiceError::Runtime`] wrapping
//! [`RuntimeError::Cancelled`]. Partial UTF-8 bytes are flushed into a final
//! token event before a normal `Done`/`Error` terminal event; a cancelled or
//! failed turn discards that tail.
//!
//! # Sampling pass-through
//!
//! `max_new_tokens` and a positive finite `temperature` are forwarded on the
//! engine `GEN` line. `temperature=0` means greedy and is omitted. The
//! protocol has no sampling-capability flag; an engine that rejects unknown
//! `GEN` keys surfaces its `ERR` as [`EngineEvent::Error`]. reference's engine
//! `GEN`/`BGEN` lines do accept `top_p`, `top_k`, `min_p`, the penalties and
//! `seed`, but [`EngineRequest`] has no fields for them (only `temperature`),
//! so this service cannot receive or forward them; adding them requires an
//! `engine_bridge` change outside this slice. Prompt rendering stays outside
//! this service too.
//!
//! # Batch slots and metadata
//!
//! [`EngineService::complete_batch_streaming`] / [`EngineService::complete_batch`]
//! use the runtime's batch-slot path when the engine reports
//! `INFO batch_slots=K` (`K > 0`). Each batch request decodes with its own
//! incremental UTF-8 decoder, so concurrent slots do not share or corrupt the
//! single-turn decoder used by [`EngineService::complete`]. Batch requests and
//! solo `complete` calls are mutually exclusive through the runtime's mode
//! lock. The runtime's [`RuntimeEventStream`] now yields typed
//! [`RuntimeEvent::Batch`] metadata frames (`PP`, `RESUME`, `STAT`, `BT`,
//! `BDONE`, `BADM`, telemetry). Tool-call payloads, reasoning-token splitting,
//! grammar control and logprob payloads have no engine protocol channel here;
//! use [`require_protocol_feature`] / [`EngineServiceError::Runtime`] with
//! [`RuntimeError::UnsupportedFeature`] as the explicit typed error.

use std::fmt;
use std::path::Path;
use std::sync::mpsc::{channel, sync_channel, Sender, SyncSender};
use std::sync::{Arc, Mutex as StdMutex};

use bitinf_control::tokenizer::Tokenizer;
use bitinf_engine::launch::{engine_launch_from_json, EngineLaunch};
use bitinf_engine::protocol::Ready;
use bitinf_engine::supervisor::{ExitInfo, SupervisorTimeouts};
use tokio::sync::mpsc as tokio_mpsc;
use tokio::sync::Mutex;

use crate::engine_bridge::{EngineEvent, EngineRequest};
use crate::engine_runtime::{
    Detokenizer, EngineRuntime, PromptTokenizer, RuntimeError, RuntimeEventStream,
};
use crate::server::EngineEventsProvider;

pub use crate::engine_runtime::{require_protocol_feature, CancellationToken, ProtocolFeature};

/// Typed failures from constructing, configuring or driving an
/// [`EngineService`] or its [`EngineWorker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineServiceError {
    /// The run config JSON could not be parsed or resolved into a launch.
    Config(String),
    /// The run-config file could not be read.
    Io { path: String, message: String },
    /// Loading, encoding or decoding through the tokenizer failed.
    Tokenizer(String),
    /// A token id outside the tokenizer's `u32` id space was supplied.
    InvalidTokenId(i64),
    /// The underlying runtime failed to start, run or stop.
    Runtime(RuntimeError),
    /// The worker thread could not be spawned or did not reply.
    Worker(String),
    /// The worker has stopped (or its channel was disconnected).
    WorkerClosed,
}

impl fmt::Display for EngineServiceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(message) => write!(f, "invalid engine run config: {message}"),
            Self::Io { path, message } => {
                write!(f, "cannot read engine run config {path}: {message}")
            }
            Self::Tokenizer(message) => write!(f, "tokenizer failed: {message}"),
            Self::InvalidTokenId(token_id) => {
                write!(
                    f,
                    "token id {token_id} is outside the tokenizer's u32 id range"
                )
            }
            Self::Runtime(error) => write!(f, "engine runtime failed: {error}"),
            Self::Worker(message) => write!(f, "engine worker failed: {message}"),
            Self::WorkerClosed => write!(f, "the engine worker is not running"),
        }
    }
}

impl std::error::Error for EngineServiceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Runtime(error) => Some(error),
            _ => None,
        }
    }
}

impl From<RuntimeError> for EngineServiceError {
    fn from(error: RuntimeError) -> Self {
        Self::Runtime(error)
    }
}

/// Prompt-text adapter for [`EngineRuntime`].
///
/// Encodes a complete rendered prompt into `i64` token ids for the engine
/// `GEN` line. By default it matches the reference server's chat-prompt path
/// and enables `parse_special`; switch it off for ordinary text that should
/// treat control-token literals as plain bytes.
#[derive(Debug, Clone)]
pub struct TokenizerPromptAdapter {
    tokenizer: Arc<Tokenizer>,
    parse_special: bool,
}

impl TokenizerPromptAdapter {
    /// Wrap a tokenizer with `parse_special = true`.
    pub fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            tokenizer,
            parse_special: true,
        }
    }

    /// Choose whether control-token literals are matched as special tokens.
    pub fn with_parse_special(mut self, parse_special: bool) -> Self {
        self.parse_special = parse_special;
        self
    }

    /// Whether control-token literals are matched as special tokens.
    pub fn parse_special(&self) -> bool {
        self.parse_special
    }

    /// The wrapped tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Tokenize one rendered prompt into engine token ids.
    pub fn encode(&self, prompt: &str) -> Result<Vec<i64>, EngineServiceError> {
        self.tokenizer
            .encode(prompt, self.parse_special)
            .map(|ids| ids.into_iter().map(i64::from).collect())
            .map_err(|error| EngineServiceError::Tokenizer(error.to_string()))
    }
}

impl PromptTokenizer for TokenizerPromptAdapter {
    fn tokenize(&self, prompt: &str) -> Result<Vec<i64>, String> {
        self.encode(prompt).map_err(|error| error.to_string())
    }
}

/// Whole-sequence detokenization plus factories for incremental decoding.
///
/// Whole decoding goes through [`Tokenizer::decode`]/[`Tokenizer::decode_strict`],
/// which concatenate each token's raw bytes before decoding UTF-8. Do not join
/// per-token strings instead: GPT-2 byte tokens are not individual characters.
#[derive(Debug, Clone)]
pub struct ByteLevelDetokenizer {
    tokenizer: Arc<Tokenizer>,
}

impl ByteLevelDetokenizer {
    /// Wrap a tokenizer for detokenization.
    pub fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self { tokenizer }
    }

    /// The wrapped tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Decode a complete id sequence with replacement characters for invalid
    /// UTF-8, matching [`Tokenizer::decode`] and the reference decoder.
    pub fn decode_whole(&self, token_ids: &[i64]) -> Result<String, EngineServiceError> {
        let ids = token_ids_to_u32(token_ids)?;
        self.tokenizer
            .decode(&ids)
            .map_err(|error| EngineServiceError::Tokenizer(error.to_string()))
    }

    /// Decode a complete id sequence and reject invalid UTF-8, matching
    /// [`Tokenizer::decode_strict`].
    pub fn decode_whole_strict(&self, token_ids: &[i64]) -> Result<String, EngineServiceError> {
        let ids = token_ids_to_u32(token_ids)?;
        self.tokenizer
            .decode_strict(&ids)
            .map_err(|error| EngineServiceError::Tokenizer(error.to_string()))
    }

    /// Start a fresh incremental decoder over the same tokenizer.
    pub fn incremental(&self) -> IncrementalDetokenizer {
        IncrementalDetokenizer::new(Arc::clone(&self.tokenizer))
    }
}

/// Stateful token-id-to-text decoder that tolerates UTF-8 scalars split across
/// tokens.
///
/// Each [`push`](Self::push) maps the token back to raw bytes (inverse GPT-2
/// alphabet or literal control/user-defined bytes) and returns only the text
/// that is now complete. An incomplete trailing UTF-8 sequence stays buffered
/// and can be completed by later pushes. [`flush`](Self::flush) resolves the
/// remaining bytes lossily, and [`reset`](Self::reset) drops them.
#[derive(Debug)]
pub struct IncrementalDetokenizer {
    tokenizer: Arc<Tokenizer>,
    pending: Vec<u8>,
}

impl IncrementalDetokenizer {
    /// Build an incremental decoder with no buffered bytes.
    pub fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            tokenizer,
            pending: Vec::new(),
        }
    }

    /// Decode one token id and return the newly completed text.
    ///
    /// Returns an empty string while the bytes so far are an incomplete UTF-8
    /// prefix. Invalid non-trailing bytes are replaced with `U+FFFD`.
    pub fn push(&mut self, token_id: i64) -> Result<String, EngineServiceError> {
        let id =
            u32::try_from(token_id).map_err(|_| EngineServiceError::InvalidTokenId(token_id))?;
        let bytes = self
            .tokenizer
            .token_bytes(id)
            .map_err(|error| EngineServiceError::Tokenizer(error.to_string()))?;
        self.pending.extend_from_slice(&bytes);
        Ok(self.take_available())
    }

    /// Decode several token ids in order and return the newly completed text.
    pub fn push_ids(&mut self, token_ids: &[i64]) -> Result<String, EngineServiceError> {
        let mut text = String::new();
        for &token_id in token_ids {
            text.push_str(&self.push(token_id)?);
        }
        Ok(text)
    }

    /// Resolve any buffered incomplete bytes lossily and clear the buffer.
    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let bytes = std::mem::take(&mut self.pending);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Discard buffered bytes, for example between requests.
    pub fn reset(&mut self) {
        self.pending.clear();
    }

    /// Number of raw bytes buffered for an incomplete UTF-8 sequence.
    pub fn pending_bytes(&self) -> usize {
        self.pending.len()
    }

    fn take_available(&mut self) -> String {
        let bytes = std::mem::take(&mut self.pending);
        let mut text = String::new();
        let mut index = 0;
        while index < bytes.len() {
            match std::str::from_utf8(&bytes[index..]) {
                Ok(rest) => {
                    text.push_str(rest);
                    index = bytes.len();
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    if valid > 0 {
                        let prefix = std::str::from_utf8(&bytes[index..index + valid])
                            .expect("valid_up_to marks a valid UTF-8 prefix");
                        text.push_str(prefix);
                        index += valid;
                    }
                    match error.error_len() {
                        Some(length) => {
                            text.push(char::REPLACEMENT_CHARACTER);
                            index += length;
                        }
                        None => break,
                    }
                }
            }
        }
        if index < bytes.len() {
            self.pending.extend_from_slice(&bytes[index..]);
        }
        text
    }
}

fn token_ids_to_u32(token_ids: &[i64]) -> Result<Vec<u32>, EngineServiceError> {
    token_ids
        .iter()
        .map(|&token_id| {
            u32::try_from(token_id).map_err(|_| EngineServiceError::InvalidTokenId(token_id))
        })
        .collect()
}

/// Per-id [`Detokenizer`] backed by a shared [`IncrementalDetokenizer`].
///
/// [`EngineService::complete`] resets it before every turn and flushes it
/// before returning, so the buffer never leaks across requests.
struct RuntimeDetokenizer {
    state: StdMutex<IncrementalDetokenizer>,
}

impl RuntimeDetokenizer {
    fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            state: StdMutex::new(IncrementalDetokenizer::new(tokenizer)),
        }
    }

    fn with_state<T>(&self, action: impl FnOnce(&mut IncrementalDetokenizer) -> T) -> T {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        action(&mut state)
    }

    fn reset(&self) {
        self.with_state(IncrementalDetokenizer::reset);
    }

    fn flush(&self) -> String {
        self.with_state(IncrementalDetokenizer::flush)
    }
}

impl Detokenizer for RuntimeDetokenizer {
    fn detokenize(&self, token_id: i64) -> Result<String, String> {
        self.with_state(|state| state.push(token_id))
            .map_err(|error| error.to_string())
    }
}

/// Per-request incremental decoder used by the concurrent batch-slot path.
struct TurnDetokenizer {
    state: Arc<StdMutex<IncrementalDetokenizer>>,
}

impl Detokenizer for TurnDetokenizer {
    fn detokenize(&self, token_id: i64) -> Result<String, String> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.push(token_id).map_err(|error| error.to_string())
    }
}

async fn lock_turn<'a>(
    turn: &'a Mutex<()>,
    cancel: Option<&CancellationToken>,
) -> Result<tokio::sync::MutexGuard<'a, ()>, EngineServiceError> {
    match cancel {
        None => Ok(turn.lock().await),
        Some(token) => {
            if token.is_cancelled() {
                return Err(EngineServiceError::Runtime(RuntimeError::Cancelled));
            }
            tokio::select! {
                biased;
                _ = token.cancelled() => Err(EngineServiceError::Runtime(RuntimeError::Cancelled)),
                guard = turn.lock() => Ok(guard),
            }
        }
    }
}

/// One engine process, its tokenizer and the async request path.
///
/// Construct with [`EngineService::from_json_str`],
/// [`EngineService::from_json_path`] or [`EngineService::from_parts`], call
/// [`EngineService::start`], run requests with [`EngineService::complete`]
/// and finish with [`EngineService::stop`]. A synchronous server should use
/// [`EngineService::spawn_worker`].
pub struct EngineService {
    runtime: Arc<EngineRuntime>,
    tokenizer: Arc<Tokenizer>,
    prompt: TokenizerPromptAdapter,
    detokenizer: ByteLevelDetokenizer,
    runtime_decoder: Arc<RuntimeDetokenizer>,
    turn: Mutex<()>,
}

impl EngineService {
    /// Build a service from an already-resolved launch and tokenizer.
    pub fn from_parts(launch: EngineLaunch, tokenizer: Tokenizer) -> Self {
        Self::from_parts_with_timeouts(launch, tokenizer, SupervisorTimeouts::default())
    }

    /// Build a service with explicit supervisor timeouts.
    pub fn from_parts_with_timeouts(
        launch: EngineLaunch,
        tokenizer: Tokenizer,
        timeouts: SupervisorTimeouts,
    ) -> Self {
        let tokenizer = Arc::new(tokenizer);
        let prompt = TokenizerPromptAdapter::new(Arc::clone(&tokenizer));
        let detokenizer = ByteLevelDetokenizer::new(Arc::clone(&tokenizer));
        let runtime_decoder = Arc::new(RuntimeDetokenizer::new(Arc::clone(&tokenizer)));
        let runtime = EngineRuntime::with_timeouts(launch, timeouts)
            .with_tokenizer(prompt.clone())
            .with_detokenizer(Arc::clone(&runtime_decoder));
        Self {
            runtime: Arc::new(runtime),
            tokenizer,
            prompt,
            detokenizer,
            runtime_decoder,
            turn: Mutex::new(()),
        }
    }

    /// Resolve run-config JSON text and load the tokenizer directory.
    ///
    /// `config_dir` is the directory that held the run-config file, when
    /// known; it resolves relative engine/tokenizer paths exactly as
    /// [`engine_launch_from_json`] does. `tokenizer_dir` is the tokenizer
    /// directory this service actually loads and uses (the launch's tokenizer
    /// path is retained only on the launch).
    pub fn from_json_str(
        config_json: &str,
        config_dir: Option<&Path>,
        tokenizer_dir: impl AsRef<Path>,
    ) -> Result<Self, EngineServiceError> {
        let launch = engine_launch_from_json(config_json, config_dir)
            .map_err(|error| EngineServiceError::Config(error.to_string()))?;
        let tokenizer = Tokenizer::from_dir(tokenizer_dir)
            .map_err(|error| EngineServiceError::Tokenizer(error.to_string()))?;
        Ok(Self::from_parts(launch, tokenizer))
    }

    /// Read a run-config file and load the tokenizer directory.
    ///
    /// Relative paths inside the config are resolved against the config
    /// file's parent directory.
    pub fn from_json_path(
        config_path: impl AsRef<Path>,
        tokenizer_dir: impl AsRef<Path>,
    ) -> Result<Self, EngineServiceError> {
        let config_path = config_path.as_ref();
        let config_json =
            std::fs::read_to_string(config_path).map_err(|error| EngineServiceError::Io {
                path: config_path.display().to_string(),
                message: error.to_string(),
            })?;
        let config_dir = config_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        Self::from_json_str(&config_json, config_dir, tokenizer_dir)
    }

    /// The wrapped tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// The prompt text adapter installed on the runtime.
    pub fn prompt_tokenizer(&self) -> &TokenizerPromptAdapter {
        &self.prompt
    }

    /// The whole/incremental detokenizer adapter.
    pub fn detokenizer(&self) -> &ByteLevelDetokenizer {
        &self.detokenizer
    }

    /// Tokenize one rendered prompt into engine token ids.
    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<i64>, EngineServiceError> {
        self.prompt.encode(prompt)
    }

    /// Decode a complete token id sequence to text (`Tokenizer::decode`).
    pub fn detokenize(&self, token_ids: &[i64]) -> Result<String, EngineServiceError> {
        self.detokenizer.decode_whole(token_ids)
    }

    /// Start a fresh incremental decoder over this service's tokenizer.
    pub fn incremental_detokenizer(&self) -> IncrementalDetokenizer {
        self.detokenizer.incremental()
    }

    /// Subscribe to the runtime's typed protocol events (INFO, READY, tokens,
    /// DONE, diagnostics).
    pub fn subscribe(&self) -> RuntimeEventStream {
        self.runtime.subscribe()
    }

    /// Start the configured engine and wait for `READY`.
    pub async fn start(&self) -> Result<Ready, EngineServiceError> {
        self.runtime.start().await.map_err(EngineServiceError::from)
    }

    /// Stop the engine and return its exit facts.
    pub async fn stop(&self) -> Result<ExitInfo, EngineServiceError> {
        let result = self.runtime.stop().await.map_err(EngineServiceError::from);
        self.runtime_decoder.reset();
        result
    }

    /// Whether a supervised child is currently running.
    pub async fn is_running(&self) -> bool {
        self.runtime.is_running().await
    }

    /// The runtime's current `READY` record, if started.
    pub async fn ready(&self) -> Option<Ready> {
        self.runtime.ready().await
    }

    /// Run one [`EngineRequest`] and collect its bridge events.
    ///
    /// Serialized with other `complete` calls. The runtime tokenizes
    /// `request.prompt`, sends `GEN` with `max_new_tokens` (and a positive
    /// finite `temperature` when set) and maps each token id through the shared
    /// incremental decoder. Incomplete UTF-8 bytes left at `DONE` are flushed
    /// into a final [`EngineEvent::Token`] before the terminal `Done`/`Error`
    /// event. Transport, tokenizer and lifecycle failures are `Err`; an engine
    /// `ERR <reason>` is the runtime's normal [`EngineEvent::Error`] event.
    pub async fn complete(
        &self,
        request: &EngineRequest,
    ) -> Result<Vec<EngineEvent>, EngineServiceError> {
        self.complete_cancellable(request, None).await
    }

    /// Run one [`EngineRequest`] under an optional [`CancellationToken`] and
    /// collect its bridge events.
    ///
    /// A token cancelled while this call waits in the service's turn queue
    /// returns [`RuntimeError::Cancelled`] without sending `GEN`. A token
    /// cancelled while the turn runs stops the engine (when `READY` allows
    /// `STOP`), drains the interrupted turn, discards buffered partial UTF-8
    /// bytes, and returns [`RuntimeError::Cancelled`]. Events collected before
    /// cancellation are dropped with the error; use
    /// [`EngineService::complete_streaming`] to observe them.
    pub async fn complete_cancellable(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<EngineEvent>, EngineServiceError> {
        let mut events = Vec::new();
        self.complete_streaming(request, cancel, |event| events.push(event))
            .await?;
        Ok(events)
    }

    /// Run one [`EngineRequest`], invoking `on_event` for each
    /// [`EngineEvent`] as the engine token arrives.
    ///
    /// Calls are serialized by the service's turn lock, which can be
    /// cancelled while waiting. Tokens are decoded with the shared incremental
    /// byte-level decoder; an incomplete UTF-8 tail at a normal `Done`/`Error`
    /// is emitted as one final [`EngineEvent::Token`] before the terminal
    /// event. `on_event` is synchronous and is not called after a
    /// cancellation, transport error or tokenizer failure.
    pub async fn complete_streaming<F>(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
        mut on_event: F,
    ) -> Result<(), EngineServiceError>
    where
        F: FnMut(EngineEvent),
    {
        let _turn = lock_turn(&self.turn, cancel).await?;
        self.runtime_decoder.reset();
        let result = self
            .runtime
            .run_streaming(request, cancel, |event| match event {
                EngineEvent::Done { .. } | EngineEvent::Error { .. } => {
                    let tail = self.runtime_decoder.flush();
                    if !tail.is_empty() {
                        on_event(EngineEvent::Token { text: tail });
                    }
                    on_event(event);
                }
                other => on_event(other),
            })
            .await;
        if result.is_err() {
            self.runtime_decoder.reset();
        }
        result.map_err(EngineServiceError::from)
    }

    /// Start a streaming completion and return a Tokio mpsc receiver of
    /// [`EngineEvent`] values.
    ///
    /// The task runs on the caller's Tokio runtime. Events are sent as they
    /// arrive; a terminal failure (cancellation, transport, tokenizer) is sent
    /// as one final `Err` item and the receiver then closes. Dropping the
    /// receiver is harmless: the engine turn still runs to completion and the
    /// serialization queue stays in step.
    pub fn complete_stream(
        self: &Arc<Self>,
        request: EngineRequest,
        cancel: Option<CancellationToken>,
    ) -> tokio_mpsc::UnboundedReceiver<Result<EngineEvent, EngineServiceError>> {
        let (sender, receiver) = tokio_mpsc::unbounded_channel();
        let service = Arc::clone(self);
        tokio::spawn(async move {
            let result = service
                .complete_streaming(&request, cancel.as_ref(), |event| {
                    let _ = sender.send(Ok(event));
                })
                .await;
            if let Err(error) = result {
                let _ = sender.send(Err(error));
            }
        });
        receiver
    }

    /// Run one batch-slot request, emitting each [`EngineEvent`] as it arrives.
    ///
    /// Requires the engine's `INFO batch_slots=K` with `K > 0`; otherwise the
    /// runtime returns [`RuntimeError::BatchUnavailable`]. Up to `K` batch
    /// requests from concurrent callers decode together; the runtime's
    /// `BatchRouter` admits them one control-line `BGEN` at a time and routes
    /// `BT`/`BDONE`/`BADM` to the owning request. Each call owns a fresh
    /// [`IncrementalDetokenizer`], so concurrent batch calls never share the
    /// single-turn decoder used by [`EngineService::complete`]. An incomplete
    /// UTF-8 tail at a normal `Done`/`Error` is flushed into a final
    /// [`EngineEvent::Token`] before the terminal event. Cancellation behaves
    /// like [`EngineService::complete_streaming`] and also removes a queued
    /// batch request or sends `BSTOP <slot>` for an admitted one.
    ///
    /// Batch calls take the runtime's shared mode lock; solo `complete` calls
    /// take its exclusive mode lock, so the two protocols never interleave.
    pub async fn complete_batch_streaming<F>(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
        mut on_event: F,
    ) -> Result<(), EngineServiceError>
    where
        F: FnMut(EngineEvent),
    {
        let state = Arc::new(StdMutex::new(IncrementalDetokenizer::new(Arc::clone(
            &self.tokenizer,
        ))));
        let detokenizer = TurnDetokenizer {
            state: Arc::clone(&state),
        };
        let result = self
            .runtime
            .run_batch_streaming_with(request, cancel, &detokenizer, |event| match event {
                EngineEvent::Done { .. } | EngineEvent::Error { .. } => {
                    let tail = {
                        let mut decoder = state
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        decoder.flush()
                    };
                    if !tail.is_empty() {
                        on_event(EngineEvent::Token { text: tail });
                    }
                    on_event(event);
                }
                other => on_event(other),
            })
            .await;
        result.map_err(EngineServiceError::from)
    }

    /// Collect one batch-slot request's bridge events.
    pub async fn complete_batch(
        &self,
        request: &EngineRequest,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<EngineEvent>, EngineServiceError> {
        let mut events = Vec::new();
        self.complete_batch_streaming(request, cancel, |event| events.push(event))
            .await?;
        Ok(events)
    }

    /// Move this service to a dedicated background thread and start its
    /// engine. The returned worker exposes a synchronous `complete` and
    /// `AppState`-compatible event provider.
    pub fn spawn_worker(self) -> Result<EngineWorker, EngineServiceError> {
        EngineWorker::spawn(self)
    }
}

enum WorkerJob {
    Complete {
        request: EngineRequest,
        cancel: Option<CancellationToken>,
        reply: SyncSender<Result<Vec<EngineEvent>, EngineServiceError>>,
    },
    CompleteStreaming {
        request: EngineRequest,
        cancel: Option<CancellationToken>,
        events: Sender<EngineEvent>,
        reply: SyncSender<Result<(), EngineServiceError>>,
    },
    Shutdown {
        reply: SyncSender<Result<(), EngineServiceError>>,
    },
}

/// Synchronous bridge to an [`EngineService`] running on its own thread.
///
/// The thread owns a current-thread Tokio runtime, starts the engine before
/// [`EngineWorker::spawn`] returns, and runs every submitted job as a task on
/// that runtime. Any number of threads may call [`EngineWorker::complete`],
/// [`EngineWorker::complete_cancellable`] or
/// [`EngineWorker::complete_streaming`] at once; the service serializes the
/// engine turns. Keep the worker alive for as long as a provider returned by
/// [`EngineWorker::engine_events_provider`] is in use; dropping the worker
/// stops the engine. [`EngineWorker::into_engine_events_provider`] avoids that
/// lifetime split by keeping the worker inside the provider.
pub struct EngineWorker {
    jobs: tokio_mpsc::UnboundedSender<WorkerJob>,
    join: StdMutex<Option<std::thread::JoinHandle<()>>>,
}

impl EngineWorker {
    /// Start the service's engine on a new worker thread and wait for startup.
    pub fn spawn(service: EngineService) -> Result<Self, EngineServiceError> {
        let (jobs, receiver) = tokio_mpsc::unbounded_channel();
        let (started, startup) = sync_channel(1);
        let join = std::thread::Builder::new()
            .name("bitinf-engine-worker".to_string())
            .spawn(move || worker_main(service, receiver, started))
            .map_err(|error| {
                EngineServiceError::Worker(format!(
                    "could not spawn the engine worker thread: {error}"
                ))
            })?;
        match startup.recv() {
            Ok(Ok(())) => Ok(Self {
                jobs,
                join: StdMutex::new(Some(join)),
            }),
            Ok(Err(error)) => {
                let _ = join.join();
                Err(error)
            }
            Err(_) => {
                let _ = join.join();
                Err(EngineServiceError::Worker(
                    "the engine worker exited before reporting startup".to_string(),
                ))
            }
        }
    }

    /// Run one request synchronously through the worker's Tokio runtime.
    pub fn complete(
        &self,
        request: &EngineRequest,
    ) -> Result<Vec<EngineEvent>, EngineServiceError> {
        complete_job(&self.jobs, request, None)
    }

    /// Run one request with cancellation and collect its events.
    pub fn complete_cancellable(
        &self,
        request: &EngineRequest,
        cancel: Option<CancellationToken>,
    ) -> Result<Vec<EngineEvent>, EngineServiceError> {
        complete_job(&self.jobs, request, cancel)
    }

    /// Run one request synchronously and forward each event as it arrives.
    ///
    /// Events cross from the worker runtime through an unbounded standard mpsc
    /// channel and are passed to `on_event` in engine order. The call returns
    /// after the worker reports the turn's terminal result; on failure it
    /// returns that error after delivering any events already produced.
    pub fn complete_streaming<F>(
        &self,
        request: &EngineRequest,
        cancel: Option<CancellationToken>,
        mut on_event: F,
    ) -> Result<(), EngineServiceError>
    where
        F: FnMut(EngineEvent),
    {
        let (events_sender, events_receiver) = channel();
        let (reply, response) = sync_channel(1);
        self.jobs
            .send(WorkerJob::CompleteStreaming {
                request: request.clone(),
                cancel,
                events: events_sender,
                reply,
            })
            .map_err(|_| EngineServiceError::WorkerClosed)?;
        for event in events_receiver {
            on_event(event);
        }
        response
            .recv()
            .unwrap_or(Err(EngineServiceError::WorkerClosed))
    }

    /// Build an `AppState::with_engine_events`-compatible closure that sends
    /// requests to this worker. Transport/worker failures become one
    /// [`EngineEvent::Error`].
    pub fn engine_events_provider(&self) -> EngineEventsProvider {
        provider_from_sender(self.jobs.clone())
    }

    /// Consume the worker into a self-contained event provider. The closure
    /// owns the worker; dropping the last provider clone stops the engine.
    pub fn into_engine_events_provider(self) -> EngineEventsProvider {
        let worker = Arc::new(self);
        Arc::new(
            move |request: &EngineRequest| match worker.complete(request) {
                Ok(events) => events,
                Err(error) => vec![EngineEvent::Error {
                    message: format!("engine service worker failed: {error}"),
                    code: None,
                }],
            },
        )
    }

    /// Stop the engine, end in-flight turns, join the worker thread and return
    /// the stop result.
    ///
    /// The engine stops first; in-flight turns finish with the runtime's
    /// stream-closed error and queued jobs are dropped as
    /// [`EngineServiceError::WorkerClosed`]. New requests submitted from this
    /// point on fail with [`EngineServiceError::WorkerClosed`].
    pub fn shutdown(&self) -> Result<(), EngineServiceError> {
        let (reply, response) = sync_channel(1);
        let result = match self.jobs.send(WorkerJob::Shutdown { reply }) {
            Ok(()) => response
                .recv()
                .unwrap_or(Err(EngineServiceError::WorkerClosed)),
            Err(_) => Err(EngineServiceError::WorkerClosed),
        };
        if self.join_worker() && result.is_ok() {
            return Err(EngineServiceError::Worker(
                "the engine worker thread panicked".to_string(),
            ));
        }
        result
    }

    fn join_worker(&self) -> bool {
        let handle = self
            .join
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        match handle {
            Some(handle) => handle.join().is_err(),
            None => false,
        }
    }
}

impl Drop for EngineWorker {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

fn complete_job(
    jobs: &tokio_mpsc::UnboundedSender<WorkerJob>,
    request: &EngineRequest,
    cancel: Option<CancellationToken>,
) -> Result<Vec<EngineEvent>, EngineServiceError> {
    let (reply, response) = sync_channel(1);
    jobs.send(WorkerJob::Complete {
        request: request.clone(),
        cancel,
        reply,
    })
    .map_err(|_| EngineServiceError::WorkerClosed)?;
    response
        .recv()
        .unwrap_or(Err(EngineServiceError::WorkerClosed))
}

fn provider_from_sender(jobs: tokio_mpsc::UnboundedSender<WorkerJob>) -> EngineEventsProvider {
    Arc::new(
        move |request: &EngineRequest| match complete_job(&jobs, request, None) {
            Ok(events) => events,
            Err(error) => vec![EngineEvent::Error {
                message: format!("engine service worker failed: {error}"),
                code: None,
            }],
        },
    )
}

fn worker_main(
    service: EngineService,
    mut jobs: tokio_mpsc::UnboundedReceiver<WorkerJob>,
    started: SyncSender<Result<(), EngineServiceError>>,
) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = started.send(Err(EngineServiceError::Worker(format!(
                "could not build the engine worker runtime: {error}"
            ))));
            return;
        }
    };
    let service = Arc::new(service);
    runtime.block_on(async move {
        if let Err(error) = service.start().await {
            let _ = started.send(Err(error));
            return;
        }
        if started.send(Ok(())).is_err() {
            let _ = service.stop().await;
            return;
        }
        let mut tasks: tokio::task::JoinSet<()> = tokio::task::JoinSet::new();
        loop {
            let job = tokio::select! {
                job = jobs.recv() => match job {
                    Some(job) => job,
                    None => break,
                },
                // Reap finished tasks while idle so results do not accumulate.
                Some(_) = tasks.join_next(), if !tasks.is_empty() => continue,
            };
            match job {
                WorkerJob::Complete {
                    request,
                    cancel,
                    reply,
                } => {
                    let service = Arc::clone(&service);
                    tasks.spawn(async move {
                        let result = service
                            .complete_cancellable(&request, cancel.as_ref())
                            .await;
                        let _ = reply.send(result);
                    });
                }
                WorkerJob::CompleteStreaming {
                    request,
                    cancel,
                    events,
                    reply,
                } => {
                    let service = Arc::clone(&service);
                    tasks.spawn(async move {
                        let result = {
                            let forward = |event| {
                                let _ = events.send(event);
                            };
                            service
                                .complete_streaming(&request, cancel.as_ref(), forward)
                                .await
                        };
                        // Close the event channel before the terminal reply so
                        // a caller draining events then waiting for the result
                        // cannot deadlock.
                        drop(events);
                        let _ = reply.send(result);
                    });
                }
                WorkerJob::Shutdown { reply } => {
                    // Stop accepting jobs, end in-flight turns by stopping the
                    // engine, drop queued jobs, then join every task.
                    jobs.close();
                    let result = service.stop().await.map(|_exit| ());
                    while let Ok(queued) = jobs.try_recv() {
                        drop(queued);
                    }
                    while tasks.join_next().await.is_some() {}
                    let _ = reply.send(result);
                    return;
                }
            }
        }
        // Every sender was dropped without an explicit shutdown.
        let _ = service.stop().await;
        while tasks.join_next().await.is_some() {}
    });
}

#[cfg(all(test, unix))]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::time::{Duration, Instant};

    use bitinf_engine::protocol::InfoValue;
    use bitinf_engine::supervisor::SupervisorError;

    use super::*;
    use crate::engine_runtime::RuntimeEvent;
    use crate::server::AppState;

    const FAKE_ENGINE: &str = r#"#!/usr/bin/env python3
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
        if "6" in ids:
            emit("ERR prompt rejected")
        elif "7" in ids:
            emit("T 4")
            emit("T 5")
            emit("DONE 2 6 1.0 2.0 stop")
        elif "8" in ids:
            emit("T 4")
            emit("DONE 1 1 1.0 2.0 stop")
        else:
            for token in ("0", "1", "2", "2", "3"):
                emit("T " + token)
            emit("DONE 5 5 1.0 2.0 stop")
    elif command == "PING":
        emit("INFO pong=1")
    elif command == "QUIT":
        break
"#;

    const CRASH_ENGINE: &str = r#"#!/usr/bin/env python3
import sys
sys.stderr.write("fake engine could not load fixture\n")
sys.stderr.flush()
sys.exit(3)
"#;

    const BATCH_ENGINE: &str = r#"#!/usr/bin/env python3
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
STEP = 0.05

def window():
    global parallel
    if len(active) >= 2:
        # The fake engine advances only once both slots decode together.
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
        tokens = [8] if "8" in ids else [0, 1, 2, 2, 3]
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

    const STREAMING_ENGINE: &str = r#"#!/usr/bin/env python3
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
        temperature = None
        for field in fields[1:-1]:
            if field.startswith("temperature="):
                temperature = field.split("=", 1)[1]
        if temperature is not None:
            emit("INFO temperature=" + temperature)
        ids = fields[-1].split(",") if fields[-1] else []
        cancel.clear()
        if "8" in ids:
            emit("T 8")
            emit("DONE 1 1 1.0 2.0 stop")
        else:
            made = 0
            for token in ("0", "1", "2", "2", "3"):
                if cancel.is_set():
                    break
                emit("T " + token)
                made += 1
                time.sleep(0.05)
            finish = "cancel" if cancel.is_set() else "stop"
            emit("DONE %d 5 1.0 2.0 %s" % (made, finish))
"#;

    struct Fixture {
        dir: PathBuf,
        config_path: PathBuf,
        tokenizer_dir: PathBuf,
        config_json: String,
    }

    impl Fixture {
        fn new(engine_source: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "bitinf-engine-service-{}-{}",
                std::process::id(),
                uuid::Uuid::new_v4().simple()
            ));
            fs::create_dir_all(&dir).expect("create fixture dir");

            let engine_path = dir.join("fake_engine.py");
            fs::write(&engine_path, engine_source).expect("write fake engine");
            let mut permissions = fs::metadata(&engine_path)
                .expect("fake engine metadata")
                .permissions();
            permissions.set_mode(0o755);
            fs::set_permissions(&engine_path, permissions).expect("make fake engine executable");

            let tokenizer_dir = dir.join("tokenizer");
            fs::create_dir_all(&tokenizer_dir).expect("create tokenizer dir");
            // One GPT-2 byte token per character plus two tokens that split
            // the UTF-8 encoding of "é" (0xC3 0xA9).
            let vocab = serde_json::json!({
                "h": 0,
                "e": 1,
                "l": 2,
                "o": 3,
                "Ã": 4,
                "©": 5,
                "!": 6,
                "?": 7,
                "x": 8
            });
            fs::write(
                tokenizer_dir.join("vocab.json"),
                serde_json::to_string(&vocab).expect("serialize vocab"),
            )
            .expect("write vocab");
            fs::write(tokenizer_dir.join("merges.txt"), "").expect("write merges");
            fs::write(
                tokenizer_dir.join("token_type.json"),
                serde_json::to_string(&vec![0_i64; 9]).expect("serialize token types"),
            )
            .expect("write token types");

            let config = serde_json::json!({
                "exe": engine_path.to_string_lossy(),
                "tokenizer": tokenizer_dir.to_string_lossy(),
                "args": []
            });
            let config_json = serde_json::to_string(&config).expect("serialize config");
            let config_path = dir.join("run.json");
            fs::write(&config_path, &config_json).expect("write config");

            Self {
                dir,
                config_path,
                tokenizer_dir,
                config_json,
            }
        }

        fn service_from_str(&self) -> EngineService {
            EngineService::from_json_str(&self.config_json, Some(&self.dir), &self.tokenizer_dir)
                .expect("service from JSON string")
        }

        fn service_from_path(&self) -> EngineService {
            EngineService::from_json_path(&self.config_path, &self.tokenizer_dir)
                .expect("service from JSON path")
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn hello_request() -> EngineRequest {
        EngineRequest {
            prompt: "hello".to_string(),
            max_new_tokens: Some(5),
            ..EngineRequest::default()
        }
    }

    fn done(prompt_tokens: u64, completion_tokens: u64) -> EngineEvent {
        EngineEvent::Done {
            finish: "stop".to_string(),
            prompt_tokens,
            completion_tokens,
            cached_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    fn x_request() -> EngineRequest {
        EngineRequest {
            prompt: "x".to_string(),
            max_new_tokens: Some(1),
            ..EngineRequest::default()
        }
    }

    fn hello_events() -> Vec<EngineEvent> {
        let mut events = Vec::new();
        for text in ["h", "e", "l", "l", "o"] {
            events.push(EngineEvent::Token {
                text: text.to_string(),
            });
        }
        events.push(done(5, 5));
        events
    }

    fn x_events() -> Vec<EngineEvent> {
        vec![
            EngineEvent::Token {
                text: "x".to_string(),
            },
            done(1, 1),
        ]
    }

    #[tokio::test]
    async fn starts_completes_and_stops_with_fake_engine() {
        let fixture = Fixture::new(FAKE_ENGINE);
        let service = fixture.service_from_str();
        assert_eq!(
            service.encode_prompt("hello").expect("encode"),
            vec![0, 1, 2, 2, 3]
        );
        assert_eq!(
            service.detokenize(&[0, 1, 2, 2, 3]).expect("decode"),
            "hello"
        );

        let ready = service.start().await.expect("fake engine starts");
        assert_eq!(ready.context, 4096);
        assert!(service.is_running().await);
        assert!(matches!(
            service.start().await,
            Err(EngineServiceError::Runtime(RuntimeError::AlreadyRunning))
        ));

        let events = service
            .complete(&hello_request())
            .await
            .expect("request completes");
        assert_eq!(
            events,
            vec![
                EngineEvent::Token {
                    text: "h".to_string()
                },
                EngineEvent::Token {
                    text: "e".to_string()
                },
                EngineEvent::Token {
                    text: "l".to_string()
                },
                EngineEvent::Token {
                    text: "l".to_string()
                },
                EngineEvent::Token {
                    text: "o".to_string()
                },
                done(5, 5),
            ]
        );

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
        assert!(!service.is_running().await);
        assert!(matches!(
            service.complete(&hello_request()).await,
            Err(EngineServiceError::Runtime(RuntimeError::NotRunning))
        ));
    }

    #[tokio::test]
    async fn byte_level_decode_keeps_partial_utf8_across_tokens() {
        let fixture = Fixture::new(FAKE_ENGINE);
        let service = fixture.service_from_str();
        assert_eq!(
            service.encode_prompt("hello?").expect("encode"),
            vec![0, 1, 2, 2, 3, 7]
        );
        assert_eq!(service.detokenize(&[4, 5]).expect("whole decode"), "é");
        assert_eq!(
            service
                .detokenizer()
                .decode_whole_strict(&[4, 5])
                .expect("strict decode"),
            "é"
        );

        let mut incremental = service.incremental_detokenizer();
        assert_eq!(incremental.push(4).expect("first byte"), "");
        assert_eq!(incremental.pending_bytes(), 1);
        assert_eq!(incremental.push(5).expect("second byte"), "é");
        assert_eq!(incremental.pending_bytes(), 0);
        assert_eq!(incremental.flush(), "");
        assert_eq!(incremental.push(4).expect("incomplete byte"), "");
        assert_eq!(incremental.flush(), "\u{fffd}");
        assert_eq!(incremental.pending_bytes(), 0);
        assert!(matches!(
            incremental.push(-1),
            Err(EngineServiceError::InvalidTokenId(-1))
        ));
        assert!(matches!(
            service.detokenize(&[99]),
            Err(EngineServiceError::Tokenizer(_))
        ));

        service.start().await.expect("fake engine starts");
        let events = service
            .complete(&EngineRequest {
                prompt: "hello?".to_string(),
                max_new_tokens: Some(2),
                ..EngineRequest::default()
            })
            .await
            .expect("request completes");
        assert_eq!(
            events,
            vec![
                EngineEvent::Token {
                    text: String::new()
                },
                EngineEvent::Token {
                    text: "é".to_string()
                },
                done(6, 2),
            ]
        );

        let events = service
            .complete(&EngineRequest {
                prompt: "x".to_string(),
                max_new_tokens: Some(1),
                ..EngineRequest::default()
            })
            .await
            .expect("request completes");
        assert_eq!(
            events,
            vec![
                EngineEvent::Token {
                    text: String::new()
                },
                EngineEvent::Token {
                    text: "\u{fffd}".to_string()
                },
                done(1, 1),
            ]
        );

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
    }

    #[tokio::test]
    async fn engine_err_becomes_error_event_and_lifecycle_errors_are_typed() {
        let fixture = Fixture::new(FAKE_ENGINE);
        let service = fixture.service_from_str();
        let request = EngineRequest {
            prompt: "o!".to_string(),
            max_new_tokens: Some(2),
            ..EngineRequest::default()
        };
        assert!(matches!(
            service.complete(&request).await,
            Err(EngineServiceError::Runtime(RuntimeError::NotRunning))
        ));

        service.start().await.expect("fake engine starts");
        let events = service.complete(&request).await.expect("ERR ends request");
        assert_eq!(
            events,
            vec![EngineEvent::Error {
                message: "prompt rejected".to_string(),
                code: None,
            }]
        );
        assert!(service.is_running().await);

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
        assert!(matches!(
            service.stop().await,
            Err(EngineServiceError::Runtime(RuntimeError::NotRunning))
        ));
    }

    #[tokio::test]
    async fn startup_failure_and_construction_errors_are_reported() {
        assert!(matches!(
            EngineService::from_json_str("{not json", None, "/nonexistent/tokenizer"),
            Err(EngineServiceError::Config(_))
        ));
        assert!(matches!(
            EngineService::from_json_str("{}", None, "/nonexistent/tokenizer"),
            Err(EngineServiceError::Config(_))
        ));
        assert!(matches!(
            EngineService::from_json_path("/nonexistent/run.json", "/nonexistent/tokenizer"),
            Err(EngineServiceError::Io { .. })
        ));

        let fixture = Fixture::new(CRASH_ENGINE);
        let missing_tokenizer = fixture.dir.join("missing-tokenizer");
        let error = match EngineService::from_json_str(
            &fixture.config_json,
            Some(&fixture.dir),
            &missing_tokenizer,
        ) {
            Ok(_) => panic!("missing tokenizer directory must be an error"),
            Err(error) => error,
        };
        assert!(matches!(error, EngineServiceError::Tokenizer(_)));

        let service = fixture.service_from_str();
        let error = service
            .start()
            .await
            .expect_err("engine exits before READY");
        assert!(matches!(
            error,
            EngineServiceError::Runtime(RuntimeError::Supervisor(
                SupervisorError::ExitedBeforeReady { .. }
                    | SupervisorError::ReadyStreamClosed { .. }
            ))
        ));
        let message = error.to_string();
        assert!(
            message.contains("exited before reporting READY")
                || message.contains("closed stdout before reporting READY"),
            "{message}"
        );
        assert!(
            message.contains("fake engine could not load fixture"),
            "{message}"
        );
        assert!(!service.is_running().await);
    }

    #[test]
    fn worker_bridge_attaches_to_app_state_and_stops() {
        let fixture = Fixture::new(FAKE_ENGINE);
        let service = fixture.service_from_path();
        let worker = service.spawn_worker().expect("worker starts engine");
        let provider = worker.engine_events_provider();
        let state = AppState::starting_now("test", "fake", "0.1")
            .with_engine_events(move |request| provider(request));
        let attached = state.engine_events.as_ref().expect("provider attached");

        let events = attached(&hello_request());
        assert_eq!(
            events,
            vec![
                EngineEvent::Token {
                    text: "h".to_string()
                },
                EngineEvent::Token {
                    text: "e".to_string()
                },
                EngineEvent::Token {
                    text: "l".to_string()
                },
                EngineEvent::Token {
                    text: "l".to_string()
                },
                EngineEvent::Token {
                    text: "o".to_string()
                },
                done(5, 5),
            ]
        );

        let error_events = attached(&EngineRequest {
            prompt: "o!".to_string(),
            max_new_tokens: Some(2),
            ..EngineRequest::default()
        });
        assert_eq!(
            error_events,
            vec![EngineEvent::Error {
                message: "prompt rejected".to_string(),
                code: None,
            }]
        );

        worker.shutdown().expect("worker stops");
        let after_stop = attached(&EngineRequest {
            prompt: "hello".to_string(),
            max_new_tokens: Some(1),
            ..EngineRequest::default()
        });
        assert!(
            matches!(
                after_stop.as_slice(),
                [EngineEvent::Error { message, .. }] if message.contains("not running")
            ),
            "unexpected events after shutdown: {after_stop:?}"
        );
    }

    #[tokio::test]
    async fn streaming_receiver_delivers_tokens_before_done() {
        let fixture = Fixture::new(STREAMING_ENGINE);
        let service = Arc::new(fixture.service_from_str());
        service.start().await.expect("fake engine starts");

        let mut receiver = service.complete_stream(hello_request(), None);
        let mut events = Vec::new();
        let mut first_token_at = None;
        let mut done_at = None;
        while let Some(item) = receiver.recv().await {
            let event = item.expect("stream item");
            match &event {
                EngineEvent::Token { .. } if first_token_at.is_none() => {
                    first_token_at = Some(Instant::now())
                }
                EngineEvent::Done { .. } => done_at = Some(Instant::now()),
                _ => {}
            }
            events.push(event);
        }
        assert_eq!(events, hello_events());
        let first_token_at = first_token_at.expect("at least one token");
        let done_at = done_at.expect("done event");
        assert!(
            done_at.duration_since(first_token_at) >= Duration::from_millis(100),
            "first token should be observed before the turn ends, not batched at DONE"
        );

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
    }

    #[tokio::test]
    async fn streaming_callback_forwards_events_and_temperature() {
        let fixture = Fixture::new(STREAMING_ENGINE);
        let service = Arc::new(fixture.service_from_str());
        service.start().await.expect("fake engine starts");
        let mut protocol_events = service.subscribe();

        let mut streamed = Vec::new();
        service
            .complete_streaming(
                &EngineRequest {
                    prompt: "x".to_string(),
                    max_new_tokens: Some(1),
                    temperature: Some(0.7),
                    ..EngineRequest::default()
                },
                None,
                |event| streamed.push(event),
            )
            .await
            .expect("streaming callback completes");
        assert_eq!(streamed, x_events());

        let mut saw_temperature = false;
        while let Ok(event) = protocol_events.try_recv() {
            if let RuntimeEvent::Info(info) = event {
                if info.get("temperature") == Some(&InfoValue::Text("0.7".to_string())) {
                    saw_temperature = true;
                }
            }
        }
        assert!(saw_temperature, "temperature=0.7 should reach the GEN line");

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
    }

    #[tokio::test]
    async fn concurrent_complete_calls_serialize_without_mixed_tokens() {
        let fixture = Fixture::new(STREAMING_ENGINE);
        let service = Arc::new(fixture.service_from_str());
        service.start().await.expect("fake engine starts");

        let started = Instant::now();
        let hello_req = hello_request();
        let x_req = x_request();
        let (hello, x) = tokio::join!(service.complete(&hello_req), service.complete(&x_req));
        let elapsed = started.elapsed();
        assert_eq!(hello.expect("hello completes"), hello_events());
        assert_eq!(x.expect("x completes"), x_events());
        assert!(
            elapsed >= Duration::from_millis(200),
            "two serialized turns take at least the slow turn: {elapsed:?}"
        );

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
    }

    #[tokio::test]
    async fn queued_request_can_be_cancelled_while_another_turn_runs() {
        let fixture = Fixture::new(STREAMING_ENGINE);
        let service = Arc::new(fixture.service_from_str());
        service.start().await.expect("fake engine starts");

        let token = CancellationToken::new();
        let canceller = token.clone();
        let hello_req = hello_request();
        let x_req = x_request();
        let (running, queued, ()) = tokio::join!(
            service.complete(&hello_req),
            service.complete_cancellable(&x_req, Some(&token)),
            async move {
                tokio::time::sleep(Duration::from_millis(60)).await;
                canceller.cancel();
            }
        );
        assert_eq!(running.expect("running turn completes"), hello_events());
        assert_eq!(
            queued,
            Err(EngineServiceError::Runtime(RuntimeError::Cancelled))
        );

        // The cancelled queued turn sent no GEN and left the queue usable.
        assert_eq!(
            service.complete(&x_request()).await.expect("x completes"),
            x_events()
        );

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
    }

    #[tokio::test]
    async fn running_stream_can_be_cancelled_and_engine_stays_in_step() {
        let fixture = Fixture::new(STREAMING_ENGINE);
        let service = Arc::new(fixture.service_from_str());
        service.start().await.expect("fake engine starts");

        let token = CancellationToken::new();
        let mut receiver = service.complete_stream(hello_request(), Some(token.clone()));
        let first = receiver
            .recv()
            .await
            .expect("first stream item")
            .expect("first token");
        assert!(matches!(first, EngineEvent::Token { .. }));
        token.cancel();

        let mut items = vec![Ok(first)];
        while let Some(item) = receiver.recv().await {
            items.push(item);
        }
        assert!(
            matches!(
                items.last(),
                Some(Err(EngineServiceError::Runtime(RuntimeError::Cancelled)))
            ),
            "stream should end with a cancellation error: {items:?}"
        );
        assert!(
            !items
                .iter()
                .any(|item| matches!(item, Ok(EngineEvent::Done { .. }))),
            "a cancelled turn has no synthetic Done: {items:?}"
        );

        // STOP plus the drain kept the engine in step for the next request.
        assert_eq!(
            service.complete(&x_request()).await.expect("x completes"),
            x_events()
        );

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
    }

    #[test]
    fn worker_bridge_handles_concurrent_requests_streaming_and_shutdown() {
        let fixture = Fixture::new(STREAMING_ENGINE);
        let worker = fixture
            .service_from_path()
            .spawn_worker()
            .expect("worker starts engine");

        let (hello, x) = std::thread::scope(|scope| {
            let hello = scope.spawn(|| worker.complete(&hello_request()));
            let x = scope.spawn(|| worker.complete(&x_request()));
            (
                hello.join().expect("hello thread"),
                x.join().expect("x thread"),
            )
        });
        assert_eq!(hello.expect("hello completes"), hello_events());
        assert_eq!(x.expect("x completes"), x_events());

        let mut streamed = Vec::new();
        let mut first_token_at = None;
        let mut done_at = None;
        worker
            .complete_streaming(&hello_request(), None, |event| {
                match &event {
                    EngineEvent::Token { .. } if first_token_at.is_none() => {
                        first_token_at = Some(Instant::now())
                    }
                    EngineEvent::Done { .. } => done_at = Some(Instant::now()),
                    _ => {}
                }
                streamed.push(event);
            })
            .expect("worker streams");
        assert_eq!(streamed, hello_events());
        assert!(
            done_at
                .expect("done event")
                .duration_since(first_token_at.expect("first token"))
                >= Duration::from_millis(100),
            "worker streaming should forward tokens before DONE"
        );

        // Cancelling a worker streaming request returns Cancelled and keeps
        // the worker usable for another request.
        let token = CancellationToken::new();
        let mut streamed_then_cancelled = Vec::new();
        worker
            .complete_streaming(&x_request(), Some(token.clone()), |event| {
                streamed_then_cancelled.push(event)
            })
            .expect("fast x request completes");
        assert_eq!(streamed_then_cancelled, x_events());
        token.cancel();

        worker.shutdown().expect("worker stops");
        assert!(matches!(
            worker.complete(&x_request()),
            Err(EngineServiceError::WorkerClosed)
        ));
    }

    #[test]
    fn worker_shutdown_ends_an_in_flight_turn() {
        let fixture = Fixture::new(STREAMING_ENGINE);
        let worker = Arc::new(
            fixture
                .service_from_path()
                .spawn_worker()
                .expect("worker starts engine"),
        );
        let running_worker = Arc::clone(&worker);
        let running = std::thread::spawn(move || {
            running_worker.complete_streaming(&hello_request(), None, |_| {})
        });
        std::thread::sleep(Duration::from_millis(60));
        worker.shutdown().expect("worker stops");
        let result = running.join().expect("streaming thread");
        // The engine may answer STOP with a DONE before exiting, or the
        // subscription may close first; both end the in-flight turn.
        assert!(
            matches!(result, Ok(()) | Err(EngineServiceError::Runtime(_))),
            "in-flight request should end with the engine stop: {result:?}"
        );
        assert!(matches!(
            worker.complete(&x_request()),
            Err(EngineServiceError::WorkerClosed)
        ));
    }

    #[tokio::test]
    async fn batch_streaming_decodes_concurrent_slots_with_per_request_decoders() {
        let fixture = Fixture::new(BATCH_ENGINE);
        let service = Arc::new(fixture.service_from_str());
        service.start().await.expect("fake batch engine starts");
        let request = hello_request();
        let mut streamed = Vec::new();
        let mut first_token_at = None;
        let mut done_at = None;
        let (stream_result, collected) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                service.complete_batch_streaming(&request, None, |event| {
                    match &event {
                        EngineEvent::Token { .. } if first_token_at.is_none() => {
                            first_token_at = Some(Instant::now())
                        }
                        EngineEvent::Done { .. } => done_at = Some(Instant::now()),
                        _ => {}
                    }
                    streamed.push(event);
                }),
                service.complete_batch(&request, None),
            )
        })
        .await
        .expect("two batch slots should admit and decode together");
        stream_result.expect("streamed batch request");
        assert_eq!(streamed, hello_events());
        assert_eq!(collected.expect("collected batch request"), hello_events());
        let first_token_at = first_token_at.expect("first batch token");
        let done_at = done_at.expect("batch done event");
        assert!(
            done_at.duration_since(first_token_at) >= Duration::from_millis(100),
            "batch tokens should stream before the slot's BDONE"
        );

        let exit = service.stop().await.expect("engine stops");
        assert!(exit.success(), "unexpected exit: {}", exit.description);
    }

    #[tokio::test]
    async fn batch_requests_without_slots_return_a_typed_error() {
        let fixture = Fixture::new(FAKE_ENGINE);
        let service = fixture.service_from_str();
        service.start().await.expect("fake solo engine starts");
        let error = service
            .complete_batch(&x_request(), None)
            .await
            .expect_err("no batch_slots INFO means no batch path");
        assert_eq!(
            error,
            EngineServiceError::Runtime(RuntimeError::BatchUnavailable)
        );
        assert!(error.to_string().contains("batch_slots"));
        service.stop().await.expect("engine stops");
    }

    #[test]
    fn unsupported_protocol_features_convert_to_service_errors() {
        let error: EngineServiceError = require_protocol_feature(ProtocolFeature::ToolCalls)
            .expect_err("tool calls are not an engine protocol event")
            .into();
        assert!(matches!(
            error,
            EngineServiceError::Runtime(RuntimeError::UnsupportedFeature(
                ProtocolFeature::ToolCalls
            ))
        ));
    }
}
