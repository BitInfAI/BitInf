//! HTTP-facing request/session integration helpers.
//!
//! This module is the seam between an HTTP handler (axum or otherwise) and
//! [`SessionAccounting`]. A handler describes a request with plain
//! [`HttpRequestStart`] values, feeds engine/OpenAI usage and timing values in
//! as `serde_json::Value` (or as [`Usage`] / [`RequestTimings`] structs), and
//! finishes the request with a [`RequestFinish`]. No HTTP framework type is
//! referenced here; the only shared state is behind mutexes, so one
//! [`HttpSession`] can be cloned/shared across handlers and worker threads.
//!
//! [`SessionAccounting`] owns totals, active requests and bounded history.
//! `HttpSession` adds the per-request model name, the latest OpenAI usage view
//! (including reasoning tokens, which the accounting counters do not carry) and
//! the latest reported timings, then hands the counters to accounting on
//! finish. A small bounded map of finished usage rows lets the handler render
//! the final OpenAI `usage` object after the request left the active set.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::api::Usage;
use crate::session::{
    ActiveRequest, RequestCompletion, RequestCounters, RequestFinish, RequestRecord, RequestState,
    RequestTimings, SessionAccounting, SessionError, SessionSnapshot, DEFAULT_HISTORY_LIMIT,
};

/// Everything a handler knows when a request enters the session, before the
/// engine has produced any tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpRequestStart {
    pub request_id: String,
    pub model: String,
    pub prompt_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
}

impl HttpRequestStart {
    pub fn new(
        request_id: impl Into<String>,
        model: impl Into<String>,
        prompt_tokens: u64,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            model: model.into(),
            prompt_tokens,
            max_tokens: None,
        }
    }

    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u64) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
}

/// Usage reported by the engine's `last`/provider dict.
///
/// Every field is optional because engines report partial rows: absent fields
/// leave the previously recorded value untouched. Names follow reference's engine
/// rows (`generated`, `reused`, `prompt_read`, `drafts_*`) with OpenAI names
/// accepted as fallbacks (`completion_tokens`, `prompt_tokens_details`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HttpProviderUsage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub reused: Option<u64>,
    pub reasoning_tokens: u64,
    pub prompt_read: Option<u64>,
    pub drafts_offered: Option<u64>,
    pub drafts_accepted: Option<u64>,
}

impl HttpProviderUsage {
    /// Merge these provider values onto the counters recorded so far.
    pub fn overlay(&self, counters: &mut RequestCounters) {
        if let Some(prompt_tokens) = self.prompt_tokens {
            counters.prompt_tokens = prompt_tokens;
        }
        if let Some(output_tokens) = self.completion_tokens {
            counters.output_tokens = output_tokens;
        }
        if let Some(reused) = self.reused {
            counters.reused = reused;
        }
        if let Some(prompt_read) = self.prompt_read {
            counters.prompt_read = Some(prompt_read);
        }
        if let Some(drafts_offered) = self.drafts_offered {
            counters.drafts_offered = drafts_offered;
        }
        if let Some(drafts_accepted) = self.drafts_accepted {
            counters.drafts_accepted = drafts_accepted;
        }
    }

    /// OpenAI usage view of these provider values over `prompt_tokens` from the
    /// request start. Cache details are present when reuse was reported.
    #[must_use]
    pub fn usage(&self, prompt_tokens: u64) -> Usage {
        let prompt = self.prompt_tokens.unwrap_or(prompt_tokens);
        let completion = self.completion_tokens.unwrap_or(0);
        match self.reused {
            Some(reused) => Usage::with_details(prompt, completion, reused, self.reasoning_tokens),
            None => Usage::new(prompt, completion),
        }
    }
}

/// Failure from an HTTP-session operation.
#[derive(Debug, Clone, PartialEq)]
pub enum HttpSessionError {
    /// Underlying accounting failure (duplicate/unknown request, bad timing).
    Session(SessionError),
    /// The request is not in the session's active or retained sets.
    UnknownRequest(String),
    /// A usage/timing JSON field had the wrong type, sign or emptiness.
    InvalidValue { field: String, message: String },
}

impl fmt::Display for HttpSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Session(error) => write!(f, "{error}"),
            Self::UnknownRequest(id) => write!(f, "request {id:?} is not tracked by this session"),
            Self::InvalidValue { field, message } => write!(f, "invalid {field}: {message}"),
        }
    }
}

impl std::error::Error for HttpSessionError {}

impl From<SessionError> for HttpSessionError {
    fn from(error: SessionError) -> Self {
        Self::Session(error)
    }
}

fn invalid(field: impl Into<String>, message: impl Into<String>) -> HttpSessionError {
    HttpSessionError::InvalidValue {
        field: field.into(),
        message: message.into(),
    }
}

/// Per-request values kept beside the accounting row.
#[derive(Debug, Clone)]
struct RequestMeta {
    model: String,
    usage: Usage,
    counters: RequestCounters,
    timings: RequestTimings,
}

impl RequestMeta {
    fn from_start(start: &HttpRequestStart) -> Self {
        Self {
            model: start.model.clone(),
            usage: Usage::new(start.prompt_tokens, 0),
            counters: RequestCounters {
                prompt_tokens: start.prompt_tokens,
                ..RequestCounters::default()
            },
            timings: RequestTimings::default(),
        }
    }

    /// Rebuild the OpenAI usage view after counters were changed directly, so
    /// provider rows that only carry token counts stay consistent.
    fn sync_usage_from_counters(&mut self) {
        let prompt = self.counters.prompt_tokens;
        let completion = self.counters.output_tokens;
        let cached = self.counters.reused;
        let reasoning = self
            .usage
            .completion_tokens_details
            .as_ref()
            .map_or(0, |details| details.reasoning_tokens);
        let has_details = self.counters.reused > 0
            || reasoning > 0
            || self.usage.prompt_tokens_details.is_some()
            || self.usage.completion_tokens_details.is_some();
        self.usage = if has_details {
            Usage::with_details(prompt, completion, cached, reasoning)
        } else {
            Usage::new(prompt, completion)
        };
    }
}

#[derive(Debug, Default)]
struct HttpState {
    active: HashMap<String, RequestMeta>,
    /// Finished usage rows, oldest first, bounded by the history limit.
    completed: VecDeque<(String, Usage)>,
}

/// Thread-safe HTTP session wrapper around [`SessionAccounting`].
///
/// All methods take `&self`; share the session with `Arc<HttpSession>`.
#[derive(Debug)]
pub struct HttpSession {
    accounting: SessionAccounting,
    history_limit: usize,
    state: Mutex<HttpState>,
}

impl HttpSession {
    /// Start a new session epoch at the current wall clock.
    pub fn new() -> Self {
        Self::with_started_at(now_unix())
    }

    /// Start a new session epoch at an explicit Unix timestamp.
    pub fn with_started_at(since: f64) -> Self {
        Self::with_started_at_and_history_limit(since, DEFAULT_HISTORY_LIMIT)
    }

    /// Start a new session epoch with an explicit history bound.
    pub fn with_started_at_and_history_limit(since: f64, history_limit: usize) -> Self {
        Self {
            accounting: SessionAccounting::with_started_at_and_history_limit(since, history_limit),
            history_limit,
            state: Mutex::new(HttpState::default()),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, HttpState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Begin a request in the `queued` state. A duplicate request id (active or
    /// retained) is rejected.
    pub fn begin_request(
        &self,
        start: &HttpRequestStart,
        queued_at: f64,
    ) -> Result<(), HttpSessionError> {
        let mut state = self.lock_state();
        if state
            .completed
            .iter()
            .any(|(id, _)| id == &start.request_id)
        {
            return Err(SessionError::DuplicateRequest(start.request_id.clone()).into());
        }
        if state.active.contains_key(&start.request_id) {
            return Err(SessionError::DuplicateRequest(start.request_id.clone()).into());
        }
        self.accounting
            .begin_request(start.request_id.clone(), start.prompt_tokens, queued_at)?;
        if let Some(max_tokens) = start.max_tokens {
            self.accounting
                .set_max_tokens(&start.request_id, max_tokens)?;
        }
        state
            .active
            .insert(start.request_id.clone(), RequestMeta::from_start(start));
        Ok(())
    }

    /// Mark a queued request as admitted by the service queue.
    pub fn mark_admitted(&self, id: &str, at: f64) -> Result<(), HttpSessionError> {
        self.require_meta(id)?;
        self.accounting.mark_admitted(id, at)?;
        Ok(())
    }

    /// Mark an admitted request as waiting for an engine slot.
    pub fn mark_waiting(&self, id: &str, at: f64) -> Result<(), HttpSessionError> {
        self.require_meta(id)?;
        self.accounting.mark_waiting(id, at)?;
        Ok(())
    }

    /// Mark a request as reading its prompt.
    pub fn mark_reading(&self, id: &str, at: f64) -> Result<(), HttpSessionError> {
        self.require_meta(id)?;
        self.accounting.mark_reading(id, at)?;
        Ok(())
    }

    /// Convenience transition for a handler that admits and starts a request
    /// at once: `admitted` then `reading` at the same timestamp.
    pub fn mark_active(&self, id: &str, at: f64) -> Result<(), HttpSessionError> {
        self.mark_admitted(id, at)?;
        self.mark_reading(id, at)
    }

    /// Record the output token limit.
    pub fn set_max_tokens(&self, id: &str, max_tokens: u64) -> Result<(), HttpSessionError> {
        self.require_meta(id)?;
        self.accounting.set_max_tokens(id, max_tokens)?;
        Ok(())
    }

    /// Update live prompt-read progress.
    pub fn record_prompt_progress(
        &self,
        id: &str,
        prompt_read: u64,
    ) -> Result<(), HttpSessionError> {
        self.require_meta(id)?;
        {
            let mut state = self.lock_state();
            let meta = state
                .active
                .get_mut(id)
                .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
            meta.counters.prompt_read = Some(prompt_read);
        }
        self.accounting.record_prompt_progress(id, prompt_read)?;
        Ok(())
    }

    /// Set the absolute output-token count, starting the decode clock on the
    /// first non-zero count.
    pub fn record_output(
        &self,
        id: &str,
        output_tokens: u64,
        at: f64,
    ) -> Result<(), HttpSessionError> {
        self.accounting.record_output(id, output_tokens, at)?;
        let mut state = self.lock_state();
        let meta = state
            .active
            .get_mut(id)
            .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
        meta.counters.output_tokens = output_tokens;
        meta.sync_usage_from_counters();
        Ok(())
    }

    /// Record a complete OpenAI usage object (struct form) and update live
    /// counters. `cached_tokens` becomes the reused prompt count.
    pub fn record_usage(&self, id: &str, usage: &Usage, at: f64) -> Result<(), HttpSessionError> {
        self.require_meta(id)?;
        let cached = usage
            .prompt_tokens_details
            .as_ref()
            .map_or(0, |details| details.cached_tokens);
        self.accounting
            .record_output(id, usage.completion_tokens, at)?;
        self.accounting.set_reused(id, cached)?;
        let mut state = self.lock_state();
        let meta = state
            .active
            .get_mut(id)
            .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
        meta.usage = usage.clone();
        meta.counters.prompt_tokens = usage.prompt_tokens;
        meta.counters.output_tokens = usage.completion_tokens;
        meta.counters.reused = cached;
        Ok(())
    }

    /// Parse an OpenAI `usage` JSON object and record it. `total_tokens` is
    /// recomputed from the parts; unknown fields are ignored.
    pub fn record_usage_json(
        &self,
        id: &str,
        value: &Value,
        at: f64,
    ) -> Result<Usage, HttpSessionError> {
        let usage = parse_openai_usage(value)?;
        self.record_usage(id, &usage, at)?;
        Ok(usage)
    }

    /// Record partial provider/engine usage values (reference `last` row names).
    pub fn record_provider_usage(
        &self,
        id: &str,
        provider: &HttpProviderUsage,
        at: f64,
    ) -> Result<(), HttpSessionError> {
        self.require_meta(id)?;
        if let Some(output_tokens) = provider.completion_tokens {
            self.accounting.record_output(id, output_tokens, at)?;
        }
        if let Some(reused) = provider.reused {
            self.accounting.set_reused(id, reused)?;
        }
        if let Some(prompt_read) = provider.prompt_read {
            self.accounting.record_prompt_progress(id, prompt_read)?;
        }
        let mut state = self.lock_state();
        let meta = state
            .active
            .get_mut(id)
            .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
        provider.overlay(&mut meta.counters);
        meta.sync_usage_from_counters();
        if provider.reasoning_tokens > 0 {
            meta.usage = Usage::with_details(
                meta.counters.prompt_tokens,
                meta.counters.output_tokens,
                meta.counters.reused,
                provider.reasoning_tokens,
            );
        }
        Ok(())
    }

    /// Parse provider usage JSON and record it.
    pub fn record_provider_usage_json(
        &self,
        id: &str,
        value: &Value,
        at: f64,
    ) -> Result<HttpProviderUsage, HttpSessionError> {
        let provider = parse_provider_usage(value)?;
        self.record_provider_usage(id, &provider, at)?;
        Ok(provider)
    }

    /// Record the engine/provider timing struct. Values are validated here so
    /// a bad clock is rejected before finish.
    pub fn record_timings(
        &self,
        id: &str,
        timings: &RequestTimings,
    ) -> Result<(), HttpSessionError> {
        validate_timings(timings)?;
        let mut state = self.lock_state();
        let meta = state
            .active
            .get_mut(id)
            .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
        meta.timings = *timings;
        Ok(())
    }

    /// Parse provider timing values (`prompt_ms`, `decode_ms`,
    /// `first_engine_token_s`, `duration_s`) and record them.
    pub fn record_timings_json(
        &self,
        id: &str,
        value: &Value,
    ) -> Result<RequestTimings, HttpSessionError> {
        let timings = parse_provider_timings(value)?;
        self.record_timings(id, &timings)?;
        Ok(timings)
    }

    /// Finish a request using the latest recorded usage and timings. The
    /// accounting totals include it unless it was explicitly rejected.
    pub fn finish_request(
        &self,
        id: &str,
        finish: RequestFinish,
        completed_at: f64,
    ) -> Result<RequestRecord, HttpSessionError> {
        let record = {
            let state = self.lock_state();
            let meta = state
                .active
                .get(id)
                .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
            let completion = RequestCompletion {
                finish,
                completed_at,
                counters: meta.counters,
                timings: meta.timings,
                admission_rejected: false,
            };
            self.accounting.finish_request(id, completion)?
        };
        self.retire_meta(id);
        Ok(record)
    }

    /// Finish with an explicit completion (for handlers that assemble counters
    /// themselves). The OpenAI usage row is rebuilt from the completion.
    pub fn finish_request_with(
        &self,
        id: &str,
        completion: RequestCompletion,
    ) -> Result<RequestRecord, HttpSessionError> {
        self.require_meta(id)?;
        let record = {
            let mut state = self.lock_state();
            let meta = state
                .active
                .get_mut(id)
                .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
            meta.counters = completion.counters;
            meta.timings = completion.timings;
            meta.sync_usage_from_counters();
            self.accounting.finish_request(id, completion)?
        };
        self.retire_meta(id);
        Ok(record)
    }

    /// Finish a request whose batch admission was refused before it read
    /// anything: retained in history, excluded from lifetime totals.
    pub fn reject_admission(
        &self,
        id: &str,
        finish: RequestFinish,
        completed_at: f64,
    ) -> Result<RequestRecord, HttpSessionError> {
        let record = {
            let state = self.lock_state();
            let meta = state
                .active
                .get(id)
                .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
            let completion = RequestCompletion {
                finish,
                completed_at,
                counters: meta.counters,
                timings: meta.timings,
                admission_rejected: true,
            };
            self.accounting.finish_request(id, completion)?
        };
        self.retire_meta(id);
        Ok(record)
    }

    /// Move the finished request's usage into the bounded completed set.
    fn retire_meta(&self, id: &str) {
        let mut state = self.lock_state();
        if let Some(meta) = state.active.remove(id) {
            if self.history_limit > 0 {
                state.completed.push_back((id.to_owned(), meta.usage));
                while state.completed.len() > self.history_limit {
                    state.completed.pop_front();
                }
            }
        }
    }

    /// Routing model recorded for an active request.
    #[must_use]
    pub fn request_model(&self, id: &str) -> Option<String> {
        self.lock_state()
            .active
            .get(id)
            .map(|meta| meta.model.clone())
    }

    /// Current accounting view of a single active request.
    #[must_use]
    pub fn active_request(&self, id: &str) -> Option<ActiveRequest> {
        self.snapshot()
            .active
            .into_iter()
            .find(|request| request.id == id)
    }

    /// Lifecycle state of an active request, or `None` once it finished.
    #[must_use]
    pub fn request_state(&self, id: &str) -> Option<RequestState> {
        self.active_request(id).map(|request| request.state)
    }

    /// Whether an active request is still waiting for admission.
    #[must_use]
    pub fn is_queued(&self, id: &str) -> bool {
        self.request_state(id)
            .is_some_and(|state| state.is_queued())
    }

    /// Consistent snapshot of totals, active requests, history and cache view.
    #[must_use]
    pub fn snapshot(&self) -> SessionSnapshot {
        self.accounting.snapshot()
    }

    /// OpenAI usage object for one request, active or retained. Returns
    /// `UnknownRequest` once the request left the retained set.
    pub fn openai_usage_json(&self, id: &str) -> Result<Value, HttpSessionError> {
        let state = self.lock_state();
        let usage = state
            .active
            .get(id)
            .map(|meta| &meta.usage)
            .or_else(|| {
                state
                    .completed
                    .iter()
                    .rev()
                    .find(|(completed_id, _)| completed_id == id)
                    .map(|(_, usage)| usage)
            })
            .ok_or_else(|| HttpSessionError::UnknownRequest(id.to_owned()))?;
        Ok(usage.to_value())
    }

    /// OpenAI usage object aggregated over the session epoch: prompt tokens,
    /// output tokens and cached (reused) prompt tokens.
    #[must_use]
    pub fn session_usage_json(&self) -> Value {
        let totals = self.accounting.snapshot().totals;
        Usage::with_details(totals.prompt_tokens, totals.output_tokens, totals.reused, 0).to_value()
    }

    /// Clear all accounting state and retained usage rows, resetting the epoch
    /// start to the current wall clock.
    pub fn reset(&self) {
        let mut state = self.lock_state();
        state.active.clear();
        state.completed.clear();
        self.accounting.reset();
    }

    /// Clear all state and set an explicit epoch start timestamp.
    pub fn reset_at(&self, since: f64) {
        let mut state = self.lock_state();
        state.active.clear();
        state.completed.clear();
        self.accounting.reset_at(since);
    }

    fn require_meta(&self, id: &str) -> Result<(), HttpSessionError> {
        if self.lock_state().active.contains_key(id) {
            Ok(())
        } else {
            Err(HttpSessionError::UnknownRequest(id.to_owned()))
        }
    }
}

impl Default for HttpSession {
    fn default() -> Self {
        Self::new()
    }
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn validate_time(value: f64, field: &str) -> Result<(), HttpSessionError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(invalid(field, "must be finite and non-negative"))
    }
}

fn validate_timings(timings: &RequestTimings) -> Result<(), HttpSessionError> {
    for (value, field) in [
        (timings.prompt_ms, "prompt_ms"),
        (timings.decode_ms, "decode_ms"),
        (timings.first_engine_token_s, "first_engine_token_s"),
        (timings.duration_s, "duration_s"),
    ] {
        if let Some(value) = value {
            validate_time(value, field)?;
        }
    }
    Ok(())
}

fn usage_object(value: &Value) -> Result<&Map<String, Value>, HttpSessionError> {
    value
        .as_object()
        .ok_or_else(|| invalid("usage", "expected a JSON object"))
}

fn optional_u64(object: &Map<String, Value>, field: &str) -> Result<Option<u64>, HttpSessionError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| invalid(field, "expected a non-negative integer")),
    }
}

fn required_u64(object: &Map<String, Value>, field: &str) -> Result<u64, HttpSessionError> {
    optional_u64(object, field)?.ok_or_else(|| invalid(field, "missing required integer"))
}

fn optional_f64(
    object: &Map<String, Value>,
    field: &str,
    aliases: &[&str],
) -> Result<Option<f64>, HttpSessionError> {
    let mut found = None;
    for name in std::iter::once(field).chain(aliases.iter().copied()) {
        if let Some(value) = object.get(name) {
            if value.is_null() {
                continue;
            }
            let number = value
                .as_f64()
                .ok_or_else(|| invalid(name, "expected a number"))?;
            validate_time(number, name)?;
            found = Some(number);
            break;
        }
    }
    Ok(found)
}

fn parse_details(
    object: &Map<String, Value>,
    field: &str,
    nested: &str,
) -> Result<Option<u64>, HttpSessionError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let details = value
                .as_object()
                .ok_or_else(|| invalid(field, "expected a JSON object"))?;
            optional_u64(details, nested)
        }
    }
}

/// Parse an OpenAI `usage` object into [`Usage`].
///
/// `prompt_tokens` and `completion_tokens` are required non-negative integers;
/// `total_tokens` is recomputed from them. Cached and reasoning details are
/// read from `prompt_tokens_details.cached_tokens` and
/// `completion_tokens_details.reasoning_tokens`.
pub fn parse_openai_usage(value: &Value) -> Result<Usage, HttpSessionError> {
    let object = usage_object(value)?;
    let prompt_tokens = required_u64(object, "prompt_tokens")?;
    let completion_tokens = required_u64(object, "completion_tokens")?;
    let cached = parse_details(object, "prompt_tokens_details", "cached_tokens")?;
    let reasoning = parse_details(object, "completion_tokens_details", "reasoning_tokens")?;
    if cached.is_some() || reasoning.is_some() {
        Ok(Usage::with_details(
            prompt_tokens,
            completion_tokens,
            cached.unwrap_or(0),
            reasoning.unwrap_or(0),
        ))
    } else {
        Ok(Usage::new(prompt_tokens, completion_tokens))
    }
}

/// Parse an engine/provider usage row into [`HttpProviderUsage`].
///
/// Accepted keys: `prompt_tokens`, `generated` / `completion_tokens`,
/// `reused` / `prompt_tokens_details.cached_tokens`, `prompt_read`,
/// `drafts_offered`, `drafts_accepted`, and
/// `completion_tokens_details.reasoning_tokens` / `reasoning_tokens`.
pub fn parse_provider_usage(value: &Value) -> Result<HttpProviderUsage, HttpSessionError> {
    let object = usage_object(value)?;
    let prompt_tokens = optional_u64(object, "prompt_tokens")?;
    let completion_tokens = match optional_u64(object, "generated")? {
        Some(generated) => Some(generated),
        None => optional_u64(object, "completion_tokens")?,
    };
    let reused = match optional_u64(object, "reused")? {
        Some(reused) => Some(reused),
        None => parse_details(object, "prompt_tokens_details", "cached_tokens")?,
    };
    let reasoning_tokens =
        match parse_details(object, "completion_tokens_details", "reasoning_tokens")? {
            Some(reasoning) => reasoning,
            None => optional_u64(object, "reasoning_tokens")?.unwrap_or(0),
        };
    Ok(HttpProviderUsage {
        prompt_tokens,
        completion_tokens,
        reused,
        reasoning_tokens,
        prompt_read: optional_u64(object, "prompt_read")?,
        drafts_offered: optional_u64(object, "drafts_offered")?,
        drafts_accepted: optional_u64(object, "drafts_accepted")?,
    })
}

/// Parse provider timing values. Keys: `prompt_ms`, `decode_ms`,
/// `first_engine_token_s` (alias `first_engine_token`), `duration_s` (alias
/// `duration`). Missing or null fields stay `None`.
pub fn parse_provider_timings(value: &Value) -> Result<RequestTimings, HttpSessionError> {
    let object = value
        .as_object()
        .ok_or_else(|| invalid("timings", "expected a JSON object"))?;
    let timings = RequestTimings {
        prompt_ms: optional_f64(object, "prompt_ms", &[])?,
        decode_ms: optional_f64(object, "decode_ms", &[])?,
        first_engine_token_s: optional_f64(
            object,
            "first_engine_token_s",
            &["first_engine_token"],
        )?,
        duration_s: optional_f64(object, "duration_s", &["duration"])?,
    };
    validate_timings(&timings)?;
    Ok(timings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::Arc;

    fn start(id: &str, prompt_tokens: u64) -> HttpRequestStart {
        HttpRequestStart::new(id, "served-model", prompt_tokens)
    }

    #[test]
    fn begin_mark_active_and_finish_update_totals() {
        let session = HttpSession::with_started_at_and_history_limit(1_700_000_000.0, 10);
        session
            .begin_request(&start("req-1", 100).with_max_tokens(64), 10.0)
            .unwrap();
        let queued = session.snapshot();
        assert_eq!((queued.queued, queued.running, queued.in_flight), (1, 0, 1));
        assert_eq!(queued.active[0].state, RequestState::Queued);
        assert_eq!(queued.active[0].max_tokens, Some(64));
        assert_eq!(
            session.request_model("req-1").as_deref(),
            Some("served-model")
        );

        session.mark_admitted("req-1", 11.0).unwrap();
        session.mark_reading("req-1", 12.0).unwrap();
        session.record_output("req-1", 5, 13.0).unwrap();
        let active = session.active_request("req-1").unwrap();
        assert_eq!(active.state, RequestState::Decoding);
        assert_eq!(active.output_tokens, 5);
        assert_eq!(active.admitted_at, Some(11.0));
        assert_eq!(active.started_at, Some(12.0));
        assert_eq!(active.first_token_at, Some(13.0));

        session
            .record_usage_json(
                "req-1",
                &json!({
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 40},
                    "completion_tokens_details": {"reasoning_tokens": 3}
                }),
                14.0,
            )
            .unwrap();
        session
            .record_timings_json("req-1", &json!({"prompt_ms": 25.0, "decode_ms": 250.0}))
            .unwrap();
        let record = session
            .finish_request("req-1", RequestFinish::Stop, 20.0)
            .unwrap();
        assert_eq!(record.counters.prompt_tokens, 100);
        assert_eq!(record.counters.output_tokens, 20);
        assert_eq!(record.counters.reused, 40);
        assert_eq!(record.first_token_at, Some(13.0));
        assert_eq!(record.timings.prompt_ms, Some(25.0));
        assert!(!record.admission_rejected);

        let snapshot = session.snapshot();
        assert_eq!(snapshot.totals.requests, 1);
        assert_eq!(snapshot.totals.prompt_tokens, 100);
        assert_eq!(snapshot.totals.output_tokens, 20);
        assert_eq!(snapshot.totals.reused, 40);
        assert_eq!(snapshot.totals.prompt_ms, 25.0);
        assert_eq!(snapshot.totals.decode_ms, 250.0);
        assert_eq!(snapshot.last_timings, Some(record.timings));
        assert_eq!(snapshot.in_flight, 0);
        assert_eq!(snapshot.activity_requests, 1);
        assert_eq!(snapshot.recent.len(), 1);
        assert_eq!(snapshot.recent[0].id, "req-1");
        assert_eq!(session.request_model("req-1"), None);
    }

    #[test]
    fn duplicate_and_unknown_requests_are_reported() {
        let session = HttpSession::with_started_at(1.0);
        session.begin_request(&start("dup", 3), 1.0).unwrap();
        let error = session.begin_request(&start("dup", 4), 2.0).unwrap_err();
        assert_eq!(
            error,
            HttpSessionError::Session(SessionError::DuplicateRequest("dup".into()))
        );
        assert_eq!(
            session.mark_admitted("missing", 2.0),
            Err(HttpSessionError::UnknownRequest("missing".into()))
        );
        assert_eq!(
            session.finish_request("missing", RequestFinish::Stop, 3.0),
            Err(HttpSessionError::UnknownRequest("missing".into()))
        );
        assert_eq!(
            session.record_usage_json(
                "missing",
                &json!({"prompt_tokens": 1, "completion_tokens": 1}),
                3.0
            ),
            Err(HttpSessionError::UnknownRequest("missing".into()))
        );
        session
            .finish_request("dup", RequestFinish::Stop, 4.0)
            .unwrap();
        let error = session.begin_request(&start("dup", 4), 5.0).unwrap_err();
        assert_eq!(
            error,
            HttpSessionError::Session(SessionError::DuplicateRequest("dup".into()))
        );
    }

    #[test]
    fn openai_usage_json_is_parsed_with_details_and_rejects_bad_values() {
        let usage = parse_openai_usage(&json!({
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 999,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
            "extra": true
        }))
        .unwrap();
        assert_eq!(usage.prompt_tokens, 12);
        assert_eq!(usage.completion_tokens, 8);
        assert_eq!(usage.total_tokens, 20);
        assert_eq!(usage.prompt_tokens_details.unwrap().cached_tokens, 4);
        assert_eq!(usage.completion_tokens_details.unwrap().reasoning_tokens, 2);

        let plain =
            parse_openai_usage(&json!({"prompt_tokens": 1, "completion_tokens": 0})).unwrap();
        assert_eq!(plain.total_tokens, 1);
        assert!(plain.prompt_tokens_details.is_none());

        assert!(matches!(
            parse_openai_usage(&json!({"prompt_tokens": 1})),
            Err(HttpSessionError::InvalidValue { .. })
        ));
        assert!(matches!(
            parse_openai_usage(&json!({"prompt_tokens": -1, "completion_tokens": 1})),
            Err(HttpSessionError::InvalidValue { .. })
        ));
        assert!(matches!(
            parse_openai_usage(&json!({"prompt_tokens": 1.5, "completion_tokens": 1})),
            Err(HttpSessionError::InvalidValue { .. })
        ));
        assert!(matches!(
            parse_openai_usage(
                &json!({"prompt_tokens": 1, "completion_tokens": 1, "prompt_tokens_details": 3})
            ),
            Err(HttpSessionError::InvalidValue { .. })
        ));
        assert!(matches!(
            parse_openai_usage(&json!([])),
            Err(HttpSessionError::InvalidValue { .. })
        ));
    }

    #[test]
    fn provider_usage_overlays_partial_rows() {
        let session = HttpSession::with_started_at_and_history_limit(1.0, 10);
        session.begin_request(&start("p", 50), 1.0).unwrap();
        let first = session
            .record_provider_usage_json(
                "p",
                &json!({
                    "generated": 7,
                    "reused": 20,
                    "prompt_read": 32,
                    "drafts_offered": 9,
                    "drafts_accepted": 4
                }),
                2.0,
            )
            .unwrap();
        assert_eq!(first.prompt_tokens, None);
        assert_eq!(first.completion_tokens, Some(7));
        let active = session.active_request("p").unwrap();
        assert_eq!(active.prompt_tokens, 50);
        assert_eq!(active.output_tokens, 7);
        assert_eq!(active.reused, Some(20));
        assert_eq!(active.prompt_read, Some(32));

        // Partial second row leaves untouched fields alone.
        session
            .record_provider_usage_json("p", &json!({"generated": 11}), 3.0)
            .unwrap();
        let active = session.active_request("p").unwrap();
        assert_eq!(active.output_tokens, 11);
        assert_eq!(active.reused, Some(20));
        assert_eq!(active.prompt_read, Some(32));

        let record = session
            .finish_request("p", RequestFinish::Length, 4.0)
            .unwrap();
        assert_eq!(record.counters.prompt_tokens, 50);
        assert_eq!(record.counters.output_tokens, 11);
        assert_eq!(record.counters.reused, 20);
        assert_eq!(record.counters.prompt_read, Some(32));
        assert_eq!(record.counters.drafts_offered, 9);
        assert_eq!(record.counters.drafts_accepted, 4);
        let totals = session.snapshot().totals;
        assert_eq!(totals.prompt_tokens, 50);
        assert_eq!(totals.output_tokens, 11);
        assert_eq!(totals.reused, 20);
        assert_eq!(totals.drafts_offered, 9);
        assert_eq!(totals.drafts_accepted, 4);
        assert_eq!(
            session.openai_usage_json("p").unwrap(),
            json!({
                "prompt_tokens": 50,
                "completion_tokens": 11,
                "total_tokens": 61,
                "prompt_tokens_details": {"cached_tokens": 20},
                "completion_tokens_details": {"reasoning_tokens": 0}
            })
        );
    }

    #[test]
    fn provider_usage_accepts_openai_names_and_full_usage_structs() {
        let parsed = parse_provider_usage(&json!({
            "prompt_tokens": 30,
            "completion_tokens": 6,
            "prompt_tokens_details": {"cached_tokens": 12},
            "completion_tokens_details": {"reasoning_tokens": 2},
            "drafts_offered": 5,
            "drafts_accepted": 3
        }))
        .unwrap();
        assert_eq!(parsed.completion_tokens, Some(6));
        assert_eq!(parsed.reused, Some(12));
        assert_eq!(parsed.reasoning_tokens, 2);
        let usage = parsed.usage(0);
        assert_eq!(usage.prompt_tokens, 30);
        assert_eq!(usage.completion_tokens, 6);
        assert_eq!(usage.prompt_tokens_details.unwrap().cached_tokens, 12);

        let session = HttpSession::with_started_at(1.0);
        session.begin_request(&start("u", 10), 1.0).unwrap();
        session
            .record_usage("u", &Usage::with_details(10, 5, 3, 2), 2.0)
            .unwrap();
        session
            .finish_request("u", RequestFinish::Stop, 3.0)
            .unwrap();
        assert_eq!(
            session.openai_usage_json("u").unwrap(),
            json!({
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2}
            })
        );
    }

    #[test]
    fn timings_json_parses_aliases_and_rejects_bad_clocks() {
        let timings = parse_provider_timings(&json!({
            "prompt_ms": 10.5,
            "decode_ms": 20,
            "first_engine_token": 0.125,
            "duration": 1.5,
            "ignored": "x"
        }))
        .unwrap();
        assert_eq!(timings.prompt_ms, Some(10.5));
        assert_eq!(timings.decode_ms, Some(20.0));
        assert_eq!(timings.first_engine_token_s, Some(0.125));
        assert_eq!(timings.duration_s, Some(1.5));
        let only_prompt =
            parse_provider_timings(&json!({"prompt_ms": 1.0, "decode_ms": null})).unwrap();
        assert_eq!(only_prompt.decode_ms, None);

        for bad in [
            json!({"prompt_ms": -1.0}),
            json!({"decode_ms": "fast"}),
            json!({"first_engine_token_s": true}),
            json!({"duration_s": null, "prompt_ms": []}),
            json!("not an object"),
        ] {
            assert!(matches!(
                parse_provider_timings(&bad),
                Err(HttpSessionError::InvalidValue { .. })
            ));
        }

        let session = HttpSession::with_started_at(1.0);
        session.begin_request(&start("t", 1), 1.0).unwrap();
        let bad = RequestTimings {
            prompt_ms: Some(f64::NAN),
            ..RequestTimings::default()
        };
        assert!(matches!(
            session.record_timings("t", &bad),
            Err(HttpSessionError::InvalidValue { .. })
        ));
        session
            .record_timings(
                "t",
                &RequestTimings {
                    prompt_ms: Some(5.0),
                    ..RequestTimings::default()
                },
            )
            .unwrap();
        let record = session
            .finish_request("t", RequestFinish::Timeout, 2.0)
            .unwrap();
        assert_eq!(record.timings.prompt_ms, Some(5.0));
        assert_eq!(session.snapshot().last_timings, Some(record.timings));
    }

    #[test]
    fn rejected_admission_is_retained_but_excluded_from_totals() {
        let session = HttpSession::with_started_at_and_history_limit(1.0, 10);
        session.begin_request(&start("rej", 77), 1.0).unwrap();
        session
            .record_provider_usage_json("rej", &json!({"generated": 0}), 2.0)
            .unwrap();
        let record = session
            .reject_admission("rej", RequestFinish::Error, 3.0)
            .unwrap();
        assert!(record.admission_rejected);
        assert_eq!(record.finish, RequestFinish::Error);
        let snapshot = session.snapshot();
        assert_eq!(snapshot.totals.requests, 0);
        assert_eq!(snapshot.totals.prompt_tokens, 0);
        assert_eq!(snapshot.in_flight, 0);
        assert_eq!(snapshot.recent.len(), 1);
        assert_eq!(snapshot.recent[0].id, "rej");
        assert!(snapshot.recent[0].admission_rejected);
        assert_eq!(session.active_request("rej"), None);
        assert_eq!(session.request_state("rej"), None);
        assert_eq!(session.snapshot().activity_requests, 0);
    }

    #[test]
    fn queue_and_waiting_states_keep_first_admission_timestamp() {
        let session = HttpSession::with_started_at_and_history_limit(1.0, 10);
        session.begin_request(&start("q", 9), 1.0).unwrap();
        assert!(session.is_queued("q"));
        assert_eq!(session.snapshot().queued, 1);

        session.mark_waiting("q", 2.0).unwrap();
        assert!(!session.is_queued("q"));
        let snapshot = session.snapshot();
        assert_eq!(
            (snapshot.queued, snapshot.running, snapshot.in_flight),
            (0, 1, 1)
        );
        assert_eq!(snapshot.active[0].state, RequestState::Waiting);

        // A repeated mark keeps the original admitted_at.
        session.mark_admitted("q", 3.0).unwrap();
        session.mark_reading("q", 4.0).unwrap();
        let active = session.active_request("q").unwrap();
        assert_eq!(active.admitted_at, Some(2.0));
        assert_eq!(active.started_at, Some(4.0));
        assert_eq!(active.state, RequestState::Reading);

        session.begin_request(&start("q2", 1), 5.0).unwrap();
        session.mark_active("q2", 6.0).unwrap();
        let active = session.active_request("q2").unwrap();
        assert_eq!(active.state, RequestState::Reading);
        assert_eq!(active.admitted_at, Some(6.0));
        assert_eq!(active.started_at, Some(6.0));
        assert_eq!(session.snapshot().in_flight, 2);
    }

    #[test]
    fn openai_usage_json_tracks_active_and_finished_requests() {
        let session = HttpSession::with_started_at_and_history_limit(1.0, 2);
        session.begin_request(&start("a", 10), 1.0).unwrap();
        assert_eq!(
            session.openai_usage_json("a").unwrap(),
            json!({
                "prompt_tokens": 10,
                "completion_tokens": 0,
                "total_tokens": 10
            })
        );
        session
            .record_usage("a", &Usage::with_details(10, 4, 6, 1), 2.0)
            .unwrap();
        assert_eq!(
            session.openai_usage_json("a").unwrap(),
            json!({
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 6},
                "completion_tokens_details": {"reasoning_tokens": 1}
            })
        );
        session
            .finish_request("a", RequestFinish::Stop, 3.0)
            .unwrap();
        assert_eq!(
            session.openai_usage_json("a").unwrap()["completion_tokens"],
            4
        );

        // Completed rows are bounded by the history limit.
        session.begin_request(&start("b", 1), 4.0).unwrap();
        session
            .finish_request("b", RequestFinish::Stop, 5.0)
            .unwrap();
        session.begin_request(&start("c", 1), 6.0).unwrap();
        session
            .finish_request("c", RequestFinish::Stop, 7.0)
            .unwrap();
        assert_eq!(
            session.openai_usage_json("a"),
            Err(HttpSessionError::UnknownRequest("a".into()))
        );
        assert!(session.openai_usage_json("b").is_ok());
        assert!(session.openai_usage_json("c").is_ok());
        assert_eq!(
            session.openai_usage_json("never"),
            Err(HttpSessionError::UnknownRequest("never".into()))
        );
    }

    #[test]
    fn session_usage_json_aggregates_completed_totals() {
        let session = HttpSession::with_started_at(1.0);
        assert_eq!(
            session.session_usage_json(),
            json!({
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0}
            })
        );
        for (id, prompt, completion, cached) in [("a", 10, 5, 2), ("b", 20, 7, 0)] {
            session.begin_request(&start(id, prompt), 1.0).unwrap();
            session
                .record_usage(id, &Usage::with_details(prompt, completion, cached, 0), 2.0)
                .unwrap();
            session
                .finish_request(id, RequestFinish::Stop, 3.0)
                .unwrap();
        }
        assert_eq!(
            session.session_usage_json(),
            json!({
                "prompt_tokens": 30,
                "completion_tokens": 12,
                "total_tokens": 42,
                "prompt_tokens_details": {"cached_tokens": 2},
                "completion_tokens_details": {"reasoning_tokens": 0}
            })
        );
    }

    #[test]
    fn explicit_completion_and_reset_clear_everything() {
        let session = HttpSession::with_started_at_and_history_limit(1.0, 5);
        session.begin_request(&start("x", 4), 1.0).unwrap();
        let completion = RequestCompletion {
            finish: RequestFinish::Cancel,
            completed_at: 5.0,
            counters: RequestCounters {
                prompt_tokens: 4,
                prompt_read: Some(4),
                reused: 1,
                output_tokens: 2,
                drafts_offered: 3,
                drafts_accepted: 2,
            },
            timings: RequestTimings {
                duration_s: Some(0.5),
                ..RequestTimings::default()
            },
            admission_rejected: false,
        };
        let record = session.finish_request_with("x", completion).unwrap();
        assert_eq!(record.finish, RequestFinish::Cancel);
        assert_eq!(record.counters.drafts_accepted, 2);
        session.begin_request(&start("y", 1), 6.0).unwrap();
        session.mark_active("y", 7.0).unwrap();

        session.reset_at(100.0);
        let snapshot = session.snapshot();
        assert_eq!(snapshot.totals.since, 100.0);
        assert_eq!(snapshot.totals.requests, 0);
        assert_eq!(snapshot.active.len(), 0);
        assert_eq!(snapshot.recent.len(), 0);
        assert_eq!(
            session.openai_usage_json("x"),
            Err(HttpSessionError::UnknownRequest("x".into()))
        );
        assert_eq!(session.request_model("y"), None);
        // Ids may be reused after a reset.
        session.begin_request(&start("x", 4), 101.0).unwrap();
    }

    #[test]
    fn session_is_shareable_across_threads() {
        let session = Arc::new(HttpSession::with_started_at_and_history_limit(1.0, 100));
        let mut handles = Vec::new();
        for worker in 0..4 {
            let session = Arc::clone(&session);
            handles.push(std::thread::spawn(move || {
                for index in 0..25 {
                    let id = format!("{worker}-{index}");
                    session.begin_request(&start(&id, 10), 1.0).unwrap();
                    session.mark_active(&id, 2.0).unwrap();
                    session.record_usage(&id, &Usage::new(10, 3), 3.0).unwrap();
                    let snapshot = session.snapshot();
                    assert!(snapshot.in_flight >= 1);
                    session
                        .finish_request(&id, RequestFinish::Stop, 4.0)
                        .unwrap();
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        let snapshot = session.snapshot();
        assert_eq!(snapshot.in_flight, 0);
        assert_eq!(snapshot.totals.requests, 100);
        assert_eq!(snapshot.totals.prompt_tokens, 1_000);
        assert_eq!(snapshot.totals.output_tokens, 300);
        assert_eq!(snapshot.recent.len(), 100);
        assert!(Arc::try_unwrap(session).is_ok());
    }
}
