//! Incremental engine streaming bridge for the HTTP API.
//!
//! [`EngineStreamProvider`] is the streaming counterpart of
//! [`crate::server::EngineEventsProvider`]: it starts an engine request and
//! returns an [`EngineEventStream`] that yields bridge events as they arrive.
//! Two adapters consume the real engine service:
//!
//! * [`provider_from_service`] wraps `Arc<EngineService>` and uses
//!   [`EngineService::complete_stream`] directly on the caller's Tokio runtime.
//! * [`provider_from_worker`] wraps `Arc<EngineWorker>` and runs
//!   [`EngineWorker::complete_streaming`] on a blocking task, forwarding every
//!   event through a Tokio mpsc channel.
//!
//! Handlers translate the event stream incrementally into OpenAI chat
//! chunks, Anthropic Messages events or Responses typed events and push each
//! translated frame into a channel-backed HTTP body ([`streaming_sse_response`]).
//! Dropping that body cancels the per-request [`CancellationToken`], which the
//! adapters pass to the engine service (queued cancellation returns without
//! `GEN`, running cancellation sends the protocol `STOP`).
//!
//! Transport/service failures arrive as an `Err` item in the stream and are
//! rendered in-band using the dialect's error event. A stream that closes
//! without a terminal `Done`/`Error` event reports "the engine ended the
//! request without an answer", matching the synchronous bridge.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::Bytes;
use axum::http::{header, HeaderName, StatusCode};
use axum::response::{IntoResponse, Response};
use hyper::body::{Frame, SizeHint};
use serde_json::{json, Value};
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver};

use crate::api::{
    assistant_role_chunk, chat_completion_chunk, sse_chunk_frame, ApiError, Usage,
    SSE_ACCEL_BUFFERING, SSE_CACHE_CONTROL, SSE_CONTENT_TYPE, SSE_DONE, SSE_KEEPALIVE,
};
use crate::dialects::{
    anthropic_stop_reason, responses_base_response, responses_failed_event, responses_finish,
    sse_event_frame, DialectError, DialectUsage, MessageMeta, NamedEvent, ResponseMeta,
    ResponsesFinish, ResponsesRequest,
};
use crate::engine_bridge::{CompletionMeta, EngineEvent, EngineRequest, FinishReason};
use crate::engine_runtime::RuntimeError;
use crate::engine_service::{CancellationToken, EngineService, EngineServiceError, EngineWorker};
use crate::http_session::HttpSession;
use crate::session::RequestFinish;
use crate::template::StructuredFormat;
use crate::tools::{self, ToolCall, ToolDefinition};

// ---------------------------------------------------------------------------
// Stream types and providers
// ---------------------------------------------------------------------------

/// Receiver half of one engine request's event stream.
pub type EngineEventReceiver = UnboundedReceiver<Result<EngineEvent, EngineServiceError>>;

/// An in-progress engine event stream plus its cancellation token.
///
/// Dropping the stream cancels the request. Callers that move the receiver
/// into a relay task keep the token (see [`EngineEventStream::cancellation_token`])
/// and cancel it when the HTTP body is dropped.
pub struct EngineEventStream {
    receiver: EngineEventReceiver,
    cancel: CancellationToken,
    finished: bool,
}

impl EngineEventStream {
    /// Wrap a receiver and cancellation token.
    pub fn from_receiver(receiver: EngineEventReceiver, cancel: CancellationToken) -> Self {
        Self {
            receiver,
            cancel,
            finished: false,
        }
    }

    /// Receive the next engine event or terminal service error.
    pub async fn recv(&mut self) -> Option<Result<EngineEvent, EngineServiceError>> {
        let item = self.receiver.recv().await;
        match &item {
            None => self.finished = true,
            Some(Ok(EngineEvent::Done { .. } | EngineEvent::Error { .. })) | Some(Err(_)) => {
                self.finished = true;
            }
            _ => {}
        }
        item
    }

    /// The per-request cancellation token.
    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancel.clone()
    }

    /// Cancel the request.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }
}

impl Drop for EngineEventStream {
    fn drop(&mut self) {
        if !self.finished {
            self.cancel.cancel();
        }
    }
}

/// Provider that starts an engine request and returns an incremental event
/// stream. The token is cancelled when the stream/HTTP body is dropped.
pub type EngineStreamProvider =
    Arc<dyn Fn(EngineRequest, CancellationToken) -> EngineEventStream + Send + Sync>;

/// Finished-text pipeline configuration for a streaming translator.
///
/// With `tool_parsing` enabled the translator buffers text that may be tool
/// call markup, parses the completed answer with [`crate::tools::finalize_output`]
/// at `Done`, emits the answer text and tool-call deltas/blocks, and suppresses
/// the call markup. With `structured` set, all answer text is buffered until
/// `Done`, validated through the template slice's validator, and either emitted
/// as canonical JSON or replaced by the dialect's structured-output error.
/// The default value preserves the original pure text/reasoning stream.
#[derive(Debug, Clone, Default)]
pub struct StreamPipeline {
    /// Parse tool-call markup from the finished answer.
    pub tool_parsing: bool,
    /// Declared tools for name filtering and argument typing.
    pub tools: Vec<ToolDefinition>,
    /// reference `recover` (recovery spellings enabled; the server default).
    pub recover: bool,
    /// Reject calls when no tools are declared (Chat Completions / Anthropic).
    pub declared_only: bool,
    /// Structured output format; buffers all text until validation.
    pub structured: Option<StructuredFormat>,
}

impl StreamPipeline {
    /// Tool-parsing pipeline with the given declared tools.
    pub fn tools(tools: Vec<ToolDefinition>, declared_only: bool) -> Self {
        Self {
            tool_parsing: true,
            tools,
            recover: true,
            declared_only,
            structured: None,
        }
    }

    /// Attach a structured-output format.
    pub fn with_structured(mut self, structured: StructuredFormat) -> Self {
        self.structured = Some(structured);
        self
    }

    fn stream_parser(&self) -> Option<tools::StreamingToolParser> {
        if self.tool_parsing && !self.tools.is_empty() {
            Some(tools::StreamingToolParser::new(
                self.tools.clone(),
                self.declared_only,
                self.recover,
            ))
        } else {
            None
        }
    }
}

/// Whether `text` ends with a possible (or complete) tool-call opener that
/// must stay buffered while streaming.
fn markup_suffix_start(text: &str, recover: bool) -> Option<usize> {
    let mut best = None;
    for (needle, active) in [
        (crate::tools::TOOL_CALL_OPEN, true),
        (crate::tools::FUNCTION_OPEN, recover),
    ] {
        if !active {
            continue;
        }
        if let Some(position) = text.find(needle) {
            best = Some(best.map_or(position, |current: usize| current.min(position)));
        }
        // A partial opener at the end is held as well.
        let tail_length = needle.len().saturating_sub(1).min(text.len());
        for length in 1..=tail_length {
            let tail = &text[text.len() - length..];
            if needle.starts_with(tail) {
                let position = text.len() - length;
                best = Some(best.map_or(position, |current: usize| current.min(position)));
                break;
            }
        }
    }
    best
}

/// Extract the prefix that can be emitted as content now and keep the rest
/// buffered. Once a complete opener is seen, `hold` is set and nothing more is
/// emitted until `Done`.
fn split_streamable_text(pending: &str, recover: bool, hold: &mut bool) -> (String, String) {
    if *hold {
        return (String::new(), pending.to_string());
    }
    let Some(position) = markup_suffix_start(pending, recover) else {
        return (pending.to_string(), String::new());
    };
    let suffix = &pending[position..];
    if suffix.starts_with(crate::tools::TOOL_CALL_OPEN)
        || (recover && suffix.starts_with(crate::tools::FUNCTION_OPEN))
    {
        *hold = true;
    }
    (
        pending[..position].to_string(),
        pending[position..].to_string(),
    )
}

/// reference-style stop-string matcher: emits safe text immediately and holds
/// only a possible stop-string prefix until more text arrives.
struct StopMatcher {
    stops: Vec<String>,
    held: String,
    hit: Option<String>,
}

impl StopMatcher {
    fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            held: String::new(),
            hit: None,
        }
    }

    fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let buf = format!("{}{}", self.held, text);
        self.held.clear();
        let mut first: Option<(usize, &str)> = None;
        for stop in &self.stops {
            if let Some(index) = buf.find(stop.as_str()) {
                if first.is_none_or(|(current, _)| index < current) {
                    first = Some((index, stop.as_str()));
                }
            }
        }
        if let Some((index, stop)) = first {
            self.hit = Some(stop.to_string());
            return buf[..index].to_string();
        }
        let mut keep = 0usize;
        for stop in &self.stops {
            let mut boundaries: Vec<usize> = stop
                .char_indices()
                .skip(1)
                .map(|(index, _)| index)
                .collect();
            boundaries.push(stop.len());
            for length in boundaries.into_iter().rev() {
                if length > buf.len() || length <= keep {
                    continue;
                }
                if buf.ends_with(&stop[..length]) {
                    keep = length;
                    break;
                }
            }
        }
        let emit_len = buf.len() - keep;
        self.held = buf[emit_len..].to_string();
        buf[..emit_len].to_string()
    }

    fn finish(&mut self) -> String {
        if self.hit.is_some() {
            String::new()
        } else {
            std::mem::take(&mut self.held)
        }
    }
}

/// Apply stop strings to an already-collected engine event list (used by the
/// synchronous provider's streaming path).
pub fn stop_filtered_events(events: &[EngineEvent], stops: &[String]) -> Vec<EngineEvent> {
    if stops.is_empty() {
        return events.to_vec();
    }
    let mut matcher = StopMatcher::new(stops.to_vec());
    let mut out = Vec::new();
    for event in events {
        match event {
            EngineEvent::Token { text } => {
                let safe = matcher.push(text);
                if !safe.is_empty() {
                    out.push(EngineEvent::Token { text: safe });
                }
            }
            EngineEvent::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                reasoning_tokens,
            } => {
                let tail = matcher.finish();
                if !tail.is_empty() {
                    out.push(EngineEvent::Token { text: tail });
                }
                out.push(EngineEvent::Done {
                    finish: if matcher.hit.is_some() {
                        "stop".to_string()
                    } else {
                        finish.clone()
                    },
                    prompt_tokens: *prompt_tokens,
                    completion_tokens: *completion_tokens,
                    cached_tokens: *cached_tokens,
                    reasoning_tokens: *reasoning_tokens,
                });
                return out;
            }
            other => out.push(other.clone()),
        }
    }
    let tail = matcher.finish();
    if !tail.is_empty() {
        out.push(EngineEvent::Token { text: tail });
    }
    out
}

/// Wrap a streaming provider with OpenAI `stop` string truncation. The
/// wrapper forwards safe token prefixes, suppresses text from the first hit,
/// flushes any held tail at Done, and rewrites the finish reason to `stop`.
/// Reasoning events and in-band engine errors pass through unchanged.
pub fn provider_with_stop_strings(
    provider: EngineStreamProvider,
    stops: Vec<String>,
) -> EngineStreamProvider {
    let stops: Vec<String> = stops.into_iter().filter(|stop| !stop.is_empty()).collect();
    if stops.is_empty() {
        return provider;
    }
    Arc::new(move |request, cancel| {
        let mut upstream = provider(request, cancel.clone());
        let (sender, receiver) = unbounded_channel();
        let stops = stops.clone();
        tokio::spawn(async move {
            let mut matcher = StopMatcher::new(stops);
            loop {
                match upstream.recv().await {
                    Some(Ok(EngineEvent::Token { text })) => {
                        let safe = matcher.push(&text);
                        if !safe.is_empty()
                            && sender.send(Ok(EngineEvent::Token { text: safe })).is_err()
                        {
                            break;
                        }
                    }
                    Some(Ok(EngineEvent::Done {
                        finish,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens,
                        reasoning_tokens,
                    })) => {
                        let tail = matcher.finish();
                        if !tail.is_empty() {
                            let _ = sender.send(Ok(EngineEvent::Token { text: tail }));
                        }
                        let finish = if matcher.hit.is_some() {
                            "stop".to_string()
                        } else {
                            finish
                        };
                        let _ = sender.send(Ok(EngineEvent::Done {
                            finish,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            reasoning_tokens,
                        }));
                        break;
                    }
                    Some(Ok(other)) => {
                        if sender.send(Ok(other)).is_err() {
                            break;
                        }
                    }
                    Some(Err(error)) => {
                        let _ = sender.send(Err(error));
                        break;
                    }
                    None => {
                        let tail = matcher.finish();
                        if !tail.is_empty() {
                            let _ = sender.send(Ok(EngineEvent::Token { text: tail }));
                        }
                        break;
                    }
                }
            }
        });
        EngineEventStream::from_receiver(receiver, cancel)
    })
}

/// Streaming provider backed by [`EngineService::complete_stream`].
pub fn provider_from_service(service: Arc<EngineService>) -> EngineStreamProvider {
    Arc::new(move |request, cancel| {
        let receiver = service.complete_stream(request, Some(cancel.clone()));
        EngineEventStream::from_receiver(receiver, cancel)
    })
}

/// Streaming provider backed by [`EngineWorker::complete_streaming`].
///
/// The worker call is synchronous, so it runs on a Tokio blocking task and
/// forwards each event through an unbounded channel as soon as it arrives.
pub fn provider_from_worker(worker: Arc<EngineWorker>) -> EngineStreamProvider {
    Arc::new(move |request, cancel| {
        let (sender, receiver) = unbounded_channel();
        let worker = Arc::clone(&worker);
        let token = cancel.clone();
        tokio::task::spawn_blocking(move || {
            let result = worker.complete_streaming(&request, Some(token), |event| {
                let _ = sender.send(Ok(event));
            });
            if let Err(error) = result {
                let _ = sender.send(Err(error));
            }
        });
        EngineEventStream::from_receiver(receiver, cancel)
    })
}

/// Whether a service error is the cancellation outcome of the engine runtime.
pub fn is_cancelled_error(error: &EngineServiceError) -> bool {
    matches!(error, EngineServiceError::Runtime(RuntimeError::Cancelled))
}

/// Map a service/transport failure onto the public OpenAI-compatible error.
pub fn stream_error_to_api_error(error: &EngineServiceError) -> ApiError {
    if is_cancelled_error(error) {
        ApiError::server_error("the request was cancelled")
    } else {
        ApiError::server_error(format!("engine service failed: {error}"))
    }
}

/// Collect every event from a stream, returning the first service error.
///
/// Used for non-streaming requests served by a streaming provider.
pub async fn collect_events(
    mut upstream: EngineEventStream,
) -> Result<Vec<EngineEvent>, EngineServiceError> {
    let mut events = Vec::new();
    while let Some(item) = upstream.recv().await {
        events.push(item?);
    }
    Ok(events)
}

/// Map an in-band engine `Error` event onto an [`ApiError`] using the same
/// code mapping as the synchronous bridge.
pub fn engine_error_to_api_error(message: &str, code: Option<&str>) -> ApiError {
    match code {
        Some("queue_wait_timeout") => {
            ApiError::new(429, "rate_limit_error", message).with_code("queue_wait_timeout")
        }
        Some("engine_died") => ApiError::server_error(message),
        Some("structured_output_failed") => ApiError::new(500, "structured_output_failed", message)
            .with_code("structured_output_failed"),
        Some("invalid_request_error") | Some("invalid_request") => {
            ApiError::invalid_request(message)
        }
        _ => ApiError::server_error(message),
    }
}

// ---------------------------------------------------------------------------
// Channel-backed HTTP body
// ---------------------------------------------------------------------------

struct SseBody {
    receiver: UnboundedReceiver<Bytes>,
    cancel: CancellationToken,
}

impl hyper::body::Body for SseBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        match this.receiver.poll_recv(cx) {
            Poll::Ready(Some(bytes)) => Poll::Ready(Some(Ok(Frame::data(bytes)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        false
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::default()
    }
}

impl Drop for SseBody {
    fn drop(&mut self) {
        // The client went away (or the response finished): stop the engine
        // turn. Cancelling after completion is harmless and idempotent.
        self.cancel.cancel();
    }
}

/// Build a chunked SSE response whose body is fed by `receiver`.
///
/// Dropping the returned response body cancels `cancel`.
pub fn streaming_sse_response(
    receiver: UnboundedReceiver<Bytes>,
    cancel: CancellationToken,
) -> Response {
    let body = axum::body::Body::new(SseBody { receiver, cancel });
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, SSE_CONTENT_TYPE),
            (header::CACHE_CONTROL, SSE_CACHE_CONTROL),
            (
                HeaderName::from_static("x-accel-buffering"),
                SSE_ACCEL_BUFFERING,
            ),
        ],
        body,
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Session accounting for relays
// ---------------------------------------------------------------------------

fn now_unix_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn request_finish_from_reason(reason: Option<&str>) -> RequestFinish {
    match reason {
        Some("length" | "max_tokens") => RequestFinish::Length,
        Some("cancel" | "cancelled") => RequestFinish::Cancel,
        Some("timeout") => RequestFinish::Timeout,
        Some("error") => RequestFinish::Error,
        _ => RequestFinish::Stop,
    }
}

/// Record stream completion/error into the shared HTTP session.
fn finish_stream_accounting(
    session: Option<&Arc<HttpSession>>,
    request_id: &str,
    usage: Option<(u64, u64)>,
    finish_reason: Option<&str>,
    success: bool,
) {
    let Some(session) = session else {
        return;
    };
    let at = now_unix_f64();
    if let Some((prompt_tokens, completion_tokens)) = usage {
        let value = json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.saturating_add(completion_tokens),
        });
        if let Err(error) = session.record_usage_json(request_id, &value, at) {
            tracing::warn!(%request_id, %error, "failed to record streaming dialect usage");
        }
    }
    let finish = if success {
        request_finish_from_reason(finish_reason)
    } else {
        RequestFinish::Error
    };
    if let Err(error) = session.finish_request(request_id, finish, at) {
        tracing::warn!(%request_id, %error, "failed to finish HTTP session request");
    }
}

fn done_usage(event: &EngineEvent) -> Option<(u64, u64)> {
    match event {
        EngineEvent::Done {
            prompt_tokens,
            completion_tokens,
            ..
        } => Some((*prompt_tokens, *completion_tokens)),
        _ => None,
    }
}

fn done_finish(event: &EngineEvent) -> Option<&str> {
    match event {
        EngineEvent::Done { finish, .. } => Some(finish.as_str()),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// OpenAI chat SSE translator (incremental)
// ---------------------------------------------------------------------------

/// Incremental OpenAI chat-completion SSE translator.
///
/// Mirrors the synchronous bridge's chunk sequence: a role chunk before the
/// first data chunk, content/reasoning deltas, a finish chunk carrying usage
/// (split into a usage-only chunk when `include_usage` is set), and finally
/// `data: [DONE]`. Errors yield the bridge's `_chat_failed` frames.
pub struct OpenAiSseTranslator {
    meta: CompletionMeta,
    include_usage: bool,
    opened: bool,
    terminal: bool,
    pipeline: StreamPipeline,
    stream_parser: Option<tools::StreamingToolParser>,
    streamed_tool_calls: usize,
    pending_rejected: Option<Value>,
    pending_unread: Option<Value>,
    text_buffer: String,
    pending: String,
    emitted: String,
    markup_hold: bool,
}

impl OpenAiSseTranslator {
    /// Build a translator for one response id/model (plain text/reasoning
    /// stream, no tool-call or structured-output processing).
    pub fn new(meta: CompletionMeta, include_usage: bool) -> Self {
        Self::with_pipeline(meta, include_usage, StreamPipeline::default())
    }

    /// Build a translator with a finished-text tool/structured pipeline.
    pub fn with_pipeline(
        meta: CompletionMeta,
        include_usage: bool,
        pipeline: StreamPipeline,
    ) -> Self {
        let stream_parser = pipeline.stream_parser();
        Self {
            meta,
            include_usage,
            opened: false,
            terminal: false,
            pipeline,
            stream_parser,
            streamed_tool_calls: 0,
            pending_rejected: None,
            pending_unread: None,
            text_buffer: String::new(),
            pending: String::new(),
            emitted: String::new(),
            markup_hold: false,
        }
    }

    /// Whether a terminal frame (finish + `[DONE]` or error + `[DONE]`) was
    /// emitted.
    pub fn is_terminal(&self) -> bool {
        self.terminal
    }

    fn open(&mut self) -> String {
        if self.opened {
            return String::new();
        }
        self.opened = true;
        let chunk = assistant_role_chunk(
            self.meta.id.clone(),
            self.meta.created,
            self.meta.model.clone(),
        );
        sse_chunk_frame(Some(&chunk), self.include_usage).unwrap_or_default()
    }

    fn text_frames(&mut self, text: &str, key: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        if key == "content" {
            self.emitted.push_str(text);
        }
        let mut out = self.open();
        let delta = json!({ key: text });
        let chunk = chat_completion_chunk(
            self.meta.id.clone(),
            self.meta.created,
            self.meta.model.clone(),
            delta,
            None,
        );
        if let Ok(frame) = sse_chunk_frame(Some(&chunk), self.include_usage) {
            out.push_str(&frame);
        }
        out
    }

    fn stream_event_frames(&mut self, event: tools::StreamingToolEvent) -> String {
        match event {
            tools::StreamingToolEvent::Content(text) => {
                if self.pipeline.structured.is_some() {
                    String::new()
                } else {
                    self.text_frames(&text, "content")
                }
            }
            tools::StreamingToolEvent::Reasoning(text) => {
                if self.pipeline.structured.is_some() {
                    String::new()
                } else {
                    self.text_frames(&text, "reasoning_content")
                }
            }
            tools::StreamingToolEvent::ToolStart { index, name } => {
                let mut out = self.open();
                let chunk = chat_completion_chunk(
                    self.meta.id.clone(),
                    self.meta.created,
                    self.meta.model.clone(),
                    json!({"tool_calls": [{
                        "index": index,
                        "id": format!("call_{}", index + 1),
                        "type": "function",
                        "function": {"name": name, "arguments": ""}
                    }]}),
                    None,
                );
                if let Ok(frame) = sse_chunk_frame(Some(&chunk), self.include_usage) {
                    out.push_str(&frame);
                }
                out
            }
            tools::StreamingToolEvent::ToolArgumentsDelta { index, delta } => {
                let mut out = self.open();
                let chunk = chat_completion_chunk(
                    self.meta.id.clone(),
                    self.meta.created,
                    self.meta.model.clone(),
                    json!({"tool_calls": [{
                        "index": index,
                        "function": {"arguments": delta}
                    }]}),
                    None,
                );
                if let Ok(frame) = sse_chunk_frame(Some(&chunk), self.include_usage) {
                    out.push_str(&frame);
                }
                out
            }
        }
    }

    fn visible_token_frames(&mut self, text: &str) -> String {
        if self.stream_parser.is_some() {
            let events = self
                .stream_parser
                .as_mut()
                .map(|parser| parser.feed(text))
                .unwrap_or_default();
            let mut out = String::new();
            for event in events {
                out.push_str(&self.stream_event_frames(event));
            }
            return out;
        }
        if self.pipeline.structured.is_some() {
            return String::new();
        }
        if !self.pipeline.tool_parsing {
            return self.text_frames(text, "content");
        }
        if self.markup_hold {
            self.pending.push_str(text);
            return String::new();
        }
        self.pending.push_str(text);
        let (prefix, rest) =
            split_streamable_text(&self.pending, self.pipeline.recover, &mut self.markup_hold);
        self.pending = rest;
        if prefix.is_empty() {
            String::new()
        } else {
            self.text_frames(&prefix, "content")
        }
    }

    fn emit_finish_chunk(
        &mut self,
        out: &mut String,
        finish: &str,
        usage: Usage,
        rejected: Option<Value>,
        unread: Option<Value>,
    ) {
        let mut chunk = chat_completion_chunk(
            self.meta.id.clone(),
            self.meta.created,
            self.meta.model.clone(),
            json!({}),
            Some(finish),
        );
        if let Some(object) = chunk.as_object_mut() {
            object.insert("usage".to_owned(), usage.to_value());
            if let Some(marker) = rejected {
                object.insert(crate::compat::REJECTED_TOOL_CALLS_KEY.to_owned(), marker);
            }
            if let Some(marker) = unread {
                object.insert(crate::compat::UNREAD_TOOL_MARKUP_KEY.to_owned(), marker);
            }
        }
        match sse_chunk_frame(Some(&chunk), self.include_usage) {
            Ok(frame) => out.push_str(&frame),
            Err(error) => {
                out.push_str(&error.stream_frames());
                self.terminal = true;
                return;
            }
        }
        out.push_str(SSE_DONE);
        self.terminal = true;
    }

    /// Finish one assistant round: flush the incremental parser, emit any
    /// remaining answer/tool-call frames, and return the parsed calls plus
    /// the raw assistant text (used by the streaming tool loop).
    ///
    /// The protocol terminal chunk (`finish_reason` + `[DONE]`) is emitted by
    /// [`Self::finish_terminal`] so a tool-loop driver can continue with
    /// another provider round first.
    pub fn prepare_round(&mut self, finish: &str) -> (String, Vec<ToolCall>, String) {
        let raw = self.text_buffer.clone();
        let finished_events = self
            .stream_parser
            .as_mut()
            .map(|parser| parser.finish())
            .unwrap_or_default();
        let mut out = String::new();
        for event in finished_events {
            out.push_str(&self.stream_event_frames(event));
        }
        self.streamed_tool_calls = self
            .stream_parser
            .as_ref()
            .map(|parser| parser.completed_calls())
            .unwrap_or(0);

        if let Some(format) = self.pipeline.structured.clone() {
            let calls_first = if self.pipeline.tool_parsing {
                tools::finalize_output_auto(
                    &self.text_buffer,
                    &self.pipeline.tools,
                    self.pipeline.recover,
                    self.pipeline.declared_only,
                    finish,
                )
                .calls
            } else {
                Vec::new()
            };
            if calls_first.is_empty() {
                return match tools::validate_structured_output(&format, &self.text_buffer, finish) {
                    Ok(canonical) => {
                        out.push_str(&self.text_frames(&canonical, "content"));
                        (out, Vec::new(), raw)
                    }
                    Err(error) => {
                        self.terminal = true;
                        out.push_str(
                            &ApiError::new(502, "structured_output_failed", error.0)
                                .with_code("structured_output_failed")
                                .stream_frames(),
                        );
                        (out, Vec::new(), raw)
                    }
                };
            }
        }

        let mut calls: Vec<ToolCall> = Vec::new();
        let mut rejected = None;
        let mut unread = None;
        if self.pipeline.tool_parsing {
            let finalized = tools::finalize_output_auto(
                &self.text_buffer,
                &self.pipeline.tools,
                self.pipeline.recover,
                self.pipeline.declared_only,
                finish,
            );
            let rest = finalized
                .content
                .strip_prefix(&self.emitted)
                .map(str::to_string)
                .unwrap_or_else(|| finalized.content.clone());
            if !rest.is_empty() {
                out.push_str(&self.text_frames(&rest, "content"));
            }
            calls = finalized.calls;
            rejected = finalized.rejected_tool_calls;
            unread = finalized.unread_tool_markup;
        } else if !self.pending.is_empty() {
            let pending = std::mem::take(&mut self.pending);
            out.push_str(&self.text_frames(&pending, "content"));
        }
        let mut out = self.open() + &out;
        let all_streamed = self.streamed_tool_calls > 0 && self.streamed_tool_calls == calls.len();
        if !calls.is_empty() && !all_streamed {
            let deltas: Vec<Value> = calls
                .iter()
                .enumerate()
                .map(|(index, call)| {
                    json!({
                        "index": index,
                        "id": call.id.clone().unwrap_or_else(|| format!("call_{}", index + 1)),
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": serde_json::to_string(&call.arguments)
                                .unwrap_or_else(|_| "{}".to_owned()),
                        }
                    })
                })
                .collect();
            let chunk = chat_completion_chunk(
                self.meta.id.clone(),
                self.meta.created,
                self.meta.model.clone(),
                json!({"tool_calls": deltas}),
                None,
            );
            if let Ok(frame) = sse_chunk_frame(Some(&chunk), self.include_usage) {
                out.push_str(&frame);
            }
        }
        self.pending_rejected = rejected;
        self.pending_unread = unread;
        (out, calls, raw)
    }

    /// Emit the protocol finish chunk (`finish_reason` + usage + `[DONE]`).
    pub fn finish_terminal(&mut self, finish: &str, usage: Usage, had_tool_calls: bool) -> String {
        let effective_finish = if had_tool_calls && finish == "stop" {
            "tool_calls".to_string()
        } else if had_tool_calls && finish == "cancel" {
            "stop".to_string()
        } else {
            finish.to_string()
        };
        let finish = match FinishReason::from_engine(&effective_finish) {
            Ok(finish) => finish,
            Err(error) => {
                self.terminal = true;
                return error.api_error().stream_frames();
            }
        };
        let mut out = String::new();
        let rejected = self.pending_rejected.take();
        let unread = self.pending_unread.take();
        self.emit_finish_chunk(&mut out, finish.as_str(), usage, rejected, unread);
        out
    }

    /// Prepare for another provider round in a server-side tool loop.
    pub fn reset_round(&mut self) {
        self.text_buffer.clear();
        self.pending.clear();
        self.emitted.clear();
        self.markup_hold = false;
        self.stream_parser = self.pipeline.stream_parser();
        self.streamed_tool_calls = 0;
        self.pending_rejected = None;
        self.pending_unread = None;
    }

    fn finish_frames(&mut self, event: &EngineEvent) -> String {
        let EngineEvent::Done {
            finish,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
        } = event
        else {
            return String::new();
        };
        let usage = Usage::with_details(
            *prompt_tokens,
            *completion_tokens,
            *cached_tokens,
            *reasoning_tokens,
        );
        let (mut out, calls, _raw) = self.prepare_round(finish);
        if self.terminal {
            return out;
        }
        out.push_str(&self.finish_terminal(finish, usage, !calls.is_empty()));
        out
    }

    /// Translate one engine event into SSE frame text (possibly empty).
    pub fn event_frames(&mut self, event: &EngineEvent) -> String {
        if self.terminal {
            return String::new();
        }
        match event {
            EngineEvent::Ping => SSE_KEEPALIVE.to_owned(),
            EngineEvent::Token { text } => {
                self.text_buffer.push_str(text);
                self.visible_token_frames(text)
            }
            EngineEvent::Reasoning { text } => self.text_frames(text, "reasoning_content"),
            EngineEvent::Done { .. } => self.finish_frames(event),
            EngineEvent::Error { message, code } => {
                let error = engine_error_to_api_error(message, code.as_deref());
                self.terminal = true;
                error.stream_frames()
            }
        }
    }

    /// Frames for a stream that closed without a terminal event.
    pub fn close_without_answer_frames(&mut self) -> String {
        if self.terminal {
            return String::new();
        }
        self.terminal = true;
        ApiError::server_error("the engine ended the request without an answer").stream_frames()
    }
}

/// Spawn the OpenAI SSE relay task with a finished-text tool/structured
/// pipeline. Returns the chunk receiver and the cancellation token held by the
/// HTTP body.
pub fn spawn_openai_sse_with_pipeline(
    mut upstream: EngineEventStream,
    meta: CompletionMeta,
    include_usage: bool,
    session: Option<Arc<HttpSession>>,
    request_id: String,
    pipeline: StreamPipeline,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    let cancel = upstream.cancellation_token();
    let (sender, receiver) = unbounded_channel();
    tokio::spawn(async move {
        let mut translator = OpenAiSseTranslator::with_pipeline(meta, include_usage, pipeline);
        let mut usage = None;
        let mut finish_reason: Option<String> = None;
        let mut success = false;
        loop {
            match upstream.recv().await {
                Some(Ok(event)) => {
                    if let Some(counts) = done_usage(&event) {
                        usage = Some(counts);
                    }
                    if let Some(finish) = done_finish(&event) {
                        finish_reason = Some(finish.to_owned());
                    }
                    if matches!(event, EngineEvent::Done { .. }) {
                        success = true;
                    }
                    let frames = translator.event_frames(&event);
                    if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                        break;
                    }
                    if translator.is_terminal() {
                        break;
                    }
                }
                Some(Err(error)) => {
                    let api_error = stream_error_to_api_error(&error);
                    let _ = sender.send(Bytes::from(api_error.stream_frames()));
                    break;
                }
                None => {
                    let frames = translator.close_without_answer_frames();
                    if !frames.is_empty() {
                        let _ = sender.send(Bytes::from(frames));
                    }
                    break;
                }
            }
        }
        finish_stream_accounting(
            session.as_ref(),
            &request_id,
            usage,
            finish_reason.as_deref(),
            success,
        );
    });
    (receiver, cancel)
}

/// Spawn the OpenAI SSE relay task (plain text/reasoning stream).
pub fn spawn_openai_sse(
    upstream: EngineEventStream,
    meta: CompletionMeta,
    include_usage: bool,
    session: Option<Arc<HttpSession>>,
    request_id: String,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    spawn_openai_sse_with_pipeline(
        upstream,
        meta,
        include_usage,
        session,
        request_id,
        StreamPipeline::default(),
    )
}

/// Synchronous SSE body from recorded events with a tool/structured pipeline
/// (used by handlers backed by `engine_events` for `stream:true`).
pub fn openai_sse_body_with_pipeline(
    events: &[EngineEvent],
    meta: &CompletionMeta,
    include_usage: bool,
    pipeline: StreamPipeline,
) -> String {
    let mut translator = OpenAiSseTranslator::with_pipeline(meta.clone(), include_usage, pipeline);
    let mut out = String::new();
    for event in events {
        out.push_str(&translator.event_frames(event));
        if translator.is_terminal() {
            break;
        }
    }
    if !translator.is_terminal() {
        out.push_str(&translator.close_without_answer_frames());
    }
    out
}

/// Spawn the OpenAI SSE relay with a server-side streaming tool loop.
///
/// Each provider round is parsed by the incremental tool parser; when tool
/// calls finish and a [`ToolRegistry`](crate::tools::ToolRegistry) is attached,
/// the registry executes them, the assistant/tool messages are appended to the
/// engine request and the provider is invoked again (up to `max_rounds`).
/// Intermediate rounds stream their tool-call deltas; only the final round
/// emits the finish chunk with aggregate usage and `[DONE]`.
#[allow(clippy::too_many_arguments)]
pub fn spawn_openai_sse_tool_loop(
    provider: EngineStreamProvider,
    mut engine_request: EngineRequest,
    registry: Arc<tools::ToolRegistry>,
    meta: CompletionMeta,
    include_usage: bool,
    session: Option<Arc<HttpSession>>,
    request_id: String,
    pipeline: StreamPipeline,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    let cancel = CancellationToken::new();
    let task_cancel = cancel.clone();
    let (sender, receiver) = unbounded_channel();
    tokio::spawn(async move {
        let mut translator = OpenAiSseTranslator::with_pipeline(meta, include_usage, pipeline);
        let mut total_prompt = 0u64;
        let mut total_completion = 0u64;
        let mut total_cached = 0u64;
        let mut total_reasoning = 0u64;
        let mut rounds = 0usize;
        let mut success = false;
        let mut final_finish: Option<String> = None;
        'outer: loop {
            let mut upstream = provider(engine_request.clone(), task_cancel.clone());
            loop {
                match upstream.recv().await {
                    Some(Ok(event)) => {
                        if let EngineEvent::Done {
                            finish,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            reasoning_tokens,
                        } = &event
                        {
                            total_prompt = total_prompt.saturating_add(*prompt_tokens);
                            total_completion = total_completion.saturating_add(*completion_tokens);
                            total_cached = total_cached.saturating_add(*cached_tokens);
                            total_reasoning = total_reasoning.saturating_add(*reasoning_tokens);
                            let (frames, calls, raw) = translator.prepare_round(finish);
                            if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                                break 'outer;
                            }
                            if translator.is_terminal() {
                                break 'outer;
                            }
                            if !calls.is_empty() && rounds + 1 < registry.max_rounds() {
                                let results = registry.call_all(&calls);
                                tools::append_tool_round(&mut engine_request, &raw, &results);
                                translator.reset_round();
                                rounds += 1;
                                continue 'outer;
                            }
                            let usage = Usage::with_details(
                                total_prompt,
                                total_completion,
                                total_cached,
                                total_reasoning,
                            );
                            let frames =
                                translator.finish_terminal(finish, usage, !calls.is_empty());
                            if !frames.is_empty() {
                                let _ = sender.send(Bytes::from(frames));
                            }
                            success = true;
                            final_finish = Some(finish.clone());
                            break 'outer;
                        }
                        let frames = translator.event_frames(&event);
                        if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                            break 'outer;
                        }
                        if translator.is_terminal() {
                            break 'outer;
                        }
                    }
                    Some(Err(error)) => {
                        let error = stream_error_to_api_error(&error);
                        let _ = sender.send(Bytes::from(error.stream_frames()));
                        break 'outer;
                    }
                    None => {
                        let frames = translator.close_without_answer_frames();
                        if !frames.is_empty() {
                            let _ = sender.send(Bytes::from(frames));
                        }
                        break 'outer;
                    }
                }
            }
        }
        let usage =
            (total_prompt > 0 || total_completion > 0).then_some((total_prompt, total_completion));
        finish_stream_accounting(
            session.as_ref(),
            &request_id,
            usage,
            final_finish.as_deref(),
            success,
        );
    });
    (receiver, cancel)
}

// ---------------------------------------------------------------------------
// Anthropic Messages SSE translator (incremental)
// ---------------------------------------------------------------------------

enum AnthropicBlock {
    Thinking(usize),
    Text(usize),
    Tool { index: usize, call_index: usize },
}

fn anthropic_error_frames(error: &DialectError) -> String {
    let kind = match error.error_type.as_str() {
        "rate_limit_error" => "rate_limit_error",
        "overloaded_error" => "overloaded_error",
        "invalid_request_error" => "invalid_request_error",
        _ => "api_error",
    };
    let mut mapped = DialectError::new(error.status, kind, &error.message);
    if let Some(code) = error.code.as_deref() {
        mapped = mapped.with_code(code);
    }
    let event = mapped.anthropic_stream_event();
    sse_event_frame(&event.event, &event.data)
}

fn anthropic_frame(event: &NamedEvent) -> String {
    sse_event_frame(&event.event, &event.data)
}

/// Incremental Anthropic Messages event builder.
///
/// Emits `message_start` at the first model event (or at `Done` for an empty
/// answer), opens/closes thinking and text content blocks around the token
/// stream, and finishes with `message_delta` + `message_stop`. The
/// `message_start` usage reports zero output and the prompt count is applied on
/// `message_delta` (the engine reports prompt tokens with its terminal `Done`).
pub struct AnthropicSseTranslator {
    meta: MessageMeta,
    started: bool,
    block: Option<AnthropicBlock>,
    next_index: usize,
    terminal: bool,
    pipeline: StreamPipeline,
    stream_parser: Option<tools::StreamingToolParser>,
    streamed_tool_calls: usize,
    pending_rejected: Option<Value>,
    pending_unread: Option<Value>,
    text_buffer: String,
    pending: String,
    emitted: String,
    markup_hold: bool,
}

impl AnthropicSseTranslator {
    /// Build a translator for one message id/model (plain text/reasoning
    /// stream, no tool-call processing).
    pub fn new(meta: MessageMeta) -> Self {
        Self::with_pipeline(meta, StreamPipeline::default())
    }

    /// Build a translator with a finished-text tool pipeline.
    pub fn with_pipeline(meta: MessageMeta, pipeline: StreamPipeline) -> Self {
        let stream_parser = pipeline.stream_parser();
        Self {
            meta,
            started: false,
            block: None,
            next_index: 0,
            terminal: false,
            pipeline,
            stream_parser,
            streamed_tool_calls: 0,
            pending_rejected: None,
            pending_unread: None,
            text_buffer: String::new(),
            pending: String::new(),
            emitted: String::new(),
            markup_hold: false,
        }
    }

    /// Whether a terminal (`message_stop` or `error`) frame was emitted.
    pub fn is_terminal(&self) -> bool {
        self.terminal
    }

    fn ensure_started(&mut self) -> String {
        if self.started {
            return String::new();
        }
        self.started = true;
        let event = NamedEvent::new(
            "message_start",
            json!({
                "type": "message_start",
                "message": {
                    "id": self.meta.id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.meta.model,
                    "content": [],
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": DialectUsage::default().anthropic_start_usage(),
                }
            }),
        );
        anthropic_frame(&event)
    }

    fn close_block(&mut self) -> String {
        match self.block.take() {
            Some(
                AnthropicBlock::Thinking(index)
                | AnthropicBlock::Text(index)
                | AnthropicBlock::Tool { index, .. },
            ) => anthropic_frame(&NamedEvent::new(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": index}),
            )),
            None => String::new(),
        }
    }

    fn start_block(&mut self, thinking: bool) -> (usize, String) {
        let index = self.next_index;
        self.next_index += 1;
        let (block, start) = if thinking {
            (
                AnthropicBlock::Thinking(index),
                json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                }),
            )
        } else {
            (
                AnthropicBlock::Text(index),
                json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "text", "text": ""},
                }),
            )
        };
        self.block = Some(block);
        (
            index,
            anthropic_frame(&NamedEvent::new("content_block_start", start)),
        )
    }

    fn delta_frames(&mut self, text: &str, thinking: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        if !thinking {
            self.emitted.push_str(text);
        }
        let mut out = self.ensure_started();
        let same_kind = matches!(
            (&self.block, thinking),
            (Some(AnthropicBlock::Thinking(_)), true) | (Some(AnthropicBlock::Text(_)), false)
        );
        if !same_kind {
            out.push_str(&self.close_block());
        }
        let index = if same_kind {
            match &self.block {
                Some(AnthropicBlock::Thinking(index) | AnthropicBlock::Text(index)) => *index,
                Some(AnthropicBlock::Tool { index, .. }) => *index,
                None => 0,
            }
        } else {
            let (index, start) = self.start_block(thinking);
            out.push_str(&start);
            index
        };
        let delta = if thinking {
            json!({"type": "thinking_delta", "thinking": text})
        } else {
            json!({"type": "text_delta", "text": text})
        };
        out.push_str(&anthropic_frame(&NamedEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": delta,
            }),
        )));
        out
    }

    fn stream_event_frames(&mut self, event: tools::StreamingToolEvent) -> String {
        match event {
            tools::StreamingToolEvent::Content(text) => self.delta_frames(&text, false),
            tools::StreamingToolEvent::Reasoning(text) => self.delta_frames(&text, true),
            tools::StreamingToolEvent::ToolStart { index, name } => {
                let mut out = self.ensure_started();
                out.push_str(&self.close_block());
                let block_index = self.next_index;
                self.next_index += 1;
                self.block = Some(AnthropicBlock::Tool {
                    index: block_index,
                    call_index: index,
                });
                out.push_str(&anthropic_frame(&NamedEvent::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": block_index,
                        "content_block": {
                            "type": "tool_use",
                            "id": format!("call_{}", index + 1),
                            "name": name,
                            "input": {},
                        },
                    }),
                )));
                out
            }
            tools::StreamingToolEvent::ToolArgumentsDelta { index, delta } => {
                let Some(AnthropicBlock::Tool {
                    index: block_index,
                    call_index,
                }) = self.block
                else {
                    return String::new();
                };
                if call_index != index {
                    return String::new();
                }
                anthropic_frame(&NamedEvent::new(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": block_index,
                        "delta": {"type": "input_json_delta", "partial_json": delta},
                    }),
                ))
            }
        }
    }

    fn visible_token_frames(&mut self, text: &str) -> String {
        if self.stream_parser.is_some() {
            let events = self
                .stream_parser
                .as_mut()
                .map(|parser| parser.feed(text))
                .unwrap_or_default();
            let mut out = String::new();
            for event in events {
                out.push_str(&self.stream_event_frames(event));
            }
            return out;
        }
        if !self.pipeline.tool_parsing {
            return self.delta_frames(text, false);
        }
        if self.markup_hold {
            self.pending.push_str(text);
            return String::new();
        }
        self.pending.push_str(text);
        let (prefix, rest) =
            split_streamable_text(&self.pending, self.pipeline.recover, &mut self.markup_hold);
        self.pending = rest;
        if prefix.is_empty() {
            String::new()
        } else {
            self.delta_frames(&prefix, false)
        }
    }

    /// Finish one assistant round: flush the parser, emit remaining text or
    /// tool blocks, close the open block, and return parsed calls + raw text.
    pub fn prepare_round(&mut self, finish: &str) -> (String, Vec<ToolCall>, String) {
        let raw = self.text_buffer.clone();
        let finished_events = self
            .stream_parser
            .as_mut()
            .map(|parser| parser.finish())
            .unwrap_or_default();
        let mut out = String::new();
        for event in finished_events {
            out.push_str(&self.stream_event_frames(event));
        }
        self.streamed_tool_calls = self
            .stream_parser
            .as_ref()
            .map(|parser| parser.completed_calls())
            .unwrap_or(0);
        let mut calls: Vec<ToolCall> = Vec::new();
        let mut rejected = None;
        let mut unread = None;
        if self.pipeline.tool_parsing {
            let finalized = tools::finalize_output_auto(
                &self.text_buffer,
                &self.pipeline.tools,
                self.pipeline.recover,
                self.pipeline.declared_only,
                finish,
            );
            let rest = finalized
                .content
                .strip_prefix(&self.emitted)
                .map(str::to_string)
                .unwrap_or_else(|| finalized.content.clone());
            if !rest.is_empty() {
                out.push_str(&self.delta_frames(&rest, false));
            }
            calls = finalized.calls;
            rejected = finalized.rejected_tool_calls;
            unread = finalized.unread_tool_markup;
        } else if !self.pending.is_empty() {
            let pending = std::mem::take(&mut self.pending);
            out.push_str(&self.delta_frames(&pending, false));
        }
        let mut out = self.ensure_started() + &out;
        out.push_str(&self.close_block());
        let all_streamed = self.streamed_tool_calls > 0 && self.streamed_tool_calls == calls.len();
        if !all_streamed {
            for (call_index, call) in calls.iter().enumerate() {
                let index = self.next_index;
                self.next_index += 1;
                let call_id = call
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("call_{}", call_index + 1));
                let arguments =
                    serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_owned());
                out.push_str(&anthropic_frame(&NamedEvent::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "tool_use",
                            "id": call_id,
                            "name": call.name,
                            "input": {},
                        },
                    }),
                )));
                out.push_str(&anthropic_frame(&NamedEvent::new(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": arguments},
                    }),
                )));
                out.push_str(&anthropic_frame(&NamedEvent::new(
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": index}),
                )));
            }
        }
        self.pending_rejected = rejected;
        self.pending_unread = unread;
        (out, calls, raw)
    }

    /// Emit `message_delta` (stop_reason + aggregate usage) and `message_stop`.
    pub fn finish_terminal(
        &mut self,
        finish: &str,
        usage: DialectUsage,
        had_tool_calls: bool,
    ) -> String {
        match anthropic_stop_reason(finish, had_tool_calls, None) {
            Ok(stop_reason) => {
                let mut out = String::new();
                let mut delta_event = json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                    "usage": usage.anthropic_delta_usage(),
                });
                if let Some(marker) = self.pending_rejected.take() {
                    delta_event[crate::compat::REJECTED_TOOL_CALLS_KEY] = marker;
                }
                if let Some(marker) = self.pending_unread.take() {
                    delta_event[crate::compat::UNREAD_TOOL_MARKUP_KEY] = marker;
                }
                out.push_str(&anthropic_frame(&NamedEvent::new(
                    "message_delta",
                    delta_event,
                )));
                out.push_str(&anthropic_frame(&NamedEvent::new(
                    "message_stop",
                    json!({"type": "message_stop"}),
                )));
                self.terminal = true;
                out
            }
            Err(error) => {
                self.terminal = true;
                anthropic_error_frames(&error)
            }
        }
    }

    /// Prepare for the next provider round of a streaming tool loop.
    pub fn reset_round(&mut self) {
        self.text_buffer.clear();
        self.pending.clear();
        self.emitted.clear();
        self.markup_hold = false;
        self.stream_parser = self.pipeline.stream_parser();
        self.streamed_tool_calls = 0;
        self.pending_rejected = None;
        self.pending_unread = None;
        self.block = None;
    }

    fn finish_frames(&mut self, event: &EngineEvent) -> String {
        let EngineEvent::Done {
            finish,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
        } = event
        else {
            return String::new();
        };
        let usage = DialectUsage {
            prompt_tokens: *prompt_tokens,
            completion_tokens: *completion_tokens,
            cached_tokens: *cached_tokens,
            reasoning_tokens: *reasoning_tokens,
        };
        let (mut out, calls, _raw) = self.prepare_round(finish);
        if !self.terminal {
            out.push_str(&self.finish_terminal(finish, usage, !calls.is_empty()));
        }
        out
    }

    /// Translate one engine event into Anthropic SSE frame text.
    pub fn event_frames(&mut self, event: &EngineEvent) -> String {
        if self.terminal {
            return String::new();
        }
        match event {
            EngineEvent::Ping => SSE_KEEPALIVE.to_owned(),
            EngineEvent::Token { text } => {
                self.text_buffer.push_str(text);
                self.visible_token_frames(text)
            }
            EngineEvent::Reasoning { text } => self.delta_frames(text, true),
            EngineEvent::Done { .. } => self.finish_frames(event),
            EngineEvent::Error { message, code } => {
                let error = DialectError::from(engine_error_to_api_error(message, code.as_deref()));
                self.terminal = true;
                anthropic_error_frames(&error)
            }
        }
    }

    /// Frames for a stream that closed without a terminal event.
    pub fn close_without_answer_frames(&mut self) -> String {
        if self.terminal {
            return String::new();
        }
        self.terminal = true;
        let error = DialectError::server_error("the engine ended the request without an answer");
        anthropic_error_frames(&error)
    }
}

/// Spawn the Anthropic SSE relay task with a finished-text tool pipeline.
pub fn spawn_anthropic_sse_with_pipeline(
    mut upstream: EngineEventStream,
    meta: MessageMeta,
    session: Option<Arc<HttpSession>>,
    request_id: String,
    pipeline: StreamPipeline,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    let cancel = upstream.cancellation_token();
    let (sender, receiver) = unbounded_channel();
    tokio::spawn(async move {
        let mut translator = AnthropicSseTranslator::with_pipeline(meta, pipeline);
        let mut usage = None;
        let mut finish_reason: Option<String> = None;
        let mut success = false;
        loop {
            match upstream.recv().await {
                Some(Ok(event)) => {
                    if let Some(counts) = done_usage(&event) {
                        usage = Some(counts);
                    }
                    if let Some(finish) = done_finish(&event) {
                        finish_reason = Some(finish.to_owned());
                    }
                    if matches!(event, EngineEvent::Done { .. }) {
                        success = true;
                    }
                    let frames = translator.event_frames(&event);
                    if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                        break;
                    }
                    if translator.is_terminal() {
                        break;
                    }
                }
                Some(Err(error)) => {
                    let error = DialectError::from(stream_error_to_api_error(&error));
                    let _ = sender.send(Bytes::from(anthropic_error_frames(&error)));
                    break;
                }
                None => {
                    let frames = translator.close_without_answer_frames();
                    if !frames.is_empty() {
                        let _ = sender.send(Bytes::from(frames));
                    }
                    break;
                }
            }
        }
        finish_stream_accounting(
            session.as_ref(),
            &request_id,
            usage,
            finish_reason.as_deref(),
            success,
        );
    });
    (receiver, cancel)
}

/// Spawn the Anthropic SSE relay task (plain text/reasoning stream).
pub fn spawn_anthropic_sse(
    upstream: EngineEventStream,
    meta: MessageMeta,
    session: Option<Arc<HttpSession>>,
    request_id: String,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    spawn_anthropic_sse_with_pipeline(
        upstream,
        meta,
        session,
        request_id,
        StreamPipeline::default(),
    )
}

/// Spawn the Anthropic SSE relay with a server-side streaming tool loop.
pub fn spawn_anthropic_sse_tool_loop(
    provider: EngineStreamProvider,
    mut engine_request: EngineRequest,
    registry: Arc<tools::ToolRegistry>,
    meta: MessageMeta,
    session: Option<Arc<HttpSession>>,
    request_id: String,
    pipeline: StreamPipeline,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    let cancel = CancellationToken::new();
    let task_cancel = cancel.clone();
    let (sender, receiver) = unbounded_channel();
    tokio::spawn(async move {
        let mut translator = AnthropicSseTranslator::with_pipeline(meta, pipeline);
        let mut total_prompt = 0u64;
        let mut total_completion = 0u64;
        let mut total_cached = 0u64;
        let mut total_reasoning = 0u64;
        let mut rounds = 0usize;
        let mut success = false;
        let mut final_finish: Option<String> = None;
        'outer: loop {
            let mut upstream = provider(engine_request.clone(), task_cancel.clone());
            loop {
                match upstream.recv().await {
                    Some(Ok(event)) => {
                        if let EngineEvent::Done {
                            finish,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            reasoning_tokens,
                        } = &event
                        {
                            total_prompt = total_prompt.saturating_add(*prompt_tokens);
                            total_completion = total_completion.saturating_add(*completion_tokens);
                            total_cached = total_cached.saturating_add(*cached_tokens);
                            total_reasoning = total_reasoning.saturating_add(*reasoning_tokens);
                            let (frames, calls, raw) = translator.prepare_round(finish);
                            if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                                break 'outer;
                            }
                            if translator.is_terminal() {
                                break 'outer;
                            }
                            if !calls.is_empty() && rounds + 1 < registry.max_rounds() {
                                let results = registry.call_all(&calls);
                                tools::append_tool_round(&mut engine_request, &raw, &results);
                                translator.reset_round();
                                rounds += 1;
                                continue 'outer;
                            }
                            let usage = DialectUsage {
                                prompt_tokens: total_prompt,
                                completion_tokens: total_completion,
                                cached_tokens: total_cached,
                                reasoning_tokens: total_reasoning,
                            };
                            let frames =
                                translator.finish_terminal(finish, usage, !calls.is_empty());
                            if !frames.is_empty() {
                                let _ = sender.send(Bytes::from(frames));
                            }
                            success = true;
                            final_finish = Some(finish.clone());
                            break 'outer;
                        }
                        let frames = translator.event_frames(&event);
                        if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                            break 'outer;
                        }
                        if translator.is_terminal() {
                            break 'outer;
                        }
                    }
                    Some(Err(error)) => {
                        let error = DialectError::from(stream_error_to_api_error(&error));
                        let _ = sender.send(Bytes::from(anthropic_error_frames(&error)));
                        break 'outer;
                    }
                    None => {
                        let frames = translator.close_without_answer_frames();
                        if !frames.is_empty() {
                            let _ = sender.send(Bytes::from(frames));
                        }
                        break 'outer;
                    }
                }
            }
        }
        let usage =
            (total_prompt > 0 || total_completion > 0).then_some((total_prompt, total_completion));
        finish_stream_accounting(
            session.as_ref(),
            &request_id,
            usage,
            final_finish.as_deref(),
            success,
        );
    });
    (receiver, cancel)
}

// ---------------------------------------------------------------------------
// OpenAI Responses SSE translator (incremental)
// ---------------------------------------------------------------------------

enum ResponsesOpenItem {
    Reasoning {
        item_id: String,
        output_index: usize,
        text: String,
    },
    Message {
        item_id: String,
        output_index: usize,
        text: String,
    },
    ToolCall {
        call_index: usize,
        item_id: String,
        output_index: usize,
        call_id: String,
        name: String,
        namespace: Option<String>,
        arguments: String,
    },
}

/// Incremental OpenAI Responses typed-event builder for text/reasoning output.
///
/// Mirrors [`crate::dialects::responses_events_from_result`] for the event
/// subset the engine bridge can produce: `response.created`,
/// `response.in_progress`, reasoning/message item and delta events, and
/// `response.completed` / `response.incomplete`. `response.failed` carries
/// engine/service failures. Tool-call events are not produced because the
/// engine event stream has no tool-call event.
pub struct ResponsesSseTranslator {
    request: ResponsesRequest,
    meta: ResponseMeta,
    started: bool,
    sequence: u64,
    output_items: Vec<Value>,
    open: Option<ResponsesOpenItem>,
    terminal: bool,
    pipeline: StreamPipeline,
    stream_parser: Option<tools::StreamingToolParser>,
    streamed_tool_calls: usize,
    text_buffer: String,
    pending: String,
    emitted: String,
    markup_hold: bool,
    rejected_tool_calls: Option<Value>,
    unread_tool_markup: Option<Value>,
}

impl ResponsesSseTranslator {
    /// Build a translator for one normalized Responses request (plain
    /// text/reasoning stream, no tool-call or structured-output processing).
    pub fn new(request: ResponsesRequest, meta: ResponseMeta) -> Self {
        Self::with_pipeline(request, meta, StreamPipeline::default())
    }

    /// Build a translator with a finished-text tool/structured pipeline.
    pub fn with_pipeline(
        request: ResponsesRequest,
        meta: ResponseMeta,
        pipeline: StreamPipeline,
    ) -> Self {
        let stream_parser = if pipeline.tool_parsing
            && !pipeline.tools.is_empty()
            && request
                .tools
                .iter()
                .all(|tool| matches!(&tool.kind, crate::dialects::DialectToolKind::Function))
        {
            pipeline.stream_parser()
        } else {
            None
        };
        Self {
            request,
            meta,
            started: false,
            sequence: 0,
            output_items: Vec::new(),
            open: None,
            terminal: false,
            pipeline,
            stream_parser,
            streamed_tool_calls: 0,
            text_buffer: String::new(),
            pending: String::new(),
            emitted: String::new(),
            markup_hold: false,
            rejected_tool_calls: None,
            unread_tool_markup: None,
        }
    }

    /// Whether a terminal event (`response.completed`,
    /// `response.incomplete` or `response.failed`) was emitted.
    pub fn is_terminal(&self) -> bool {
        self.terminal
    }

    fn next_sequence(&mut self) -> u64 {
        let current = self.sequence;
        self.sequence = self.sequence.saturating_add(1);
        current
    }

    fn typed(&mut self, kind: &str, mut fields: Value) -> String {
        let sequence = self.next_sequence();
        if let Some(object) = fields.as_object_mut() {
            object.insert("type".to_owned(), Value::String(kind.to_owned()));
            object.insert("sequence_number".to_owned(), Value::from(sequence));
        }
        sse_event_frame(kind, &fields)
    }

    fn ensure_started(&mut self) -> String {
        if self.started {
            return String::new();
        }
        self.started = true;
        let base = responses_base_response(&self.request, &self.meta);
        let mut out = self.typed("response.created", json!({"response": base}));
        out.push_str(&self.typed("response.in_progress", json!({"response": base})));
        out
    }

    fn close_open(&mut self) -> String {
        let Some(open) = self.open.take() else {
            return String::new();
        };
        let mut out = String::new();
        match open {
            ResponsesOpenItem::Reasoning {
                item_id,
                output_index,
                text,
            } => {
                out.push_str(&self.typed(
                    "response.reasoning_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                ));
                let item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": text}],
                });
                out.push_str(&self.typed(
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": item}),
                ));
                self.output_items.push(item);
            }
            ResponsesOpenItem::Message {
                item_id,
                output_index,
                text,
            } => {
                out.push_str(&self.typed(
                    "response.output_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                        "logprobs": [],
                    }),
                ));
                let part = json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                    "logprobs": [],
                });
                out.push_str(&self.typed(
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                ));
                let item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [part],
                });
                out.push_str(&self.typed(
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": item}),
                ));
                self.output_items.push(item);
            }
            ResponsesOpenItem::ToolCall {
                item_id,
                output_index,
                call_id,
                name,
                namespace,
                arguments,
                ..
            } => {
                out.push_str(&self.typed(
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "name": name,
                        "arguments": arguments,
                    }),
                ));
                let mut item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                });
                if let Some(namespace) = namespace {
                    item["namespace"] = Value::String(namespace);
                }
                out.push_str(&self.typed(
                    "response.output_item.done",
                    json!({"output_index": output_index, "item": item}),
                ));
                self.output_items.push(item);
            }
        }
        out
    }

    fn derive_item_id(&self, prefix: &str) -> String {
        let suffix = self.meta.id.strip_prefix("resp_").unwrap_or(&self.meta.id);
        format!("{prefix}_{suffix}")
    }

    fn text_frames(&mut self, text: &str, reasoning: bool) -> String {
        if text.is_empty() {
            return String::new();
        }
        if !reasoning {
            self.emitted.push_str(text);
        }
        let mut out = self.ensure_started();
        let same_kind = matches!(
            (&self.open, reasoning),
            (Some(ResponsesOpenItem::Reasoning { .. }), true)
                | (Some(ResponsesOpenItem::Message { .. }), false)
        );
        if !same_kind {
            out.push_str(&self.close_open());
        }
        if !same_kind {
            let output_index = self.output_items.len();
            if reasoning {
                let item_id = self.derive_item_id("rs");
                let item = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                    "content": [{"type": "reasoning_text", "text": ""}],
                });
                out.push_str(&self.typed(
                    "response.output_item.added",
                    json!({"output_index": output_index, "item": item}),
                ));
                self.open = Some(ResponsesOpenItem::Reasoning {
                    item_id,
                    output_index,
                    text: String::new(),
                });
            } else {
                let item_id = self.derive_item_id("msg");
                let item = json!({
                    "id": item_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                });
                out.push_str(&self.typed(
                    "response.output_item.added",
                    json!({"output_index": output_index, "item": item}),
                ));
                out.push_str(&self.typed(
                    "response.content_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": {
                            "type": "output_text",
                            "text": "",
                            "annotations": [],
                            "logprobs": [],
                        },
                    }),
                ));
                self.open = Some(ResponsesOpenItem::Message {
                    item_id,
                    output_index,
                    text: String::new(),
                });
            }
        }
        let delta = match &mut self.open {
            Some(ResponsesOpenItem::Reasoning {
                item_id,
                output_index,
                text: current,
            }) => {
                current.push_str(text);
                Some((
                    "response.reasoning_text.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": text,
                    }),
                ))
            }
            Some(ResponsesOpenItem::Message {
                item_id,
                output_index,
                text: current,
            }) => {
                current.push_str(text);
                Some((
                    "response.output_text.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": text,
                        "logprobs": [],
                    }),
                ))
            }
            Some(ResponsesOpenItem::ToolCall { .. }) | None => None,
        };
        if let Some((kind, fields)) = delta {
            out.push_str(&self.typed(kind, fields));
        }
        out
    }

    fn stream_event_frames(&mut self, event: tools::StreamingToolEvent) -> String {
        match event {
            tools::StreamingToolEvent::Content(text) => {
                if self.pipeline.structured.is_some() {
                    String::new()
                } else {
                    self.text_frames(&text, false)
                }
            }
            tools::StreamingToolEvent::Reasoning(text) => {
                if self.pipeline.structured.is_some() {
                    String::new()
                } else {
                    self.text_frames(&text, true)
                }
            }
            tools::StreamingToolEvent::ToolStart { index, name } => {
                let mut out = self.ensure_started();
                out.push_str(&self.close_open());
                let output_index = self.output_items.len();
                let definition = self.request.tools.iter().find(|tool| tool.name == name);
                let namespace = definition.and_then(|tool| tool.namespace.clone());
                let output_name = definition
                    .map(|tool| tool.response_name().to_owned())
                    .unwrap_or_else(|| name.clone());
                let call_id = format!("call_{}", index + 1);
                let base_item_id = self.derive_item_id("fc");
                let item_id = if index == 0 {
                    base_item_id
                } else {
                    format!("{base_item_id}_{index}")
                };
                let mut open_item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": call_id,
                    "name": output_name,
                    "arguments": "",
                });
                if let Some(namespace) = &namespace {
                    open_item["namespace"] = Value::String(namespace.clone());
                }
                out.push_str(&self.typed(
                    "response.output_item.added",
                    json!({"output_index": output_index, "item": open_item}),
                ));
                self.open = Some(ResponsesOpenItem::ToolCall {
                    call_index: index,
                    item_id,
                    output_index,
                    call_id,
                    name: output_name,
                    namespace,
                    arguments: String::new(),
                });
                out
            }
            tools::StreamingToolEvent::ToolArgumentsDelta { index, delta } => {
                let (item_id, output_index) = {
                    let Some(ResponsesOpenItem::ToolCall {
                        call_index,
                        item_id,
                        output_index,
                        arguments,
                        ..
                    }) = &mut self.open
                    else {
                        return String::new();
                    };
                    if *call_index != index {
                        return String::new();
                    }
                    arguments.push_str(&delta);
                    (item_id.clone(), *output_index)
                };
                self.typed(
                    "response.function_call_arguments.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": delta,
                    }),
                )
            }
        }
    }

    fn visible_token_frames(&mut self, text: &str) -> String {
        if self.stream_parser.is_some() {
            let events = self
                .stream_parser
                .as_mut()
                .map(|parser| parser.feed(text))
                .unwrap_or_default();
            let mut out = String::new();
            for event in events {
                out.push_str(&self.stream_event_frames(event));
            }
            return out;
        }
        if self.pipeline.structured.is_some() {
            return String::new();
        }
        if !self.pipeline.tool_parsing {
            return self.text_frames(text, false);
        }
        if self.markup_hold {
            self.pending.push_str(text);
            return String::new();
        }
        self.pending.push_str(text);
        let (prefix, rest) =
            split_streamable_text(&self.pending, self.pipeline.recover, &mut self.markup_hold);
        self.pending = rest;
        if prefix.is_empty() {
            String::new()
        } else {
            self.text_frames(&prefix, false)
        }
    }

    fn snapshot(&self) -> Value {
        let mut response = responses_base_response(&self.request, &self.meta);
        response["output"] = Value::Array(self.output_items.clone());
        if let Some(marker) = &self.rejected_tool_calls {
            response[crate::compat::REJECTED_TOOL_CALLS_KEY] = marker.clone();
        }
        if let Some(marker) = &self.unread_tool_markup {
            response[crate::compat::UNREAD_TOOL_MARKUP_KEY] = marker.clone();
        }
        response
    }

    fn failed_frames(&mut self, message: &str, code: &str) -> String {
        let snapshot = self.snapshot();
        let sequence = self.next_sequence();
        let event = responses_failed_event(&snapshot, sequence, message, code);
        sse_event_frame(&event.event, &event.data)
    }

    fn emit_tool_call_items(&mut self, calls: &[ToolCall]) -> String {
        let mut out = String::new();
        for (call_index, call) in calls.iter().enumerate() {
            let output_index = self.output_items.len();
            let definition = self
                .request
                .tools
                .iter()
                .find(|tool| tool.name == call.name);
            let kind = definition
                .map(|tool| tool.kind)
                .unwrap_or(crate::dialects::DialectToolKind::Function);
            let namespace = definition.and_then(|tool| tool.namespace.clone());
            let output_name = definition
                .map(|tool| tool.response_name().to_owned())
                .unwrap_or_else(|| call.name.clone());
            let call_id = call
                .id
                .clone()
                .unwrap_or_else(|| format!("call_{}", call_index + 1));
            let prefix = match kind {
                crate::dialects::DialectToolKind::Function => "fc",
                crate::dialects::DialectToolKind::Custom => "ctc",
                crate::dialects::DialectToolKind::ToolSearch => "tsc",
            };
            let base_item_id = self.derive_item_id(prefix);
            let item_id = if call_index == 0 {
                base_item_id
            } else {
                format!("{base_item_id}_{call_index}")
            };
            match kind {
                crate::dialects::DialectToolKind::Custom => {
                    let input = call
                        .arguments
                        .get("input")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| {
                            crate::template::python_json_dumps(&Value::Object(
                                call.arguments.clone(),
                            ))
                        });
                    let mut open_item = json!({
                        "id": item_id,
                        "type": "custom_tool_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "name": output_name,
                        "input": "",
                    });
                    if let Some(namespace) = &namespace {
                        open_item["namespace"] = Value::String(namespace.clone());
                    }
                    out.push_str(&self.typed(
                        "response.output_item.added",
                        json!({"output_index": output_index, "item": open_item}),
                    ));
                    out.push_str(&self.typed(
                        "response.custom_tool_call_input.delta",
                        json!({"item_id": item_id, "output_index": output_index, "delta": input}),
                    ));
                    out.push_str(&self.typed(
                        "response.custom_tool_call_input.done",
                        json!({"item_id": item_id, "output_index": output_index, "input": input}),
                    ));
                    let mut item = json!({
                        "id": item_id,
                        "type": "custom_tool_call",
                        "status": "completed",
                        "call_id": call_id,
                        "name": output_name,
                        "input": input,
                    });
                    if let Some(namespace) = &namespace {
                        item["namespace"] = Value::String(namespace.clone());
                    }
                    out.push_str(&self.typed(
                        "response.output_item.done",
                        json!({"output_index": output_index, "item": item}),
                    ));
                    self.output_items.push(item);
                }
                crate::dialects::DialectToolKind::ToolSearch => {
                    let open_item = json!({
                        "id": item_id,
                        "type": "tool_search_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "execution": "client",
                        "arguments": {},
                    });
                    out.push_str(&self.typed(
                        "response.output_item.added",
                        json!({"output_index": output_index, "item": open_item}),
                    ));
                    let arguments = Value::Object(call.arguments.clone());
                    let item = json!({
                        "id": item_id,
                        "type": "tool_search_call",
                        "status": "completed",
                        "call_id": call_id,
                        "execution": "client",
                        "arguments": arguments,
                    });
                    out.push_str(&self.typed(
                        "response.output_item.done",
                        json!({"output_index": output_index, "item": item}),
                    ));
                    self.output_items.push(item);
                }
                crate::dialects::DialectToolKind::Function => {
                    let arguments =
                        serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_owned());
                    let mut open_item = json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "name": output_name,
                        "arguments": "",
                    });
                    if let Some(namespace) = &namespace {
                        open_item["namespace"] = Value::String(namespace.clone());
                    }
                    out.push_str(&self.typed(
                        "response.output_item.added",
                        json!({"output_index": output_index, "item": open_item}),
                    ));
                    out.push_str(&self.typed(
                        "response.function_call_arguments.delta",
                        json!({"item_id": item_id, "output_index": output_index, "delta": arguments}),
                    ));
                    out.push_str(&self.typed(
                        "response.function_call_arguments.done",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "name": output_name,
                            "arguments": arguments,
                        }),
                    ));
                    let mut item = json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "completed",
                        "call_id": call_id,
                        "name": output_name,
                        "arguments": arguments,
                    });
                    if let Some(namespace) = &namespace {
                        item["namespace"] = Value::String(namespace.clone());
                    }
                    out.push_str(&self.typed(
                        "response.output_item.done",
                        json!({"output_index": output_index, "item": item}),
                    ));
                    self.output_items.push(item);
                }
            }
        }
        out
    }

    /// Finish one assistant round: flush the parser, emit remaining content,
    /// close the open output item and emit any finished-text fallback tool
    /// items. Returns frames, parsed calls and the raw assistant text.
    pub fn prepare_round(&mut self, finish: &str) -> (String, Vec<ToolCall>, String) {
        let raw = self.text_buffer.clone();
        let finished_events = self
            .stream_parser
            .as_mut()
            .map(|parser| parser.finish())
            .unwrap_or_default();
        let mut out = String::new();
        for event in finished_events {
            out.push_str(&self.stream_event_frames(event));
        }
        self.streamed_tool_calls = self
            .stream_parser
            .as_ref()
            .map(|parser| parser.completed_calls())
            .unwrap_or(0);
        let mut calls: Vec<ToolCall> = Vec::new();
        let structured_calls = if self.pipeline.structured.is_some() && self.pipeline.tool_parsing {
            tools::finalize_output_auto(
                &self.text_buffer,
                &self.pipeline.tools,
                self.pipeline.recover,
                self.pipeline.declared_only,
                finish,
            )
            .calls
        } else {
            Vec::new()
        };
        let validate_structured = self.pipeline.structured.is_some() && structured_calls.is_empty();
        if validate_structured {
            let format = self
                .pipeline
                .structured
                .clone()
                .unwrap_or_else(|| unreachable!("structured format checked above"));
            match tools::validate_structured_output(&format, &self.text_buffer, finish) {
                Ok(canonical) => {
                    out.push_str(&self.text_frames(&canonical, false));
                }
                Err(error) => {
                    let mut failed = self.ensure_started();
                    failed.push_str(&self.failed_frames(&error.0, "structured_output_failed"));
                    self.terminal = true;
                    return (failed, Vec::new(), raw);
                }
            }
        } else if self.pipeline.tool_parsing {
            let finalized = tools::finalize_output_auto(
                &self.text_buffer,
                &self.pipeline.tools,
                self.pipeline.recover,
                self.pipeline.declared_only,
                finish,
            );
            let rest = finalized
                .content
                .strip_prefix(&self.emitted)
                .map(str::to_string)
                .unwrap_or_else(|| finalized.content.clone());
            if !rest.is_empty() {
                out.push_str(&self.text_frames(&rest, false));
            }
            self.rejected_tool_calls = finalized.rejected_tool_calls;
            self.unread_tool_markup = finalized.unread_tool_markup;
            calls = finalized.calls;
        } else if !self.pending.is_empty() {
            let pending = std::mem::take(&mut self.pending);
            out.push_str(&self.text_frames(&pending, false));
        }
        let mut out = self.ensure_started() + &out;
        out.push_str(&self.close_open());
        let all_streamed = self.streamed_tool_calls > 0 && self.streamed_tool_calls == calls.len();
        if !calls.is_empty() && !all_streamed {
            out.push_str(&self.emit_tool_call_items(&calls));
        }
        (out, calls, raw)
    }

    /// Emit `response.completed` / `response.incomplete` (or `failed`) with
    /// the aggregate usage over every tool-loop round.
    pub fn finish_terminal(
        &mut self,
        finish: &str,
        usage: DialectUsage,
        _had_tool_calls: bool,
    ) -> String {
        let finish = match responses_finish(finish) {
            Ok(finish) => finish,
            Err(error) => {
                self.terminal = true;
                return self.failed_frames(&error.message, "server_error");
            }
        };
        let mut response = self.snapshot();
        response["usage"] = usage.responses_usage();
        let (event_name, _status) = match finish {
            ResponsesFinish::Completed => {
                response["status"] = Value::String("completed".to_owned());
                response["completed_at"] = Value::from(self.meta.completed_at);
                ("response.completed", "completed")
            }
            ResponsesFinish::Incomplete => {
                response["status"] = Value::String("incomplete".to_owned());
                response["incomplete_details"] = json!({"reason": "max_output_tokens"});
                ("response.incomplete", "incomplete")
            }
        };
        self.terminal = true;
        self.typed(event_name, json!({"response": response}))
    }

    /// Prepare for the next provider round in a server-side tool loop.
    pub fn reset_round(&mut self) {
        self.text_buffer.clear();
        self.pending.clear();
        self.emitted.clear();
        self.markup_hold = false;
        self.stream_parser = self.pipeline.stream_parser();
        self.streamed_tool_calls = 0;
        self.open = None;
        self.rejected_tool_calls = None;
        self.unread_tool_markup = None;
    }

    fn finish_frames(&mut self, event: &EngineEvent) -> String {
        let EngineEvent::Done {
            finish,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            reasoning_tokens,
        } = event
        else {
            return String::new();
        };
        let usage = DialectUsage {
            prompt_tokens: *prompt_tokens,
            completion_tokens: *completion_tokens,
            cached_tokens: *cached_tokens,
            reasoning_tokens: *reasoning_tokens,
        };
        let (mut out, calls, _raw) = self.prepare_round(finish);
        if !self.terminal {
            out.push_str(&self.finish_terminal(finish, usage, !calls.is_empty()));
        }
        out
    }

    /// Translate one engine event into Responses SSE frame text.
    pub fn event_frames(&mut self, event: &EngineEvent) -> String {
        if self.terminal {
            return String::new();
        }
        match event {
            EngineEvent::Ping => SSE_KEEPALIVE.to_owned(),
            EngineEvent::Token { text } => {
                self.text_buffer.push_str(text);
                self.visible_token_frames(text)
            }
            EngineEvent::Reasoning { text } => self.text_frames(text, true),
            EngineEvent::Done { .. } => self.finish_frames(event),
            EngineEvent::Error { message, code } => {
                let api_error = engine_error_to_api_error(message, code.as_deref());
                let code = api_error.code.as_deref().unwrap_or("server_error");
                let mut out = self.ensure_started();
                out.push_str(&self.failed_frames(&api_error.message, code));
                self.terminal = true;
                out
            }
        }
    }

    fn stream_error_frames(&mut self, error: &DialectError) -> String {
        let code = error.code.as_deref().unwrap_or("server_error");
        let mut out = self.ensure_started();
        out.push_str(&self.failed_frames(&error.message, code));
        self.terminal = true;
        out
    }

    /// Frames for a stream that closed without a terminal event.
    pub fn close_without_answer_frames(&mut self) -> String {
        if self.terminal {
            return String::new();
        }
        let mut out = self.ensure_started();
        out.push_str(&self.failed_frames(
            "the engine ended the request without an answer",
            "server_error",
        ));
        self.terminal = true;
        out
    }
}

/// Spawn the Responses SSE relay task with a finished-text tool/structured
/// pipeline.
pub fn spawn_responses_sse_with_pipeline(
    mut upstream: EngineEventStream,
    request: ResponsesRequest,
    meta: ResponseMeta,
    session: Option<Arc<HttpSession>>,
    request_id: String,
    pipeline: StreamPipeline,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    let cancel = upstream.cancellation_token();
    let (sender, receiver) = unbounded_channel();
    tokio::spawn(async move {
        let mut translator = ResponsesSseTranslator::with_pipeline(request, meta, pipeline);
        let mut usage = None;
        let mut finish_reason: Option<String> = None;
        let mut success = false;
        loop {
            match upstream.recv().await {
                Some(Ok(event)) => {
                    if let Some(counts) = done_usage(&event) {
                        usage = Some(counts);
                    }
                    if let Some(finish) = done_finish(&event) {
                        finish_reason = Some(finish.to_owned());
                    }
                    if matches!(event, EngineEvent::Done { .. }) {
                        success = true;
                    }
                    let frames = translator.event_frames(&event);
                    if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                        break;
                    }
                    if translator.is_terminal() {
                        break;
                    }
                }
                Some(Err(error)) => {
                    let error = DialectError::from(stream_error_to_api_error(&error));
                    let frames = translator.stream_error_frames(&error);
                    if !frames.is_empty() {
                        let _ = sender.send(Bytes::from(frames));
                    }
                    break;
                }
                None => {
                    let frames = translator.close_without_answer_frames();
                    if !frames.is_empty() {
                        let _ = sender.send(Bytes::from(frames));
                    }
                    break;
                }
            }
        }
        finish_stream_accounting(
            session.as_ref(),
            &request_id,
            usage,
            finish_reason.as_deref(),
            success,
        );
    });
    (receiver, cancel)
}

/// Spawn the Responses SSE relay task (plain text/reasoning stream).
pub fn spawn_responses_sse(
    upstream: EngineEventStream,
    request: ResponsesRequest,
    meta: ResponseMeta,
    session: Option<Arc<HttpSession>>,
    request_id: String,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    spawn_responses_sse_with_pipeline(
        upstream,
        request,
        meta,
        session,
        request_id,
        StreamPipeline::default(),
    )
}

/// Spawn the Responses SSE relay with a server-side streaming tool loop.
#[allow(clippy::too_many_arguments)]
pub fn spawn_responses_sse_tool_loop(
    provider: EngineStreamProvider,
    mut engine_request: EngineRequest,
    registry: Arc<tools::ToolRegistry>,
    request: ResponsesRequest,
    meta: ResponseMeta,
    session: Option<Arc<HttpSession>>,
    request_id: String,
    pipeline: StreamPipeline,
) -> (UnboundedReceiver<Bytes>, CancellationToken) {
    let cancel = CancellationToken::new();
    let task_cancel = cancel.clone();
    let (sender, receiver) = unbounded_channel();
    tokio::spawn(async move {
        let mut translator = ResponsesSseTranslator::with_pipeline(request, meta, pipeline);
        let mut total_prompt = 0u64;
        let mut total_completion = 0u64;
        let mut total_cached = 0u64;
        let mut total_reasoning = 0u64;
        let mut rounds = 0usize;
        let mut success = false;
        let mut final_finish: Option<String> = None;
        'outer: loop {
            let mut upstream = provider(engine_request.clone(), task_cancel.clone());
            loop {
                match upstream.recv().await {
                    Some(Ok(event)) => {
                        if let EngineEvent::Done {
                            finish,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            reasoning_tokens,
                        } = &event
                        {
                            total_prompt = total_prompt.saturating_add(*prompt_tokens);
                            total_completion = total_completion.saturating_add(*completion_tokens);
                            total_cached = total_cached.saturating_add(*cached_tokens);
                            total_reasoning = total_reasoning.saturating_add(*reasoning_tokens);
                            let (frames, calls, raw) = translator.prepare_round(finish);
                            if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                                break 'outer;
                            }
                            if translator.is_terminal() {
                                break 'outer;
                            }
                            if !calls.is_empty() && rounds + 1 < registry.max_rounds() {
                                let results = registry.call_all(&calls);
                                tools::append_tool_round(&mut engine_request, &raw, &results);
                                translator.reset_round();
                                rounds += 1;
                                continue 'outer;
                            }
                            let usage = DialectUsage {
                                prompt_tokens: total_prompt,
                                completion_tokens: total_completion,
                                cached_tokens: total_cached,
                                reasoning_tokens: total_reasoning,
                            };
                            let frames =
                                translator.finish_terminal(finish, usage, !calls.is_empty());
                            if !frames.is_empty() {
                                let _ = sender.send(Bytes::from(frames));
                            }
                            success = true;
                            final_finish = Some(finish.clone());
                            break 'outer;
                        }
                        let frames = translator.event_frames(&event);
                        if !frames.is_empty() && sender.send(Bytes::from(frames)).is_err() {
                            break 'outer;
                        }
                        if translator.is_terminal() {
                            break 'outer;
                        }
                    }
                    Some(Err(error)) => {
                        let error = DialectError::from(stream_error_to_api_error(&error));
                        let frames = translator.stream_error_frames(&error);
                        let _ = sender.send(Bytes::from(frames));
                        break 'outer;
                    }
                    None => {
                        let frames = translator.close_without_answer_frames();
                        if !frames.is_empty() {
                            let _ = sender.send(Bytes::from(frames));
                        }
                        break 'outer;
                    }
                }
            }
        }
        let usage =
            (total_prompt > 0 || total_completion > 0).then_some((total_prompt, total_completion));
        finish_stream_accounting(
            session.as_ref(),
            &request_id,
            usage,
            final_finish.as_deref(),
            success,
        );
    });
    (receiver, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn responses_request() -> ResponsesRequest {
        ResponsesRequest {
            model: None,
            instructions: None,
            messages: vec![crate::api::ChatMessage {
                role: "user".to_owned(),
                content: "hi".to_owned(),
                ..Default::default()
            }],
            tools: Vec::new(),
            skipped_tools: Vec::new(),
            tool_choice: Default::default(),
            parallel_tool_calls: None,
            max_output_tokens: None,
            temperature: None,
            top_p: None,
            stream: false,
            reasoning: None,
            text: None,
            metadata: None,
        }
    }

    #[test]
    fn openai_translator_emits_incremental_chunks() {
        let meta = CompletionMeta::new("chatcmpl-test", 1_700_000_000, "qwen-test");
        let mut translator = OpenAiSseTranslator::new(meta, true);
        let first = translator.event_frames(&EngineEvent::Token {
            text: "Hel".to_owned(),
        });
        assert!(first.contains(r#""role":"assistant""#), "frames: {first}");
        assert!(first.contains(r#""content":"Hel""#), "frames: {first}");
        let second = translator.event_frames(&EngineEvent::Token {
            text: "lo".to_owned(),
        });
        assert!(second.contains(r#""content":"lo""#), "frames: {second}");
        assert!(
            !second.contains(r#""role":"assistant""#),
            "frames: {second}"
        );
        let done = translator.event_frames(&EngineEvent::Done {
            finish: "stop".to_owned(),
            prompt_tokens: 3,
            completion_tokens: 2,
            cached_tokens: 0,
            reasoning_tokens: 0,
        });
        assert!(done.contains(r#""finish_reason":"stop""#), "frames: {done}");
        assert!(done.contains(r#""choices":[]"#), "frames: {done}");
        assert!(done.ends_with("data: [DONE]\n\n"), "frames: {done}");
        assert!(translator.is_terminal());
    }

    #[test]
    fn anthropic_translator_emits_message_events_per_token() {
        let mut translator = AnthropicSseTranslator::new(MessageMeta::new("msg_test", "m"));
        let first = translator.event_frames(&EngineEvent::Token {
            text: "Hel".to_owned(),
        });
        assert!(first.contains("event: message_start\n"), "frames: {first}");
        assert!(
            first.contains("event: content_block_start\n"),
            "frames: {first}"
        );
        assert!(first.contains(r#""text":"Hel""#), "frames: {first}");
        let second = translator.event_frames(&EngineEvent::Token {
            text: "lo".to_owned(),
        });
        assert!(second.contains(r#""text":"lo""#), "frames: {second}");
        assert!(!second.contains("message_start"), "frames: {second}");
        let done = translator.event_frames(&EngineEvent::Done {
            finish: "stop".to_owned(),
            prompt_tokens: 7,
            completion_tokens: 2,
            cached_tokens: 0,
            reasoning_tokens: 0,
        });
        assert!(
            done.contains("event: content_block_stop\n"),
            "frames: {done}"
        );
        assert!(done.contains("event: message_delta\n"), "frames: {done}");
        assert!(done.contains("event: message_stop\n"), "frames: {done}");
        assert!(translator.is_terminal());
    }

    #[test]
    fn responses_translator_emits_typed_events_per_token() {
        let meta = ResponseMeta::new("resp_test", "m", 10, 11);
        let mut translator = ResponsesSseTranslator::new(responses_request(), meta);
        let first = translator.event_frames(&EngineEvent::Token {
            text: "Hel".to_owned(),
        });
        assert!(
            first.contains("event: response.created\n"),
            "frames: {first}"
        );
        assert!(
            first.contains("event: response.in_progress\n"),
            "frames: {first}"
        );
        assert!(
            first.contains("event: response.output_item.added\n"),
            "frames: {first}"
        );
        assert!(
            first.contains("event: response.content_part.added\n"),
            "frames: {first}"
        );
        assert!(
            first.contains("event: response.output_text.delta\n"),
            "frames: {first}"
        );
        assert!(first.contains(r#""delta":"Hel""#), "frames: {first}");
        let second = translator.event_frames(&EngineEvent::Token {
            text: "lo".to_owned(),
        });
        assert!(second.contains(r#""delta":"lo""#), "frames: {second}");
        assert!(!second.contains("response.created"), "frames: {second}");
        let done = translator.event_frames(&EngineEvent::Done {
            finish: "stop".to_owned(),
            prompt_tokens: 7,
            completion_tokens: 2,
            cached_tokens: 0,
            reasoning_tokens: 0,
        });
        assert!(
            done.contains("event: response.output_text.done\n"),
            "frames: {done}"
        );
        assert!(
            done.contains("event: response.output_item.done\n"),
            "frames: {done}"
        );
        assert!(
            done.contains("event: response.completed\n"),
            "frames: {done}"
        );
        assert!(done.contains(r#""total_tokens":9"#), "frames: {done}");
        assert!(translator.is_terminal());
    }

    #[test]
    fn translators_report_error_frames() {
        let mut openai =
            OpenAiSseTranslator::new(CompletionMeta::new("chatcmpl-test", 0, "m"), false);
        let frames = openai.event_frames(&EngineEvent::Error {
            message: "boom".to_owned(),
            code: None,
        });
        assert!(frames.contains(r#""message":"boom""#), "frames: {frames}");
        assert!(frames.ends_with("data: [DONE]\n\n"), "frames: {frames}");

        let mut anthropic = AnthropicSseTranslator::new(MessageMeta::new("msg_test", "m"));
        let frames = anthropic.event_frames(&EngineEvent::Error {
            message: "boom".to_owned(),
            code: None,
        });
        assert!(frames.contains("event: error\n"), "frames: {frames}");
        assert!(frames.contains("boom"), "frames: {frames}");

        let mut responses = ResponsesSseTranslator::new(
            responses_request(),
            ResponseMeta::new("resp_test", "m", 0, 0),
        );
        let frames = responses.event_frames(&EngineEvent::Error {
            message: "boom".to_owned(),
            code: None,
        });
        assert!(
            frames.contains("event: response.failed\n"),
            "frames: {frames}"
        );
        assert!(frames.contains(r#""status":"failed""#), "frames: {frames}");
    }

    fn lookup_pipeline(declared_only: bool) -> StreamPipeline {
        StreamPipeline::tools(
            vec![ToolDefinition::new(
                "lookup",
                "Look a value up",
                json!({
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"]
                }),
            )
            .unwrap()],
            declared_only,
        )
    }

    #[test]
    fn openai_translator_streams_tool_argument_deltas_before_done() {
        let meta = CompletionMeta::new("chatcmpl-test", 0, "m");
        let mut translator = OpenAiSseTranslator::with_pipeline(meta, true, lookup_pipeline(true));
        let first = translator.event_frames(&EngineEvent::Token {
            text: "Let me <tool_call>\n<function=lookup>\n<parameter=q>\n".to_string(),
        });
        assert!(first.contains(r#""content":"Let me ""#), "first: {first}");
        assert!(first.contains(r#""name":"lookup""#), "first: {first}");
        let second = translator.event_frames(&EngineEvent::Token {
            text: "x\n</parameter>\n</function>\n</tool_call>".to_string(),
        });
        assert!(
            second.contains(r#""arguments":"{\"q\":\"x\""#),
            "second: {second}"
        );
        assert!(second.contains(r#""arguments":"}""#), "second: {second}");
        assert!(!second.contains("<tool_call>"), "second: {second}");
        let done = translator.event_frames(&EngineEvent::Done {
            finish: "stop".to_owned(),
            prompt_tokens: 3,
            completion_tokens: 5,
            cached_tokens: 0,
            reasoning_tokens: 0,
        });
        assert!(
            done.contains(r#""finish_reason":"tool_calls""#),
            "done: {done}"
        );
        assert!(!done.contains(r#""name":"lookup""#), "done: {done}");
        assert!(done.ends_with("data: [DONE]\n\n"), "done: {done}");

        let all = format!("{first}{second}{done}");
        let mut arguments = String::new();
        let mut name = String::new();
        let mut fragments = 0usize;
        for line in all.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                continue;
            }
            let chunk: Value = serde_json::from_str(payload).unwrap();
            if let Some(calls) = chunk["choices"][0]["delta"]["tool_calls"].as_array() {
                for call in calls {
                    if let Some(value) = call["function"]["name"].as_str() {
                        name.push_str(value);
                    }
                    if let Some(value) = call["function"]["arguments"].as_str() {
                        arguments.push_str(value);
                        if !value.is_empty() && value != "}" {
                            fragments += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(name, "lookup");
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"q": "x"})
        );
        assert!(fragments >= 1);
    }

    #[test]
    fn anthropic_translator_streams_input_json_deltas_before_done() {
        let mut translator = AnthropicSseTranslator::with_pipeline(
            MessageMeta::new("msg_test", "m"),
            lookup_pipeline(true),
        );
        let first = translator.event_frames(&EngineEvent::Token {
            text: "Hi <tool_call>\n<function=lookup>\n<parameter=q>\n".to_string(),
        });
        assert!(first.contains(r#""type":"tool_use""#), "first: {first}");
        assert!(first.contains(r#""name":"lookup""#), "first: {first}");
        let second = translator.event_frames(&EngineEvent::Token {
            text: "x\n</parameter>\n</function>\n</tool_call>".to_string(),
        });
        let partials: Vec<String> = second
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|payload| serde_json::from_str::<Value>(payload).ok())
            .filter(|data| data["delta"]["type"] == "input_json_delta")
            .filter_map(|data| data["delta"]["partial_json"].as_str().map(str::to_owned))
            .collect();
        assert!(partials.len() > 1, "partials: {partials:?}");
        let arguments = partials.concat();
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"q": "x"})
        );
        assert!(!second.contains("<tool_call>"), "second: {second}");
        let done = translator.event_frames(&EngineEvent::Done {
            finish: "stop".to_owned(),
            prompt_tokens: 3,
            completion_tokens: 5,
            cached_tokens: 0,
            reasoning_tokens: 0,
        });
        assert!(done.contains("event: message_delta\n"), "done: {done}");
        assert!(done.contains(r#""stop_reason":"tool_use""#), "done: {done}");
        assert!(done.contains("event: message_stop\n"), "done: {done}");
        assert!(!done.contains(r#""type":"tool_use""#), "done: {done}");
    }

    #[test]
    fn responses_translator_streams_function_call_argument_deltas() {
        let mut request = responses_request();
        request.tools = vec![crate::dialects::DialectToolDefinition {
            name: "lookup".to_string(),
            description: "Look a value up".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"]
            }),
            kind: crate::dialects::DialectToolKind::Function,
            namespace: None,
            deferred: false,
        }];
        let mut translator = ResponsesSseTranslator::with_pipeline(
            request,
            ResponseMeta::new("resp_test", "m", 10, 11),
            lookup_pipeline(false),
        );
        let first = translator.event_frames(&EngineEvent::Token {
            text: "Hi <tool_call>\n<function=lookup>\n<parameter=q>\n".to_string(),
        });
        assert!(
            first.contains("event: response.output_item.added\n"),
            "first: {first}"
        );
        assert!(
            first.contains(r#""type":"function_call""#),
            "first: {first}"
        );
        let second = translator.event_frames(&EngineEvent::Token {
            text: "x\n</parameter>\n</function>\n</tool_call>".to_string(),
        });
        let deltas: Vec<String> = second
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|payload| serde_json::from_str::<Value>(payload).ok())
            .filter(|data| data["type"] == "response.function_call_arguments.delta")
            .filter_map(|data| data["delta"].as_str().map(str::to_owned))
            .collect();
        assert!(deltas.len() > 1, "deltas: {deltas:?}");
        let arguments = deltas.concat();
        assert_eq!(
            serde_json::from_str::<Value>(&arguments).unwrap(),
            json!({"q": "x"})
        );
        assert!(!second.contains("<tool_call>"), "second: {second}");
        let done = translator.event_frames(&EngineEvent::Done {
            finish: "stop".to_owned(),
            prompt_tokens: 3,
            completion_tokens: 5,
            cached_tokens: 0,
            reasoning_tokens: 0,
        });
        assert!(
            done.contains("event: response.function_call_arguments.done\n"),
            "done: {done}"
        );
        assert!(done.contains("event: response.completed\n"), "done: {done}");
        assert!(
            !done.contains("event: response.output_item.added\n"),
            "done: {done}"
        );
        assert!(done.contains(r#""type":"function_call""#), "done: {done}");
    }

    #[tokio::test]
    async fn openai_tool_loop_executes_registry_and_aggregates_usage() {
        use std::sync::Mutex as StdMutex;

        let calls = Arc::new(StdMutex::new(Vec::<String>::new()));
        let handler_calls = Arc::clone(&calls);
        let mut registry = crate::tools::ToolRegistry::new().with_max_rounds(3);
        registry.set_handler(Box::new(move |_server, tool, arguments| {
            handler_calls
                .lock()
                .unwrap()
                .push(format!("{tool}:{arguments:?}"));
            Ok(json!("42"))
        }));
        registry
            .register(
                ToolDefinition::new(
                    "lookup",
                    "Look a value up",
                    json!({
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"]
                    }),
                )
                .unwrap(),
            )
            .unwrap();
        let registry = Arc::new(registry);

        let requests = Arc::new(StdMutex::new(Vec::<EngineRequest>::new()));
        let requests_sink = Arc::clone(&requests);
        let provider: EngineStreamProvider = Arc::new(move |request, cancel| {
            let round = {
                let mut guard = requests_sink.lock().unwrap();
                guard.push(request.clone());
                guard.len()
            };
            let (sender, receiver) = unbounded_channel();
            let events = if round == 1 {
                vec![
                    EngineEvent::Token {
                        text: "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
                            .to_string(),
                    },
                    EngineEvent::Done {
                        finish: "stop".to_string(),
                        prompt_tokens: 10,
                        completion_tokens: 5,
                        cached_tokens: 1,
                        reasoning_tokens: 0,
                    },
                ]
            } else {
                vec![
                    EngineEvent::Token {
                        text: "Done".to_string(),
                    },
                    EngineEvent::Done {
                        finish: "stop".to_string(),
                        prompt_tokens: 20,
                        completion_tokens: 2,
                        cached_tokens: 1,
                        reasoning_tokens: 0,
                    },
                ]
            };
            for event in events {
                let _ = sender.send(Ok(event));
            }
            EngineEventStream::from_receiver(receiver, cancel)
        });

        let (mut receiver, _cancel) = spawn_openai_sse_tool_loop(
            provider,
            EngineRequest {
                prompt: "hi".to_string(),
                ..Default::default()
            },
            registry,
            CompletionMeta::new("chatcmpl-test", 0, "m"),
            true,
            None,
            "req_test".to_string(),
            lookup_pipeline(true),
        );
        let mut body = Vec::new();
        while let Some(bytes) = receiver.recv().await {
            body.extend_from_slice(&bytes);
        }
        let text = String::from_utf8(body).unwrap();
        assert!(text.contains(r#""name":"lookup""#), "body: {text}");
        assert!(text.contains(r#""content":"Done""#), "body: {text}");
        assert!(text.contains(r#""finish_reason":"stop""#), "body: {text}");
        assert!(text.contains(r#""completion_tokens":7"#), "body: {text}");
        assert!(text.contains(r#""prompt_tokens":30"#), "body: {text}");
        assert!(text.contains(r#""total_tokens":37"#), "body: {text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "body: {text}");
        assert!(!text.contains("<tool_call>"), "body: {text}");

        let calls = calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].starts_with("lookup:{"));
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].messages.len(), 2);
        assert_eq!(requests[1].messages[0].role, "assistant");
        assert_eq!(requests[1].messages[1].role, "tool");
        assert_eq!(requests[1].messages[1].content, "42");
    }
}
