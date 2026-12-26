//! Translation bridge between normalized OpenAI chat requests and an engine's
//! event stream.
//!
//! This slice ports the request-to-engine and engine-to-OpenAI seams of
//! reference `4f07a6b18` (`terminal/serve/server.py`: `_openai`, `openai_chunks`,
//! `_chat_failed`; `terminal/serve/server_parts/openai_api.py`: `openai_collect`)
//! on top of the pure helpers in [`crate::api`]:
//!
//! * [`engine_request`] turns a [`ChatCompletionRequest`] into an
//!   [`EngineRequest`] with normalized engine messages, a deterministic
//!   ChatML-style prompt, the resolved response model and generation options.
//! * [`EngineEvent`] is the small, self-contained engine event enum this crate
//!   can consume: text tokens, reasoning tokens, keep-alive pings, a terminal
//!   `done` record and an engine error. It also parses from JSON Lines via
//!   [`parse_engine_event`] / [`parse_engine_events`].
//! * [`chunks_from_events`] turns those events into `chat.completion.chunk`
//!   values (role chunk, content/reasoning deltas, finish chunk with usage).
//! * [`completion_from_events`] folds the same chunks with
//!   [`crate::api::collect_chat_completion`], so a non-streaming response and a
//!   streamed response assembled by the client agree.
//! * [`sse_from_events`] emits SSE frames, including keep-alive comments, the
//!   `include_usage` usage-only chunk split, mid-stream error frames and the
//!   final `data: [DONE]` frame.
//! * [`respond`] selects JSON or SSE from the request and maps errors to HTTP
//!   statuses (JSON) or stream error frames (SSE), matching reference's
//!   `_chat_failed` shape.
//!
//! Dependency note: `bitinf-engine` is not a dependency of `bitinf-serve`, so
//! this module is deliberately self-contained and does not import
//! `bitinf_engine::protocol`. The engine protocol's `T <id>` lines carry token
//! ids and need a tokenizer to become text; this bridge begins after that
//! detokenization step, so [`EngineEvent::Token`] / [`EngineEvent::Reasoning`]
//! carry text. JSON Lines use `{"type": ...}` tags, for example:
//!
//! ```json
//! {"type":"reasoning","text":"think"}
//! {"type":"token","text":"Hel"}
//! {"type":"token","text":"lo"}
//! {"type":"done","finish":"stop","prompt_tokens":7,"completion_tokens":2}
//! ```
//!
//! Everything here is synchronous and pure: response ids and timestamps are
//! supplied by the caller in [`CompletionMeta`], and no clock, UUID, network,
//! filesystem or engine access happens in this module.
//!
//! Deliberate limits: tool-call events, timing records, logprobs, prompt
//! progress and grammar validation are not carried by this slice. Message
//! normalization (text parts, tool-result reordering, late-system demotion)
//! is already performed by [`crate::api::normalize_chat_request`]; engine
//! message conversion keeps only role and content, as the text path does.

use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::api::{
    assistant_role_chunk, chat_completion_chunk, collect_chat_completion, require_messages,
    resolve_model, sse_chunk_frame, sse_done_frame, sse_keepalive_frame, ApiError,
    ChatCompletionRequest, ChatMessage, Usage,
};

/// Start-of-turn marker used by the bridge-local prompt renderer.
pub const CHATML_IM_START: &str = "<|im_start|>";
/// End-of-turn marker used by the bridge-local prompt renderer.
pub const CHATML_IM_END: &str = "<|im_end|>";
/// The assistant opener appended after the rendered messages.
pub const CHATML_ASSISTANT_SUFFIX: &str = "<|im_start|>assistant\n";

/// A normalized message handed to the engine prompt renderer.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl From<&ChatMessage> for EngineMessage {
    fn from(message: &ChatMessage) -> Self {
        Self {
            role: message.role.clone(),
            content: message.content.clone(),
            tool_call_id: message.tool_call_id.clone(),
            tool_calls: message
                .tool_calls
                .as_ref()
                .and_then(|calls| serde_json::to_value(calls).ok()),
            reasoning_content: message.reasoning_content.clone(),
        }
    }
}

/// A normalized engine prompt/request.
///
/// `model` is the response model resolved by [`resolve_model`] (an advertised
/// alias is echoed, otherwise the served model is used). `max_new_tokens`
/// carries the effective OpenAI cap already normalized by
/// [`crate::api::normalize_chat_request`]: a positive cap or `-1` (rest of
/// context), with absent/`0` becoming `None`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EngineRequest {
    pub model: String,
    pub messages: Vec<EngineMessage>,
    /// Deterministic ChatML-style rendering of `messages`, ending with the
    /// assistant opener. See [`render_chatml_prompt`].
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_new_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// Optional nucleus-sampling threshold in `(0.0, 1.0]` (`top_p`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Optional top-k cut; `<= 0` or absent leaves the sampler default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    /// Optional min-p threshold in `[0.0, 1.0]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f64>,
    /// Optional repetition penalty (`1.0` is neutral).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f64>,
    /// Optional frequency penalty (`0.0` is neutral).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    /// Optional presence penalty (`0.0` is neutral).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    /// Optional sampling PRNG seed; `0` is deterministic in the local sampler.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub stream: bool,
    pub include_usage: bool,
    /// Request-level chat-template keyword arguments (for example
    /// `{"enable_thinking": true}`), consumed by local template rendering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<serde_json::Value>,
    /// Optional top-level `reasoning_effort` value for local template rendering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<serde_json::Value>,
    /// Optional `reasoning` object (for example `{"effort": "high"}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<serde_json::Value>,
    /// Raw OpenAI `tools` array forwarded to local template rendering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
}

impl EngineRequest {
    /// Convert a normalized chat request into an engine request.
    ///
    /// Returns the same 400 [`ApiError`] as reference's `require_messages` when
    /// the conversation is empty.
    pub fn from_chat_completion(
        request: &ChatCompletionRequest,
        served_model: &str,
        aliases: &[String],
    ) -> Result<Self, ApiError> {
        require_messages(&request.messages)?;
        let messages: Vec<EngineMessage> =
            request.messages.iter().map(EngineMessage::from).collect();
        let prompt = render_chatml_prompt(&messages);
        Ok(Self {
            model: resolve_model(request.model.as_deref(), served_model, aliases),
            messages,
            prompt,
            max_new_tokens: request.max_tokens,
            temperature: request.temperature,
            // The shared chat request currently carries only temperature;
            // broader sampling fields are filled by callers that have them.
            top_p: None,
            top_k: None,
            min_p: None,
            repetition_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stream: request.stream,
            include_usage: request.include_usage,
            chat_template_kwargs: request.chat_template_kwargs.clone(),
            reasoning_effort: request.reasoning_effort.clone(),
            reasoning: request.reasoning.clone(),
            tools: request.tools.clone(),
        })
    }
}

/// Convert a normalized chat request into an engine request.
pub fn engine_request(
    request: &ChatCompletionRequest,
    served_model: &str,
    aliases: &[String],
) -> Result<EngineRequest, ApiError> {
    EngineRequest::from_chat_completion(request, served_model, aliases)
}

/// Render engine messages with the deterministic ChatML-style template used by
/// this bridge slice:
///
/// ```text
/// <|im_start|>role
/// content<|im_end|>
/// ...
/// <|im_start|>assistant
/// ```
///
/// The template is bridge-local: this crate has no tokenizer or model-specific
/// chat-template implementation yet, so an integrating tokenizer may replace
/// the rendered prompt while keeping the normalized messages.
pub fn render_chatml_prompt(messages: &[EngineMessage]) -> String {
    let mut out = String::new();
    for message in messages {
        out.push_str(CHATML_IM_START);
        out.push_str(&message.role);
        out.push('\n');
        out.push_str(&message.content);
        out.push_str(CHATML_IM_END);
        out.push('\n');
    }
    out.push_str(CHATML_ASSISTANT_SUFFIX);
    out
}

/// One event from the engine, either constructed directly or parsed from a
/// JSON Lines record (`{"type": ...}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineEvent {
    /// A generated text token, already detokenized.
    Token { text: String },
    /// A reasoning/thinking token, already detokenized.
    Reasoning { text: String },
    /// The engine is still reading the prompt: emit an SSE keep-alive comment.
    Ping,
    /// The request ended. `finish` uses the engine's finish vocabulary
    /// (`stop`, `length`, `cancel`, `tool_calls`, ...); see
    /// [`FinishReason::from_engine`].
    Done {
        finish: String,
        #[serde(default)]
        prompt_tokens: u64,
        #[serde(default)]
        completion_tokens: u64,
        #[serde(default)]
        cached_tokens: u64,
        #[serde(default)]
        reasoning_tokens: u64,
    },
    /// The engine refused or failed the request. `code` selects an OpenAI
    /// error mapping; absent or unknown codes become `server_error`.
    Error {
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<String>,
    },
}

/// Parse one engine event line. Blank lines produce `Ok(None)`.
pub fn parse_engine_event(line: &str) -> Result<Option<EngineEvent>, BridgeError> {
    let line = line.trim_end_matches(['\r', '\n']);
    if line.trim().is_empty() {
        return Ok(None);
    }
    serde_json::from_str::<EngineEvent>(line)
        .map(Some)
        .map_err(|error| BridgeError::Protocol(format!("invalid engine event JSON: {error}")))
}

/// Parse JSON Lines engine events. Blank lines are skipped; a malformed line
/// reports its 1-based line number in [`BridgeError::Protocol`].
pub fn parse_engine_events(jsonl: &str) -> Result<Vec<EngineEvent>, BridgeError> {
    let mut events = Vec::new();
    for (index, line) in jsonl.lines().enumerate() {
        match parse_engine_event(line) {
            Ok(Some(event)) => events.push(event),
            Ok(None) => {}
            Err(BridgeError::Protocol(message)) => {
                return Err(BridgeError::Protocol(format!(
                    "line {}: {message}",
                    index + 1
                )));
            }
            Err(other) => return Err(other),
        }
    }
    Ok(events)
}

/// Why a bridge translation failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BridgeError {
    /// The request itself was invalid (400 `invalid_request_error`).
    InvalidRequest(String),
    /// The engine queue wait expired (429 `rate_limit_error`,
    /// `code: "queue_wait_timeout"`, as in reference's `_chat_failed`).
    QueueTimeout(String),
    /// The engine process died (500 `server_error`).
    EngineDied(String),
    /// Structured output validation failed (500
    /// `structured_output_failed`, same type/code as reference).
    StructuredOutputFailed(String),
    /// Any other engine refusal or failure (500 `server_error`).
    Engine(String),
    /// The event stream ended without a `done` record. reference treats this as
    /// `EngineDied("the engine ended the request without an answer")`.
    EngineEndedWithoutAnswer,
    /// A malformed event line, unsupported finish reason, or malformed chunk.
    Protocol(String),
}

impl BridgeError {
    /// The OpenAI-style error for JSON responses (with the mapped HTTP status)
    /// and for SSE error frames (type + optional code + message).
    pub fn api_error(&self) -> ApiError {
        match self {
            Self::InvalidRequest(message) => ApiError::invalid_request(message.clone()),
            Self::QueueTimeout(message) => ApiError::new(429, "rate_limit_error", message.clone())
                .with_code("queue_wait_timeout"),
            Self::EngineDied(message) => ApiError::new(500, "server_error", message.clone()),
            Self::StructuredOutputFailed(message) => {
                ApiError::new(500, "structured_output_failed", message.clone())
                    .with_code("structured_output_failed")
            }
            Self::Engine(message) => ApiError::server_error(message.clone()),
            Self::EngineEndedWithoutAnswer => {
                ApiError::server_error("the engine ended the request without an answer")
            }
            Self::Protocol(message) => {
                ApiError::server_error(format!("engine protocol error: {message}"))
            }
        }
    }

    /// The SSE body for a failure after streaming started: one error data
    /// frame followed by `data: [DONE]`, matching reference's `_chat_failed`.
    pub fn stream_frames(&self) -> String {
        self.api_error().stream_frames()
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(message) => write!(f, "{message}"),
            Self::QueueTimeout(message) => write!(f, "{message}"),
            Self::EngineDied(message) => write!(f, "{message}"),
            Self::StructuredOutputFailed(message) => write!(f, "{message}"),
            Self::Engine(message) => write!(f, "{message}"),
            Self::EngineEndedWithoutAnswer => {
                write!(f, "the engine ended the request without an answer")
            }
            Self::Protocol(message) => write!(f, "engine protocol error: {message}"),
        }
    }
}

impl std::error::Error for BridgeError {}

/// OpenAI `finish_reason` values this bridge can emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
}

impl FinishReason {
    /// Map the engine's finish to OpenAI's vocabulary.
    ///
    /// reference maps an engine `cancel` to the client-visible `stop`
    /// (`{"cancel": "stop"}.get(x["finish"], x["finish"])`). Engine terminal
    /// failures (`error`, `timeout`, `disconnect`) are errors rather than
    /// invented finish reasons; an unknown value is a protocol error.
    pub fn from_engine(finish: &str) -> Result<Self, BridgeError> {
        match finish {
            "stop" => Ok(Self::Stop),
            "length" => Ok(Self::Length),
            // Engine-side cancellation: the OpenAI-visible end is "stop".
            "cancel" => Ok(Self::Stop),
            "tool_calls" => Ok(Self::ToolCalls),
            "content_filter" => Ok(Self::ContentFilter),
            "error" => Err(BridgeError::Engine(
                "the engine finished with an error".to_owned(),
            )),
            "timeout" => Err(BridgeError::Engine(
                "the engine timed out before finishing".to_owned(),
            )),
            "disconnect" => Err(BridgeError::Engine(
                "the engine disconnected before finishing".to_owned(),
            )),
            other => Err(BridgeError::Protocol(format!(
                "unsupported engine finish reason: {other}"
            ))),
        }
    }

    /// The string written to `finish_reason`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
            Self::ContentFilter => "content_filter",
        }
    }
}

/// Deterministic identity of one response. Supplied by the caller so this
/// module stays pure (no clock or UUID).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionMeta {
    pub id: String,
    pub created: u64,
    pub model: String,
}

impl CompletionMeta {
    /// Build response identity from explicit parts.
    pub fn new(id: impl Into<String>, created: u64, model: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            created,
            model: model.into(),
        }
    }

    /// Build response identity for a request: the model uses reference's
    /// `model_for` rule via [`resolve_model`].
    pub fn for_request(
        request: &ChatCompletionRequest,
        served_model: &str,
        aliases: &[String],
        id: impl Into<String>,
        created: u64,
    ) -> Self {
        Self {
            id: id.into(),
            created,
            model: resolve_model(request.model.as_deref(), served_model, aliases),
        }
    }
}

/// One thing emitted in order while translating events: a keep-alive comment
/// or an OpenAI chunk.
#[derive(Debug, Clone, PartialEq)]
enum FrameItem {
    KeepAlive,
    Chunk(Value),
}

struct Translator<'a> {
    meta: &'a CompletionMeta,
    opened: bool,
    items: Vec<FrameItem>,
}

impl<'a> Translator<'a> {
    fn new(meta: &'a CompletionMeta) -> Self {
        Self {
            meta,
            opened: false,
            items: Vec::new(),
        }
    }

    /// Emit the assistant role chunk immediately before the first data chunk.
    fn open(&mut self) {
        if self.opened {
            return;
        }
        self.opened = true;
        self.items.push(FrameItem::Chunk(assistant_role_chunk(
            self.meta.id.clone(),
            self.meta.created,
            self.meta.model.clone(),
        )));
    }

    fn push_text(&mut self, text: &str, key: &str) {
        if text.is_empty() {
            return;
        }
        self.open();
        let mut delta = Map::new();
        delta.insert(key.to_owned(), Value::String(text.to_owned()));
        self.items.push(FrameItem::Chunk(chat_completion_chunk(
            self.meta.id.clone(),
            self.meta.created,
            self.meta.model.clone(),
            Value::Object(delta),
            None,
        )));
    }

    fn finish(&mut self, finish: FinishReason, usage: Usage) {
        self.open();
        let mut chunk = chat_completion_chunk(
            self.meta.id.clone(),
            self.meta.created,
            self.meta.model.clone(),
            json!({}),
            Some(finish.as_str()),
        );
        if let Some(object) = chunk.as_object_mut() {
            object.insert("usage".to_owned(), usage.to_value());
        }
        self.items.push(FrameItem::Chunk(chunk));
    }
}

fn error_from_engine(message: String, code: Option<&str>) -> BridgeError {
    match code {
        Some("queue_wait_timeout") => BridgeError::QueueTimeout(message),
        Some("engine_died") => BridgeError::EngineDied(message),
        Some("structured_output_failed") => BridgeError::StructuredOutputFailed(message),
        Some("invalid_request_error") | Some("invalid_request") => {
            BridgeError::InvalidRequest(message)
        }
        _ => BridgeError::Engine(message),
    }
}

/// Translate events in order. On failure, returns both the items emitted so
/// far (for a mid-stream SSE error) and the error.
fn collect_items(
    events: &[EngineEvent],
    meta: &CompletionMeta,
) -> Result<Vec<FrameItem>, (Vec<FrameItem>, BridgeError)> {
    let mut translator = Translator::new(meta);

    for event in events {
        match event {
            EngineEvent::Ping => translator.items.push(FrameItem::KeepAlive),
            EngineEvent::Token { text } => translator.push_text(text, "content"),
            EngineEvent::Reasoning { text } => translator.push_text(text, "reasoning_content"),
            EngineEvent::Error { message, code } => {
                let error = error_from_engine(message.clone(), code.as_deref());
                return Err((translator.items, error));
            }
            EngineEvent::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                reasoning_tokens,
            } => {
                let finish = match FinishReason::from_engine(finish) {
                    Ok(finish) => finish,
                    Err(error) => return Err((translator.items, error)),
                };
                translator.finish(
                    finish,
                    Usage::with_details(
                        *prompt_tokens,
                        *completion_tokens,
                        *cached_tokens,
                        *reasoning_tokens,
                    ),
                );
                return Ok(translator.items);
            }
        }
    }

    Err((translator.items, BridgeError::EngineEndedWithoutAnswer))
}

fn chunk_values(items: &[FrameItem]) -> Vec<Value> {
    items
        .iter()
        .filter_map(|item| match item {
            FrameItem::Chunk(chunk) => Some(chunk.clone()),
            FrameItem::KeepAlive => None,
        })
        .collect()
}

/// Translate engine events into OpenAI stream chunks, excluding keep-alive
/// markers. The sequence is: optional role chunk, content/reasoning deltas,
/// and a final empty-delta chunk carrying the finish reason and usage.
pub fn chunks_from_events(
    events: &[EngineEvent],
    meta: &CompletionMeta,
) -> Result<Vec<Value>, BridgeError> {
    match collect_items(events, meta) {
        Ok(items) => Ok(chunk_values(&items)),
        Err((_, error)) => Err(error),
    }
}

/// Assemble the non-streaming `chat.completion` from engine events.
///
/// This folds the translated chunks with [`collect_chat_completion`], the same
/// fold reference's `openai_collect` performs, so the final message, finish
/// reason and usage match what streaming clients assemble.
pub fn completion_from_events(
    events: &[EngineEvent],
    meta: &CompletionMeta,
) -> Result<Value, BridgeError> {
    let chunks = chunks_from_events(events, meta)?;
    collect_chat_completion(&chunks).map_err(|error| BridgeError::Protocol(error.message))
}

/// Result of translating events into an SSE body.
#[derive(Debug, Clone, PartialEq)]
pub struct SseTranslation {
    /// Complete SSE body. On success it ends with `data: [DONE]`; on failure
    /// it ends with an error data frame and `data: [DONE]`.
    pub frames: String,
    /// Set when the engine failed. A stream that has already started still
    /// reports success status to the HTTP client; the error is in the frames.
    pub error: Option<ApiError>,
}

fn append_frames(
    out: &mut String,
    items: &[FrameItem],
    include_usage: bool,
) -> Result<(), ApiError> {
    for item in items {
        match item {
            FrameItem::KeepAlive => out.push_str(sse_keepalive_frame()),
            FrameItem::Chunk(chunk) => {
                out.push_str(&sse_chunk_frame(Some(chunk), include_usage)?);
            }
        }
    }
    Ok(())
}

/// Translate engine events into a complete SSE body.
///
/// * `Ping` becomes `: keep-alive\n\n` in event order.
/// * The role chunk is emitted right before the first data chunk, or before
///   the finish chunk for an empty answer.
/// * With `include_usage` true, the finish chunk's usage is split into a
///   usage-only chunk with `choices: []` (via
///   [`crate::api::sse_chunk_frame`]).
/// * An engine error or a failed translation ends with reference's `_chat_failed`
///   pair: an `{"error": ...}` data frame and `data: [DONE]`, never a made-up
///   finish reason.
pub fn sse_from_events(
    events: &[EngineEvent],
    meta: &CompletionMeta,
    include_usage: bool,
) -> SseTranslation {
    let mut frames = String::new();
    match collect_items(events, meta) {
        Ok(items) => {
            if let Err(error) = append_frames(&mut frames, &items, include_usage) {
                frames.push_str(&error.stream_frames());
                return SseTranslation {
                    frames,
                    error: Some(error),
                };
            }
            frames.push_str(sse_done_frame());
            SseTranslation {
                frames,
                error: None,
            }
        }
        Err((items, error)) => {
            if let Err(render_error) = append_frames(&mut frames, &items, include_usage) {
                frames.push_str(&render_error.stream_frames());
                return SseTranslation {
                    frames,
                    error: Some(render_error),
                };
            }
            frames.push_str(&error.stream_frames());
            SseTranslation {
                frames,
                error: Some(error.api_error()),
            }
        }
    }
}

/// The response selected for a chat request.
#[derive(Debug, Clone, PartialEq)]
pub enum BridgeResponse {
    /// Non-streaming JSON body with its HTTP status.
    Json { status: u16, body: Value },
    /// Streaming SSE body. `status` is 200 once streaming starts; failures
    /// after that point are represented by `error` and by the error frame in
    /// `body`.
    Sse {
        status: u16,
        body: String,
        error: Option<ApiError>,
    },
}

impl BridgeResponse {
    /// The HTTP status to send.
    pub fn status(&self) -> u16 {
        match self {
            Self::Json { status, .. } | Self::Sse { status, .. } => *status,
        }
    }

    /// Whether this is an SSE response.
    pub fn is_sse(&self) -> bool {
        matches!(self, Self::Sse { .. })
    }
}

/// Respond to a chat request from a recorded engine event stream.
///
/// A request is validated first (`require_messages`), as reference does before
/// streaming starts. Non-streaming requests return JSON with an OpenAI error
/// status on failure; streaming requests return 200 with an SSE body, where a
/// mid-stream failure is the `_chat_failed` error frame plus `[DONE]`.
pub fn respond(
    request: &ChatCompletionRequest,
    events: &[EngineEvent],
    meta: &CompletionMeta,
) -> BridgeResponse {
    if let Err(error) = require_messages(&request.messages) {
        return BridgeResponse::Json {
            status: error.status,
            body: error.envelope(),
        };
    }

    if request.stream {
        let translation = sse_from_events(events, meta, request.include_usage);
        BridgeResponse::Sse {
            status: 200,
            body: translation.frames,
            error: translation.error,
        }
    } else {
        match completion_from_events(events, meta) {
            Ok(body) => BridgeResponse::Json { status: 200, body },
            Err(error) => {
                let api_error = error.api_error();
                BridgeResponse::Json {
                    status: api_error.status,
                    body: api_error.envelope(),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{normalize_chat_request, ChatMessage};
    use serde_json::json;

    fn meta() -> CompletionMeta {
        CompletionMeta::new("chatcmpl-test", 1_700_000_000, "served-model")
    }

    fn done(finish: &str, prompt_tokens: u64, completion_tokens: u64) -> EngineEvent {
        EngineEvent::Done {
            finish: finish.to_owned(),
            prompt_tokens,
            completion_tokens,
            cached_tokens: 0,
            reasoning_tokens: 0,
        }
    }

    fn chat_request(stream: bool, include_usage: bool) -> ChatCompletionRequest {
        ChatCompletionRequest {
            messages: vec![ChatMessage {
                role: "user".to_owned(),
                content: "hi".to_owned(),
                ..ChatMessage::default()
            }],
            model: Some("alias".to_owned()),
            max_tokens: Some(64),
            temperature: Some(0.5),
            stream,
            include_usage,
            chat_template_kwargs: None,
            reasoning_effort: None,
            reasoning: None,
            tools: None,
        }
    }

    /// Data frames, excluding comments and the `[DONE]` sentinel.
    fn data_payloads(frames: &str) -> Vec<Value> {
        frames
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .filter(|payload| *payload != "[DONE]")
            .map(|payload| serde_json::from_str(payload).expect("data frame is JSON"))
            .collect()
    }

    #[test]
    fn engine_request_normalizes_messages_and_renders_prompt() {
        let request = normalize_chat_request(&json!({
            "model": "alias",
            "messages": [
                {"role": "developer", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "system", "content": "late"}
            ],
            "max_tokens": 5,
            "max_completion_tokens": 16,
            "temperature": 0.2,
            "stream": true,
            "stream_options": {"include_usage": true}
        }))
        .unwrap();
        let aliases = vec!["alias".to_owned()];

        let engine = engine_request(&request, "served-model", &aliases).unwrap();

        assert_eq!(engine.model, "alias");
        assert_eq!(
            engine.messages,
            vec![
                EngineMessage {
                    role: "system".to_owned(),
                    content: "be brief".to_owned(),
                    tool_call_id: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                EngineMessage {
                    role: "user".to_owned(),
                    content: "hi".to_owned(),
                    tool_call_id: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
                EngineMessage {
                    role: "user".to_owned(),
                    content: "late".to_owned(),
                    tool_call_id: None,
                    tool_calls: None,
                    reasoning_content: None,
                },
            ]
        );
        assert_eq!(
            engine.prompt,
            "<|im_start|>system\nbe brief<|im_end|>\n\
             <|im_start|>user\nhi<|im_end|>\n\
             <|im_start|>user\nlate<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        // max_completion_tokens wins over max_tokens, as in normalize_chat_request.
        assert_eq!(engine.max_new_tokens, Some(16));
        assert_eq!(engine.temperature, Some(0.2));
        assert!(engine.stream);
        assert!(engine.include_usage);

        // A non-advertised requested model answers with the served model.
        let engine = engine_request(&request, "served-model", &[]).unwrap();
        assert_eq!(engine.model, "served-model");
    }

    #[test]
    fn engine_request_rejects_an_empty_conversation() {
        let request = ChatCompletionRequest::default();
        let error = engine_request(&request, "served-model", &[]).unwrap_err();
        assert_eq!(error.status, 400);
        assert_eq!(error.error_type, "invalid_request_error");
        assert!(error.message.contains("messages must be a non-empty list"));
    }

    #[test]
    fn engine_request_carries_sampling_fields_and_defaults_them_absent() {
        let mut engine = EngineRequest {
            model: "served-model".to_owned(),
            prompt: "hello".to_owned(),
            max_new_tokens: Some(4),
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(32),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
            frequency_penalty: Some(0.2),
            presence_penalty: Some(-0.1),
            seed: Some(42),
            stream: true,
            include_usage: true,
            ..EngineRequest::default()
        };
        let json = serde_json::to_value(&engine).expect("serialize request");
        assert_eq!(json["top_p"], 0.9);
        assert_eq!(json["top_k"], 32);
        assert_eq!(json["min_p"], 0.05);
        assert_eq!(json["repetition_penalty"], 1.1);
        assert_eq!(json["frequency_penalty"], 0.2);
        assert_eq!(json["presence_penalty"], -0.1);
        assert_eq!(json["seed"], 42);
        let parsed: EngineRequest = serde_json::from_value(json).expect("deserialize request");
        assert_eq!(parsed, engine);

        // A request JSON without the broader fields keeps them absent.
        let mut bare = serde_json::to_value(&engine).expect("serialize request");
        let object = bare.as_object_mut().expect("object");
        for key in [
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
            "seed",
        ] {
            object.remove(key);
        }
        let parsed: EngineRequest = serde_json::from_value(bare).expect("deserialize bare request");
        assert_eq!(parsed.top_p, None);
        assert_eq!(parsed.top_k, None);
        assert_eq!(parsed.min_p, None);
        assert_eq!(parsed.repetition_penalty, None);
        assert_eq!(parsed.frequency_penalty, None);
        assert_eq!(parsed.presence_penalty, None);
        assert_eq!(parsed.seed, None);

        // from_chat_completion fills only the shared chat-request fields.
        engine =
            EngineRequest::from_chat_completion(&chat_request(false, false), "served-model", &[])
                .expect("chat request");
        assert_eq!(engine.temperature, Some(0.5));
        assert_eq!(engine.top_p, None);
        assert_eq!(engine.top_k, None);
        assert_eq!(engine.min_p, None);
        assert_eq!(engine.seed, None);
    }

    #[test]
    fn engine_events_parse_from_json_lines() {
        let jsonl = "\
{\"type\":\"ping\"}\n\
{\"type\":\"reasoning\",\"text\":\"think\"}\n\
{\"type\":\"token\",\"text\":\"Hel\"}\n\
\n\
{\"type\":\"token\",\"text\":\"lo\"}\n\
{\"type\":\"done\",\"finish\":\"cancel\",\"prompt_tokens\":7,\"completion_tokens\":2,\"cached_tokens\":3,\"reasoning_tokens\":1}\n";

        let events = parse_engine_events(jsonl).unwrap();

        assert_eq!(
            events,
            vec![
                EngineEvent::Ping,
                EngineEvent::Reasoning {
                    text: "think".to_owned(),
                },
                EngineEvent::Token {
                    text: "Hel".to_owned(),
                },
                EngineEvent::Token {
                    text: "lo".to_owned(),
                },
                EngineEvent::Done {
                    finish: "cancel".to_owned(),
                    prompt_tokens: 7,
                    completion_tokens: 2,
                    cached_tokens: 3,
                    reasoning_tokens: 1,
                },
            ]
        );
        assert_eq!(parse_engine_event(" \n").unwrap(), None);
        assert_eq!(
            parse_engine_event("{\"type\":\"ping\"}\r\n").unwrap(),
            Some(EngineEvent::Ping)
        );
    }

    #[test]
    fn malformed_engine_event_line_reports_its_line_number() {
        let error = parse_engine_events("{\"type\":\"ping\"}\nnot json\n").unwrap_err();
        match error {
            BridgeError::Protocol(message) => {
                assert!(message.starts_with("line 2: "), "{message}");
                assert!(message.contains("invalid engine event JSON"), "{message}");
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn non_streaming_assembles_content_reasoning_usage_and_finish() {
        let events = vec![
            EngineEvent::Ping,
            EngineEvent::Reasoning {
                text: "think".to_owned(),
            },
            EngineEvent::Token {
                text: "Hel".to_owned(),
            },
            EngineEvent::Token {
                text: "lo".to_owned(),
            },
            EngineEvent::Done {
                finish: "stop".to_owned(),
                prompt_tokens: 7,
                completion_tokens: 2,
                cached_tokens: 3,
                reasoning_tokens: 1,
            },
        ];

        let response = completion_from_events(&events, &meta()).unwrap();

        assert_eq!(response["id"], "chatcmpl-test");
        assert_eq!(response["object"], "chat.completion");
        assert_eq!(response["created"], 1_700_000_000);
        assert_eq!(response["model"], "served-model");
        assert_eq!(response["choices"][0]["message"]["role"], "assistant");
        assert_eq!(response["choices"][0]["message"]["content"], "Hello");
        assert_eq!(
            response["choices"][0]["message"]["reasoning_content"],
            "think"
        );
        assert_eq!(response["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            response["usage"],
            json!({
                "prompt_tokens": 7,
                "completion_tokens": 2,
                "total_tokens": 9,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 1}
            })
        );

        // Folding the streamed chunks gives the same non-streaming result.
        let chunks = chunks_from_events(&events, &meta()).unwrap();
        assert_eq!(
            collect_chat_completion(&chunks).unwrap(),
            response,
            "non-streaming assembly and streamed chunks must agree"
        );
    }

    #[test]
    fn streaming_emits_role_content_finish_with_usage_and_done() {
        let events = vec![
            EngineEvent::Ping,
            EngineEvent::Token {
                text: "Hi".to_owned(),
            },
            done("stop", 3, 1),
        ];

        let translation = sse_from_events(&events, &meta(), false);

        assert!(translation.error.is_none());
        assert!(translation.frames.starts_with(": keep-alive\n\n"));
        assert!(translation.frames.ends_with("data: [DONE]\n\n"));
        let payloads = data_payloads(&translation.frames);
        assert_eq!(payloads.len(), 3);
        assert_eq!(
            payloads[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert!(payloads[0]["choices"][0]["finish_reason"].is_null());
        assert_eq!(payloads[1]["choices"][0]["delta"], json!({"content": "Hi"}));
        assert_eq!(payloads[2]["choices"][0]["delta"], json!({}));
        assert_eq!(payloads[2]["choices"][0]["finish_reason"], "stop");
        assert_eq!(payloads[2]["usage"]["prompt_tokens"], 3);
        assert_eq!(payloads[2]["usage"]["completion_tokens"], 1);
        assert_eq!(payloads[2]["usage"]["total_tokens"], 4);
        // Without include_usage there is no choices:[] usage chunk.
        assert!(payloads.iter().all(|payload| {
            payload["choices"]
                .as_array()
                .is_some_and(|choices| !choices.is_empty())
        }));
        for payload in &payloads {
            assert_eq!(payload["id"], "chatcmpl-test");
            assert_eq!(payload["object"], "chat.completion.chunk");
            assert_eq!(payload["created"], 1_700_000_000);
            assert_eq!(payload["model"], "served-model");
        }
    }

    #[test]
    fn streaming_include_usage_splits_usage_into_choices_empty_chunk() {
        let events = vec![
            EngineEvent::Token {
                text: "Hi".to_owned(),
            },
            done("stop", 3, 1),
        ];

        let translation = sse_from_events(&events, &meta(), true);

        assert!(translation.error.is_none());
        assert!(translation.frames.ends_with("data: [DONE]\n\n"));
        let payloads = data_payloads(&translation.frames);
        assert_eq!(payloads.len(), 4);
        assert_eq!(
            payloads[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert_eq!(payloads[1]["choices"][0]["delta"], json!({"content": "Hi"}));
        // Finish chunk loses its usage and keeps the finish reason.
        assert_eq!(payloads[2]["choices"][0]["finish_reason"], "stop");
        assert!(payloads[2].get("usage").is_none());
        // The last data chunk is usage-only and carries the same identity.
        assert_eq!(payloads[3]["choices"], json!([]));
        assert_eq!(payloads[3]["usage"]["total_tokens"], 4);
        for key in ["id", "object", "created", "model"] {
            assert_eq!(payloads[3][key], payloads[2][key], "{key}");
        }
        assert_eq!(
            payloads
                .iter()
                .filter(|payload| payload.get("usage").is_some())
                .count(),
            1
        );
    }

    #[test]
    fn empty_content_still_opens_role_and_finishes() {
        let events = vec![
            EngineEvent::Token {
                text: String::new(),
            },
            done("stop", 5, 0),
        ];

        let response = completion_from_events(&events, &meta()).unwrap();
        assert_eq!(response["choices"][0]["message"]["content"], "");
        assert!(response["choices"][0]["message"]
            .get("reasoning_content")
            .is_none());
        assert_eq!(response["choices"][0]["finish_reason"], "stop");

        let translation = sse_from_events(&events, &meta(), false);
        assert!(translation.error.is_none());
        let payloads = data_payloads(&translation.frames);
        assert_eq!(payloads.len(), 2, "no empty content chunk is emitted");
        assert_eq!(
            payloads[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert_eq!(payloads[1]["choices"][0]["delta"], json!({}));
        assert_eq!(payloads[1]["choices"][0]["finish_reason"], "stop");
        assert_eq!(payloads[1]["usage"]["completion_tokens"], 0);
    }

    #[test]
    fn engine_errors_map_to_openai_errors_and_stream_frames() {
        let events = vec![EngineEvent::Error {
            message: "queue full".to_owned(),
            code: Some("queue_wait_timeout".to_owned()),
        }];

        let error = completion_from_events(&events, &meta()).unwrap_err();
        assert_eq!(error, BridgeError::QueueTimeout("queue full".to_owned()));
        let api_error = error.api_error();
        assert_eq!(api_error.status, 429);
        assert_eq!(api_error.error_type, "rate_limit_error");
        assert_eq!(api_error.code.as_deref(), Some("queue_wait_timeout"));
        assert_eq!(api_error.message, "queue full");

        let translation = sse_from_events(&events, &meta(), false);
        assert_eq!(translation.error, Some(api_error));
        assert!(translation.frames.ends_with("data: [DONE]\n\n"));
        let payloads = data_payloads(&translation.frames);
        assert_eq!(payloads.len(), 1);
        assert_eq!(payloads[0]["error"]["type"], "rate_limit_error");
        assert_eq!(payloads[0]["error"]["code"], "queue_wait_timeout");
        assert_eq!(payloads[0]["error"]["message"], "queue full");
        assert!(!translation.frames.contains("chat.completion.chunk"));
    }

    #[test]
    fn engine_error_codes_select_mapped_errors() {
        let died = BridgeError::EngineDied("engine exited".to_owned());
        assert_eq!(died.api_error().status, 500);
        assert_eq!(died.api_error().error_type, "server_error");
        assert_eq!(
            error_from_engine("engine exited".to_owned(), Some("engine_died")),
            died
        );

        let structured = BridgeError::StructuredOutputFailed("bad json".to_owned());
        assert_eq!(
            structured.api_error().error_type,
            "structured_output_failed"
        );
        assert_eq!(
            structured.api_error().code.as_deref(),
            Some("structured_output_failed")
        );
        assert_eq!(
            error_from_engine("bad json".to_owned(), Some("structured_output_failed")),
            structured
        );

        let invalid = BridgeError::InvalidRequest("bad".to_owned());
        assert_eq!(invalid.api_error().status, 400);
        assert_eq!(
            error_from_engine("bad".to_owned(), Some("invalid_request_error")),
            invalid
        );

        let generic = error_from_engine("refused".to_owned(), Some("something_else"));
        assert_eq!(generic, BridgeError::Engine("refused".to_owned()));
        assert_eq!(generic.api_error().status, 500);
        assert_eq!(generic.api_error().error_type, "server_error");
    }

    #[test]
    fn error_after_tokens_keeps_content_frames_and_omits_a_finish_chunk() {
        let events = vec![
            EngineEvent::Token {
                text: "partial".to_owned(),
            },
            EngineEvent::Error {
                message: "engine died".to_owned(),
                code: Some("engine_died".to_owned()),
            },
        ];

        assert_eq!(
            completion_from_events(&events, &meta()).unwrap_err(),
            BridgeError::EngineDied("engine died".to_owned())
        );

        let translation = sse_from_events(&events, &meta(), false);
        assert!(translation.error.is_some());
        let payloads = data_payloads(&translation.frames);
        assert_eq!(payloads.len(), 3);
        assert_eq!(
            payloads[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert_eq!(
            payloads[1]["choices"][0]["delta"],
            json!({"content": "partial"})
        );
        assert_eq!(payloads[2]["error"]["type"], "server_error");
        assert!(payloads[2].get("choices").is_none());
        assert!(translation.frames.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn finish_reasons_map_cancel_to_stop_and_reject_engine_failures() {
        for (engine, expected, openai) in [
            ("stop", FinishReason::Stop, "stop"),
            ("length", FinishReason::Length, "length"),
            ("cancel", FinishReason::Stop, "stop"),
            ("tool_calls", FinishReason::ToolCalls, "tool_calls"),
            (
                "content_filter",
                FinishReason::ContentFilter,
                "content_filter",
            ),
        ] {
            assert_eq!(FinishReason::from_engine(engine).unwrap(), expected);
            assert_eq!(expected.as_str(), openai);
        }

        for engine in ["error", "timeout", "disconnect"] {
            assert!(matches!(
                FinishReason::from_engine(engine),
                Err(BridgeError::Engine(_))
            ));
        }
        assert!(matches!(
            FinishReason::from_engine("bogus"),
            Err(BridgeError::Protocol(_))
        ));

        let response = completion_from_events(&[done("cancel", 2, 1)], &meta()).unwrap();
        assert_eq!(response["choices"][0]["finish_reason"], "stop");

        let length = completion_from_events(&[done("length", 2, 1)], &meta()).unwrap();
        assert_eq!(length["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn engine_finished_with_error_or_without_done_is_stream_error() {
        let failed = vec![done("error", 2, 1)];
        assert!(matches!(
            completion_from_events(&failed, &meta()),
            Err(BridgeError::Engine(_))
        ));
        let translation = sse_from_events(&failed, &meta(), false);
        assert!(translation.error.is_some());
        let payloads = data_payloads(&translation.frames);
        assert_eq!(payloads.len(), 1);
        assert_eq!(payloads[0]["error"]["type"], "server_error");
        assert!(translation.frames.ends_with("data: [DONE]\n\n"));

        let missing_done = vec![
            EngineEvent::Token {
                text: "never finished".to_owned(),
            },
            EngineEvent::Error {
                message: "x".to_owned(),
                code: None,
            },
        ];
        // Sanity: an error event is the terminal failure here.
        assert!(matches!(
            completion_from_events(&missing_done, &meta()),
            Err(BridgeError::Engine(_))
        ));

        let truncated = vec![EngineEvent::Token {
            text: "never finished".to_owned(),
        }];
        assert_eq!(
            completion_from_events(&truncated, &meta()).unwrap_err(),
            BridgeError::EngineEndedWithoutAnswer
        );
        let translation = sse_from_events(&truncated, &meta(), false);
        assert!(translation.error.is_some());
        let payloads = data_payloads(&translation.frames);
        assert_eq!(
            payloads.len(),
            3,
            "role chunk, content chunk, then the error frame"
        );
        assert_eq!(
            payloads[1]["choices"][0]["delta"]["content"],
            "never finished"
        );
        assert_eq!(
            payloads[2]["error"]["message"],
            "the engine ended the request without an answer"
        );
        assert!(translation.frames.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn respond_dispatches_non_streaming_json() {
        let events = vec![
            EngineEvent::Token {
                text: "Hi".to_owned(),
            },
            done("stop", 2, 1),
        ];

        match respond(&chat_request(false, false), &events, &meta()) {
            BridgeResponse::Json { status, body } => {
                assert_eq!(status, 200);
                assert_eq!(body["object"], "chat.completion");
                assert_eq!(body["choices"][0]["message"]["content"], "Hi");
                assert_eq!(body["choices"][0]["finish_reason"], "stop");
            }
            other => panic!("expected JSON, got {other:?}"),
        }
    }

    #[test]
    fn respond_dispatches_streaming_sse_with_usage() {
        let events = vec![
            EngineEvent::Ping,
            EngineEvent::Token {
                text: "Hi".to_owned(),
            },
            done("stop", 2, 1),
        ];

        let response = respond(&chat_request(true, true), &events, &meta());
        assert_eq!(response.status(), 200);
        assert!(response.is_sse());
        match response {
            BridgeResponse::Sse {
                status,
                body,
                error,
            } => {
                assert_eq!(status, 200);
                assert!(error.is_none());
                assert!(body.starts_with(": keep-alive\n\n"));
                assert!(body.ends_with("data: [DONE]\n\n"));
                let payloads = data_payloads(&body);
                assert_eq!(payloads.len(), 4);
                assert_eq!(payloads[3]["choices"], json!([]));
                assert_eq!(payloads[3]["usage"]["total_tokens"], 3);
            }
            other => panic!("expected SSE, got {other:?}"),
        }
    }

    #[test]
    fn respond_maps_errors_and_rejects_empty_messages() {
        let events = vec![EngineEvent::Error {
            message: "queue full".to_owned(),
            code: Some("queue_wait_timeout".to_owned()),
        }];

        match respond(&chat_request(false, false), &events, &meta()) {
            BridgeResponse::Json { status, body } => {
                assert_eq!(status, 429);
                assert_eq!(body["error"]["type"], "rate_limit_error");
                assert_eq!(body["error"]["code"], "queue_wait_timeout");
                assert_eq!(body["error"]["message"], "queue full");
            }
            other => panic!("expected JSON error, got {other:?}"),
        }

        let response = respond(&chat_request(true, false), &events, &meta());
        assert_eq!(response.status(), 200);
        match response {
            BridgeResponse::Sse {
                status,
                body,
                error,
            } => {
                assert_eq!(status, 200);
                assert_eq!(error.unwrap().status, 429);
                let payloads = data_payloads(&body);
                assert_eq!(payloads.len(), 1);
                assert_eq!(payloads[0]["error"]["type"], "rate_limit_error");
                assert!(body.ends_with("data: [DONE]\n\n"));
            }
            other => panic!("expected SSE error, got {other:?}"),
        }

        let mut empty = chat_request(false, false);
        empty.messages.clear();
        match respond(&empty, &[], &meta()) {
            BridgeResponse::Json { status, body } => {
                assert_eq!(status, 400);
                assert_eq!(body["error"]["type"], "invalid_request_error");
                assert!(body["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("messages must be a non-empty list"));
            }
            other => panic!("expected JSON invalid-request error, got {other:?}"),
        }
        let mut empty_stream = empty;
        empty_stream.stream = true;
        assert!(matches!(
            respond(&empty_stream, &[], &meta()),
            BridgeResponse::Json { status: 400, .. }
        ));
    }
}
