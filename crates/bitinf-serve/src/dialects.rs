//! Anthropic Messages (`/v1/messages`) and OpenAI Responses (`/v1/responses`)
//! dialect translation helpers.
//!
//! This is the pure, synchronous slice: JSON values in, normalized requests or
//! response values/events/framed SSE out. It mirrors the shape of reference's
//! `terminal/serve/frontend.py` (`anthropic_to_messages`), `serve/responses.py`
//! (`input_messages`, `request_tools`, `Assembler`, `error_body`),
//! `server_parts/anthropic_api.py` (`anthropic_collect`) and the route handlers
//! in `serve/server.py`. There is no engine, clock, UUID or file access here:
//! callers supply ids/timestamps, so fixtures are deterministic.
//!
//! # Ported subset
//!
//! * Anthropic request: `system` text blocks, string/block `messages`, `text`,
//!   `thinking`, `tool_use`, `tool_result` (including `tool_reference` to a
//!   deferred tool), image blocks (`image`, `image_url`, `input_image`),
//!   `tool_addition` blocks in system messages, `tools`
//!   (`name`/`description`/`input_schema`, `defer_loading`),
//!   `tool_choice` (`auto`/`any`/`none`/`tool`), `max_tokens`, `temperature`,
//!   `top_p`, `stream`, `stop_sequences`. Rich messages (images preserved as
//!   template parts) are in `rich_messages`; `messages` is their text-only
//!   projection for the existing engine bridge.
//! * Responses request: `instructions`, string/array `input` with `message`
//!   (`user`/`assistant`/`system`/`developer`), `reasoning` (text content and
//!   `reference.r1:` encrypted replay), `function_call`, `function_call_output`,
//!   `custom_tool_call`, `custom_tool_call_output`, `compaction_trigger`,
//!   function/custom/namespace/client `tool_search` `tools`, `tool_choice`,
//!   `max_output_tokens`, `temperature`, `top_p`, `stream`, `reasoning`,
//!   `text` (structured format + directive), `metadata` and `include`.
//!   Stateless requests reusing `previous_response_id`, `conversation`,
//!   `background` or `prompt` are refused like reference; stored response routes
//!   get the 404 shape from [`responses_stored_response_not_found`].
//!   [`normalize_responses_request_rich`] exposes images, the structured
//!   format and the encryption flag; [`normalize_responses_request`] keeps the
//!   original [`ResponsesRequest`] field set.
//! * Tool-call recovery: reference's `cut_arguments`/`_Lenient` recover complete
//!   members from truncated JSON-object arguments, unless the tool declares a
//!   parameter literally named `arguments`.
//! * Structured outputs: `text.format` -> response format, prompt directive
//!   injection, `extract_json`, `repair_latex_escapes`, duplicate-key checks,
//!   a JSON Schema subset (type, enum, const, anyOf/oneOf/allOf/not, local
//!   `$ref`, required, properties, additionalProperties, array items/bounds,
//!   string bounds, numeric bounds) and canonical compact JSON.
//! * Anthropic response: `message` object, the `message_start` /
//!   `content_block_*` / `message_delta` / `message_stop` events,
//!   [`anthropic_collect`], SSE `event:` + `data:` framing and error bodies /
//!   `event: error` frames.
//! * Responses response: the `response` base object, the typed event order
//!   (`response.created`, `response.in_progress`, item/delta/done events,
//!   `response.completed` / `response.incomplete` / `response.failed`), typed
//!   SSE framing, [`responses_collect`], error bodies with `param`/`code`,
//!   custom/tool-search/namespace output items and optional reasoning
//!   `encrypted_content`.
//! * Finish mapping: Anthropic `stop_reason` and Responses `completed` /
//!   `incomplete`; usage: Anthropic start/delta counts and Responses
//!   input/output/detail counts.
//!
//! # Deliberate gaps
//!
//! * Audio/document/file content blocks are ignored (Anthropic) or unsupported
//!   (Responses); only text and images are represented.
//! * Anthropic `redacted_thinking`, server tool blocks and tool-search
//!   orchestration beyond a single `tool_reference` load are not translated.
//! * Responses hosted tools are reported in `skipped_tools`; `agent_message`,
//!   `multi_agent_call`, `item_reference`, `tool_search_call` and
//!   `tool_search_output` input items are rejected (client `tool_search`
//!   declarations and output items are supported), `additional_tools` is
//!   ignored, and namespaces are one level deep.
//! * Structured schema validation is a documented subset: `pattern`,
//!   `format`, `multipleOf`, `uniqueItems`, `contains`, `if/then/else`,
//!   property dependencies, `$dynamicRef` and full metaschema checking are not
//!   implemented. Canonical JSON uses `serde_json`'s sorted object keys;
//!   reference's Python `json.dumps` preserves insertion order.
//! * Thinking/effort translation into engine kwargs and stop matching remain
//!   engine/template concerns.
//! * Deterministic response ids: item ids are derived from the supplied
//!   response id (`resp_x` -> `msg_x`, `rs_x`, `fc_x`, with `_N` suffixes for
//!   multiple tool calls) instead of reference's random UUIDs. SSE/event JSON is
//!   compact `serde_json` text where reference uses Python's `json.dumps` spacing
//!   (argument/tool-output strings use Python-style spacing where parity was
//!   practical).

use std::collections::{HashMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::api::{
    normalize_temperature, token_limit, value_is_truthy, ApiError, ChatMessage, ChatToolCall,
    ChatToolFunction,
};

/// Anthropic Messages endpoint path.
pub const ANTHROPIC_MESSAGES_PATH: &str = "/v1/messages";
/// OpenAI Responses endpoint path.
pub const RESPONSES_PATH: &str = "/v1/responses";
/// Anthropic non-streaming message `type`.
pub const ANTHROPIC_MESSAGE_TYPE: &str = "message";
/// Responses object `object` field.
pub const RESPONSE_OBJECT_TYPE: &str = "response";
/// SSE comment reference writes while the engine is still reading the prompt.
pub const SSE_KEEPALIVE: &str = ": keep-alive\n\n";

// ---------------------------------------------------------------------------
// Errors and framing
// ---------------------------------------------------------------------------

/// A request/response error carrying the HTTP status and the fields either
/// dialect renders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DialectError {
    pub status: u16,
    pub error_type: String,
    pub message: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

impl DialectError {
    pub fn new(status: u16, error_type: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            status,
            error_type: error_type.into(),
            message: message.into(),
            param: None,
            code: None,
        }
    }

    /// A 400 `invalid_request_error`.
    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", message)
    }

    /// A 500 `server_error`.
    pub fn server_error(message: impl Into<String>) -> Self {
        Self::new(500, "server_error", message)
    }

    /// A 400 error naming an unsupported parameter/code.
    pub fn unsupported(param: impl Into<String>, message: impl Into<String>) -> Self {
        Self::invalid_request(message)
            .with_param(param)
            .with_code("unsupported_parameter")
    }

    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    /// Anthropic non-streaming body: `{"error": {"type", "message", "code"?}}`.
    pub fn anthropic_envelope(&self) -> Value {
        anthropic_error_envelope(&self.message, &self.error_type, self.code.as_deref())
    }

    /// Responses body: `{"error": {"message", "type", "param", "code"}}`
    /// with explicit `null`s for absent `param`/`code`, as reference sends.
    pub fn responses_envelope(&self) -> Value {
        responses_error_envelope(
            &self.message,
            &self.error_type,
            self.param.as_deref(),
            self.code.as_deref(),
        )
    }

    /// Anthropic `event: error` event after the SSE headers are sent.
    pub fn anthropic_stream_event(&self) -> NamedEvent {
        anthropic_stream_error_event(&self.message, &self.error_type, self.code.as_deref())
    }
}

impl fmt::Display for DialectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for DialectError {}

impl From<ApiError> for DialectError {
    fn from(error: ApiError) -> Self {
        Self {
            status: error.status,
            error_type: error.error_type,
            message: error.message,
            param: error.param,
            code: error.code,
        }
    }
}

/// Anthropic error object. `code` is omitted when absent/empty.
fn anthropic_error_object(message: &str, error_type: &str, code: Option<&str>) -> Value {
    let mut error = Map::new();
    error.insert("type".to_owned(), Value::String(error_type.to_owned()));
    if let Some(code) = code.filter(|code| !code.is_empty()) {
        error.insert("code".to_owned(), Value::String(code.to_owned()));
    }
    error.insert("message".to_owned(), Value::String(message.to_owned()));
    Value::Object(error)
}

/// Anthropic non-streaming error body.
pub fn anthropic_error_envelope(message: &str, error_type: &str, code: Option<&str>) -> Value {
    json!({ "error": anthropic_error_object(message, error_type, code) })
}

/// Anthropic streamed error event (`event: error`, data `{"type":"error",...}`).
pub fn anthropic_stream_error_event(
    message: &str,
    error_type: &str,
    code: Option<&str>,
) -> NamedEvent {
    NamedEvent::new(
        "error",
        json!({
            "type": "error",
            "error": anthropic_error_object(message, error_type, code),
        }),
    )
}

/// A complete Anthropic error SSE frame.
pub fn anthropic_stream_error_frame(message: &str, error_type: &str, code: Option<&str>) -> String {
    let event = anthropic_stream_error_event(message, error_type, code);
    sse_event_frame(&event.event, &event.data)
}

/// Responses error body. Unlike Anthropic's, it always carries `param` and
/// `code`, as `null` when absent (reference `responses.error_body`).
pub fn responses_error_envelope(
    message: &str,
    error_type: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> Value {
    json!({
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    })
}

/// A stored-response route (`GET/DELETE/POST /v1/responses/{id}`) answer:
/// this server keeps none, exactly the 404 body reference sends.
pub fn responses_stored_response_not_found() -> (u16, Value) {
    (
        404,
        responses_error_envelope(
            "this server keeps no responses (stateless); send the whole conversation to POST /v1/responses",
            "invalid_request_error",
            None,
            Some("not_found"),
        ),
    )
}

/// Frame one named event: `event: NAME\ndata: JSON\n\n` (no trailing newline
/// after the blank line beyond the frame's own `\n\n`).
pub fn sse_event_frame(event_name: &str, data: &Value) -> String {
    let payload = serde_json::to_string(data).unwrap_or_else(|_| "null".to_owned());
    format!("event: {event_name}\ndata: {payload}\n\n")
}

/// One SSE event; `event` is the SSE event name and `data` its JSON payload.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedEvent {
    pub event: String,
    pub data: Value,
}

impl NamedEvent {
    pub fn new(event: impl Into<String>, data: Value) -> Self {
        Self {
            event: event.into(),
            data,
        }
    }
}

/// Frame a slice of named events into an SSE body (heartbeats are not
/// injected here; callers write [`SSE_KEEPALIVE`] when the engine pings).
pub fn sse_named_events(events: &[NamedEvent]) -> String {
    let mut out = String::new();
    for event in events {
        out.push_str(&sse_event_frame(&event.event, &event.data));
    }
    out
}

/// Complete Anthropic SSE stream for the supplied events.
pub fn anthropic_sse_stream(events: &[NamedEvent]) -> String {
    sse_named_events(events)
}

/// Complete Responses SSE stream for the supplied events.
pub fn responses_sse_stream(events: &[NamedEvent]) -> String {
    sse_named_events(events)
}

// ---------------------------------------------------------------------------
// Shared request/response value types
// ---------------------------------------------------------------------------

/// How a Responses tool call is rendered back to the client.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialectToolKind {
    #[default]
    Function,
    /// A free-form custom tool: the call carries one `input` string.
    Custom,
    /// Codex's client-side tool search (the item is `tool_search_call`).
    ToolSearch,
}

/// A normalized tool declaration consumed by a chat template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DialectToolDefinition {
    /// Template-facing name. Namespace members are flattened as
    /// `namespace.name`.
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub parameters: Value,
    #[serde(default)]
    pub kind: DialectToolKind,
    /// Responses namespace a call is rendered back into.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    /// Anthropic `defer_loading`: callable, but absent from the prompt's
    /// tools list until a `tool_reference` loads it.
    #[serde(default)]
    pub deferred: bool,
}

impl DialectToolDefinition {
    /// Responses-shaped echo of this declaration.
    pub fn to_responses_value(&self) -> Value {
        match self.kind {
            DialectToolKind::Function => json!({
                "type": "function",
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }),
            DialectToolKind::Custom => json!({
                "type": "custom",
                "name": self.name,
                "description": self.description,
            }),
            DialectToolKind::ToolSearch => json!({
                "type": "tool_search",
                "execution": "client",
            }),
        }
    }

    /// Template-facing declaration: what Anthropic `tool_reference` and
    /// `tool_addition` render inside `<tools>`.
    pub fn to_template_value(&self) -> Value {
        json!({
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        })
    }

    /// The un-namespaced name a Responses output item carries.
    pub fn response_name(&self) -> &str {
        match self.namespace.as_deref() {
            Some(namespace) => self
                .name
                .strip_prefix(&format!("{namespace}."))
                .unwrap_or(&self.name),
            None => &self.name,
        }
    }
}

/// Normalized message content: a plain string when there is no image, or
/// template parts (`{"type":"text","text":...}` /
/// `{"type":"image","source":...}`) when there is one, mirroring reference's
/// `_parts_of`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DialectContent {
    Text(String),
    Parts(Vec<Value>),
}

impl DialectContent {
    /// The text projection of this content (text parts concatenated).
    pub fn text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect(),
        }
    }

    pub fn has_image(&self) -> bool {
        matches!(self, Self::Parts(parts) if parts.iter().any(|part| part.get("type").and_then(Value::as_str) == Some("image")))
    }
}

impl From<String> for DialectContent {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for DialectContent {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

/// A normalized message that keeps image content parts intact. The legacy
/// [`ChatMessage`] view on requests is the text projection of these messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DialectMessage {
    pub role: String,
    pub content: DialectContent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

impl DialectMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: DialectContent::Text(content.into()),
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        }
    }

    pub fn rich(role: impl Into<String>, content: DialectContent) -> Self {
        Self {
            role: role.into(),
            content,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        }
    }

    pub fn tool_result(call_id: Option<String>, content: DialectContent) -> Self {
        Self {
            role: "tool".to_owned(),
            content,
            tool_call_id: call_id,
            reasoning_content: None,
            tool_calls: None,
        }
    }

    /// The text-only projection used by [`ChatMessage`] consumers.
    pub fn to_chat_message(&self) -> ChatMessage {
        ChatMessage {
            role: self.role.clone(),
            content: self.content.text(),
            tool_call_id: self.tool_call_id.clone(),
            reasoning_content: self.reasoning_content.clone(),
            tool_calls: self.tool_calls.clone(),
        }
    }
}

/// An image content part in template form: `{"type":"image","source":...}`.
fn image_part(source: &str) -> Value {
    json!({"type": "image", "source": source})
}

fn text_part(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

/// `_parts_of` for a list of typed text/image parts: a string when there is
/// no image, otherwise the template list preserving order.
fn parts_content(parts: Vec<Value>, has_image: bool, text: String) -> DialectContent {
    if has_image {
        DialectContent::Parts(parts)
    } else {
        DialectContent::Text(text)
    }
}

/// Normalized tool-choice value shared by both dialects.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DialectToolChoice {
    #[default]
    Auto,
    None,
    Required,
    /// Force one named tool.
    Tool(String),
}

impl DialectToolChoice {
    /// Responses-shaped echo (`"auto"` / `"none"` / `"required"` or
    /// `{"type":"function","name":...}`).
    pub fn to_responses_value(&self) -> Value {
        match self {
            Self::Auto => Value::String("auto".to_owned()),
            Self::None => Value::String("none".to_owned()),
            Self::Required => Value::String("required".to_owned()),
            Self::Tool(name) => json!({ "type": "function", "name": name }),
        }
    }
}

/// Token accounting normalized across dialects. `cached_tokens` is reference's
/// `reused`; `reasoning_tokens` is the engine's thinking-token count.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DialectUsage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl DialectUsage {
    pub fn new(prompt_tokens: u64, completion_tokens: u64) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            ..Self::default()
        }
    }

    /// `message_start.message.usage`: the prompt count is known, output is 0.
    pub fn anthropic_start_usage(&self) -> Value {
        json!({
            "input_tokens": self.prompt_tokens,
            "output_tokens": 0,
        })
    }

    /// Anthropic `message_delta.usage`, matching reference's cache accounting:
    /// `input_tokens` stays 1 (the last prompt token), the rest of the prompt
    /// is split into cache creation and cache reads.
    pub fn anthropic_delta_usage(&self) -> Value {
        let whole = self.prompt_tokens;
        let reused = self.cached_tokens.min(whole.saturating_sub(1));
        let read_now = whole.saturating_sub(reused);
        json!({
            "input_tokens": 1,
            "cache_creation_input_tokens": read_now.saturating_sub(1),
            "cache_read_input_tokens": reused,
            "output_tokens": self.completion_tokens,
        })
    }

    /// Responses `response.usage`.
    pub fn responses_usage(&self) -> Value {
        let prompt = self.prompt_tokens;
        let completion = self.completion_tokens;
        json!({
            "input_tokens": prompt,
            "input_tokens_details": { "cached_tokens": self.cached_tokens.min(prompt) },
            "output_tokens": completion,
            "output_tokens_details": { "reasoning_tokens": self.reasoning_tokens },
            "total_tokens": prompt.saturating_add(completion),
        })
    }
}

/// One complete tool call produced by the engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DialectToolCall {
    pub call_id: String,
    pub name: String,
    /// Arguments as the template's JSON value (normally an object).
    pub arguments: Value,
}

impl DialectToolCall {
    pub fn new(call_id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            call_id: call_id.into(),
            name: name.into(),
            arguments,
        }
    }
}

/// Internal result from which either dialect response is built. Finish uses
/// the engine vocabulary: `stop`, `length`, `cancel`, `tool_calls`,
/// `content_filter` (terminal failures `error`/`timeout`/`disconnect` are
/// errors, not responses).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DialectResult {
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<DialectToolCall>,
    pub finish_reason: String,
    #[serde(default)]
    pub usage: DialectUsage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    /// reference's `reference_rejected_tool_calls` marker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejected_tool_calls: Option<Value>,
    /// reference's `reference_unread_tool_markup` marker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unread_tool_markup: Option<Value>,
    /// Optional engine timings carried on the final event.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timings: Option<Value>,
}

// ---------------------------------------------------------------------------
// Anthropic Messages request
// ---------------------------------------------------------------------------

/// A normalized Anthropic Messages request.
///
/// `messages` is the template-ready conversation: `system` is prepended as a
/// leading `system` message, later `system` messages become `user` messages,
/// text blocks are concatenated, `thinking` becomes `reasoning_content`,
/// `tool_use` becomes a normalized tool call and `tool_result` becomes a
/// `tool` message. Tool results are reordered into call order when the run is
/// complete and unambiguous.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnthropicRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Text-only projection of `rich_messages` (existing chat-template view).
    pub messages: Vec<ChatMessage>,
    /// Full-fidelity normalized messages, including image content parts and
    /// `tool_reference`/`tool_addition` expansions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rich_messages: Vec<DialectMessage>,
    /// Prompt tool list: top-level non-deferred tools (empty when
    /// `tool_choice` is `"none"`). Added tools appear inline in the
    /// conversation instead.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<DialectToolDefinition>,
    /// Every callable tool: top-level tools (deferred included) and tools
    /// added by system `tool_addition` blocks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub callable_tools: Vec<DialectToolDefinition>,
    #[serde(default)]
    pub tool_choice: DialectToolChoice,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
}

/// Parse an Anthropic request body from JSON text (empty text is `{}`).
pub fn parse_anthropic_request(input: &str) -> Result<AnthropicRequest, DialectError> {
    let body = parse_json_body(input)?;
    normalize_anthropic_request(&body)
}

/// Normalize an Anthropic `/v1/messages` request.
fn env_to_user_rich(mut messages: Vec<DialectMessage>) -> Vec<DialectMessage> {
    if messages.len() < 2 || messages[0].role != "system" {
        return messages;
    }
    let DialectContent::Text(system) = &messages[0].content else {
        return messages;
    };
    let system = system.clone();
    let Some(env_start) = system.find("<env>\n") else {
        return messages;
    };
    let Some(env_end_rel) = system[env_start..].find("</env>") else {
        return messages;
    };
    let env_end = env_start + env_end_rel + "</env>".len();
    let before_env = system[..env_start].trim_end_matches('\n');
    let line_start = before_env.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let mut start = env_start;
    if before_env[line_start..].ends_with("environment you are running in:") {
        start = line_start;
    }
    let mut block = system[start..env_end].trim_end_matches('\n').to_string();
    let rest = format!(
        "{}{}",
        &system[..start],
        system[env_end..].trim_start_matches('\n')
    );
    let Some(user) = messages
        .iter_mut()
        .skip(1)
        .find(|message| message.role == "user")
    else {
        return messages;
    };
    match &mut user.content {
        DialectContent::Text(text) => {
            *text = format!("{block}\n\n{text}");
        }
        DialectContent::Parts(parts) => {
            block.push_str("\n\n");
            parts.insert(0, json!({"type": "text", "text": block}));
        }
    }
    messages[0].content = DialectContent::Text(rest);
    messages
}

pub fn normalize_anthropic_request(body: &Value) -> Result<AnthropicRequest, DialectError> {
    let object = body
        .as_object()
        .ok_or_else(|| DialectError::invalid_request("send a JSON object"))?;

    let model = object
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_owned);

    let tool_choice = anthropic_tool_choice(object.get("tool_choice"))?;
    let declared = anthropic_tools(object.get("tools"))?;
    let mut tools: Vec<DialectToolDefinition> = declared
        .iter()
        .filter(|tool| !tool.deferred)
        .cloned()
        .collect();
    let deferred: HashMap<String, DialectToolDefinition> = declared
        .iter()
        .filter(|tool| tool.deferred)
        .map(|tool| (tool.name.clone(), tool.clone()))
        .collect();
    let mut shown: HashSet<String> = tools.iter().map(|tool| tool.name.clone()).collect();
    let mut callable_tools = declared.clone();
    for addition in anthropic_tool_additions(object) {
        if !callable_tools.iter().any(|tool| tool.name == addition.name) {
            callable_tools.push(addition);
        }
    }

    let mut rich_messages: Vec<DialectMessage> = Vec::new();
    if let Some(system) = anthropic_system_text(object.get("system"))? {
        rich_messages.push(DialectMessage::text("system", system));
    }

    for (index, message) in object_list(object.get("messages"), "messages")?
        .into_iter()
        .enumerate()
    {
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                DialectError::invalid_request(format!("messages[{index}].role must be a string"))
            })?
            .to_owned();
        let content = message.get("content");
        match content {
            None | Some(Value::Null) => {}
            Some(Value::String(text)) => {
                rich_messages.push(DialectMessage::text(role, text.clone()))
            }
            Some(Value::Array(blocks)) => {
                // Claude Code's image user turn: text and images only, no
                // tool results (reference keeps it as one content list).
                if role == "user"
                    && blocks_have_image(blocks)
                    && !blocks.iter().any(|block| {
                        block.get("type").and_then(Value::as_str) == Some("tool_result")
                    })
                {
                    let content = anthropic_blocks_parts(blocks, &deferred, false)?;
                    rich_messages.push(DialectMessage::rich(role, content));
                    continue;
                }

                let mut text = String::new();
                let mut reasoning = String::new();
                let mut calls: Vec<ChatToolCall> = Vec::new();
                let mut parts: Vec<Value> = Vec::new();
                let mut has_image = false;
                for (block_index, block) in blocks.iter().enumerate() {
                    let Some(block) = block.as_object() else {
                        continue;
                    };
                    let path = format!("messages[{index}].content[{block_index}]");
                    match block.get("type").and_then(Value::as_str).unwrap_or("") {
                        "text" => {
                            let value = optional_string(block, "text", &path)?;
                            text.push_str(&value);
                            parts.push(text_part(&value));
                        }
                        "image" | "image_url" | "input_image" => {
                            parts.push(image_part(&image_source(block)));
                            has_image = true;
                        }
                        "thinking" => match block.get("thinking") {
                            None | Some(Value::Null) => {}
                            Some(Value::String(value)) => reasoning.push_str(value),
                            Some(_) => {
                                return Err(DialectError::invalid_request(format!(
                                    "{path}.thinking must be a string"
                                )))
                            }
                        },
                        "tool_use" => {
                            let name = block
                                .get("name")
                                .and_then(Value::as_str)
                                .filter(|name| !name.is_empty())
                                .ok_or_else(|| {
                                    DialectError::invalid_request(format!(
                                        "{path}.name must be a non-empty string"
                                    ))
                                })?;
                            let declared_parameters = declared_parameters(&declared, name);
                            calls.push(ChatToolCall {
                                id: string_field(block, "id"),
                                kind: None,
                                function: ChatToolFunction {
                                    name: Some(name.to_owned()),
                                    arguments: anthropic_tool_arguments(
                                        block.get("input"),
                                        declared_parameters.as_ref(),
                                    ),
                                },
                            });
                        }
                        "tool_result" => {
                            let content = anthropic_blocks_parts_value(
                                block.get("content"),
                                &format!("{path}.content"),
                                &deferred,
                                true,
                            )?;
                            rich_messages.push(DialectMessage::tool_result(
                                string_field(block, "tool_use_id"),
                                content,
                            ));
                        }
                        "tool_addition" if role == "system" => {
                            if let Some(addition) = anthropic_tool_addition(block) {
                                if !shown.contains(&addition.name) {
                                    shown.insert(addition.name.clone());
                                    let definition = callable_tools
                                        .iter()
                                        .find(|tool| tool.name == addition.name)
                                        .cloned()
                                        .unwrap_or(addition);
                                    let added = format!(
                                        "<tools>\n{}\n</tools>",
                                        definition.to_template_value()
                                    );
                                    text.push_str(&added);
                                    parts.push(text_part(&added));
                                }
                            }
                        }
                        // `redacted_thinking`, server tool blocks and
                        // unknown block types are not read.
                        _ => {}
                    }
                }
                if !text.is_empty()
                    || !calls.is_empty()
                    || !reasoning.is_empty()
                    || !parts.is_empty()
                {
                    rich_messages.push(DialectMessage {
                        role,
                        content: parts_content(parts, has_image, text),
                        tool_call_id: None,
                        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                        tool_calls: (!calls.is_empty()).then_some(calls),
                    });
                }
            }
            Some(_) => {
                return Err(DialectError::invalid_request(format!(
                    "messages[{index}].content must be a string or an array of content blocks"
                )))
            }
        }
    }

    order_tool_results_rich(&mut rich_messages);
    late_system_to_user_rich(&mut rich_messages);
    if crate::template::env_to_user_enabled() {
        rich_messages = env_to_user_rich(rich_messages);
    }

    if tool_choice == DialectToolChoice::None {
        tools.clear();
    }
    let messages: Vec<ChatMessage> = rich_messages
        .iter()
        .map(DialectMessage::to_chat_message)
        .collect();

    let max_tokens =
        token_limit(object.get("max_tokens"), "max_tokens").map_err(DialectError::from)?;
    let temperature =
        normalize_temperature(object.get("temperature")).map_err(DialectError::from)?;
    let top_p = normalize_number(object.get("top_p"), "top_p")?;
    let stream = object.get("stream").map(value_is_truthy).unwrap_or(false);
    let stop_sequences = normalize_stop_sequences(object.get("stop_sequences"))?;

    Ok(AnthropicRequest {
        model,
        messages,
        rich_messages,
        tools,
        callable_tools,
        tool_choice,
        max_tokens,
        temperature,
        top_p,
        stream,
        stop_sequences,
    })
}

fn blocks_have_image(blocks: &[Value]) -> bool {
    blocks.iter().any(|block| {
        block
            .as_object()
            .and_then(|block| block.get("type"))
            .and_then(Value::as_str)
            .is_some_and(|kind| matches!(kind, "image" | "image_url" | "input_image"))
    })
}

/// `_image_source`: a data: URL / http(s) URL / path from any image block
/// shape the dialects send.
fn image_source(part: &Map<String, Value>) -> String {
    if part.get("type").and_then(Value::as_str) == Some("image") {
        let source = part.get("source").and_then(Value::as_object);
        if source
            .and_then(|source| source.get("type"))
            .and_then(Value::as_str)
            == Some("base64")
        {
            let media_type = source
                .and_then(|source| source.get("media_type"))
                .and_then(Value::as_str)
                .unwrap_or("image/png");
            let data = source
                .and_then(|source| source.get("data"))
                .and_then(Value::as_str)
                .unwrap_or("");
            return format!("data:{media_type};base64,{data}");
        }
        return source
            .and_then(|source| {
                source
                    .get("url")
                    .or_else(|| source.get("path"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("")
            .to_owned();
    }
    match part.get("image_url") {
        Some(Value::Object(url)) => url
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned(),
        Some(Value::String(url)) => url.clone(),
        _ => String::new(),
    }
}

/// Template parts for an Anthropic block list. `tool_references` replaces a
/// known deferred tool reference with the tool's declaration, as reference's
/// `_tool_references` does.
fn anthropic_blocks_parts(
    blocks: &[Value],
    deferred: &HashMap<String, DialectToolDefinition>,
    tool_references: bool,
) -> Result<DialectContent, DialectError> {
    let value = Value::Array(blocks.to_vec());
    anthropic_blocks_parts_value(Some(&value), "", deferred, tool_references)
}

fn anthropic_blocks_parts_value(
    value: Option<&Value>,
    path: &str,
    deferred: &HashMap<String, DialectToolDefinition>,
    tool_references: bool,
) -> Result<DialectContent, DialectError> {
    match value {
        None | Some(Value::Null) => Ok(DialectContent::Text(String::new())),
        Some(Value::String(text)) => Ok(DialectContent::Text(text.clone())),
        Some(Value::Array(blocks)) => {
            let mut text = String::new();
            let mut parts = Vec::new();
            let mut has_image = false;
            for (index, block) in blocks.iter().enumerate() {
                let Some(block) = block.as_object() else {
                    continue;
                };
                let block_path = if path.is_empty() {
                    format!("[{index}]")
                } else {
                    format!("{path}[{index}]")
                };
                match block.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text" | "input_text" | "" => {
                        let value = optional_string(block, "text", &block_path)?;
                        text.push_str(&value);
                        parts.push(text_part(&value));
                    }
                    "image" | "image_url" | "input_image" => {
                        parts.push(image_part(&image_source(block)));
                        has_image = true;
                    }
                    "tool_reference" if tool_references => {
                        if let Some(definition) = block
                            .get("tool_name")
                            .and_then(Value::as_str)
                            .and_then(|name| deferred.get(name))
                        {
                            let loaded =
                                format!("<tools>\n{}\n</tools>", definition.to_template_value());
                            text.push_str(&loaded);
                            parts.push(text_part(&loaded));
                        }
                    }
                    // Unknown/unread blocks are left out of `_parts_of`.
                    _ => {}
                }
            }
            Ok(parts_content(parts, has_image, text))
        }
        Some(_) => Err(DialectError::invalid_request(format!(
            "{path} must be a string or an array of content parts"
        ))),
    }
}

fn anthropic_system_text(value: Option<&Value>) -> Result<Option<String>, DialectError> {
    let Some(value) = value.filter(|value| value_is_truthy(value)) else {
        return Ok(None);
    };
    match value {
        Value::String(text) => Ok(Some(text.clone())),
        Value::Array(parts) => {
            let mut out = String::new();
            for (index, part) in parts.iter().enumerate() {
                let Some(part) = part.as_object() else {
                    continue;
                };
                match part.get("type").and_then(Value::as_str) {
                    Some("text" | "input_text") | None => {
                        out.push_str(&optional_string(part, "text", &format!("system[{index}]"))?);
                    }
                    _ => {}
                }
            }
            Ok(Some(out))
        }
        _ => Err(DialectError::invalid_request(
            "system must be a string or an array of content blocks",
        )),
    }
}

fn anthropic_tools(value: Option<&Value>) -> Result<Vec<DialectToolDefinition>, DialectError> {
    let raw = object_list(value, "tools")?;
    let mut tools = Vec::with_capacity(raw.len());
    for (index, tool) in raw.iter().enumerate() {
        let name = tool
            .get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                DialectError::invalid_request(format!(
                    "tools[{index}] has no name: each tool must be {{\"name\": ..., \"input_schema\": {{...}}}}"
                ))
            })?;
        let description = match tool.get("description") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(description)) => description.clone(),
            Some(_) => {
                return Err(DialectError::invalid_request(format!(
                    "tools[{index}].description must be a string"
                )))
            }
        };
        let parameters = match tool.get("input_schema") {
            None | Some(Value::Null) => json!({}),
            Some(Value::Object(schema)) => Value::Object(schema.clone()),
            Some(_) => {
                return Err(DialectError::invalid_request(format!(
                    "tools[{index}] ({name}): \"input_schema\" must be an object (the JSON schema of its parameters)"
                )))
            }
        };
        tools.push(DialectToolDefinition {
            name: name.to_owned(),
            description,
            parameters,
            kind: DialectToolKind::Function,
            namespace: None,
            deferred: tool
                .get("defer_loading")
                .map(value_is_truthy)
                .unwrap_or(false),
        });
    }
    Ok(tools)
}

/// One `tool_addition` block's definition (Claude Code adds MCP tools this
/// way inside a system message).
fn anthropic_tool_addition(block: &Map<String, Value>) -> Option<DialectToolDefinition> {
    if block.get("type").and_then(Value::as_str) != Some("tool_addition") {
        return None;
    }
    let tool = block.get("tool")?.as_object()?;
    if tool.get("type").and_then(Value::as_str) != Some("tool_definition") {
        return None;
    }
    let definition = tool.get("definition")?.as_object()?;
    let name = definition
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| !name.is_empty())?;
    let description = match definition.get("description") {
        None | Some(Value::Null) => "",
        Some(Value::String(text)) => text.as_str(),
        Some(_) => return None,
    };
    let parameters = match definition.get("input_schema") {
        None | Some(Value::Null) => json!({}),
        Some(Value::Object(schema)) => Value::Object(schema.clone()),
        Some(_) => return None,
    };
    Some(DialectToolDefinition {
        name: name.to_owned(),
        description: description.to_owned(),
        parameters,
        kind: DialectToolKind::Function,
        namespace: None,
        deferred: false,
    })
}

/// Every valid tool definition a system message adds, in order.
fn anthropic_tool_additions(body: &Map<String, Value>) -> Vec<DialectToolDefinition> {
    let mut out = Vec::new();
    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return out;
    };
    for message in messages {
        let Some(message) = message.as_object() else {
            continue;
        };
        if message.get("role").and_then(Value::as_str) != Some("system") {
            continue;
        }
        let Some(content) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for block in content {
            if let Some(block) = block.as_object() {
                if let Some(addition) = anthropic_tool_addition(block) {
                    out.push(addition);
                }
            }
        }
    }
    out
}

/// The declared parameter names for a tool call, used by lenient argument
/// recovery (reference's `declared_parameters`).
fn declared_parameters(tools: &[DialectToolDefinition], name: &str) -> Option<HashSet<String>> {
    for tool in tools {
        let matches = tool.name == name
            || tool.name.strip_prefix(&format!("{name}.")).is_some()
            || name.strip_prefix(&format!("{}.", tool.name)).is_some()
            || name.ends_with(&format!(".{}", tool.name));
        if !matches {
            continue;
        }
        let properties = tool
            .parameters
            .as_object()
            .and_then(|schema| schema.get("properties"))
            .and_then(Value::as_object);
        return Some(
            properties
                .map(|properties| properties.keys().cloned().collect())
                .unwrap_or_default(),
        );
    }
    None
}

fn anthropic_tool_choice(value: Option<&Value>) -> Result<DialectToolChoice, DialectError> {
    match value {
        None | Some(Value::Null) => Ok(DialectToolChoice::Auto),
        Some(Value::Object(choice)) => match choice.get("type").and_then(Value::as_str) {
            Some("auto") => Ok(DialectToolChoice::Auto),
            Some("any") => Ok(DialectToolChoice::Required),
            Some("none") => Ok(DialectToolChoice::None),
            Some("tool") => {
                let name = choice
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| {
                        DialectError::invalid_request(
                            "tool_choice.name must be a non-empty string for type \"tool\"",
                        )
                        .with_param("tool_choice.name")
                    })?;
                Ok(DialectToolChoice::Tool(name.to_owned()))
            }
            _ => Err(DialectError::invalid_request(
                "tool_choice.type must be auto, any, none or tool",
            )
            .with_param("tool_choice.type")),
        },
        Some(_) => Err(
            DialectError::invalid_request("tool_choice must be an object")
                .with_param("tool_choice"),
        ),
    }
}

fn normalize_stop_sequences(value: Option<&Value>) -> Result<Vec<String>, DialectError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let text = item.as_str().ok_or_else(|| {
                    DialectError::invalid_request("stop_sequences must be a list of strings")
                })?;
                if !text.is_empty() {
                    out.push(text.to_owned());
                }
            }
            Ok(out)
        }
        Some(_) => Err(DialectError::invalid_request(
            "stop_sequences must be a list of strings",
        )),
    }
}

// ---------------------------------------------------------------------------
// OpenAI Responses request
// ---------------------------------------------------------------------------

/// A normalized OpenAI Responses request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponsesRequest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Normalized `instructions` text (string form); also present as the
    /// leading system message in `messages` when non-empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Text-only projection of the normalized conversation.
    pub messages: Vec<ChatMessage>,
    /// Effective template tool declarations (empty when `tool_choice` is
    /// `"none"`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<DialectToolDefinition>,
    /// Hosted/unsupported tool types reference would leave out of the prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_tools: Vec<String>,
    #[serde(default)]
    pub tool_choice: DialectToolChoice,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default)]
    pub stream: bool,
    /// Validated `reasoning` object (effort/summary kept for the response echo).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Value>,
    /// Validated `text` object (format kept for the response echo; structured
    /// validation is available through [`structured_format_from_text`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Value>,
}

/// The full-fidelity Responses normalization used by the extended helpers.
/// [`ResponsesRequest`] itself keeps the original field set for callers that
/// construct it directly; this wrapper adds rich messages, structured-output
/// metadata and the reasoning-encryption include flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponsesRichRequest {
    pub request: ResponsesRequest,
    pub rich_instructions: Option<DialectContent>,
    pub rich_messages: Vec<DialectMessage>,
    pub structured_format: Option<StructuredFormat>,
    pub include_encrypted_reasoning: bool,
}

/// Parse a Responses request body from JSON text (empty text is `{}`).
pub fn parse_responses_request(input: &str) -> Result<ResponsesRequest, DialectError> {
    let body = parse_json_body(input)?;
    normalize_responses_request(&body)
}

/// Normalize an OpenAI `/v1/responses` request (the compatibility view).
pub fn normalize_responses_request(body: &Value) -> Result<ResponsesRequest, DialectError> {
    Ok(normalize_responses_request_rich(body)?.request)
}

/// Full-fidelity normalization: rich messages, structured format and the
/// reasoning-encryption include flag alongside the compatibility request.
pub fn normalize_responses_request_rich(
    body: &Value,
) -> Result<ResponsesRichRequest, DialectError> {
    let object = body
        .as_object()
        .ok_or_else(|| DialectError::invalid_request("send a JSON object"))?;

    // Stateless server refusals from responses.check_request.
    if object
        .get("previous_response_id")
        .map(value_is_truthy)
        .unwrap_or(false)
    {
        return Err(DialectError::unsupported(
            "previous_response_id",
            "this server keeps no responses (stateless): send the whole conversation in input instead of previous_response_id",
        ));
    }
    if object
        .get("conversation")
        .map(value_is_truthy)
        .unwrap_or(false)
    {
        return Err(DialectError::unsupported(
            "conversation",
            "this server keeps no conversations (stateless): send the whole conversation in input",
        ));
    }
    if object
        .get("background")
        .map(value_is_truthy)
        .unwrap_or(false)
    {
        return Err(DialectError::unsupported(
            "background",
            "background responses are not supported: use stream or wait for the answer",
        ));
    }
    if object.get("prompt").map(value_is_truthy).unwrap_or(false) {
        return Err(DialectError::unsupported(
            "prompt",
            "stored prompt templates are not supported: send instructions and input",
        ));
    }

    let max_output_tokens = token_limit(object.get("max_output_tokens"), "max_output_tokens")
        .map_err(DialectError::from)?;

    let reasoning = match object.get("reasoning") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => {
            if let Some(effort) = map.get("effort") {
                if !valid_reasoning_effort(effort) {
                    return Err(DialectError::invalid_request(format!(
                        "unknown reasoning effort {}: use none, low, medium or high",
                        effort
                    ))
                    .with_param("reasoning.effort"));
                }
            }
            Some(Value::Object(map.clone()))
        }
        Some(_) => {
            return Err(DialectError::invalid_request("reasoning must be an object")
                .with_param("reasoning"))
        }
    };

    let text = match object.get("text") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(Value::Object(map.clone())),
        Some(_) => {
            return Err(DialectError::invalid_request("text must be an object").with_param("text"))
        }
    };

    let metadata = match object.get("metadata") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(Value::Object(map.clone())),
        Some(_) => {
            return Err(
                DialectError::invalid_request("metadata must be an object").with_param("metadata")
            )
        }
    };

    let rich_instructions = match object.get("instructions") {
        None | Some(Value::Null) => None,
        Some(Value::String(instructions)) => {
            if instructions.is_empty() {
                None
            } else {
                Some(DialectContent::Text(instructions.clone()))
            }
        }
        Some(value) => Some(responses_content_typed(Some(value), "instructions")?),
    };
    let instructions = rich_instructions.as_ref().map(DialectContent::text);

    let tool_choice = responses_tool_choice(object.get("tool_choice"))?;
    let (all_tools, skipped_tools) = responses_tools(object.get("tools"))?;
    let mut rich_messages =
        responses_input_messages(object, rich_instructions.as_ref(), &all_tools)?;
    let mut tools = all_tools;
    if tool_choice == DialectToolChoice::None {
        tools.clear();
    }

    let response_format = responses_text_format_from_text(object.get("text"))?;
    let structured_format = prepare_structured_output(
        &mut rich_messages,
        response_format.as_ref(),
        !tools.is_empty(),
    )
    .map_err(|error| {
        let message = error.message.replace("response_format", "text.format");
        // Keep the status/type/code fields, only rewrite the field
        // names in the message as the Responses handler does.
        let mut mapped = error;
        mapped.message = message;
        mapped
    })?;

    let messages: Vec<ChatMessage> = rich_messages
        .iter()
        .map(DialectMessage::to_chat_message)
        .collect();

    let parallel_tool_calls = match object.get("parallel_tool_calls") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(value)) => Some(*value),
        Some(_) => {
            return Err(
                DialectError::invalid_request("parallel_tool_calls must be a boolean")
                    .with_param("parallel_tool_calls"),
            )
        }
    };

    let model = object
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_owned);
    let temperature =
        normalize_temperature(object.get("temperature")).map_err(DialectError::from)?;
    let top_p = normalize_number(object.get("top_p"), "top_p")?;
    let stream = object.get("stream").map(value_is_truthy).unwrap_or(false);
    let include_encrypted_reasoning =
        object
            .get("include")
            .and_then(Value::as_array)
            .is_some_and(|include| {
                include
                    .iter()
                    .any(|item| item.as_str() == Some("reasoning.encrypted_content"))
            });

    Ok(ResponsesRichRequest {
        request: ResponsesRequest {
            model,
            instructions,
            messages,
            tools,
            skipped_tools,
            tool_choice,
            parallel_tool_calls,
            max_output_tokens,
            temperature,
            top_p,
            stream,
            reasoning,
            text,
            metadata,
        },
        rich_instructions,
        rich_messages,
        structured_format,
        include_encrypted_reasoning,
    })
}

fn responses_input_messages(
    object: &Map<String, Value>,
    instructions: Option<&DialectContent>,
    declared_tools: &[DialectToolDefinition],
) -> Result<Vec<DialectMessage>, DialectError> {
    let mut messages = Vec::new();
    if let Some(instructions) = instructions {
        messages.push(DialectMessage::rich("system", instructions.clone()));
    }

    let input = object.get("input").ok_or_else(|| {
        DialectError::unsupported(
            "input",
            "input is required: a string or an array of input items",
        )
    })?;
    let raw_items: Vec<Value> = match input {
        Value::String(text) => vec![json!({"type": "message", "role": "user", "content": text})],
        Value::Array(items) => items.clone(),
        Value::Null => {
            return Err(DialectError::unsupported(
                "input",
                "input is required: a string or an array of input items",
            ))
        }
        _ => {
            return Err(DialectError::invalid_request(
                "input must be a string or an array of input items",
            )
            .with_param("input"))
        }
    };

    let mut thinking: Vec<String> = Vec::new();
    let mut open_turn: Option<usize> = None;

    for (index, item) in raw_items.iter().enumerate() {
        let param = format!("input[{index}]");
        let Some(item) = item.as_object() else {
            return Err(
                DialectError::invalid_request("expected an input item object").with_param(param),
            );
        };
        let kind = match item.get("type") {
            None | Some(Value::Null) => {
                if item.contains_key("role") {
                    Some("message")
                } else {
                    None
                }
            }
            Some(Value::String(kind)) if !kind.is_empty() => Some(kind.as_str()),
            Some(Value::String(_)) => {
                if item.contains_key("role") {
                    Some("message")
                } else {
                    None
                }
            }
            Some(_) => {
                return Err(
                    DialectError::invalid_request("input item type must be a string")
                        .with_param(format!("{param}.type")),
                )
            }
        };

        match kind {
            Some("message") => {
                let role = item.get("role").and_then(Value::as_str).ok_or_else(|| {
                    DialectError::invalid_request(format!("{param}.role must be a string"))
                })?;
                if !matches!(role, "user" | "assistant" | "system" | "developer") {
                    return Err(DialectError::invalid_request(format!(
                        "unknown message role {role:?}"
                    ))
                    .with_param(format!("{param}.role")));
                }
                let content = responses_content_typed(item.get("content"), &format!("{param}.content"))?;
                if role == "assistant" {
                    // reference keeps only the text of an assistant message's
                    // content parts (`turn(...)` joins text parts).
                    let index = start_assistant_turn(&mut messages, &mut thinking, content.text());
                    open_turn = Some(index);
                } else {
                    open_turn = None;
                    thinking.clear();
                    messages.push(DialectMessage::rich(
                        if role == "developer" { "system" } else { role },
                        content,
                    ));
                }
            }
            Some("reasoning") => {
                let text = responses_reasoning_text(item, &param)?;
                if !text.is_empty() {
                    if let Some(index) = open_turn {
                        let turn = &messages[index];
                        if turn.tool_calls.as_ref().is_some_and(|calls| !calls.is_empty())
                            || !turn.content.text().is_empty()
                        {
                            open_turn = None;
                        }
                    }
                    thinking.push(text);
                }
            }
            Some("function_call" | "custom_tool_call") => {
                let custom = kind == Some("custom_tool_call");
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| {
                        DialectError::invalid_request(format!("a {} needs a name", kind.unwrap_or("function_call")))
                            .with_param(format!("{param}.name"))
                    })?;
                let name = match item
                    .get("namespace")
                    .and_then(Value::as_str)
                    .filter(|namespace| !namespace.is_empty())
                {
                    Some(namespace) => format!("{namespace}.{name}"),
                    None => name.to_owned(),
                };
                let arguments = if custom {
                    json!({
                        "input": match item.get("input") {
                            Some(Value::String(input)) => input.clone(),
                            _ => String::new(),
                        }
                    })
                } else {
                    let declared = declared_parameters(declared_tools, &name);
                    responses_tool_arguments(
                        item.get("arguments"),
                        &format!("{param}.arguments"),
                        declared.as_ref(),
                    )?
                };
                let target = if open_turn.is_none() || !thinking.is_empty() {
                    let index = start_assistant_turn(&mut messages, &mut thinking, String::new());
                    open_turn = Some(index);
                    index
                } else {
                    open_turn.unwrap_or_default()
                };
                messages[target]
                    .tool_calls
                    .get_or_insert_with(Vec::new)
                    .push(ChatToolCall {
                        id: string_field(item, "call_id"),
                        kind: None,
                        function: ChatToolFunction {
                            name: Some(name),
                            arguments,
                        },
                    });
            }
            Some("function_call_output" | "custom_tool_call_output") => {
                let content =
                    responses_tool_output_typed(item, &format!("{param}.output"))?;
                messages.push(DialectMessage::tool_result(
                    string_field(item, "call_id"),
                    content,
                ));
                open_turn = None;
                thinking.clear();
            }
            Some("compaction_trigger") => {
                let content = match item.get("content") {
                    Some(value)
                        if !matches!(value, Value::Null)
                            && !(matches!(value, Value::String(text) if text.is_empty()))
                            && !(matches!(value, Value::Array(items) if items.is_empty())) =>
                    {
                        Some(responses_content_typed(
                            item.get("content"),
                            &format!("{param}.content"),
                        )?)
                    }
                    _ => item
                        .get("prompt")
                        .or_else(|| item.get("text"))
                        .and_then(Value::as_str)
                        .filter(|text| !text.trim().is_empty())
                        .map(|text| DialectContent::Text(text.to_owned())),
                };
                if let Some(content) = content {
                    open_turn = None;
                    thinking.clear();
                    messages.push(DialectMessage::rich("user", content));
                }
            }
            // Accepted marker this slice does not need to translate.
            Some("additional_tools") => {}
            Some("item_reference") => {
                return Err(DialectError::unsupported(
                    param,
                    "item references need stored responses, and this server keeps none: send the items themselves",
                ))
            }
            Some(other) => {
                return Err(DialectError::unsupported(
                    format!("{param}.type"),
                    format!("input items of type {other:?} are not supported in this port"),
                ))
            }
            None => {
                return Err(DialectError::unsupported(
                    format!("{param}.type"),
                    "input items of type null are not supported",
                ))
            }
        }
    }

    order_tool_results_rich(&mut messages);
    merge_leading_system_rich(&mut messages);
    late_system_to_user_rich(&mut messages);
    Ok(messages)
}

fn start_assistant_turn(
    messages: &mut Vec<DialectMessage>,
    thinking: &mut Vec<String>,
    content: String,
) -> usize {
    let reasoning = if thinking.is_empty() {
        None
    } else {
        let joined = thinking.join("");
        thinking.clear();
        Some(joined)
    };
    messages.push(DialectMessage {
        role: "assistant".to_owned(),
        content: DialectContent::Text(content),
        tool_call_id: None,
        reasoning_content: reasoning,
        tool_calls: None,
    });
    messages.len() - 1
}

fn responses_reasoning_text(
    item: &Map<String, Value>,
    param: &str,
) -> Result<String, DialectError> {
    let mut texts = Vec::new();
    if let Some(Value::Array(content)) = item.get("content") {
        for part in content {
            let Some(part) = part.as_object() else {
                continue;
            };
            if matches!(
                part.get("type").and_then(Value::as_str),
                Some("reasoning_text" | "text")
            ) {
                texts.push(part.get("text").and_then(Value::as_str).unwrap_or(""));
            }
        }
    }
    if !texts.is_empty() {
        return Ok(texts.join(""));
    }
    if let Some(encrypted) = item.get("encrypted_content").and_then(Value::as_str) {
        if let Some(rest) = encrypted.strip_prefix(crate::compat::ENCRYPTED_REASONING_PREFIX) {
            let damaged = |_error: &str| {
                DialectError::invalid_request("this reasoning item's encrypted_content is damaged")
                    .with_param(format!("{param}.encrypted_content"))
                    .with_code("invalid_encrypted_content")
            };
            let decoded = base64_decode(rest).map_err(|_| damaged("base64"))?;
            let value: Value = serde_json::from_slice(&decoded).map_err(|_| damaged("json"))?;
            let text = value
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| damaged("text"))?;
            return Ok(text.to_owned());
        }
    }
    Ok(String::new())
}

/// Responses content parts -> text or template parts. Text-like parts and
/// refusals are admitted; image parts become `{"type":"image","source":...}`.
fn responses_content_typed(
    value: Option<&Value>,
    param: &str,
) -> Result<DialectContent, DialectError> {
    match value {
        None | Some(Value::Null) => Ok(DialectContent::Text(String::new())),
        Some(Value::String(text)) => Ok(DialectContent::Text(text.clone())),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            let mut out = Vec::new();
            let mut has_image = false;
            for (index, part) in parts.iter().enumerate() {
                if let Some(piece) = part.as_str() {
                    text.push_str(piece);
                    out.push(text_part(piece));
                    continue;
                }
                let Some(part) = part.as_object() else {
                    return Err(
                        DialectError::invalid_request("expected a content part object")
                            .with_param(format!("{param}[{index}]")),
                    );
                };
                match part.get("type").and_then(Value::as_str) {
                    Some("input_text" | "output_text" | "text" | "summary_text" | "reasoning_text") => {
                        let piece = optional_string(part, "text", &format!("{param}[{index}]"))?;
                        text.push_str(&piece);
                        out.push(text_part(&piece));
                    }
                    Some("refusal") => {
                        let piece = optional_string(part, "refusal", &format!("{param}[{index}]"))?;
                        text.push_str(&piece);
                        out.push(text_part(&piece));
                    }
                    Some("input_image" | "image_url") => {
                        if !part.get("image_url").is_some_and(value_is_truthy) {
                            return Err(DialectError::unsupported(
                                format!("{param}[{index}]"),
                                "only images given as image_url (a data: or http(s) URL) are supported; this server keeps no files",
                            ));
                        }
                        out.push(image_part(&image_source(part)));
                        has_image = true;
                    }
                    other => {
                        return Err(DialectError::unsupported(
                            format!("{param}[{index}].type"),
                            format!(
                                "content parts of type {other:?} are not supported (text and images are)"
                            ),
                        ))
                    }
                }
            }
            Ok(parts_content(out, has_image, text))
        }
        Some(_) => Err(DialectError::invalid_request(
            "expected a string or an array of content parts",
        )
        .with_param(param)),
    }
}

fn responses_tool_output_typed(
    item: &Map<String, Value>,
    param: &str,
) -> Result<DialectContent, DialectError> {
    match item.get("output") {
        Some(Value::Object(map)) => Ok(DialectContent::Text(python_json_dumps(&Value::Object(
            map.clone(),
        )))),
        Some(Value::String(text)) => Ok(DialectContent::Text(text.clone())),
        other => responses_content_typed(other, param),
    }
}

fn responses_tools(
    value: Option<&Value>,
) -> Result<(Vec<DialectToolDefinition>, Vec<String>), DialectError> {
    let raw = match value {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items.clone(),
        Some(Value::String(text)) if text.is_empty() => Vec::new(),
        _ => {
            return Err(DialectError::invalid_request("tools must be an array").with_param("tools"))
        }
    };
    let mut tools = Vec::new();
    let mut skipped = Vec::new();
    for (index, tool) in raw.iter().enumerate() {
        let param = format!("tools[{index}]");
        let Some(tool) = tool.as_object() else {
            return Err(DialectError::invalid_request("expected a tool object").with_param(param));
        };
        match tool.get("type").and_then(Value::as_str) {
            Some("function") => {
                declare_responses_tool(
                    tool,
                    &param,
                    None,
                    "",
                    DialectToolKind::Function,
                    &mut tools,
                )?;
            }
            Some("custom") => {
                declare_responses_tool(
                    tool,
                    &param,
                    None,
                    "",
                    DialectToolKind::Custom,
                    &mut tools,
                )?;
            }
            Some("tool_search")
                if tool.get("execution").and_then(Value::as_str) == Some("client") =>
            {
                if !tools.iter().any(|tool| tool.name == "tool_search") {
                    declare_responses_tool(
                        tool,
                        &param,
                        None,
                        "",
                        DialectToolKind::ToolSearch,
                        &mut tools,
                    )?;
                }
            }
            Some("namespace") => {
                let namespace = tool
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| {
                        DialectError::invalid_request("a namespace tool needs a name")
                            .with_param(format!("{param}.name"))
                    })?;
                let namespace_description = tool
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let members = match tool.get("tools") {
                    None | Some(Value::Null) => Vec::new(),
                    Some(Value::Array(members)) => members.clone(),
                    Some(value) if !value_is_truthy(value) => Vec::new(),
                    Some(_) => {
                        return Err(DialectError::invalid_request(
                            "a namespace tools field must be an array",
                        )
                        .with_param(format!("{param}.tools")))
                    }
                };
                for (member_index, member) in members.iter().enumerate() {
                    let member_param = format!("{param}.tools[{member_index}]");
                    let Some(member) = member.as_object() else {
                        return Err(DialectError::invalid_request(
                            "a namespace holds function tools",
                        )
                        .with_param(member_param));
                    };
                    let kind = match member
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("function")
                    {
                        "function" => DialectToolKind::Function,
                        "custom" => DialectToolKind::Custom,
                        _ => {
                            return Err(DialectError::invalid_request(
                                "a namespace holds function tools",
                            )
                            .with_param(format!("{member_param}.type")))
                        }
                    };
                    declare_responses_tool(
                        member,
                        &member_param,
                        Some(namespace),
                        namespace_description,
                        kind,
                        &mut tools,
                    )?;
                }
            }
            Some(kind) => skipped.push(kind.to_owned()),
            None => {
                return Err(DialectError::invalid_request("a tool needs a type")
                    .with_param(format!("{param}.type")))
            }
        }
    }
    Ok((tools, skipped))
}

fn declare_responses_tool(
    tool: &Map<String, Value>,
    param: &str,
    namespace: Option<&str>,
    namespace_description: &str,
    kind: DialectToolKind,
    tools: &mut Vec<DialectToolDefinition>,
) -> Result<(), DialectError> {
    let name = if kind == DialectToolKind::ToolSearch {
        "tool_search"
    } else {
        tool.get("name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| {
                DialectError::invalid_request("a tool needs a name")
                    .with_param(format!("{param}.name"))
            })?
    };
    let mut description = match tool.get("description") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(description)) => description.clone(),
        Some(_) => {
            return Err(
                DialectError::invalid_request("a tool description must be a string")
                    .with_param(format!("{param}.description")),
            )
        }
    };
    let parameters = if kind == DialectToolKind::Custom {
        if let Some(format) = tool.get("format").and_then(Value::as_object) {
            if format.get("type").and_then(Value::as_str) == Some("grammar") {
                if let Some(definition) = format.get("definition").and_then(Value::as_str) {
                    description.push_str(&format!(
                        "\n\nThe input must follow this {} grammar:\n{definition}",
                        format.get("syntax").and_then(Value::as_str).unwrap_or("")
                    ));
                }
            }
        }
        json!({
            "type": "object",
            "properties": {"input": {"type": "string", "description": "the raw input"}},
            "required": ["input"],
        })
    } else {
        match tool.get("parameters") {
            None | Some(Value::Null) => json!({"type": "object", "properties": {}}),
            Some(Value::Object(map)) => Value::Object(map.clone()),
            Some(_) => {
                return Err(
                    DialectError::invalid_request("tool parameters must be an object")
                        .with_param(format!("{param}.parameters")),
                )
            }
        }
    };
    let flat_name = match namespace {
        Some(namespace) if !namespace.is_empty() => format!("{namespace}.{name}"),
        _ => name.to_owned(),
    };
    let description = if namespace_description.is_empty() {
        description
    } else if description.is_empty() {
        namespace_description.to_owned()
    } else {
        format!("{namespace_description}\n\n{description}")
    };
    tools.push(DialectToolDefinition {
        name: flat_name,
        description,
        parameters,
        kind,
        namespace: namespace.map(str::to_owned),
        deferred: false,
    });
    Ok(())
}

fn responses_tool_choice(value: Option<&Value>) -> Result<DialectToolChoice, DialectError> {
    match value {
        None | Some(Value::Null) => Ok(DialectToolChoice::Auto),
        Some(Value::String(choice)) => match choice.as_str() {
            "auto" => Ok(DialectToolChoice::Auto),
            "none" => Ok(DialectToolChoice::None),
            "required" => Ok(DialectToolChoice::Required),
            _ => Err(DialectError::invalid_request(
                "tool_choice must be auto, none, required, or {\"type\": \"function\", \"name\": ...}",
            )
            .with_param("tool_choice")),
        },
        Some(Value::Object(choice)) => match choice.get("type").and_then(Value::as_str) {
            Some("function") => {
                let name = choice
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| {
                        DialectError::invalid_request(
                            "a function tool_choice needs a non-empty name",
                        )
                        .with_param("tool_choice.name")
                    })?;
                Ok(DialectToolChoice::Tool(name.to_owned()))
            }
            _ => Err(DialectError::invalid_request(
                "tool_choice must be auto, none, required, or {\"type\": \"function\", \"name\": ...}",
            )
            .with_param("tool_choice")),
        },
        Some(_) => Err(DialectError::invalid_request(
            "tool_choice must be auto, none, required, or {\"type\": \"function\", \"name\": ...}",
        )
        .with_param("tool_choice")),
    }
}

fn valid_reasoning_effort(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(false) => true,
        Value::String(text) if text.is_empty() => true,
        Value::String(text) => matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "none"
                | "off"
                | "minimal"
                | "disabled"
                | "false"
                | "low"
                | "medium"
                | "high"
                | "xhigh"
                | "max"
                | "maximum"
        ),
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Shared normalization helpers
// ---------------------------------------------------------------------------

fn parse_json_body(input: &str) -> Result<Value, DialectError> {
    let value = if input.trim().is_empty() {
        Value::Object(Map::new())
    } else {
        serde_json::from_str::<Value>(input)
            .map_err(|error| DialectError::invalid_request(format!("invalid JSON: {error}")))?
    };
    if !value.is_object() {
        return Err(DialectError::invalid_request("send a JSON object"));
    }
    Ok(value)
}

/// Decode a list of objects; a JSON-encoded string is decoded like reference's
/// `_object_list`, and absent/null is an empty list.
fn object_list(value: Option<&Value>, name: &str) -> Result<Vec<Map<String, Value>>, DialectError> {
    let decoded;
    let source = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(text)) => {
            decoded = serde_json::from_str::<Value>(text).map_err(|_| {
                DialectError::invalid_request(format!(
                    "{name} must be a list of objects (a string was sent that is not JSON)"
                ))
            })?;
            &decoded
        }
        Some(value) => value,
    };
    let items = source.as_array().ok_or_else(|| {
        DialectError::invalid_request(format!("{name} must be a list of objects"))
    })?;
    items
        .iter()
        .map(|item| {
            item.as_object().cloned().ok_or_else(|| {
                DialectError::invalid_request(format!("{name} must be a list of objects"))
            })
        })
        .collect()
}

fn optional_string(
    object: &Map<String, Value>,
    field: &str,
    path: &str,
) -> Result<String, DialectError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(_) => Err(DialectError::invalid_request(format!(
            "{path}.{field} must be a string"
        ))),
    }
}

fn string_field(object: &Map<String, Value>, field: &str) -> Option<String> {
    object
        .get(field)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

fn normalize_number(value: Option<&Value>, name: &str) -> Result<Option<f64>, DialectError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => {
            let number = text
                .trim()
                .parse::<f64>()
                .map_err(|_| DialectError::invalid_request(format!("{name}: a number")))?;
            if !number.is_finite() {
                return Err(DialectError::invalid_request(format!(
                    "{name}: a finite number"
                )));
            }
            Ok(Some(number))
        }
        Some(Value::Number(number)) => {
            let number = number
                .as_f64()
                .ok_or_else(|| DialectError::invalid_request(format!("{name}: a number")))?;
            if !number.is_finite() {
                return Err(DialectError::invalid_request(format!(
                    "{name}: a finite number"
                )));
            }
            Ok(Some(number))
        }
        Some(_) => Err(DialectError::invalid_request(format!("{name}: a number"))),
    }
}

const LENIENT_MAX: usize = 1 << 20;

/// reference's `_Lenient`: a JSON reader for the slips a model makes inside an
/// object/array argument (single quotes, trailing/doubled commas, Python
/// words, unclosed brackets). It never guesses at a value.
struct Lenient {
    chars: Vec<char>,
    i: usize,
    cut_ok: bool,
    cut: bool,
}

impl Lenient {
    fn new(text: &str) -> Self {
        Self {
            chars: text.chars().collect(),
            i: 0,
            cut_ok: false,
            cut: false,
        }
    }

    fn peek(&mut self) -> Option<char> {
        while self.i < self.chars.len() && matches!(self.chars[self.i], ' ' | '\t' | '\r' | '\n') {
            self.i += 1;
        }
        self.chars.get(self.i).copied()
    }

    fn string(&mut self) -> Result<String, ()> {
        let quote = *self.chars.get(self.i).ok_or(())?;
        self.i += 1;
        let mut out = String::new();
        while self.i < self.chars.len() {
            let c = self.chars[self.i];
            if c == quote {
                self.i += 1;
                return Ok(out);
            }
            if c == '\\' {
                self.i += 1;
                let e = self.chars.get(self.i).copied();
                if self.cut_ok {
                    let cut_escape = match e {
                        None => true,
                        Some('u') => {
                            let rest: String = self.chars[self.i + 1..].iter().collect();
                            rest.len() < 4 && rest.chars().all(|ch| ch.is_ascii_hexdigit())
                        }
                        _ => false,
                    };
                    if cut_escape {
                        self.i = self.chars.len();
                        self.cut = true;
                        return Ok(out);
                    }
                }
                match e {
                    Some('u') => {
                        let hex: String = self.chars[self.i + 1..self.chars.len().min(self.i + 5)]
                            .iter()
                            .collect();
                        if hex.chars().count() == 4 && hex.chars().all(|ch| ch.is_ascii_hexdigit())
                        {
                            let code = u32::from_str_radix(&hex, 16).map_err(|_| ())?;
                            if (0xD800..=0xDBFF).contains(&code)
                                && self.chars.get(self.i + 5) == Some(&'\\')
                                && self.chars.get(self.i + 6) == Some(&'u')
                            {
                                let low: String = self.chars
                                    [self.i + 7..self.chars.len().min(self.i + 11)]
                                    .iter()
                                    .collect();
                                if low.chars().count() == 4
                                    && low.chars().all(|ch| ch.is_ascii_hexdigit())
                                {
                                    let low_code = u32::from_str_radix(&low, 16).map_err(|_| ())?;
                                    if (0xDC00..=0xDFFF).contains(&low_code) {
                                        let combined =
                                            0x10000 + ((code - 0xD800) << 10) + (low_code - 0xDC00);
                                        if let Some(ch) = char::from_u32(combined) {
                                            out.push(ch);
                                            self.i += 11;
                                            continue;
                                        }
                                    }
                                }
                            }
                            out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                            self.i += 5;
                            continue;
                        }
                        return Err(());
                    }
                    Some(mapped) => {
                        out.push(match mapped {
                            '"' => '"',
                            '\'' => '\'',
                            '\\' => '\\',
                            '/' => '/',
                            'b' => '\u{8}',
                            'f' => '\u{c}',
                            'n' => '\n',
                            'r' => '\r',
                            't' => '\t',
                            _ => return Err(()),
                        });
                    }
                    None => return Err(()),
                }
            } else {
                out.push(c);
            }
            self.i += 1;
        }
        if self.cut_ok {
            self.cut = true;
            Ok(out)
        } else {
            Err(())
        }
    }

    fn value(&mut self, depth: usize) -> Result<Value, ()> {
        if depth > 64 {
            return Err(());
        }
        let Some(c) = self.peek() else {
            return Err(());
        };
        match c {
            '{' => self.object(depth + 1),
            '[' => self.array(depth + 1),
            '"' | '\'' => self.string().map(Value::String),
            _ => {
                let start = self.i;
                while self.i < self.chars.len() {
                    let ch = self.chars[self.i];
                    if ch.is_whitespace() || matches!(ch, ',' | ']' | '}' | ':') {
                        break;
                    }
                    self.i += 1;
                }
                if self.i == start {
                    return Err(());
                }
                let token: String = self.chars[start..self.i].iter().collect();
                match token.as_str() {
                    "true" | "True" => Ok(Value::Bool(true)),
                    "false" | "False" => Ok(Value::Bool(false)),
                    "null" | "None" => Ok(Value::Null),
                    _ => serde_json::from_str::<Value>(&token).map_err(|_| ()),
                }
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Value, ()> {
        self.i += 1;
        let mut out = Map::new();
        loop {
            let Some(c) = self.peek() else {
                self.i += 1;
                return Ok(Value::Object(out));
            };
            if c == '}' {
                self.i += 1;
                return Ok(Value::Object(out));
            }
            if c == ',' {
                self.i += 1;
                continue;
            }
            if c != '"' && c != '\'' {
                return Err(());
            }
            let key = self.string()?;
            if self.peek() == Some(':') {
                self.i += 1;
                let value = self.value(depth)?;
                out.insert(key, value);
            } else if !matches!(self.peek(), Some(',') | Some('}') | None) {
                return Err(());
            }
        }
    }

    fn array(&mut self, depth: usize) -> Result<Value, ()> {
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let Some(c) = self.peek() else {
                self.i += 1;
                return Ok(Value::Array(out));
            };
            if c == ']' {
                self.i += 1;
                return Ok(Value::Array(out));
            }
            if c == ',' {
                self.i += 1;
                continue;
            }
            out.push(self.value(depth)?);
            if !matches!(self.peek(), Some(',') | Some(']') | None) {
                return Err(());
            }
        }
    }
}

/// Read a JSON object/array past the slips `_Lenient` forgives. Valid JSON is
/// not its business: callers try the strict parser first.
pub fn lenient_json(text: &str) -> Result<Value, String> {
    let mut t = text.trim().to_owned();
    if let Some(rest) = t.strip_prefix("```") {
        if let Some(newline) = rest.find('\n') {
            let mut body = rest[newline + 1..].to_string();
            let trimmed = body.trim_end();
            if let Some(stripped) = trimmed.strip_suffix("```") {
                body = stripped.trim_end().to_owned();
            }
            t = body.trim().to_owned();
        }
    }
    if !(t.starts_with('{') || t.starts_with('[')) || t.chars().count() > LENIENT_MAX {
        return Err("not an array or object".to_owned());
    }
    let mut reader = Lenient::new(&t);
    let value = reader
        .value(0)
        .map_err(|()| "invalid lenient JSON".to_owned())?;
    let rest: String = reader.chars[reader.i.min(reader.chars.len())..]
        .iter()
        .collect();
    if !rest
        .trim_matches(|ch| matches!(ch, ']' | '}' | ')' | ' ' | '\t' | '\r' | '\n'))
        .is_empty()
    {
        return Err("text after the value".to_owned());
    }
    Ok(value)
}

/// The members a call's JSON-object arguments got before the output ended
/// inside them (reference's `cut_arguments`): complete `"key": value` pairs and a
/// final string value as far as it goes. `None` when the text is not an object
/// cut short.
pub fn cut_arguments(text: &str) -> Option<Value> {
    let t = text.trim();
    if !t.starts_with('{') || t.chars().count() > LENIENT_MAX {
        return None;
    }
    let mut reader = Lenient::new(t);
    reader.cut_ok = true;
    reader.i = 1;
    if let Some(first) = reader.peek() {
        if first != '"' && first != '\'' {
            return None;
        }
    }
    let mut out = Map::new();
    loop {
        match reader.peek() {
            None | Some('}') => break,
            Some(',') => {
                reader.i += 1;
                continue;
            }
            Some('"') | Some('\'') => {}
            Some(_) => break,
        }
        let key = match reader.string() {
            Ok(key) => key,
            Err(()) => break,
        };
        if reader.cut || reader.peek() != Some(':') {
            break;
        }
        reader.i += 1;
        let value = match reader.value(0) {
            Ok(value) => value,
            Err(()) => break,
        };
        if reader.cut {
            if let Value::String(text) = &value {
                out.insert(key, Value::String(text.clone()));
            }
            break;
        }
        if reader.i >= reader.chars.len() && !matches!(value, Value::String(_)) {
            break;
        }
        out.insert(key, value);
    }
    Some(Value::Object(out))
}

/// Port of reference's `tool_arguments` for Anthropic history: JSON objects pass
/// through, empty/non-JSON text is kept under `arguments`, a truncated object
/// recovers its complete members, and other JSON values are rendered as text
/// under `arguments`.
fn anthropic_tool_arguments(raw: Option<&Value>, declared: Option<&HashSet<String>>) -> Value {
    match raw {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(text)) if text.trim().is_empty() => json!({}),
        Some(Value::Object(map)) => Value::Object(map.clone()),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(value @ Value::Object(_)) => value,
            _ => {
                if declared.is_none_or(|names| !names.contains("arguments")) {
                    if let Some(cut) = cut_arguments(text) {
                        return cut;
                    }
                }
                json!({ "arguments": text })
            }
        },
        Some(other) => json!({ "arguments": python_json_dumps(other) }),
    }
}

/// Port of Responses' `_arguments`: objects pass, JSON text is parsed (a
/// non-object value or unreadable text is kept under `arguments`), a
/// truncated object recovers its complete members, and non-string JSON types
/// are a 400.
fn responses_tool_arguments(
    raw: Option<&Value>,
    param: &str,
    declared: Option<&HashSet<String>>,
) -> Result<Value, DialectError> {
    match raw {
        None | Some(Value::Null) => Ok(json!({})),
        Some(Value::Object(map)) => Ok(Value::Object(map.clone())),
        Some(Value::String(text)) if text.trim().is_empty() => Ok(json!({})),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(value @ Value::Object(_)) => Ok(value),
            _ => {
                if declared.is_none_or(|names| !names.contains("arguments")) {
                    if let Some(cut) = cut_arguments(text) {
                        return Ok(cut);
                    }
                }
                Ok(json!({ "arguments": text }))
            }
        },
        Some(_) => Err(
            DialectError::invalid_request(format!("{param} must be a JSON string"))
                .with_param(param),
        ),
    }
}

/// Python-style `json.dumps` spacing used inside arguments strings by reference.
fn python_json_dumps(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(value) => value.to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_owned()),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(python_json_dumps).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, value)| {
                    let key = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_owned());
                    format!("{key}: {}", python_json_dumps(value))
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// Rich-message equivalent of [`order_tool_results`].
fn order_tool_results_rich(messages: &mut [DialectMessage]) {
    let mut index = 0;
    while index < messages.len() {
        if messages[index].role != "tool" {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < messages.len() && messages[end].role == "tool" {
            end += 1;
        }
        if index > 0 && messages[index - 1].role == "assistant" {
            let call_ids: Option<Vec<String>> =
                messages[index - 1].tool_calls.as_ref().and_then(|calls| {
                    calls
                        .iter()
                        .map(|call| call.id.clone().filter(|id| !id.is_empty()))
                        .collect()
                });
            let result_ids: Option<Vec<String>> = messages[index..end]
                .iter()
                .map(|message| message.tool_call_id.clone().filter(|id| !id.is_empty()))
                .collect();
            if let (Some(call_ids), Some(result_ids)) = (call_ids, result_ids) {
                let unique_calls: HashSet<&str> = call_ids.iter().map(String::as_str).collect();
                let unique_results: HashSet<&str> = result_ids.iter().map(String::as_str).collect();
                if call_ids.len() == result_ids.len()
                    && unique_calls.len() == call_ids.len()
                    && unique_results.len() == result_ids.len()
                    && unique_calls == unique_results
                {
                    let rank: HashMap<&str, usize> = call_ids
                        .iter()
                        .enumerate()
                        .map(|(rank, id)| (id.as_str(), rank))
                        .collect();
                    messages[index..end].sort_by_key(|message| {
                        message
                            .tool_call_id
                            .as_deref()
                            .and_then(|id| rank.get(id).copied())
                            .unwrap_or(usize::MAX)
                    });
                }
            }
        }
        index = end;
    }
}

/// reference's `_late_system_to_user` for rich messages.
fn late_system_to_user_rich(messages: &mut [DialectMessage]) {
    for (index, message) in messages.iter_mut().enumerate() {
        if index > 0 && message.role == "system" {
            message.role = "user".to_owned();
        }
    }
}

/// Merge consecutive leading `system` messages whose content is a plain
/// string (reference's Responses `input_messages` merge); a parts content stops
/// the run, as `isinstance(content, str)` does in reference.
fn merge_leading_system_rich(messages: &mut Vec<DialectMessage>) {
    let mut lead = 0;
    while lead < messages.len()
        && messages[lead].role == "system"
        && matches!(messages[lead].content, DialectContent::Text(_))
    {
        lead += 1;
    }
    if lead > 1 {
        let content = messages[..lead]
            .iter()
            .map(|message| message.content.text())
            .collect::<Vec<_>>()
            .join("\n\n");
        messages.splice(
            0..lead,
            std::iter::once(DialectMessage::text("system", content)),
        );
    }
}

// ---------------------------------------------------------------------------
// Structured outputs (`text.format` / `response_format`)
// ---------------------------------------------------------------------------

/// A validated structured-output format: the JSON schema the answer must
/// match, plus reference's opt-in LaTeX backslash repair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuredFormat {
    pub schema: Value,
    #[serde(default)]
    pub repair_latex_escapes: bool,
}

impl StructuredFormat {
    /// Validate one complete answer and return its canonical compact JSON.
    ///
    /// Mirrors `structured.validated_json`: only a `stop` finish is valid,
    /// the JSON object is extracted from fences/text, parsed strictly (with
    /// optional LaTeX-escape repair), the schema is checked, and the canonical
    /// compact JSON is returned. Errors carry status 502, type `server_error`
    /// and code `structured_output_failed`, as the Responses handler sends.
    pub fn validate(&self, text: &str, finish: &str) -> Result<String, DialectError> {
        if finish != "stop" {
            return Err(structured_error(format!(
                "structured output was incomplete (finish_reason={finish}); increase the output budget"
            )));
        }
        let extracted = extract_json(text);
        let value = match parse_json_checked(&extracted) {
            Ok(value) => value,
            Err(error) => {
                if self.repair_latex_escapes {
                    match parse_json_checked(&repair_latex_escapes(&extracted)) {
                        Ok(value) => value,
                        Err(_) => {
                            return Err(structured_error(format!(
                                "model did not return valid JSON: {error}"
                            )))
                        }
                    }
                } else {
                    return Err(structured_error(format!(
                        "model did not return valid JSON: {error}"
                    )));
                }
            }
        };
        let canonical = serde_json::to_string(&value).map_err(|error| {
            structured_error(format!("model did not return valid JSON: {error}"))
        })?;
        if let Some((path, message)) = validate_schema(&value, &self.schema, &self.schema) {
            return Err(structured_error(format!(
                "model output failed the JSON Schema at {path}: {message}"
            )));
        }
        Ok(canonical)
    }
}

fn structured_error(message: impl Into<String>) -> DialectError {
    DialectError::new(502, "server_error", message).with_code("structured_output_failed")
}

/// `responses.text_format(req)` -> the chat path's `response_format` value.
pub fn responses_text_format_from_text(
    text: Option<&Value>,
) -> Result<Option<Value>, DialectError> {
    let Some(text) = text.filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Some(text) = text.as_object() else {
        return Err(DialectError::invalid_request("text must be an object").with_param("text"));
    };
    let Some(format) = text.get("format").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Some(format) = format.as_object() else {
        return Err(
            DialectError::invalid_request("text.format must be an object")
                .with_param("text.format"),
        );
    };
    let kind = format.get("type");
    if kind.is_none() || kind.and_then(Value::as_str) == Some("text") {
        return Ok(None);
    }
    let repair = format.get("repair_latex_escapes") == Some(&Value::Bool(true));
    match kind.and_then(Value::as_str) {
        Some("json_object") => Ok(Some(if repair {
            json!({"type": "json_object", "repair_latex_escapes": true})
        } else {
            json!({"type": "json_object"})
        })),
        Some("json_schema") => {
            let mut spec = Map::new();
            for key in ["name", "schema", "strict", "description"] {
                if let Some(value) = format.get(key) {
                    spec.insert(key.to_owned(), value.clone());
                }
            }
            let mut out = Map::new();
            out.insert("type".to_owned(), Value::String("json_schema".to_owned()));
            out.insert("json_schema".to_owned(), Value::Object(spec));
            if repair {
                out.insert("repair_latex_escapes".to_owned(), Value::Bool(true));
            }
            Ok(Some(Value::Object(out)))
        }
        _ => Err(DialectError::invalid_request(
            "text.format.type must be text, json_object or json_schema",
        )
        .with_param("text.format.type")),
    }
}

/// Validate a `response_format` value into the format used to check a
/// finished answer, without injecting any prompt directive.
pub fn structured_format_from_response_format(
    response_format: Option<&Value>,
) -> Result<Option<StructuredFormat>, DialectError> {
    let Some(response_format) = response_format else {
        return Ok(None);
    };
    let Some(format) = response_format.as_object() else {
        return Err(DialectError::invalid_request(
            "response_format must be an object",
        ));
    };
    let repair = format.get("repair_latex_escapes") == Some(&Value::Bool(true));
    let schema = match format.get("type").and_then(Value::as_str) {
        Some("text") => return Ok(None),
        Some("json_object") => json!({"type": "object"}),
        Some("json_schema") => {
            let spec = format
                .get("json_schema")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    DialectError::invalid_request(
                        "response_format.json_schema needs a schema object",
                    )
                })?;
            let schema = spec
                .get("schema")
                .filter(|schema| schema.is_object())
                .cloned()
                .ok_or_else(|| {
                    DialectError::invalid_request(
                        "response_format.json_schema needs a schema object",
                    )
                })?;
            if !spec
                .get("name")
                .and_then(Value::as_str)
                .is_some_and(|name| !name.is_empty())
            {
                return Err(DialectError::invalid_request(
                    "response_format.json_schema needs a name",
                ));
            }
            if spec
                .get("strict")
                .is_some_and(|strict| !strict.is_boolean())
            {
                return Err(DialectError::invalid_request(
                    "response_format.json_schema.strict must be boolean",
                ));
            }
            if !only_objects(&schema, &schema, &[]) {
                return Err(DialectError::invalid_request(
                    "response_format schema must accept only JSON objects at its root (type object, or anyOf/oneOf of object schemas)",
                ));
            }
            check_schema_refs(&schema)?;
            schema
        }
        _ => {
            return Err(DialectError::invalid_request(
                "response_format.type must be text, json_object or json_schema",
            ))
        }
    };
    Ok(Some(StructuredFormat {
        schema,
        repair_latex_escapes: repair,
    }))
}

/// The structured format for a raw Responses `text` object, when it names
/// `json_object` or `json_schema`.
pub fn structured_format_from_text(
    text: Option<&Value>,
) -> Result<Option<StructuredFormat>, DialectError> {
    let response_format = responses_text_format_from_text(text)?;
    structured_format_from_response_format(response_format.as_ref())
}

/// Port of `structured.prepare_format`: validate the response format, inject
/// the output-format directive into the leading system message (or prepend
/// one), and return the format used to validate the finished answer.
///
/// `response_format` is the value from [`responses_text_format_from_text`].
pub fn prepare_structured_output(
    messages: &mut Vec<DialectMessage>,
    response_format: Option<&Value>,
    with_tools: bool,
) -> Result<Option<StructuredFormat>, DialectError> {
    let Some(format) = structured_format_from_response_format(response_format)? else {
        return Ok(None);
    };
    let schema_text = serde_json::to_string(&format.schema)
        .map_err(|error| DialectError::invalid_request(format!("invalid schema: {error}")))?;
    let mut directive = format!(
        "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. No Markdown, headings, code fences, commentary, or text outside the JSON. Use every required field, correct types, and only allowed fields. Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n{schema_text}"
    );
    if with_tools {
        directive.push_str("\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is what you write once you are done with the tools.");
    }
    if let Some(first) = messages
        .first_mut()
        .filter(|message| message.role == "system")
    {
        match &mut first.content {
            DialectContent::Text(content) => {
                content.push_str("\n\n");
                content.push_str(&directive);
            }
            DialectContent::Parts(parts) => parts.push(text_part(&directive)),
        }
    } else {
        messages.insert(0, DialectMessage::text("system", directive));
    }
    Ok(Some(format))
}

/// `structured._only_objects`: every value the schema accepts is a JSON object.
fn only_objects(node: &Value, root: &Value, refs: &[String]) -> bool {
    let Some(node) = node.as_object() else {
        return false;
    };
    if node.get("type").and_then(Value::as_str) == Some("object") {
        return true;
    }
    if let Some(reference) = node.get("$ref").and_then(Value::as_str) {
        if reference.starts_with('#') && !refs.iter().any(|seen| seen == reference) {
            if let Some(target) = resolve_local_ref(root, reference) {
                let mut next = refs.to_vec();
                next.push(reference.to_owned());
                return only_objects(target, root, &next);
            }
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(branches) = node.get(key).and_then(Value::as_array) {
            if !branches.is_empty()
                && branches
                    .iter()
                    .all(|branch| only_objects(branch, root, refs))
            {
                return true;
            }
        }
    }
    node.get("allOf")
        .and_then(Value::as_array)
        .is_some_and(|branches| {
            branches
                .iter()
                .any(|branch| only_objects(branch, root, refs))
        })
}

fn resolve_local_ref<'a>(root: &'a Value, reference: &str) -> Option<&'a Value> {
    let pointer = reference.strip_prefix('#')?;
    let mut target = root;
    for part in pointer.split('/').skip(1) {
        let part = part.replace("~1", "/").replace("~0", "~");
        target = target.as_object()?.get(&part)?;
    }
    Some(target)
}

fn check_schema_refs(node: &Value) -> Result<(), DialectError> {
    match node {
        Value::Object(map) => {
            for (key, value) in map {
                if (key == "$ref" || key == "$dynamicRef")
                    && value.as_str().is_some_and(|text| !text.starts_with('#'))
                {
                    return Err(DialectError::invalid_request(
                        "response_format supports only local schema references (#...)",
                    ));
                }
                check_schema_refs(value)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                check_schema_refs(item)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// First JSON object in `text` (reference's `extract_json`): a fenced block's
/// inside when present, else from its first `{`; a leading JSON array that
/// contains the first object is returned whole.
pub fn extract_json(text: &str) -> String {
    let mut chars: Vec<char> = text.trim().chars().collect();
    if chars.starts_with(&['`', '`', '`']) {
        if let Some(first) = chars.iter().position(|ch| *ch == '\n') {
            if let Some(end) = (first + 1..chars.len())
                .find(|index| chars.get(*index..*index + 3) == Some(&['`', '`', '`']))
            {
                chars = chars[first + 1..end].to_vec();
                while chars.last().is_some_and(|ch| ch.is_whitespace()) {
                    chars.pop();
                }
            }
        }
    }
    let Some(start) = chars.iter().position(|ch| *ch == '{') else {
        return chars.iter().collect();
    };
    for index in 0..start {
        if chars[index] != '[' {
            continue;
        }
        let between: String = chars[index + 1..start].iter().collect();
        if between.replace('[', "").trim().is_empty() {
            return chars[index..].iter().collect();
        }
        if let Some(end) = scan_container_end(&chars, index, '[', ']') {
            let slice: String = chars[index..=end].iter().collect();
            if end > start && matches!(serde_json::from_str::<Value>(&slice), Ok(Value::Array(_))) {
                return slice;
            }
        }
    }
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for index in start..chars.len() {
        let ch = chars[index];
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
        } else if ch == '"' {
            in_string = true;
        } else if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                return chars[start..=index].iter().collect();
            }
        }
    }
    chars[start..].iter().collect()
}

fn scan_container_end(chars: &[char], start: usize, open: char, close: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (index, ch) in chars.iter().enumerate().skip(start) {
        if in_string {
            if escaped {
                escaped = false;
            } else if *ch == '\\' {
                escaped = true;
            } else if *ch == '"' {
                in_string = false;
            }
            continue;
        }
        match *ch {
            '"' => in_string = true,
            ch if ch == open => depth += 1,
            ch if ch == close => {
                depth -= 1;
                if depth == 0 {
                    return Some(index);
                }
            }
            _ => {}
        }
    }
    None
}

/// `structured.repair_latex_escapes`: double backslashes that do not start a
/// valid JSON escape, leaving valid escapes (and well-formed `\uXXXX`) alone.
pub fn repair_latex_escapes(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch != '\\' {
            out.push(ch);
            index += 1;
            continue;
        }
        let next = chars.get(index + 1).copied();
        if matches!(next, Some('\\' | '"' | '/' | 'b' | 'f' | 'n' | 'r' | 't')) {
            out.push('\\');
            out.push(next.unwrap_or_default());
            index += 2;
        } else if next == Some('u')
            && index + 6 <= chars.len()
            && chars[index + 2..index + 6]
                .iter()
                .all(|ch| ch.is_ascii_hexdigit())
        {
            out.extend(&chars[index..index + 6]);
            index += 6;
        } else {
            out.push_str("\\\\");
            index += 1;
        }
    }
    out
}

/// Strict JSON parse with duplicate-key rejection (reference's `validated_json`
/// uses an `object_pairs_hook` for this). Syntax errors are left to
/// `serde_json`; NaN/Infinity are rejected by it as invalid JSON.
fn parse_json_checked(text: &str) -> Result<Value, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0;
    check_duplicate_keys(&chars, &mut index)?;
    serde_json::from_str::<Value>(text).map_err(|error| error.to_string())
}

fn skip_ws(chars: &[char], index: &mut usize) {
    while *index < chars.len() && chars[*index].is_whitespace() {
        *index += 1;
    }
}

fn check_duplicate_keys(chars: &[char], index: &mut usize) -> Result<(), String> {
    skip_ws(chars, index);
    match chars.get(*index) {
        Some('{') => {
            *index += 1;
            let mut seen = HashSet::new();
            loop {
                skip_ws(chars, index);
                match chars.get(*index) {
                    Some('}') => {
                        *index += 1;
                        return Ok(());
                    }
                    Some(',') => {
                        *index += 1;
                        continue;
                    }
                    Some('"') => {}
                    _ => return Ok(()),
                }
                let start = *index;
                scan_string_end(chars, index);
                let raw: String = chars[start..*index].iter().collect();
                let Ok(key) = serde_json::from_str::<String>(&raw) else {
                    return Ok(());
                };
                if !seen.insert(key.clone()) {
                    return Err(format!("duplicate JSON key: {key}"));
                }
                skip_ws(chars, index);
                if chars.get(*index) != Some(&':') {
                    return Ok(());
                }
                *index += 1;
                check_duplicate_keys(chars, index)?;
            }
        }
        Some('[') => {
            *index += 1;
            loop {
                skip_ws(chars, index);
                match chars.get(*index) {
                    Some(']') => {
                        *index += 1;
                        return Ok(());
                    }
                    Some(',') => {
                        *index += 1;
                        continue;
                    }
                    None => return Ok(()),
                    _ => {}
                }
                check_duplicate_keys(chars, index)?;
            }
        }
        Some('"') => {
            scan_string_end(chars, index);
            Ok(())
        }
        Some(_) => {
            while *index < chars.len()
                && !chars[*index].is_whitespace()
                && !matches!(chars[*index], ',' | ']' | '}')
            {
                *index += 1;
            }
            Ok(())
        }
        None => Ok(()),
    }
}

fn scan_string_end(chars: &[char], index: &mut usize) {
    if chars.get(*index) != Some(&'"') {
        return;
    }
    *index += 1;
    while *index < chars.len() {
        match chars[*index] {
            '\\' => *index += 2,
            '"' => {
                *index += 1;
                return;
            }
            _ => *index += 1,
        }
    }
}

fn type_matches(value: &Value, kind: &str) -> bool {
    match kind {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        _ => true,
    }
}

fn validate_schema(value: &Value, schema: &Value, root: &Value) -> Option<(String, String)> {
    validate_schema_at(value, schema, root, &[], 0)
}

fn validate_schema_at(
    value: &Value,
    schema: &Value,
    root: &Value,
    path: &[String],
    depth: usize,
) -> Option<(String, String)> {
    if depth > 128 {
        return Some((path_string(path), "schema nesting is too deep".to_owned()));
    }
    let fail = |message: String| Some((path_string(path), message));
    match schema {
        Value::Bool(true) => None,
        Value::Bool(false) => fail("False schema does not allow this value".to_owned()),
        Value::Object(map) => {
            if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
                if let Some(target) = resolve_local_ref(root, reference) {
                    if let Some(error) = validate_schema_at(value, target, root, path, depth + 1) {
                        return Some(error);
                    }
                }
            }
            if let Some(expected) = map.get("type") {
                let matches = match expected {
                    Value::String(kind) => type_matches(value, kind),
                    Value::Array(kinds) => kinds
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|kind| type_matches(value, kind)),
                    _ => true,
                };
                if !matches {
                    return fail(format!(
                        "{} is not of type {}",
                        value,
                        serde_json::to_string(expected).unwrap_or_default()
                    ));
                }
            }
            if let Some(options) = map.get("enum").and_then(Value::as_array) {
                if !options.iter().any(|option| option == value) {
                    return fail(format!(
                        "{value} is not one of {}",
                        serde_json::to_string(&Value::Array(options.clone())).unwrap_or_default()
                    ));
                }
            }
            if let Some(constant) = map.get("const") {
                if value != constant {
                    return fail(format!("{constant} was expected"));
                }
            }
            if let Some(branches) = map.get("anyOf").and_then(Value::as_array) {
                if !branches.iter().any(|branch| {
                    validate_schema_at(value, branch, root, path, depth + 1).is_none()
                }) {
                    return fail("is not valid under any of the given schemas".to_owned());
                }
            }
            if let Some(branches) = map.get("oneOf").and_then(Value::as_array) {
                let passing = branches
                    .iter()
                    .filter(|branch| {
                        validate_schema_at(value, branch, root, path, depth + 1).is_none()
                    })
                    .count();
                if passing != 1 {
                    return fail(format!(
                        "is not valid under exactly one of the given schemas ({passing} matched)"
                    ));
                }
            }
            if let Some(branches) = map.get("allOf").and_then(Value::as_array) {
                for branch in branches {
                    if let Some(error) = validate_schema_at(value, branch, root, path, depth + 1) {
                        return Some(error);
                    }
                }
            }
            if let Some(not) = map.get("not") {
                if validate_schema_at(value, not, root, path, depth + 1).is_none() {
                    return fail("should not be valid under the 'not' schema".to_owned());
                }
            }
            if let (Some(object), Some(required)) = (
                value.as_object(),
                map.get("required").and_then(Value::as_array),
            ) {
                for key in required.iter().filter_map(Value::as_str) {
                    if !object.contains_key(key) {
                        return fail(format!("'{key}' is a required property"));
                    }
                }
            }
            if let Some(object) = value.as_object() {
                if let Some(properties) = map.get("properties").and_then(Value::as_object) {
                    for (key, subschema) in properties {
                        if let Some(child) = object.get(key) {
                            let mut child_path = path.to_vec();
                            child_path.push(key.clone());
                            if let Some(error) =
                                validate_schema_at(child, subschema, root, &child_path, depth + 1)
                            {
                                return Some(error);
                            }
                        }
                    }
                }
                if let Some(additional) = map.get("additionalProperties") {
                    let properties = map.get("properties").and_then(Value::as_object);
                    for (key, child) in object {
                        if properties.is_some_and(|properties| properties.contains_key(key)) {
                            continue;
                        }
                        match additional {
                            Value::Bool(false) => {
                                return fail(format!(
                                    "Additional properties are not allowed ('{key}' was unexpected)"
                                ))
                            }
                            schema @ Value::Object(_) => {
                                let mut child_path = path.to_vec();
                                child_path.push(key.clone());
                                if let Some(error) =
                                    validate_schema_at(child, schema, root, &child_path, depth + 1)
                                {
                                    return Some(error);
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(min) = map.get("minProperties").and_then(Value::as_u64) {
                    if (object.len() as u64) < min {
                        return fail(format!("{min} properties were expected at minimum"));
                    }
                }
                if let Some(max) = map.get("maxProperties").and_then(Value::as_u64) {
                    if (object.len() as u64) > max {
                        return fail(format!("{max} properties were expected at maximum"));
                    }
                }
            }
            if let Some(array) = value.as_array() {
                if let Some(items) = map.get("items") {
                    match items {
                        Value::Array(tuple) => {
                            for (index, child) in array.iter().enumerate() {
                                if let Some(subschema) = tuple.get(index) {
                                    let mut child_path = path.to_vec();
                                    child_path.push(index.to_string());
                                    if let Some(error) = validate_schema_at(
                                        child,
                                        subschema,
                                        root,
                                        &child_path,
                                        depth + 1,
                                    ) {
                                        return Some(error);
                                    }
                                }
                            }
                        }
                        schema => {
                            for (index, child) in array.iter().enumerate() {
                                let mut child_path = path.to_vec();
                                child_path.push(index.to_string());
                                if let Some(error) =
                                    validate_schema_at(child, schema, root, &child_path, depth + 1)
                                {
                                    return Some(error);
                                }
                            }
                        }
                    }
                }
                if let Some(min) = map.get("minItems").and_then(Value::as_u64) {
                    if (array.len() as u64) < min {
                        return fail(format!("{min} items were expected at minimum"));
                    }
                }
                if let Some(max) = map.get("maxItems").and_then(Value::as_u64) {
                    if (array.len() as u64) > max {
                        return fail(format!("{max} items were expected at maximum"));
                    }
                }
            }
            if let Some(text) = value.as_str() {
                let length = text.chars().count() as u64;
                if let Some(min) = map.get("minLength").and_then(Value::as_u64) {
                    if length < min {
                        return fail(format!("{text:?} is too short"));
                    }
                }
                if let Some(max) = map.get("maxLength").and_then(Value::as_u64) {
                    if length > max {
                        return fail(format!("{text:?} is too long"));
                    }
                }
            }
            if let Some(number) = value.as_f64() {
                if let Some(minimum) = map.get("minimum").and_then(Value::as_f64) {
                    let exclusive = map.get("exclusiveMinimum") == Some(&Value::Bool(true));
                    if number < minimum || (exclusive && number == minimum) {
                        return fail(format!("{number} is less than the minimum of {minimum}"));
                    }
                }
                if let Some(maximum) = map.get("maximum").and_then(Value::as_f64) {
                    let exclusive = map.get("exclusiveMaximum") == Some(&Value::Bool(true));
                    if number > maximum || (exclusive && number == maximum) {
                        return fail(format!("{number} is greater than the maximum of {maximum}"));
                    }
                }
                if let Some(minimum) = map.get("exclusiveMinimum").and_then(Value::as_f64) {
                    if number <= minimum {
                        return fail(format!("{number} is less than or equal to {minimum}"));
                    }
                }
                if let Some(maximum) = map.get("exclusiveMaximum").and_then(Value::as_f64) {
                    if number >= maximum {
                        return fail(format!("{number} is greater than or equal to {maximum}"));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn path_string(path: &[String]) -> String {
    format!("/{}", path.join("/"))
}

fn base64_decode(input: &str) -> Result<Vec<u8>, ()> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(());
    }
    let value = |byte: u8| -> Option<u8> {
        match byte {
            b'A'..=b'Z' => Some(byte - b'A'),
            b'a'..=b'z' => Some(byte - b'a' + 26),
            b'0'..=b'9' => Some(byte - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::new();
    for (chunk_index, chunk) in bytes.chunks(4).enumerate() {
        let last = chunk_index + 1 == bytes.len() / 4;
        let padding = chunk.iter().rev().take_while(|byte| **byte == b'=').count();
        if padding > 2 || (padding > 0 && !last) {
            return Err(());
        }
        let mut bits = 0u32;
        for (index, byte) in chunk.iter().enumerate() {
            let sextet = if *byte == b'=' {
                if index < 4 - padding {
                    return Err(());
                }
                0
            } else {
                value(*byte).ok_or(())? as u32
            };
            bits = (bits << 6) | sextet;
        }
        let decoded = [
            ((bits >> 16) & 0xff) as u8,
            ((bits >> 8) & 0xff) as u8,
            (bits & 0xff) as u8,
        ];
        out.extend_from_slice(&decoded[..3 - padding]);
    }
    Ok(out)
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let a = chunk[0] as u32;
        let b = chunk.get(1).copied().unwrap_or(0) as u32;
        let c = chunk.get(2).copied().unwrap_or(0) as u32;
        let bits = (a << 16) | (b << 8) | c;
        out.push(TABLE[((bits >> 18) & 63) as usize] as char);
        out.push(TABLE[((bits >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((bits >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(bits & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// reference's `reference.r1:` reasoning replay payload: base64 of
/// `json.dumps({"text": text}, ensure_ascii=False)`.
pub fn encrypted_reasoning_content(text: &str) -> String {
    let payload = python_json_dumps(&json!({"text": text}));
    format!(
        "{}{}",
        crate::compat::ENCRYPTED_REASONING_PREFIX,
        base64_encode(payload.as_bytes())
    )
}

// ---------------------------------------------------------------------------
// Anthropic Messages response
// ---------------------------------------------------------------------------

/// Identity of an Anthropic message response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MessageMeta {
    pub id: String,
    pub model: String,
}

impl MessageMeta {
    pub fn new(id: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            model: model.into(),
        }
    }
}

/// Anthropic `stop_reason` mapping.
///
/// A present `stop_sequence` wins (even over `length`), matching reference; a
/// stop/cancel/tool_calls end with tool calls becomes `tool_use`; `stop` and
/// `cancel` become `end_turn` without tools; `length` becomes `max_tokens`;
/// `content_filter` becomes `refusal`. Terminal engine failures and unknown
/// values are errors.
pub fn anthropic_stop_reason(
    finish: &str,
    has_tool_calls: bool,
    stop_sequence: Option<&str>,
) -> Result<&'static str, DialectError> {
    if stop_sequence.is_some() {
        return Ok("stop_sequence");
    }
    if has_tool_calls && matches!(finish, "stop" | "cancel" | "tool_calls") {
        return Ok("tool_use");
    }
    match finish {
        "stop" | "cancel" => Ok("end_turn"),
        "length" => Ok("max_tokens"),
        "tool_calls" => Ok("tool_use"),
        "content_filter" => Ok("refusal"),
        "error" | "timeout" | "disconnect" => Err(DialectError::server_error(format!(
            "the engine finished with {finish}"
        ))),
        other => Err(DialectError::server_error(format!(
            "unsupported engine finish reason: {other}"
        ))),
    }
}

/// Build the Anthropic streaming event sequence for a complete result:
/// `message_start`, one block per reasoning/text/tool-call segment,
/// `message_delta`, `message_stop`.
pub fn anthropic_events_from_result(
    meta: &MessageMeta,
    result: &DialectResult,
) -> Result<Vec<NamedEvent>, DialectError> {
    let stop_reason = anthropic_stop_reason(
        &result.finish_reason,
        !result.tool_calls.is_empty(),
        result.stop_sequence.as_deref(),
    )?;
    let mut events = Vec::new();
    events.push(NamedEvent::new(
        "message_start",
        json!({
            "type": "message_start",
            "message": {
                "id": meta.id,
                "type": ANTHROPIC_MESSAGE_TYPE,
                "role": "assistant",
                "model": meta.model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": result.usage.anthropic_start_usage(),
            }
        }),
    ));

    let mut index = 0usize;

    if let Some(reasoning) = result
        .reasoning_content
        .as_ref()
        .filter(|text| !text.is_empty())
    {
        events.push(NamedEvent::new(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            }),
        ));
        events.push(NamedEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "thinking_delta", "thinking": reasoning},
            }),
        ));
        events.push(NamedEvent::new(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        ));
        index += 1;
    }

    if !result.content.is_empty() {
        events.push(NamedEvent::new(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "text", "text": ""},
            }),
        ));
        events.push(NamedEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "text_delta", "text": result.content},
            }),
        ));
        events.push(NamedEvent::new(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        ));
        index += 1;
    }

    for call in &result.tool_calls {
        let arguments = serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_owned());
        events.push(NamedEvent::new(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": index,
                "content_block": {
                    "type": "tool_use",
                    "id": call.call_id,
                    "name": call.name,
                    "input": {},
                },
            }),
        ));
        events.push(NamedEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "input_json_delta", "partial_json": arguments},
            }),
        ));
        events.push(NamedEvent::new(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        ));
        index += 1;
    }

    let mut delta_event = json!({
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": result.stop_sequence},
        "usage": result.usage.anthropic_delta_usage(),
    });
    if let Some(marker) = &result.rejected_tool_calls {
        delta_event[crate::compat::REJECTED_TOOL_CALLS_KEY] = marker.clone();
    }
    if let Some(marker) = &result.unread_tool_markup {
        delta_event[crate::compat::UNREAD_TOOL_MARKUP_KEY] = marker.clone();
    }
    events.push(NamedEvent::new("message_delta", delta_event));
    events.push(NamedEvent::new(
        "message_stop",
        json!({"type": "message_stop"}),
    ));
    Ok(events)
}

/// Build a non-streaming Anthropic `message` object from a result by folding
/// the same events the stream sends, exactly as reference's `anthropic_collect`.
pub fn anthropic_message_from_result(
    meta: &MessageMeta,
    result: &DialectResult,
) -> Result<Value, DialectError> {
    let events = anthropic_events_from_result(meta, result)?;
    anthropic_collect(&events)
}

/// Fold streamed Anthropic events into the final `message` object.
///
/// Port of `anthropic_collect`: block starts are copied, deltas appended,
/// `input_json_delta` is decoded at `content_block_stop` (an undecodable call
/// at the end of output is dropped), `message_delta` updates stop/usage and
/// markers, and a thinking block identical to the immediately following text
/// block is removed. `None` heartbeats are not represented here; callers do
/// not include them in the slice.
pub fn anthropic_collect(events: &[NamedEvent]) -> Result<Value, DialectError> {
    let mut message: Option<Map<String, Value>> = None;
    let mut blocks: Vec<Map<String, Value>> = Vec::new();

    for event in events {
        match event.event.as_str() {
            "message_start" => {
                let msg = event
                    .data
                    .get("message")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        DialectError::server_error(
                            "malformed Anthropic event: message_start has no message object",
                        )
                    })?;
                message = Some(msg.clone());
            }
            "content_block_start" => {
                let block = event
                    .data
                    .get("content_block")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        DialectError::server_error(
                            "malformed Anthropic event: content_block_start has no content_block object",
                        )
                    })?;
                blocks.push(block.clone());
            }
            "content_block_delta" => {
                let delta = event
                    .data
                    .get("delta")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        DialectError::server_error(
                            "malformed Anthropic event: content_block_delta has no delta object",
                        )
                    })?;
                let block = blocks.last_mut().ok_or_else(|| {
                    DialectError::server_error(
                        "malformed Anthropic events: content_block_delta before content_block_start",
                    )
                })?;
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        append_block_text(block, "text", delta.get("text"))?;
                    }
                    Some("thinking_delta") => {
                        append_block_text(block, "thinking", delta.get("thinking"))?;
                    }
                    _ => {
                        let partial = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .ok_or_else(|| {
                                DialectError::server_error(
                                    "malformed Anthropic event: input_json_delta has no partial_json",
                                )
                            })?;
                        let existing = match block.get("_json") {
                            None | Some(Value::Null) => String::new(),
                            Some(Value::String(text)) => text.clone(),
                            Some(_) => {
                                return Err(DialectError::server_error(
                                    "malformed Anthropic event: _json is not a string",
                                ))
                            }
                        };
                        block.insert(
                            "_json".to_owned(),
                            Value::String(format!("{existing}{partial}")),
                        );
                    }
                }
            }
            "content_block_stop" => {
                if let Some(block) = blocks.last_mut() {
                    if block.contains_key("_json") {
                        if let Some(Value::String(raw)) = block.remove("_json") {
                            let raw = if raw.is_empty() { "{}" } else { raw.as_str() };
                            match serde_json::from_str::<Value>(raw) {
                                Ok(value) => {
                                    block.insert("input".to_owned(), value);
                                }
                                Err(_) => {
                                    // A call the output ended inside has no input to give.
                                    blocks.pop();
                                }
                            }
                        }
                    }
                }
            }
            "message_delta" => {
                let msg = message.as_mut().ok_or_else(|| {
                    DialectError::server_error(
                        "malformed Anthropic events: message_delta before message_start",
                    )
                })?;
                let delta = event
                    .data
                    .get("delta")
                    .and_then(Value::as_object)
                    .ok_or_else(|| {
                        DialectError::server_error(
                            "malformed Anthropic event: message_delta has no delta object",
                        )
                    })?;
                msg.insert(
                    "stop_reason".to_owned(),
                    delta.get("stop_reason").cloned().unwrap_or(Value::Null),
                );
                msg.insert(
                    "stop_sequence".to_owned(),
                    delta.get("stop_sequence").cloned().unwrap_or(Value::Null),
                );
                if let Some(usage) = event.data.get("usage").and_then(Value::as_object) {
                    match msg.get_mut("usage") {
                        Some(Value::Object(current)) => {
                            for (key, value) in usage {
                                current.insert(key.clone(), value.clone());
                            }
                        }
                        _ => {
                            msg.insert("usage".to_owned(), Value::Object(usage.clone()));
                        }
                    }
                }
                for marker in [
                    crate::compat::REJECTED_TOOL_CALLS_KEY,
                    crate::compat::UNREAD_TOOL_MARKUP_KEY,
                ] {
                    if let Some(value) = event.data.get(marker) {
                        msg.insert(marker.to_owned(), value.clone());
                    }
                }
            }
            _ => {}
        }
    }

    let mut msg = message.ok_or_else(|| {
        DialectError::server_error("malformed Anthropic events: no message_start event")
    })?;

    // A turn with no </think>: the text is the answer and is not also a
    // thinking block (only the first adjacent identical pair, as reference).
    if blocks.len() >= 2 {
        for index in 0..blocks.len() - 1 {
            let first = &blocks[index];
            let second = &blocks[index + 1];
            if first.get("type").and_then(Value::as_str) == Some("thinking")
                && second.get("type").and_then(Value::as_str) == Some("text")
                && first
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim()
                    == second
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
            {
                blocks.remove(index);
                break;
            }
        }
    }

    msg.insert(
        "content".to_owned(),
        Value::Array(blocks.into_iter().map(Value::Object).collect()),
    );
    Ok(Value::Object(msg))
}

fn append_block_text(
    block: &mut Map<String, Value>,
    field: &str,
    value: Option<&Value>,
) -> Result<(), DialectError> {
    let text = value.and_then(Value::as_str).ok_or_else(|| {
        DialectError::server_error(format!(
            "malformed Anthropic event: delta has no {field} string"
        ))
    })?;
    match block.get_mut(field) {
        Some(Value::String(current)) => current.push_str(text),
        _ => {
            return Err(DialectError::server_error(format!(
                "malformed Anthropic event: content block has no {field} string"
            )))
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// OpenAI Responses response
// ---------------------------------------------------------------------------

/// Identity and timestamps of a Responses response (caller supplied so the
/// module stays pure/deterministic).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseMeta {
    pub id: String,
    pub model: String,
    pub created_at: u64,
    pub completed_at: u64,
}

impl ResponseMeta {
    pub fn new(
        id: impl Into<String>,
        model: impl Into<String>,
        created_at: u64,
        completed_at: u64,
    ) -> Self {
        Self {
            id: id.into(),
            model: model.into(),
            created_at,
            completed_at,
        }
    }
}

/// Final outcome of a Responses run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponsesFinish {
    Completed,
    Incomplete,
}

/// Map an engine finish to the Responses terminal status. Only `length`
/// becomes `incomplete` (`incomplete_details.reason = max_output_tokens`), as
/// in reference's Assembler.finish; terminal failures and unknown finishes are
/// errors.
pub fn responses_finish(finish: &str) -> Result<ResponsesFinish, DialectError> {
    match finish {
        "stop" | "cancel" | "tool_calls" | "content_filter" => Ok(ResponsesFinish::Completed),
        "length" => Ok(ResponsesFinish::Incomplete),
        "error" | "timeout" | "disconnect" => Err(DialectError::server_error(format!(
            "the engine finished with {finish}"
        ))),
        other => Err(DialectError::server_error(format!(
            "unsupported engine finish reason: {other}"
        ))),
    }
}

/// The initial Responses `response` object (status `in_progress`, no output,
/// no usage), echoing the request fields reference echoes.
pub fn responses_base_response(request: &ResponsesRequest, meta: &ResponseMeta) -> Value {
    let effort = request
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.get("effort"))
        .cloned()
        .unwrap_or(Value::Null);
    let summary = request
        .reasoning
        .as_ref()
        .and_then(|reasoning| reasoning.get("summary"))
        .cloned()
        .unwrap_or(Value::Null);
    let tools = request
        .tools
        .iter()
        .map(DialectToolDefinition::to_responses_value)
        .collect::<Vec<_>>();
    let metadata = request
        .metadata
        .clone()
        .filter(value_is_truthy)
        .unwrap_or_else(|| json!({}));
    json!({
        "id": meta.id,
        "object": RESPONSE_OBJECT_TYPE,
        "created_at": meta.created_at,
        "status": "in_progress",
        "background": false,
        "error": null,
        "incomplete_details": null,
        "instructions": request.instructions,
        "max_output_tokens": request.max_output_tokens,
        "model": meta.model,
        "output": [],
        "parallel_tool_calls": request.parallel_tool_calls.unwrap_or(true),
        "previous_response_id": null,
        "reasoning": { "effort": effort, "summary": summary },
        "store": false,
        "temperature": request.temperature,
        "text": request
            .text
            .clone()
            .unwrap_or_else(|| json!({"format": {"type": "text"}})),
        "tool_choice": request.tool_choice.to_responses_value(),
        "tools": tools,
        "top_p": request.top_p,
        "truncation": "disabled",
        "usage": null,
        "user": null,
        "metadata": metadata,
    })
}

fn derive_item_id(prefix: &str, response_id: &str) -> String {
    let suffix = response_id.strip_prefix("resp_").unwrap_or(response_id);
    format!("{prefix}_{suffix}")
}

fn responses_event(kind: &str, sequence_number: u64, fields: Value) -> NamedEvent {
    let mut object = fields.as_object().cloned().unwrap_or_default();
    object.insert("type".to_owned(), Value::String(kind.to_owned()));
    object.insert("sequence_number".to_owned(), Value::from(sequence_number));
    NamedEvent::new(kind, Value::Object(object))
}

fn next_sequence(sequence: &mut u64) -> u64 {
    let current = *sequence;
    *sequence = sequence.saturating_add(1);
    current
}

/// Build the complete typed Responses event sequence for a result:
/// `response.created`, `response.in_progress`, reasoning/message/function-call
/// item events, then `response.completed` (or `response.incomplete` for
/// `length`). Item ids derive deterministically from the response id.
fn responses_events_core(
    request: &ResponsesRequest,
    meta: &ResponseMeta,
    result: &DialectResult,
    structured_format: Option<&StructuredFormat>,
    include_encrypted_reasoning: bool,
) -> Result<Vec<NamedEvent>, DialectError> {
    let finish = responses_finish(&result.finish_reason)?;
    // Structured output: a complete, non-tool answer is validated (with the
    // canonical JSON emitted); a turn that calls a tool, or a length-cut
    // answer, goes out as written, as reference's Assembler does.
    let mut canonical_result: Option<DialectResult> = None;
    if let Some(format) = structured_format {
        if result.tool_calls.is_empty() && finish == ResponsesFinish::Completed {
            let canonical = format.validate(&result.content, &result.finish_reason)?;
            if canonical != result.content {
                let mut adjusted = result.clone();
                adjusted.content = canonical;
                canonical_result = Some(adjusted);
            }
        }
    }
    let result = canonical_result.as_ref().unwrap_or(result);
    let base = responses_base_response(request, meta);
    let mut events = Vec::new();
    let mut sequence = 0u64;
    events.push(responses_event(
        "response.created",
        next_sequence(&mut sequence),
        json!({ "response": base }),
    ));
    events.push(responses_event(
        "response.in_progress",
        next_sequence(&mut sequence),
        json!({ "response": base }),
    ));

    let mut output_items: Vec<Value> = Vec::new();

    if let Some(reasoning) = result
        .reasoning_content
        .as_ref()
        .filter(|text| !text.is_empty())
    {
        let output_index = output_items.len();
        let item_id = derive_item_id("rs", &meta.id);
        let mut item = json!({
            "id": item_id,
            "type": "reasoning",
            "status": "in_progress",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": ""}],
        });
        events.push(responses_event(
            "response.output_item.added",
            next_sequence(&mut sequence),
            json!({ "output_index": output_index, "item": item }),
        ));
        events.push(responses_event(
            "response.reasoning_text.delta",
            next_sequence(&mut sequence),
            json!({
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": reasoning,
            }),
        ));
        events.push(responses_event(
            "response.reasoning_text.done",
            next_sequence(&mut sequence),
            json!({
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "text": reasoning,
            }),
        ));
        item["status"] = Value::String("completed".to_owned());
        item["content"][0]["text"] = Value::String(reasoning.clone());
        if include_encrypted_reasoning {
            item["encrypted_content"] = Value::String(encrypted_reasoning_content(reasoning));
        }
        events.push(responses_event(
            "response.output_item.done",
            next_sequence(&mut sequence),
            json!({ "output_index": output_index, "item": item }),
        ));
        output_items.push(item);
    }

    if !result.content.is_empty() {
        let output_index = output_items.len();
        let item_id = derive_item_id("msg", &meta.id);
        let open_item = json!({
            "id": item_id,
            "type": "message",
            "status": "in_progress",
            "role": "assistant",
            "content": [],
        });
        events.push(responses_event(
            "response.output_item.added",
            next_sequence(&mut sequence),
            json!({ "output_index": output_index, "item": open_item }),
        ));
        let empty_part = json!({
            "type": "output_text",
            "text": "",
            "annotations": [],
            "logprobs": [],
        });
        events.push(responses_event(
            "response.content_part.added",
            next_sequence(&mut sequence),
            json!({
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": empty_part,
            }),
        ));
        events.push(responses_event(
            "response.output_text.delta",
            next_sequence(&mut sequence),
            json!({
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": result.content,
                "logprobs": [],
            }),
        ));
        events.push(responses_event(
            "response.output_text.done",
            next_sequence(&mut sequence),
            json!({
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "text": result.content,
                "logprobs": [],
            }),
        ));
        let part = json!({
            "type": "output_text",
            "text": result.content,
            "annotations": [],
            "logprobs": [],
        });
        events.push(responses_event(
            "response.content_part.done",
            next_sequence(&mut sequence),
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
        events.push(responses_event(
            "response.output_item.done",
            next_sequence(&mut sequence),
            json!({ "output_index": output_index, "item": item }),
        ));
        output_items.push(item);
    }

    for (call_index, call) in result.tool_calls.iter().enumerate() {
        let output_index = output_items.len();
        let definition = request.tools.iter().find(|tool| tool.name == call.name);
        let kind = definition
            .map(|tool| tool.kind)
            .unwrap_or(DialectToolKind::Function);
        let namespace = definition.and_then(|tool| tool.namespace.clone());
        let output_name = definition
            .map(|tool| tool.response_name().to_owned())
            .unwrap_or_else(|| call.name.clone());
        let prefix = match kind {
            DialectToolKind::Function => "fc",
            DialectToolKind::Custom => "ctc",
            DialectToolKind::ToolSearch => "tsc",
        };
        let base_item_id = derive_item_id(prefix, &meta.id);
        let item_id = if call_index == 0 {
            base_item_id
        } else {
            format!("{base_item_id}_{call_index}")
        };
        match kind {
            DialectToolKind::Custom => {
                let input = call
                    .arguments
                    .get("input")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| python_json_dumps(&call.arguments));
                let mut open_item = json!({
                    "id": item_id,
                    "type": "custom_tool_call",
                    "status": "in_progress",
                    "call_id": call.call_id,
                    "name": output_name,
                    "input": "",
                });
                if let Some(namespace) = &namespace {
                    open_item["namespace"] = Value::String(namespace.clone());
                }
                events.push(responses_event(
                    "response.output_item.added",
                    next_sequence(&mut sequence),
                    json!({ "output_index": output_index, "item": open_item }),
                ));
                events.push(responses_event(
                    "response.custom_tool_call_input.delta",
                    next_sequence(&mut sequence),
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": input,
                    }),
                ));
                events.push(responses_event(
                    "response.custom_tool_call_input.done",
                    next_sequence(&mut sequence),
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "input": input,
                    }),
                ));
                let mut item = json!({
                    "id": item_id,
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": call.call_id,
                    "name": output_name,
                    "input": input,
                });
                if let Some(namespace) = &namespace {
                    item["namespace"] = Value::String(namespace.clone());
                }
                events.push(responses_event(
                    "response.output_item.done",
                    next_sequence(&mut sequence),
                    json!({ "output_index": output_index, "item": item }),
                ));
                output_items.push(item);
            }
            DialectToolKind::ToolSearch => {
                let open_item = json!({
                    "id": item_id,
                    "type": "tool_search_call",
                    "status": "in_progress",
                    "call_id": call.call_id,
                    "execution": "client",
                    "arguments": {},
                });
                events.push(responses_event(
                    "response.output_item.added",
                    next_sequence(&mut sequence),
                    json!({ "output_index": output_index, "item": open_item }),
                ));
                let arguments = if call.arguments.is_object() {
                    call.arguments.clone()
                } else {
                    json!({})
                };
                let item = json!({
                    "id": item_id,
                    "type": "tool_search_call",
                    "status": "completed",
                    "call_id": call.call_id,
                    "execution": "client",
                    "arguments": arguments,
                });
                events.push(responses_event(
                    "response.output_item.done",
                    next_sequence(&mut sequence),
                    json!({ "output_index": output_index, "item": item }),
                ));
                output_items.push(item);
            }
            DialectToolKind::Function => {
                let arguments =
                    serde_json::to_string(&call.arguments).unwrap_or_else(|_| "{}".to_owned());
                let mut open_item = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": call.call_id,
                    "name": output_name,
                    "arguments": "",
                });
                if let Some(namespace) = &namespace {
                    open_item["namespace"] = Value::String(namespace.clone());
                }
                events.push(responses_event(
                    "response.output_item.added",
                    next_sequence(&mut sequence),
                    json!({ "output_index": output_index, "item": open_item }),
                ));
                events.push(responses_event(
                    "response.function_call_arguments.delta",
                    next_sequence(&mut sequence),
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": arguments,
                    }),
                ));
                events.push(responses_event(
                    "response.function_call_arguments.done",
                    next_sequence(&mut sequence),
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
                    "call_id": call.call_id,
                    "name": output_name,
                    "arguments": arguments,
                });
                if let Some(namespace) = &namespace {
                    item["namespace"] = Value::String(namespace.clone());
                }
                events.push(responses_event(
                    "response.output_item.done",
                    next_sequence(&mut sequence),
                    json!({ "output_index": output_index, "item": item }),
                ));
                output_items.push(item);
            }
        }
    }

    let mut response = base;
    response["output"] = Value::Array(output_items);
    response["usage"] = result.usage.responses_usage();
    if let Some(marker) = &result.rejected_tool_calls {
        response[crate::compat::REJECTED_TOOL_CALLS_KEY] = marker.clone();
    }
    if let Some(marker) = &result.unread_tool_markup {
        response[crate::compat::UNREAD_TOOL_MARKUP_KEY] = marker.clone();
    }

    let (event_name, incomplete) = match finish {
        ResponsesFinish::Completed => {
            response["status"] = Value::String("completed".to_owned());
            response["completed_at"] = Value::from(meta.completed_at);
            ("response.completed", false)
        }
        ResponsesFinish::Incomplete => {
            response["status"] = Value::String("incomplete".to_owned());
            response["incomplete_details"] = json!({"reason": "max_output_tokens"});
            ("response.incomplete", true)
        }
    };
    let _ = incomplete;
    let mut final_event = responses_event(
        event_name,
        next_sequence(&mut sequence),
        json!({ "response": response }),
    );
    if let Some(timings) = &result.timings {
        final_event.data["timings"] = timings.clone();
    }
    events.push(final_event);
    Ok(events)
}

/// Build the complete typed Responses event sequence for a result, using the
/// structured format and encryption flag from the normalized rich request.
pub fn responses_events_from_rich_result(
    request: &ResponsesRichRequest,
    meta: &ResponseMeta,
    result: &DialectResult,
) -> Result<Vec<NamedEvent>, DialectError> {
    responses_events_core(
        &request.request,
        meta,
        result,
        request.structured_format.as_ref(),
        request.include_encrypted_reasoning,
    )
}

/// Build the complete typed Responses event sequence for a compatibility
/// [`ResponsesRequest`]. The structured format is read from `request.text`.
pub fn responses_events_from_result(
    request: &ResponsesRequest,
    meta: &ResponseMeta,
    result: &DialectResult,
) -> Result<Vec<NamedEvent>, DialectError> {
    let structured = structured_format_from_text(request.text.as_ref())?;
    responses_events_core(request, meta, result, structured.as_ref(), false)
}

/// Build a non-streaming Responses `response` object by folding the same event
/// sequence the stream sends (reference's `responses.collect`).
pub fn responses_response_from_result(
    request: &ResponsesRequest,
    meta: &ResponseMeta,
    result: &DialectResult,
) -> Result<Value, DialectError> {
    let events = responses_events_from_result(request, meta, result)?;
    responses_collect(&events)
}

/// Build a non-streaming Responses `response` from the rich request (honors
/// `structured_format` and `include_encrypted_reasoning`).
pub fn responses_response_from_rich_result(
    request: &ResponsesRichRequest,
    meta: &ResponseMeta,
    result: &DialectResult,
) -> Result<Value, DialectError> {
    let events = responses_events_from_rich_result(request, meta, result)?;
    responses_collect(&events)
}

/// Fold streamed Responses events into the final `response` object: the
/// `response` of the last event, with a top-level `timings` merged in when
/// present on that event (as reference's `responses.collect`).
pub fn responses_collect(events: &[NamedEvent]) -> Result<Value, DialectError> {
    let last = events.last().ok_or_else(|| {
        DialectError::server_error("malformed Responses events: no events to collect")
    })?;
    let mut response = last
        .data
        .get("response")
        .and_then(Value::as_object)
        .cloned()
        .ok_or_else(|| {
            DialectError::server_error(format!(
                "malformed Responses events: last event {} has no response object",
                last.event
            ))
        })?;
    if let Some(timings) = last.data.get("timings") {
        response.insert("timings".to_owned(), timings.clone());
    }
    Ok(Value::Object(response))
}

/// A `response.in_progress` event carrying the supplied snapshot (used as a
/// keep-alive while a long stream is quiet).
pub fn responses_in_progress_event(response: &Value, sequence_number: u64) -> NamedEvent {
    responses_event(
        "response.in_progress",
        sequence_number,
        json!({ "response": response }),
    )
}

/// A `response.failed` event: the supplied response snapshot gets
/// `status: "failed"` and `error: {"code","message"}`. The caller owns the
/// snapshot (run output items included) and the sequence number, as reference's
/// `Assembler.failed` keeps whatever was already output.
pub fn responses_failed_event(
    response: &Value,
    sequence_number: u64,
    message: &str,
    code: &str,
) -> NamedEvent {
    let mut failed = response.clone();
    if let Some(object) = failed.as_object_mut() {
        object.insert("status".to_owned(), Value::String("failed".to_owned()));
        object.insert(
            "error".to_owned(),
            json!({"code": code, "message": message}),
        );
    }
    responses_event(
        "response.failed",
        sequence_number,
        json!({ "response": failed }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn user(content: &str) -> Value {
        json!({"role": "user", "content": content})
    }

    #[test]
    fn anthropic_request_normalizes_system_messages_and_tools() {
        let request = normalize_anthropic_request(&json!({
            "model": "claude-sonnet",
            "max_tokens": "1024",
            "temperature": "0.25",
            "stream": true,
            "system": [{"type": "text", "text": "be terse"}, {"type": "image", "source": {}}],
            "tools": [{
                "name": "lookup",
                "description": "find a thing",
                "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}
            }],
            "tool_choice": {"type": "tool", "name": "lookup"},
            "stop_sequences": ["END", "", "STOP"],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]},
                {"role": "system", "content": "late system"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "let me think"},
                    {"type": "text", "text": "calling"},
                    {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {"q": "x"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": [{"type": "text", "text": "found"}]}
                ]}
            ]
        }))
        .unwrap();

        assert_eq!(request.model.as_deref(), Some("claude-sonnet"));
        assert_eq!(request.max_tokens, Some(1024));
        assert_eq!(request.temperature, Some(0.25));
        assert!(request.stream);
        assert_eq!(request.stop_sequences, vec!["END", "STOP"]);
        assert_eq!(
            request.tool_choice,
            DialectToolChoice::Tool("lookup".to_owned())
        );
        assert_eq!(request.tools.len(), 1);
        assert_eq!(request.tools[0].name, "lookup");
        assert_eq!(
            request.tools[0].parameters["properties"]["q"]["type"],
            "string"
        );

        let roles: Vec<&str> = request.messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["system", "user", "user", "assistant", "tool"]);
        assert_eq!(request.messages[0].content, "be terse");
        assert_eq!(request.messages[1].content, "hi there");
        assert_eq!(request.messages[2].content, "late system");
        assert_eq!(request.messages[3].content, "calling");
        assert_eq!(
            request.messages[3].reasoning_content.as_deref(),
            Some("let me think")
        );
        let call = &request.messages[3].tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.id.as_deref(), Some("tu_1"));
        assert_eq!(call.function.name.as_deref(), Some("lookup"));
        assert_eq!(call.function.arguments, json!({"q": "x"}));
        assert_eq!(request.messages[4].role, "tool");
        assert_eq!(request.messages[4].content, "found");
        assert_eq!(request.messages[4].tool_call_id.as_deref(), Some("tu_1"));
    }

    #[test]
    fn anthropic_request_orders_tool_results_and_handles_bad_arguments() {
        let request = normalize_anthropic_request(&json!({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "a", "name": "one", "input": "{\"x\": 1}"},
                    {"type": "tool_use", "id": "b", "name": "two", "input": "not json"}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "b", "content": "B"},
                    {"type": "tool_result", "tool_use_id": "a", "content": "A"}
                ]}
            ]
        }))
        .unwrap();
        assert_eq!(
            request.messages[0].tool_calls.as_ref().unwrap()[0]
                .function
                .arguments,
            json!({"x": 1})
        );
        assert_eq!(
            request.messages[0].tool_calls.as_ref().unwrap()[1]
                .function
                .arguments,
            json!({"arguments": "not json"})
        );
        assert_eq!(request.messages[1].tool_call_id.as_deref(), Some("a"));
        assert_eq!(request.messages[1].content, "A");
        assert_eq!(request.messages[2].tool_call_id.as_deref(), Some("b"));
        assert_eq!(request.messages[2].content, "B");
    }

    #[test]
    fn anthropic_request_tool_choice_none_clears_tools_and_validates_fields() {
        let request = normalize_anthropic_request(&json!({
            "tools": [{"name": "one"}],
            "tool_choice": {"type": "none"},
            "messages": [user("hi")]
        }))
        .unwrap();
        assert!(request.tools.is_empty());
        assert_eq!(request.tool_choice, DialectToolChoice::None);

        let error = normalize_anthropic_request(&json!({"messages": 5})).unwrap_err();
        assert_eq!(error.status, 400);
        assert_eq!(error.error_type, "invalid_request_error");
        let error = normalize_anthropic_request(&json!({
            "tools": [{"name": "bad", "input_schema": "not an object"}]
        }))
        .unwrap_err();
        assert!(error.message.contains("input_schema"));
        let error = normalize_anthropic_request(&json!({
            "messages": [{"role": "user", "content": [{"type": "text", "text": 3}]}]
        }))
        .unwrap_err();
        assert_eq!(
            error.message,
            "messages[0].content[0].text must be a string"
        );
    }

    #[test]
    fn anthropic_usage_and_finish_mapping() {
        let mut usage = DialectUsage::new(10, 3);
        usage.cached_tokens = 4;
        assert_eq!(
            usage.anthropic_start_usage(),
            json!({"input_tokens": 10, "output_tokens": 0})
        );
        assert_eq!(
            usage.anthropic_delta_usage(),
            json!({
                "input_tokens": 1,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 4,
                "output_tokens": 3
            })
        );
        assert_eq!(
            anthropic_stop_reason("stop", false, None).unwrap(),
            "end_turn"
        );
        assert_eq!(
            anthropic_stop_reason("cancel", false, None).unwrap(),
            "end_turn"
        );
        assert_eq!(
            anthropic_stop_reason("length", false, None).unwrap(),
            "max_tokens"
        );
        assert_eq!(
            anthropic_stop_reason("stop", true, None).unwrap(),
            "tool_use"
        );
        assert_eq!(
            anthropic_stop_reason("tool_calls", true, None).unwrap(),
            "tool_use"
        );
        assert_eq!(
            anthropic_stop_reason("length", true, Some("STOP")).unwrap(),
            "stop_sequence"
        );
        assert!(anthropic_stop_reason("timeout", false, None).is_err());
    }

    #[test]
    fn anthropic_events_and_collect_build_message() {
        let meta = MessageMeta::new("msg_test", "model-a");
        let result = DialectResult {
            content: "answer".to_owned(),
            reasoning_content: Some("reason".to_owned()),
            tool_calls: vec![DialectToolCall::new("call_1", "lookup", json!({"q": "x"}))],
            finish_reason: "stop".to_owned(),
            usage: DialectUsage {
                prompt_tokens: 10,
                completion_tokens: 3,
                cached_tokens: 4,
                reasoning_tokens: 2,
            },
            rejected_tool_calls: Some(json!(["bad"])),
            unread_tool_markup: None,
            ..DialectResult::default()
        };
        let events = anthropic_events_from_result(&meta, &result).unwrap();
        let names: Vec<&str> = events.iter().map(|event| event.event.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(events[0].data["message"]["id"], "msg_test");
        assert_eq!(events[0].data["message"]["usage"]["input_tokens"], 10);
        assert_eq!(
            events[4].data["content_block"],
            json!({"type": "text", "text": ""})
        );
        assert_eq!(events[7].data["content_block"]["type"], "tool_use");
        assert_eq!(
            events[8].data["delta"]["partial_json"],
            json!("{\"q\":\"x\"}")
        );
        assert_eq!(events[10].data["delta"]["stop_reason"], "tool_use");
        assert_eq!(
            events[10].data[crate::compat::REJECTED_TOOL_CALLS_KEY],
            json!(["bad"])
        );
        assert!(events[10]
            .data
            .get(crate::compat::UNREAD_TOOL_MARKUP_KEY)
            .is_none());
        assert_eq!(
            events[10].data["usage"],
            json!({
                "input_tokens": 1,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 4,
                "output_tokens": 3
            })
        );

        let message = anthropic_collect(&events).unwrap();
        assert_eq!(message["id"], "msg_test");
        assert_eq!(message["type"], "message");
        assert_eq!(message["role"], "assistant");
        assert_eq!(message["stop_reason"], "tool_use");
        assert_eq!(message["content"][0]["type"], "thinking");
        assert_eq!(message["content"][0]["thinking"], "reason");
        assert_eq!(message["content"][1]["text"], "answer");
        assert_eq!(message["content"][2]["input"], json!({"q": "x"}));
        assert_eq!(
            message["usage"],
            json!({
                "input_tokens": 1,
                "cache_creation_input_tokens": 5,
                "cache_read_input_tokens": 4,
                "output_tokens": 3
            })
        );
        assert_eq!(
            message[crate::compat::REJECTED_TOOL_CALLS_KEY],
            json!(["bad"])
        );
    }

    #[test]
    fn anthropic_collect_drops_duplicate_thinking_and_unfinished_tool_input() {
        let events = vec![
            NamedEvent::new(
                "message_start",
                json!({"type": "message_start", "message": {
                    "id": "m", "type": "message", "role": "assistant", "model": "x",
                    "content": [], "stop_reason": null, "stop_sequence": null,
                    "usage": {"input_tokens": 5, "output_tokens": 0}
                }}),
            ),
            NamedEvent::new(
                "content_block_start",
                json!({"type": "content_block_start", "index": 0,
                       "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            ),
            NamedEvent::new(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 0,
                       "delta": {"type": "thinking_delta", "thinking": "same"}}),
            ),
            NamedEvent::new(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 0}),
            ),
            NamedEvent::new(
                "content_block_start",
                json!({"type": "content_block_start", "index": 1,
                       "content_block": {"type": "text", "text": ""}}),
            ),
            NamedEvent::new(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 1,
                       "delta": {"type": "text_delta", "text": "same"}}),
            ),
            NamedEvent::new(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 1}),
            ),
            NamedEvent::new(
                "content_block_start",
                json!({"type": "content_block_start", "index": 2,
                       "content_block": {"type": "tool_use", "id": "c", "name": "n", "input": {}}}),
            ),
            NamedEvent::new(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": 2,
                       "delta": {"type": "input_json_delta", "partial_json": "{\"x\": "}}),
            ),
            NamedEvent::new(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": 2}),
            ),
        ];
        let message = anthropic_collect(&events).unwrap();
        assert_eq!(message["content"].as_array().unwrap().len(), 1);
        assert_eq!(message["content"][0]["type"], "text");
        assert_eq!(message["content"][0]["text"], "same");
    }

    #[test]
    fn anthropic_frames_and_error_bodies() {
        let events = vec![NamedEvent::new(
            "message_stop",
            json!({"type": "message_stop"}),
        )];
        assert_eq!(
            anthropic_sse_stream(&events),
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        assert_eq!(
            anthropic_error_envelope("bad", "invalid_request_error", None),
            json!({"error": {"type": "invalid_request_error", "message": "bad"}})
        );
        assert_eq!(
            anthropic_error_envelope("slow", "rate_limit_error", Some("queue_wait_timeout")),
            json!({"error": {
                "type": "rate_limit_error",
                "code": "queue_wait_timeout",
                "message": "slow"
            }})
        );
        let frame = anthropic_stream_error_frame("bad", "api_error", None);
        assert!(frame.starts_with("event: error\ndata: "));
        assert!(frame.ends_with("\n\n"));
        let payload: Value =
            serde_json::from_str(&frame["event: error\ndata: ".len()..frame.len() - 2]).unwrap();
        assert_eq!(
            payload,
            json!({"type": "error", "error": {"type": "api_error", "message": "bad"}})
        );
    }

    #[test]
    fn responses_request_normalizes_input_and_tools() {
        let request = normalize_responses_request(&json!({
            "model": "codex-model",
            "instructions": "follow the rules",
            "max_output_tokens": 2048,
            "temperature": 0.5,
            "top_p": "0.9",
            "stream": true,
            "reasoning": {"effort": "high", "summary": "auto"},
            "tool_choice": {"type": "function", "name": "lookup"},
            "tools": [
                {"type": "function", "name": "lookup", "description": "find", "parameters": {"type": "object"}},
                {"type": "namespace", "name": "ns", "description": "boxed", "tools": [
                    {"type": "function", "name": "inner", "description": "inner tool"}
                ]},
                {"type": "web_search"},
                {"type": "custom", "name": "freeform"}
            ],
            "input": [
                {"type": "message", "role": "developer", "content": "dev rules"},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "because"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "calling"}]},
                {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{\"q\":\"x\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "found"},
                {"type": "message", "role": "system", "content": "late"}
            ]
        }))
        .unwrap();

        assert_eq!(request.model.as_deref(), Some("codex-model"));
        assert_eq!(request.instructions.as_deref(), Some("follow the rules"));
        assert_eq!(request.max_output_tokens, Some(2048));
        assert_eq!(request.temperature, Some(0.5));
        assert_eq!(request.top_p, Some(0.9));
        assert!(request.stream);
        assert_eq!(
            request.tool_choice,
            DialectToolChoice::Tool("lookup".to_owned())
        );
        assert_eq!(request.reasoning.as_ref().unwrap()["effort"], "high");
        assert_eq!(request.skipped_tools, vec!["web_search"]);
        assert_eq!(request.tools.len(), 3);
        assert_eq!(request.tools[1].name, "ns.inner");
        assert_eq!(request.tools[1].description, "boxed\n\ninner tool");
        assert_eq!(
            request.tools[1].parameters,
            json!({"type": "object", "properties": {}})
        );
        assert_eq!(request.tools[2].name, "freeform");
        assert_eq!(request.tools[2].kind, DialectToolKind::Custom);
        assert_eq!(
            request.tools[2].parameters["properties"]["input"]["type"],
            "string"
        );

        let roles: Vec<&str> = request.messages.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "tool", "user"]);
        assert_eq!(request.messages[0].content, "follow the rules\n\ndev rules");
        assert_eq!(request.messages[1].content, "hi");
        assert_eq!(request.messages[2].content, "calling");
        assert_eq!(
            request.messages[2].reasoning_content.as_deref(),
            Some("because")
        );
        let call = &request.messages[2].tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.id.as_deref(), Some("call_1"));
        assert_eq!(call.function.name.as_deref(), Some("lookup"));
        assert_eq!(call.function.arguments, json!({"q": "x"}));
        assert_eq!(request.messages[3].role, "tool");
        assert_eq!(request.messages[3].content, "found");
        assert_eq!(request.messages[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(request.messages[4].content, "late");
    }

    #[test]
    fn responses_request_string_input_and_validation_errors() {
        let request = normalize_responses_request(&json!({"input": "hello"})).unwrap();
        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.messages[0].role, "user");
        assert_eq!(request.messages[0].content, "hello");

        let error = normalize_responses_request(&json!({})).unwrap_err();
        assert_eq!(error.code.as_deref(), Some("unsupported_parameter"));
        assert_eq!(error.param.as_deref(), Some("input"));
        assert_eq!(error.status, 400);

        let error = normalize_responses_request(&json!({
            "previous_response_id": "resp_1", "input": "x"
        }))
        .unwrap_err();
        assert_eq!(error.error_type, "invalid_request_error");
        assert_eq!(error.param.as_deref(), Some("previous_response_id"));
        assert_eq!(error.code.as_deref(), Some("unsupported_parameter"));

        let error = normalize_responses_request(&json!({
            "input": [{"type": "item_reference", "id": "x"}]
        }))
        .unwrap_err();
        assert_eq!(error.code.as_deref(), Some("unsupported_parameter"));
        let image_request = normalize_responses_request_rich(&json!({
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "data:image/png;base64,AA"}
            ]}]
        }))
        .unwrap();
        assert_eq!(image_request.rich_messages.len(), 1);
        assert_eq!(
            image_request.rich_messages[0].content,
            DialectContent::Parts(vec![
                json!({"type": "text", "text": "look"}),
                json!({"type": "image", "source": "data:image/png;base64,AA"}),
            ])
        );
        assert_eq!(image_request.request.messages[0].content, "look");
        let error = normalize_responses_request(&json!({
            "input": "x", "reasoning": {"effort": "extreme"}
        }))
        .unwrap_err();
        assert_eq!(error.param.as_deref(), Some("reasoning.effort"));
    }

    #[test]
    fn responses_tool_choice_none_clears_tools() {
        let request = normalize_responses_request(&json!({
            "tool_choice": "none",
            "tools": [{"type": "function", "name": "one"}],
            "input": "hi"
        }))
        .unwrap();
        assert_eq!(request.tool_choice, DialectToolChoice::None);
        assert!(request.tools.is_empty());
    }

    #[test]
    fn responses_result_builds_typed_events_and_collects_response() {
        let request = normalize_responses_request(&json!({
            "model": "codex-model",
            "instructions": "rules",
            "input": "hi",
            "max_output_tokens": 100,
            "tools": [{"type": "function", "name": "lookup"}]
        }))
        .unwrap();
        let meta = ResponseMeta::new("resp_test", "codex-model", 100, 105);
        let result = DialectResult {
            content: "answer".to_owned(),
            reasoning_content: Some("reason".to_owned()),
            tool_calls: vec![
                DialectToolCall::new("call_1", "lookup", json!({"q": "x"})),
                DialectToolCall::new("call_2", "lookup", json!({"q": "y"})),
            ],
            finish_reason: "stop".to_owned(),
            usage: DialectUsage {
                prompt_tokens: 10,
                completion_tokens: 4,
                cached_tokens: 6,
                reasoning_tokens: 2,
            },
            timings: Some(json!({"total_ms": 12})),
            ..DialectResult::default()
        };
        let events = responses_events_from_result(&request, &meta, &result).unwrap();
        let names: Vec<&str> = events.iter().map(|event| event.event.as_str()).collect();
        assert_eq!(names[0], "response.created");
        assert_eq!(names[1], "response.in_progress");
        assert_eq!(
            names,
            vec![
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_text.delta",
                "response.reasoning_text.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.completed"
            ]
        );
        let sequence: Vec<u64> = events
            .iter()
            .map(|event| event.data["sequence_number"].as_u64().unwrap())
            .collect();
        assert_eq!(sequence, (0..events.len() as u64).collect::<Vec<_>>());
        assert_eq!(events[0].data["response"]["status"], "in_progress");
        assert_eq!(events[0].data["response"]["store"], false);
        assert_eq!(events[0].data["response"]["instructions"], "rules");
        assert_eq!(events[2].data["item"]["id"], "rs_test");
        assert_eq!(events[8].data["item_id"], "msg_test");
        assert_eq!(events[12].data["item"]["id"], "fc_test");
        assert_eq!(events[16].data["item"]["id"], "fc_test_1");
        assert_eq!(events[20].data["response"]["status"], "completed");
        assert_eq!(events[20].data["response"]["completed_at"], 105);
        assert_eq!(events[20].data["timings"], json!({"total_ms": 12}));

        let response = responses_collect(&events).unwrap();
        assert_eq!(response["id"], "resp_test");
        assert_eq!(response["object"], "response");
        assert_eq!(response["status"], "completed");
        assert_eq!(response["output"].as_array().unwrap().len(), 4);
        assert_eq!(response["output"][0]["type"], "reasoning");
        assert_eq!(response["output"][1]["type"], "message");
        assert_eq!(response["output"][2]["type"], "function_call");
        assert_eq!(response["output"][2]["arguments"], json!("{\"q\":\"x\"}"));
        assert_eq!(response["output"][3]["call_id"], "call_2");
        assert_eq!(
            response["usage"],
            json!({
                "input_tokens": 10,
                "input_tokens_details": {"cached_tokens": 6},
                "output_tokens": 4,
                "output_tokens_details": {"reasoning_tokens": 2},
                "total_tokens": 14
            })
        );
        assert_eq!(response["timings"], json!({"total_ms": 12}));

        let direct = responses_response_from_result(&request, &meta, &result).unwrap();
        assert_eq!(direct, response);
    }

    #[test]
    fn responses_length_finish_is_incomplete_and_content_flows_have_no_reasoning_item() {
        let request = normalize_responses_request(&json!({"input": "hi"})).unwrap();
        let meta = ResponseMeta::new("resp_len", "m", 1, 2);
        let result = DialectResult {
            content: "partial".to_owned(),
            finish_reason: "length".to_owned(),
            usage: DialectUsage::new(3, 5),
            ..DialectResult::default()
        };
        let events = responses_events_from_result(&request, &meta, &result).unwrap();
        assert_eq!(events.last().unwrap().event, "response.incomplete");
        let response = responses_collect(&events).unwrap();
        assert_eq!(response["status"], "incomplete");
        assert_eq!(
            response["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
        assert_eq!(response["output"].as_array().unwrap().len(), 1);
        assert_eq!(response["output"][0]["content"][0]["text"], "partial");
        assert_eq!(
            responses_finish("stop").unwrap(),
            ResponsesFinish::Completed
        );
        assert_eq!(
            responses_finish("length").unwrap(),
            ResponsesFinish::Incomplete
        );
        assert!(responses_finish("timeout").is_err());
    }

    #[test]
    fn responses_frames_errors_and_failed_event() {
        let request = normalize_responses_request(&json!({"input": "hi"})).unwrap();
        let meta = ResponseMeta::new("resp_fail", "m", 1, 2);
        let base = responses_base_response(&request, &meta);
        let event = responses_failed_event(&base, 7, "boom", "server_error");
        assert_eq!(event.event, "response.failed");
        assert_eq!(event.data["sequence_number"], 7);
        assert_eq!(event.data["response"]["status"], "failed");
        assert_eq!(
            event.data["response"]["error"],
            json!({"code": "server_error", "message": "boom"})
        );
        let frame = responses_sse_stream(&[event]);
        assert!(frame.starts_with("event: response.failed\ndata: "));
        assert!(frame.ends_with("\n\n"));
        assert!(frame.contains("\"sequence_number\":7"));
        assert!(frame.contains("\"status\":\"failed\""));
        let payload: Value =
            serde_json::from_str(&frame["event: response.failed\ndata: ".len()..frame.len() - 2])
                .unwrap();
        assert_eq!(payload["type"], "response.failed");
        assert_eq!(payload["response"]["status"], "failed");
        assert_eq!(
            responses_error_envelope(
                "bad",
                "invalid_request_error",
                Some("input"),
                Some("missing_required_parameter")
            ),
            json!({"error": {
                "message": "bad",
                "type": "invalid_request_error",
                "param": "input",
                "code": "missing_required_parameter"
            }})
        );
        assert_eq!(
            responses_error_envelope("bad", "server_error", None, None),
            json!({"error": {"message": "bad", "type": "server_error", "param": null, "code": null}})
        );
        let error = DialectError::server_error("oops");
        assert_eq!(
            error.responses_envelope(),
            responses_error_envelope("oops", "server_error", None, None)
        );
    }

    #[test]
    fn anthropic_error_helpers_match_envelopes_and_frames() {
        let error = DialectError::invalid_request("bad");
        assert_eq!(
            error.anthropic_envelope(),
            json!({"error": {"type": "invalid_request_error", "message": "bad"}})
        );
        assert_eq!(
            error.anthropic_stream_event().data,
            json!({"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}})
        );
        let with_code =
            DialectError::new(429, "rate_limit_error", "slow").with_code("queue_wait_timeout");
        assert_eq!(
            with_code.anthropic_envelope(),
            json!({"error": {"type": "rate_limit_error", "code": "queue_wait_timeout", "message": "slow"}})
        );
    }

    #[test]
    fn truncated_arguments_and_lenient_json_recover_complete_members() {
        assert_eq!(
            cut_arguments(r#"{"a": 1, "b": "hel"#),
            Some(json!({"a": 1, "b": "hel"}))
        );
        assert_eq!(cut_arguments(r#"{"a": 1, "b": "#), Some(json!({"a": 1})));
        assert_eq!(cut_arguments(r#"{"pa"#), Some(json!({})));
        assert_eq!(cut_arguments("{cut"), None);
        assert_eq!(cut_arguments("hello"), None);
        assert_eq!(
            cut_arguments("{'a': 'x', 'b': True,}"),
            Some(json!({"a": "x", "b": true}))
        );
        assert_eq!(
            lenient_json("['a', True, None,]").unwrap(),
            json!(["a", true, null])
        );
        assert_eq!(
            lenient_json("```json\n{\"a\": 1,}\n```").unwrap(),
            json!({"a": 1})
        );
        assert!(lenient_json("not json").is_err());
    }

    #[test]
    fn anthropic_request_keeps_images_deferred_tools_and_tool_references() {
        let request = normalize_anthropic_request(&json!({
            "tools": [
                {"name": "web", "description": "search", "input_schema": {"type": "object"}, "defer_loading": true},
                {"name": "calc", "description": "add", "input_schema": {"type": "object"}}
            ],
            "messages": [
                {"role": "system", "content": [{
                    "type": "tool_addition",
                    "tool": {"type": "tool_definition", "definition": {
                        "name": "extra", "description": "added", "input_schema": {"type": "object"}
                    }}
                }]},
                {"role": "user", "content": [
                    {"type": "text", "text": "see"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "web", "input": {"q": "x"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": [
                        {"type": "tool_reference", "tool_name": "web"},
                        {"type": "image", "source": {"type": "url", "url": "https://example.invalid/i.png"}}
                    ]}
                ]}
            ]
        }))
        .unwrap();

        assert_eq!(request.tools.len(), 1);
        assert_eq!(request.tools[0].name, "calc");
        let callable: Vec<&str> = request
            .callable_tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect();
        assert_eq!(callable, vec!["web", "calc", "extra"]);
        assert!(request.callable_tools[0].deferred);

        let roles: Vec<&str> = request
            .rich_messages
            .iter()
            .map(|message| message.role.as_str())
            .collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "tool"]);
        assert_eq!(
            request.rich_messages[0].content,
            DialectContent::Text(format!(
                "<tools>\n{}\n</tools>",
                json!({"name": "extra", "description": "added", "parameters": {"type": "object"}})
            ))
        );
        assert_eq!(
            request.rich_messages[1].content,
            DialectContent::Parts(vec![
                json!({"type": "text", "text": "see"}),
                json!({"type": "image", "source": "data:image/png;base64,AA"}),
            ])
        );
        assert!(request.rich_messages[3]
            .content
            .text()
            .contains("\"name\":\"web\""));
        assert_eq!(
            request.rich_messages[3].content,
            DialectContent::Parts(vec![
                json!({"type": "text", "text": format!(
                    "<tools>\n{}\n</tools>",
                    json!({"name": "web", "description": "search", "parameters": {"type": "object"}})
                )}),
                json!({"type": "image", "source": "https://example.invalid/i.png"}),
            ])
        );
        assert_eq!(request.messages[3].role, "tool");
        assert!(request.messages[3].content.contains("<tools>"));
    }

    #[test]
    fn anthropic_request_recovers_truncated_tool_arguments_unless_arguments_is_declared() {
        let request = normalize_anthropic_request(&json!({
            "tools": [{"name": "weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [{"role": "assistant", "content": [
                {"type": "tool_use", "id": "a", "name": "weather", "input": "{\"city\": \"Par"}
            ]}]
        }))
        .unwrap();
        assert_eq!(
            request.messages[0].tool_calls.as_ref().unwrap()[0]
                .function
                .arguments,
            json!({"city": "Par"})
        );

        let declared = normalize_anthropic_request(&json!({
            "tools": [{"name": "echo", "input_schema": {"type": "object", "properties": {"arguments": {"type": "string"}}}}],
            "messages": [{"role": "assistant", "content": [
                {"type": "tool_use", "id": "a", "name": "echo", "input": "{\"arguments\": \"Par"}
            ]}]
        }))
        .unwrap();
        assert_eq!(
            declared.messages[0].tool_calls.as_ref().unwrap()[0]
                .function
                .arguments,
            json!({"arguments": "{\"arguments\": \"Par"})
        );
    }

    #[test]
    fn responses_request_images_custom_tool_calls_and_encrypted_reasoning() {
        let encrypted = encrypted_reasoning_content("secret thought");
        let request = normalize_responses_request_rich(&json!({
            "tools": [
                {"type": "custom", "name": "freeform", "description": "free", "format": {
                    "type": "grammar", "syntax": "lark", "definition": "start: /[a-z]+/"
                }},
                {"type": "tool_search", "execution": "client", "description": "search tools"}
            ],
            "input": [
                {"role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": {"url": "https://example.invalid/p.png"}}
                ]},
                {"type": "reasoning", "encrypted_content": encrypted},
                {"type": "custom_tool_call", "call_id": "c1", "name": "freeform", "input": "raw input"},
                {"type": "custom_tool_call_output", "call_id": "c1", "output": {"ok": true, "n": 2}}
            ]
        }))
        .unwrap();
        let request = request.request;
        assert_eq!(request.tools.len(), 2);
        assert_eq!(request.tools[0].kind, DialectToolKind::Custom);
        assert!(request.tools[0]
            .description
            .contains("The input must follow this lark grammar"));
        assert_eq!(request.tools[1].kind, DialectToolKind::ToolSearch);
        assert_eq!(request.tools[1].name, "tool_search");

        let rich = normalize_responses_request_rich(&json!({
            "input": [
                {"role": "user", "content": [
                    {"type": "input_text", "text": "look"},
                    {"type": "input_image", "image_url": {"url": "https://example.invalid/p.png"}}
                ]}
            ]
        }))
        .unwrap();
        assert_eq!(
            rich.rich_messages[0].content,
            DialectContent::Parts(vec![
                json!({"type": "text", "text": "look"}),
                json!({"type": "image", "source": "https://example.invalid/p.png"}),
            ])
        );

        let messages = normalize_responses_request(&json!({
            "input": [
                {"role": "user", "content": "go"},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "secret thought"}]},
                {"type": "custom_tool_call", "call_id": "c1", "name": "freeform", "input": "raw input"},
                {"type": "custom_tool_call_output", "call_id": "c1", "output": {"ok": true, "n": 2}}
            ]
        }))
        .unwrap();
        assert_eq!(messages.messages.len(), 3);
        assert_eq!(messages.messages[1].role, "assistant");
        assert_eq!(
            messages.messages[1].reasoning_content.as_deref(),
            Some("secret thought")
        );
        let call = &messages.messages[1].tool_calls.as_ref().unwrap()[0];
        assert_eq!(call.function.name.as_deref(), Some("freeform"));
        assert_eq!(call.function.arguments, json!({"input": "raw input"}));
        assert_eq!(messages.messages[2].role, "tool");
        assert_eq!(messages.messages[2].content, r#"{"n": 2, "ok": true}"#);

        // The same payload as content parts (not encrypted) is read too.
        let _ = encrypted;
    }

    #[test]
    fn responses_custom_and_tool_search_event_shapes() {
        let rich = normalize_responses_request_rich(&json!({
            "tools": [
                {"type": "namespace", "name": "ns", "tools": [
                    {"type": "custom", "name": "free"}
                ]},
                {"type": "tool_search", "execution": "client"}
            ],
            "input": "hi"
        }))
        .unwrap();
        let meta = ResponseMeta::new("resp_tools", "m", 10, 20);
        let result = DialectResult {
            tool_calls: vec![
                DialectToolCall::new("c1", "ns.free", json!({"input": "abc"})),
                DialectToolCall::new("c2", "tool_search", json!({"query": "x"})),
            ],
            finish_reason: "tool_calls".to_owned(),
            usage: DialectUsage::new(2, 3),
            ..DialectResult::default()
        };
        let events = responses_events_from_rich_result(&rich, &meta, &result).unwrap();
        let names: Vec<&str> = events.iter().map(|event| event.event.as_str()).collect();
        assert!(names.contains(&"response.custom_tool_call_input.delta"));
        assert!(names.contains(&"response.custom_tool_call_input.done"));
        assert_eq!(events.last().unwrap().event, "response.completed");
        let response = responses_collect(&events).unwrap();
        assert_eq!(response["output"][0]["type"], "custom_tool_call");
        assert_eq!(response["output"][0]["name"], "free");
        assert_eq!(response["output"][0]["namespace"], "ns");
        assert_eq!(response["output"][0]["input"], "abc");
        assert_eq!(response["output"][1]["type"], "tool_search_call");
        assert_eq!(response["output"][1]["execution"], "client");
        assert_eq!(response["output"][1]["arguments"], json!({"query": "x"}));
    }

    #[test]
    fn responses_structured_output_directive_validation_and_repair() {
        let rich = normalize_responses_request_rich(&json!({
            "instructions": "answer",
            "input": "hi",
            "text": {"format": {
                "type": "json_schema",
                "name": "answer",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                    "additionalProperties": false
                }
            }}
        }))
        .unwrap();
        let format = rich.structured_format.clone().unwrap();
        let system = match &rich.rich_messages[0].content {
            DialectContent::Text(text) => text.clone(),
            DialectContent::Parts(parts) => parts[0]["text"].as_str().unwrap().to_owned(),
        };
        assert!(system.starts_with("answer\n\nOUTPUT FORMAT REQUIREMENT:"));
        assert!(system.contains("\"properties\":{\"n\":{\"type\":\"integer\"}}"));

        assert_eq!(
            format.validate("```json\n{\"n\": 2}\n```", "stop").unwrap(),
            "{\"n\":2}"
        );
        let error = format.validate("{\"n\": \"x\"}", "stop").unwrap_err();
        assert_eq!(error.status, 502);
        assert_eq!(error.error_type, "server_error");
        assert_eq!(error.code.as_deref(), Some("structured_output_failed"));
        assert!(error.message.contains("at /n:"));
        let error = format.validate("{\"m\": 1}", "stop").unwrap_err();
        assert!(error.message.contains("'n' is a required property"));
        let error = format.validate("{\"n\": 1}", "length").unwrap_err();
        assert!(error.message.contains("structured output was incomplete"));
        let error = format.validate("{\"n\": 1, \"n\": 2}", "stop").unwrap_err();
        assert!(error.message.contains("duplicate JSON key: n"));

        let repaired = normalize_responses_request_rich(&json!({
            "input": "hi",
            "text": {"format": {"type": "json_object", "repair_latex_escapes": true}}
        }))
        .unwrap()
        .structured_format
        .unwrap();
        assert_eq!(
            repaired
                .validate(r#"{"path": "C:\alpha"}"#, "stop")
                .unwrap(),
            r#"{"path":"C:\\alpha"}"#
        );
        assert!(repaired.validate(r#"{"path": "C:\alpha"}"#, "stop").is_ok());
    }

    #[test]
    fn responses_structured_events_emit_canonical_json_and_fail_invalid() {
        let rich = normalize_responses_request_rich(&json!({
            "input": "hi",
            "text": {"format": {"type": "json_object"}}
        }))
        .unwrap();
        let meta = ResponseMeta::new("resp_json", "m", 1, 2);
        let result = DialectResult {
            content: "```json\n{\"b\": 2, \"a\": 1}\n```".to_owned(),
            finish_reason: "stop".to_owned(),
            usage: DialectUsage::new(1, 1),
            ..DialectResult::default()
        };
        let response = responses_response_from_rich_result(&rich, &meta, &result).unwrap();
        assert_eq!(
            response["output"][0]["content"][0]["text"],
            "{\"a\":1,\"b\":2}"
        );

        let invalid = DialectResult {
            content: "not json".to_owned(),
            finish_reason: "stop".to_owned(),
            ..DialectResult::default()
        };
        let error = responses_response_from_rich_result(&rich, &meta, &invalid).unwrap_err();
        assert_eq!(error.code.as_deref(), Some("structured_output_failed"));
        assert_eq!(error.status, 502);
        // A tool-call turn is not validated; the held text goes out as written.
        let with_tool = DialectResult {
            content: "not json".to_owned(),
            tool_calls: vec![DialectToolCall::new("c", "f", json!({}))],
            finish_reason: "tool_calls".to_owned(),
            ..DialectResult::default()
        };
        let events = responses_events_from_rich_result(&rich, &meta, &with_tool).unwrap();
        assert_eq!(events.last().unwrap().event, "response.completed");
    }

    #[test]
    fn responses_reasoning_encryption_round_trips_and_failed_stored_shape() {
        let payload = encrypted_reasoning_content("reason");
        assert!(payload.starts_with(crate::compat::ENCRYPTED_REASONING_PREFIX));
        let request = normalize_responses_request_rich(&json!({
            "include": ["reasoning.encrypted_content"],
            "input": "hi"
        }))
        .unwrap();
        assert!(request.include_encrypted_reasoning);
        let meta = ResponseMeta::new("resp_enc", "m", 1, 2);
        let result = DialectResult {
            reasoning_content: Some("reason".to_owned()),
            content: "answer".to_owned(),
            finish_reason: "stop".to_owned(),
            ..DialectResult::default()
        };
        let response = responses_response_from_rich_result(&request, &meta, &result).unwrap();
        assert_eq!(response["output"][0]["encrypted_content"], payload);

        let error = normalize_responses_request_rich(&json!({
            "input": [{"type": "reasoning", "encrypted_content": format!("{}!!!", crate::compat::ENCRYPTED_REASONING_PREFIX)}]
        }))
        .unwrap_err();
        assert_eq!(error.code.as_deref(), Some("invalid_encrypted_content"));

        let (status, body) = responses_stored_response_not_found();
        assert_eq!(status, 404);
        assert_eq!(body["error"]["code"], "not_found");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], Value::Null);
    }

    #[test]
    fn structured_helpers_extract_repair_and_validate_core_keywords() {
        assert_eq!(extract_json("pre {\"a\": 1} post"), "{\"a\": 1}");
        assert_eq!(
            extract_json("```\n{\"a\": {\"b\": 2}}\n```"),
            "{\"a\": {\"b\": 2}}"
        );
        assert_eq!(extract_json("x [1, 2] y {\"a\": 1}"), "{\"a\": 1}");
        assert_eq!(extract_json("[1, {\"a\": 2}] trailing"), "[1, {\"a\": 2}]");
        assert_eq!(
            repair_latex_escapes(r#"\alpha \n \\ \u0041"#),
            "\\\\alpha \\n \\\\ \\u0041"
        );
        let schema = json!({
            "type": "object",
            "properties": {
                "items": {"type": "array", "items": {"type": "string"}},
                "kind": {"enum": ["a", "b"]},
                "count": {"type": "integer", "minimum": 1}
            },
            "required": ["items"],
            "additionalProperties": false
        });
        let format = StructuredFormat {
            schema,
            repair_latex_escapes: false,
        };
        assert_eq!(
            format
                .validate(
                    "{\"items\": [\"x\"], \"kind\": \"a\", \"count\": 1}",
                    "stop"
                )
                .unwrap(),
            "{\"count\":1,\"items\":[\"x\"],\"kind\":\"a\"}"
        );
        let error = format.validate("{\"items\": [1]}", "stop").unwrap_err();
        assert!(error.message.contains("at /items/0:"));
        let error = format
            .validate("{\"items\": [], \"kind\": \"c\"}", "stop")
            .unwrap_err();
        assert!(error.message.contains("at /kind:"));
        let error = format
            .validate("{\"items\": [], \"extra\": true}", "stop")
            .unwrap_err();
        assert!(error.message.contains("Additional properties"));
    }

    #[test]
    fn anthropic_env_to_user_rich_moves_env_block() {
        let sys = "You are opencode.\nHere is some useful information about the environment you are running in:\n<env>\n  Working directory: C:/a\n</env>\nInstructions.";
        let messages = vec![
            DialectMessage::text("system", sys),
            DialectMessage::text("user", "hi"),
        ];
        let out = env_to_user_rich(messages);
        assert_eq!(out[0].content.text(), "You are opencode.\nInstructions.");
        assert!(out[1].content.text().contains("<env>"));
        assert!(out[1].content.text().ends_with("</env>\n\nhi"));
    }
}
