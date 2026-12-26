//! OpenAI Chat Completions translation helpers.
//!
//! This module ports the pure JSON-facing behavior of reference's
//! `terminal/serve/frontend.py` request conversion and
//! `terminal/serve/server_parts/openai_api.py` response collection, plus the
//! streaming and error envelopes written by `server.py`:
//!
//! * [`normalize_chat_request`] / [`parse_chat_completion_request`] turn an
//!   OpenAI request into a normalized request: text messages (including
//!   `developer` → `system`, late system → user, text content parts, refusals
//!   and normalized tool-call arguments), model, effective `max_tokens`,
//!   `temperature`, `stream`, and `stream_options.include_usage`.
//! * [`chat_completion`] and [`chat_completion_from_result`] build a
//!   `chat.completion` object from an internal result;
//!   [`collect_chat_completion`] folds streamed `chat.completion.chunk` values
//!   into the same shape, mirroring `openai_collect`.
//! * [`sse_data_frame`], [`sse_chunk_frame`], [`sse_chat_stream`] and
//!   [`SSE_DONE`] produce Server-Sent Events framing.
//! * [`error_envelope`], [`stream_error_envelope`], [`stream_error_frames`]
//!   and [`ApiError`] produce the OpenAI-style error bodies.
//!
//! Everything here is synchronous and pure: values in, values (or framed
//! strings) out. No network, filesystem, clock or engine access happens in
//! this module.
//!
//! Deliberate scope: this slice normalizes textual chat content. Image parts
//! and `tools` schema validation from reference's full frontend are not carried
//! here; unknown content parts are ignored exactly as reference's text path
//! ignores them. Tool-call arguments are parsed into JSON objects so a
//! downstream template layer can consume them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// `object` value on a non-streaming chat completion.
pub const CHAT_COMPLETION_OBJECT: &str = "chat.completion";
/// `object` value on a streaming chat completion chunk.
pub const CHAT_COMPLETION_CHUNK_OBJECT: &str = "chat.completion.chunk";
/// Content type for an SSE response.
pub const SSE_CONTENT_TYPE: &str = "text/event-stream";
/// Cache control header value used by reference's SSE responses.
pub const SSE_CACHE_CONTROL: &str = "no-cache";
/// Value of the `X-Accel-Buffering` header used by reference's SSE responses.
pub const SSE_ACCEL_BUFFERING: &str = "no";
/// An SSE comment emitted while the engine is still reading the prompt.
pub const SSE_KEEPALIVE: &str = ": keep-alive\n\n";
/// Final SSE frame of a successful stream.
pub const SSE_DONE: &str = "data: [DONE]\n\n";
/// OpenAI's limit on `stop` sequences.
pub const OPENAI_MAX_STOP: usize = 4;

/// A structured error that can be rendered as an HTTP status and an OpenAI
/// error body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub error_type: String,
    pub message: String,
    pub param: Option<String>,
    pub code: Option<String>,
}

impl ApiError {
    /// Build an error with an explicit HTTP status, OpenAI error type and
    /// message.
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

    /// A 404 `model_not_found` error matching reference's `check_model`.
    pub fn model_not_found(asked: &str, served: &str, aliases: &[String]) -> Self {
        let asked = asked.trim();
        let aliases_note = if aliases.is_empty() {
            String::new()
        } else {
            format!(" (aliases: {})", aliases.join(", "))
        };
        Self {
            status: 404,
            error_type: "invalid_request_error".to_owned(),
            message: format!(
                "The model '{asked}' is not loaded; currently serving '{served}'{aliases_note}"
            ),
            param: Some("model".to_owned()),
            code: Some("model_not_found".to_owned()),
        }
    }

    /// Attach an error `code`.
    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    /// Attach the offending `param`.
    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    /// The `error` object: `type`, `message`, and optional `param` / `code`.
    pub fn error_object(&self) -> Value {
        let mut error = Map::new();
        error.insert("type".to_owned(), Value::String(self.error_type.clone()));
        if let Some(param) = self.param.as_deref().filter(|s| !s.is_empty()) {
            error.insert("param".to_owned(), Value::String(param.to_owned()));
        }
        if let Some(code) = self.code.as_deref().filter(|s| !s.is_empty()) {
            error.insert("code".to_owned(), Value::String(code.to_owned()));
        }
        error.insert("message".to_owned(), Value::String(self.message.clone()));
        Value::Object(error)
    }

    /// The non-streaming response body: `{"error": {...}}`.
    pub fn envelope(&self) -> Value {
        json!({ "error": self.error_object() })
    }

    /// The error object used inside a stream: `type`, optional `code` and
    /// `message` (no `param`, as in reference's `_chat_failed`).
    pub fn stream_error_object(&self) -> Value {
        let code = self.code.as_deref().filter(|s| !s.is_empty());
        stream_error_envelope(&self.message, &self.error_type, code)
            .get("error")
            .cloned()
            .unwrap_or_else(|| json!({}))
    }

    /// A stream that fails after its headers were sent: an error data frame
    /// followed by `[DONE]`.
    pub fn stream_frames(&self) -> String {
        let code = self.code.as_deref().filter(|s| !s.is_empty());
        stream_error_frames(&self.message, &self.error_type, code)
    }
}

impl fmt::Display for ApiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for ApiError {}

/// Build an OpenAI error body with an explicit `type`; `param` and `code` are
/// omitted when absent or empty.
pub fn error_envelope(
    message: &str,
    error_type: &str,
    code: Option<&str>,
    param: Option<&str>,
) -> Value {
    let mut error = Map::new();
    error.insert("type".to_owned(), Value::String(error_type.to_owned()));
    if let Some(param) = param.filter(|s| !s.is_empty()) {
        error.insert("param".to_owned(), Value::String(param.to_owned()));
    }
    if let Some(code) = code.filter(|s| !s.is_empty()) {
        error.insert("code".to_owned(), Value::String(code.to_owned()));
    }
    error.insert("message".to_owned(), Value::String(message.to_owned()));
    json!({ "error": error })
}

/// The 400 body reference uses for an invalid request.
pub fn invalid_request_envelope(message: &str) -> Value {
    error_envelope(message, "invalid_request_error", None, None)
}

/// The 5xx body reference uses for a server-side failure.
pub fn server_error_envelope(message: &str) -> Value {
    error_envelope(message, "server_error", None, None)
}

/// The 404 body reference's `check_model` returns for a mismatched model id.
pub fn model_not_found_envelope(asked: &str, served: &str, aliases: &[String]) -> Value {
    ApiError::model_not_found(asked, served, aliases).envelope()
}

/// A stream error body: `type`, optional `code`, and `message`.
pub fn stream_error_envelope(message: &str, error_type: &str, code: Option<&str>) -> Value {
    let mut error = Map::new();
    error.insert("type".to_owned(), Value::String(error_type.to_owned()));
    if let Some(code) = code.filter(|s| !s.is_empty()) {
        error.insert("code".to_owned(), Value::String(code.to_owned()));
    }
    error.insert("message".to_owned(), Value::String(message.to_owned()));
    json!({ "error": error })
}

/// A stream error frame followed by `[DONE]`, exactly the pair reference writes
/// from `_chat_failed`.
pub fn stream_error_frames(message: &str, error_type: &str, code: Option<&str>) -> String {
    let mut out = sse_data_frame(&stream_error_envelope(message, error_type, code));
    out.push_str(SSE_DONE);
    out
}

/// Python truthiness for JSON values: `null`, `false`, zero, empty strings,
/// empty arrays and empty objects are false; everything else is true.
pub fn value_is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|v| v != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// A message after text/content normalization.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

/// An assistant tool call whose arguments are the JSON value a template
/// consumes (normally an object).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    pub function: ChatToolFunction,
}

/// The `function` member of a normalized tool call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatToolFunction {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub arguments: Value,
}

/// A normalized OpenAI chat-completion request.
///
/// `max_tokens` is the effective cap after `max_completion_tokens` precedence
/// and Python truthiness (as in reference's `limit_new or limit_old or 0`): a
/// positive cap or `-1` (no cap) is preserved, while absent/`0` becomes
/// `None`, which callers should treat as "no explicit cap" (0 / rest of
/// context).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub messages: Vec<ChatMessage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default)]
    pub stream: bool,
    /// `stream_options.include_usage` (only an object value is consulted).
    #[serde(default)]
    pub include_usage: bool,
    /// Request-level chat-template keyword arguments (for example
    /// `{"enable_thinking": true}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Value>,
    /// Optional top-level `reasoning_effort` value passed to template rendering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<Value>,
    /// Optional `reasoning` object (for example `{"effort": "high"}`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Value>,
    /// Raw OpenAI `tools` array; rendered into the model prompt by the local
    /// serve frontend and validated by the tool pipeline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
}

/// Parse and normalize a chat-completion request body from JSON text.
///
/// An empty body is treated as `{}`, mirroring `self._body() or b"{}"` in
/// reference's HTTP layer.
pub fn parse_chat_completion_request(input: &str) -> Result<ChatCompletionRequest, ApiError> {
    let value = if input.trim().is_empty() {
        Value::Object(Map::new())
    } else {
        serde_json::from_str::<Value>(input)
            .map_err(|e| ApiError::invalid_request(format!("invalid JSON: {e}")))?
    };
    normalize_chat_request(&value)
}

/// Normalize a JSON request body into a [`ChatCompletionRequest`].
///
/// Validation follows reference's request conversion: the body must be an
/// object, `messages` may be a JSON string containing the message array,
/// must be an array of objects, and `messages` must be non-empty for a chat
/// completion. Content is reduced to text; `refusal` parts become text.
pub fn normalize_chat_request(body: &Value) -> Result<ChatCompletionRequest, ApiError> {
    let object = body
        .as_object()
        .ok_or_else(|| ApiError::invalid_request("send a JSON object"))?;

    let messages = normalize_messages(object.get("messages"))?;
    require_messages(&messages)?;

    let model = object
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let limit_new = token_limit(object.get("max_completion_tokens"), "max_completion_tokens")?;
    let limit_old = token_limit(object.get("max_tokens"), "max_tokens")?;
    let max_tokens = limit_new
        .filter(|value| *value != 0)
        .or_else(|| limit_old.filter(|value| *value != 0));

    let temperature = normalize_temperature(object.get("temperature"))?;
    let stream = object.get("stream").map(value_is_truthy).unwrap_or(false);
    let include_usage = match object.get("stream_options") {
        Some(Value::Object(options)) => options
            .get("include_usage")
            .map(value_is_truthy)
            .unwrap_or(false),
        _ => false,
    };
    let chat_template_kwargs = object.get("chat_template_kwargs").cloned();
    let reasoning_effort = object.get("reasoning_effort").cloned();
    let reasoning = object.get("reasoning").cloned();

    Ok(ChatCompletionRequest {
        messages,
        model,
        max_tokens,
        temperature,
        stream,
        include_usage,
        chat_template_kwargs,
        reasoning_effort,
        reasoning,
        tools: object
            .get("tools")
            .filter(|value| !value.is_null())
            .cloned(),
    })
}

/// Require a non-empty conversation, as reference's `require_messages` does.
pub fn require_messages(messages: &[ChatMessage]) -> Result<(), ApiError> {
    if messages.is_empty() {
        Err(ApiError::invalid_request(
            "messages must be a non-empty list: send at least one message",
        ))
    } else {
        Ok(())
    }
}

/// Normalize the `messages` array without enforcing non-emptiness.
///
/// Consecutive tool results are reordered by call id when the run is
/// complete and unambiguous, and a `system` message after the first message
/// becomes a `user` message, matching reference's chat-template conversion.
pub fn normalize_messages(value: Option<&Value>) -> Result<Vec<ChatMessage>, ApiError> {
    let raw = object_list(value, "messages")?;
    let mut messages = Vec::with_capacity(raw.len());

    for (index, raw_message) in raw.iter().enumerate() {
        let role = match raw_message.get("role") {
            Some(Value::String(role)) if role == "developer" => "system".to_owned(),
            Some(Value::String(role)) => role.clone(),
            _ => {
                return Err(ApiError::invalid_request(format!(
                    "messages[{index}].role must be a string"
                )))
            }
        };

        let content = normalize_content(
            raw_message.get("content"),
            &format!("messages[{index}].content"),
        )?;

        let tool_call_id = if role == "tool" {
            raw_message
                .get("tool_call_id")
                .and_then(Value::as_str)
                .map(str::to_owned)
        } else {
            None
        };

        let reasoning_content = match raw_message.get("reasoning_content") {
            None | Some(Value::Null) => None,
            Some(value) if !value_is_truthy(value) => None,
            Some(Value::String(value)) => Some(value.clone()),
            Some(_) => {
                return Err(ApiError::invalid_request(format!(
                    "messages[{index}].reasoning_content must be a string"
                )))
            }
        };

        let tool_calls = normalize_tool_calls(raw_message.get("tool_calls"))?;

        messages.push(ChatMessage {
            role,
            content,
            tool_call_id,
            reasoning_content,
            tool_calls,
        });
    }

    order_tool_results(&mut messages);

    for (index, message) in messages.iter_mut().enumerate() {
        if index > 0 && message.role == "system" {
            message.role = "user".to_owned();
        }
    }

    Ok(messages)
}

fn order_tool_results(messages: &mut [ChatMessage]) {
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
            if let Some(calls) = &messages[index - 1].tool_calls {
                let call_ids: Option<Vec<String>> = calls
                    .iter()
                    .map(|call| call.id.clone().filter(|id| !id.is_empty()))
                    .collect();
                let result_ids: Option<Vec<String>> = messages[index..end]
                    .iter()
                    .map(|message| message.tool_call_id.clone().filter(|id| !id.is_empty()))
                    .collect();

                if let (Some(call_ids), Some(result_ids)) = (call_ids, result_ids) {
                    let unique_calls: HashSet<&str> = call_ids.iter().map(String::as_str).collect();
                    let unique_results: HashSet<&str> =
                        result_ids.iter().map(String::as_str).collect();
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
        }
        index = end;
    }
}

fn object_list(value: Option<&Value>, name: &str) -> Result<Vec<Map<String, Value>>, ApiError> {
    let decoded;
    let source = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(text)) => {
            decoded = serde_json::from_str::<Value>(text).map_err(|_| {
                ApiError::invalid_request(format!(
                    "{name} must be a list of objects (a string was sent that is not JSON)"
                ))
            })?;
            &decoded
        }
        Some(value) => value,
    };

    let items = source
        .as_array()
        .ok_or_else(|| ApiError::invalid_request(format!("{name} must be a list of objects")))?;
    items
        .iter()
        .map(|item| {
            item.as_object().cloned().ok_or_else(|| {
                ApiError::invalid_request(format!("{name} must be a list of objects"))
            })
        })
        .collect()
}

fn normalize_content(value: Option<&Value>, path: &str) -> Result<String, ApiError> {
    match value {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for (index, part) in parts.iter().enumerate() {
                let Some(part) = part.as_object() else {
                    continue;
                };
                match part.get("type") {
                    Some(Value::String(kind)) if kind == "refusal" => {
                        let refusal = match part.get("refusal") {
                            None | Some(Value::Null) => "",
                            Some(value) if !value_is_truthy(value) => "",
                            Some(Value::String(text)) => text.as_str(),
                            Some(_) => {
                                return Err(ApiError::invalid_request(format!(
                                    "{path}[{index}].refusal must be a string"
                                )))
                            }
                        };
                        out.push_str(refusal);
                    }
                    Some(Value::String(kind)) if kind == "text" || kind == "input_text" => {
                        push_text_part(part, &mut out, path, index)?;
                    }
                    None | Some(Value::Null) => {
                        push_text_part(part, &mut out, path, index)?;
                    }
                    Some(_) => {
                        // Unsupported content parts (including images on the
                        // text-only path) are ignored, as reference does.
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err(ApiError::invalid_request(format!(
            "{path} must be a string or an array of content parts"
        ))),
    }
}

fn push_text_part(
    part: &Map<String, Value>,
    out: &mut String,
    path: &str,
    index: usize,
) -> Result<(), ApiError> {
    let Some(text) = part.get("text") else {
        return Ok(());
    };
    let text = text.as_str().ok_or_else(|| {
        ApiError::invalid_request(format!("{path}[{index}].text must be a string"))
    })?;
    out.push_str(text);
    Ok(())
}

fn normalize_tool_calls(value: Option<&Value>) -> Result<Option<Vec<ChatToolCall>>, ApiError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if !value_is_truthy(value) {
        return Ok(None);
    }

    let raw_calls = object_list(Some(value), "tool_calls")?;
    let mut calls = Vec::with_capacity(raw_calls.len());

    for raw_call in &raw_calls {
        let function = match raw_call.get("function") {
            Some(Value::Object(function)) => function,
            Some(_) => {
                return Err(ApiError::invalid_request(
                    "tool_calls must be a list of objects (each with a \"function\" object)",
                ))
            }
            None => raw_call,
        };

        let name = match function.get("name") {
            None | Some(Value::Null) => None,
            Some(Value::String(name)) => Some(name.clone()),
            Some(_) => {
                return Err(ApiError::invalid_request(
                    "tool_calls[].function.name must be a string",
                ))
            }
        };

        calls.push(ChatToolCall {
            id: raw_call
                .get("id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            kind: raw_call
                .get("type")
                .and_then(Value::as_str)
                .map(str::to_owned),
            function: ChatToolFunction {
                name,
                arguments: normalize_tool_arguments(function.get("arguments")),
            },
        });
    }

    Ok(Some(calls))
}

fn normalize_tool_arguments(raw: Option<&Value>) -> Value {
    match raw {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(text)) if text.trim().is_empty() => json!({}),
        Some(Value::Object(map)) => Value::Object(map.clone()),
        Some(Value::String(text)) => match serde_json::from_str::<Value>(text) {
            Ok(value @ Value::Object(_)) => value,
            _ => json!({ "arguments": text }),
        },
        Some(other) => json!({ "arguments": python_json_dumps(other) }),
    }
}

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

/// Parse `max_tokens` / `max_completion_tokens` like reference's `token_limit`.
///
/// Accepted: a whole integer, a whole float (`4096.0`), or a string of
/// digits with an optional sign. Values below `-1`, fractions, booleans and
/// other JSON types are 400 errors. `null` or absent is `None`.
pub fn token_limit(value: Option<&Value>, name: &str) -> Result<Option<i64>, ApiError> {
    let value = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(value) => value,
    };

    let number = match value {
        Value::String(text) => parse_integer_string(text).ok_or_else(|| limit_error(name))?,
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                value
            } else if let Some(value) = number.as_u64() {
                value.min(i64::MAX as u64) as i64
            } else {
                let value = number.as_f64().ok_or_else(|| limit_error(name))?;
                if !value.is_finite() || value.fract() != 0.0 || value < -1.0 {
                    return Err(limit_error(name));
                }
                if value >= i64::MAX as f64 {
                    i64::MAX
                } else {
                    value as i64
                }
            }
        }
        _ => return Err(limit_error(name)),
    };

    if number < -1 {
        return Err(limit_error(name));
    }
    Ok(Some(number))
}

fn limit_error(name: &str) -> ApiError {
    ApiError::invalid_request(format!(
        "{name} must be a whole number, 1 or more, or -1 or 0 for no cap"
    ))
}

fn parse_integer_string(text: &str) -> Option<i64> {
    let bytes = text.as_bytes();
    let (negative, digits) = match bytes.first() {
        Some(b'+') => (false, &bytes[1..]),
        Some(b'-') => (true, &bytes[1..]),
        Some(_) => (false, bytes),
        None => return None,
    };
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }

    let mut value: i128 = 0;
    for digit in digits {
        value = value
            .saturating_mul(10)
            .saturating_add(i128::from(digit - b'0'));
    }
    let value = if negative { -value } else { value };
    Some(value.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

/// Parse `temperature` with reference's `check_request_sampling` rules: numbers
/// and numeric strings are accepted (booleans are not), and the value must
/// be finite. Range is left to the engine (`temperature <= 0` means greedy).
pub fn normalize_temperature(value: Option<&Value>) -> Result<Option<f64>, ApiError> {
    let Some(value) = value else {
        return Ok(None);
    };
    match value {
        Value::Null => Ok(None),
        Value::String(text) if !text.trim().is_empty() => {
            let value: f64 = text
                .trim()
                .parse()
                .map_err(|_| ApiError::invalid_request("temperature: a number"))?;
            if !value.is_finite() {
                return Err(ApiError::invalid_request("temperature: a number"));
            }
            Ok(Some(value))
        }
        Value::Number(number) => {
            let value = number
                .as_f64()
                .ok_or_else(|| ApiError::invalid_request("temperature: a number"))?;
            if !value.is_finite() {
                return Err(ApiError::invalid_request("temperature: a finite number"));
            }
            Ok(Some(value))
        }
        _ => Err(ApiError::invalid_request("temperature: a number")),
    }
}

/// Pick the response model name using reference's `model_for` rule: a requested
/// alias is echoed back; anything else answers with the served model.
pub fn resolve_model(requested: Option<&str>, served: &str, aliases: &[String]) -> String {
    if let Some(requested) = requested {
        if aliases.iter().any(|alias| alias == requested) {
            return requested.to_owned();
        }
    }
    served.to_owned()
}

/// Token accounting for a chat completion.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

/// `usage.prompt_tokens_details`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptTokensDetails {
    pub cached_tokens: u64,
}

/// `usage.completion_tokens_details`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompletionTokensDetails {
    pub reasoning_tokens: u64,
}

impl Usage {
    /// Basic token counts with `total_tokens` summed.
    pub fn new(prompt_tokens: u64, completion_tokens: u64) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            prompt_tokens_details: None,
            completion_tokens_details: None,
        }
    }

    /// Token counts with reference's cached/reasoning detail fields populated.
    pub fn with_details(
        prompt_tokens: u64,
        completion_tokens: u64,
        cached_tokens: u64,
        reasoning_tokens: u64,
    ) -> Self {
        Self {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens.saturating_add(completion_tokens),
            prompt_tokens_details: Some(PromptTokensDetails { cached_tokens }),
            completion_tokens_details: Some(CompletionTokensDetails { reasoning_tokens }),
        }
    }

    /// Serialize as a JSON object.
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Internal non-streaming result from which the OpenAI response is built.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatResult {
    pub id: String,
    pub created: u64,
    pub model: String,
    /// Answer text; `None` is never stored here: empty text becomes `""`
    /// unless there are tool calls, in which case the response builder uses
    /// JSON `null`.
    pub content: String,
    pub reasoning_content: Option<String>,
    /// Whole tool calls in OpenAI shape (`id`, `type`, `function`).
    pub tool_calls: Vec<Value>,
    pub finish_reason: String,
    pub usage: Usage,
}

/// Build a `chat.completion` object from explicit parts.
///
/// The `object` field is always [`CHAT_COMPLETION_OBJECT`].
pub fn chat_completion(
    id: impl Into<String>,
    created: u64,
    model: impl Into<String>,
    choices: Vec<Value>,
    usage: Usage,
) -> Value {
    json!({
        "id": id.into(),
        "object": CHAT_COMPLETION_OBJECT,
        "created": created,
        "model": model.into(),
        "choices": choices,
        "usage": usage,
    })
}

/// Build a `chat.completion` object from an internal [`ChatResult`].
///
/// As in reference's `openai_collect`: content is `null` only when there are
/// tool calls and no text; reasoning whose trimmed text equals the trimmed
/// answer is omitted (the text is the answer, not reasoning).
pub fn chat_completion_from_result(result: &ChatResult) -> Value {
    let message = assistant_message(
        &result.content,
        result.reasoning_content.as_deref(),
        &result.tool_calls,
        None,
    );
    let choice = json!({
        "index": 0,
        "message": Value::Object(message),
        "finish_reason": result.finish_reason,
    });
    chat_completion(
        result.id.clone(),
        result.created,
        result.model.clone(),
        vec![choice],
        result.usage.clone(),
    )
}

fn kept_reasoning<'a>(reasoning: Option<&'a str>, content: &str) -> Option<&'a str> {
    let reasoning = reasoning?;
    if reasoning.is_empty() {
        return None;
    }
    let trimmed = reasoning.trim();
    if !trimmed.is_empty() && trimmed == content.trim() {
        None
    } else {
        Some(reasoning)
    }
}

fn assistant_message(
    content: &str,
    reasoning: Option<&str>,
    tool_calls: &[Value],
    mcp: Option<Vec<Value>>,
) -> Map<String, Value> {
    let mut message = Map::new();
    message.insert("role".to_owned(), Value::String("assistant".to_owned()));
    let content_value = if content.is_empty() && !tool_calls.is_empty() {
        Value::Null
    } else {
        Value::String(content.to_owned())
    };
    if let Some(reasoning) = kept_reasoning(reasoning, content) {
        message.insert(
            "reasoning_content".to_owned(),
            Value::String(reasoning.to_owned()),
        );
    }
    message.insert("content".to_owned(), content_value);
    if !tool_calls.is_empty() {
        message.insert("tool_calls".to_owned(), Value::Array(tool_calls.to_vec()));
    }
    if let Some(mcp) = mcp.filter(|items| !items.is_empty()) {
        message.insert(crate::compat::MCP_KEY.to_owned(), Value::Array(mcp));
    }
    message
}

/// Build a `chat.completion.chunk` from a delta and optional finish reason.
pub fn chat_completion_chunk(
    id: impl Into<String>,
    created: u64,
    model: impl Into<String>,
    delta: Value,
    finish_reason: Option<&str>,
) -> Value {
    let finish_reason = finish_reason
        .map(|reason| Value::String(reason.to_owned()))
        .unwrap_or(Value::Null);
    json!({
        "id": id.into(),
        "object": CHAT_COMPLETION_CHUNK_OBJECT,
        "created": created,
        "model": model.into(),
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    })
}

/// The role-only opening chunk (`{"role":"assistant","content":""}`).
pub fn assistant_role_chunk(
    id: impl Into<String>,
    created: u64,
    model: impl Into<String>,
) -> Value {
    chat_completion_chunk(
        id,
        created,
        model,
        json!({ "role": "assistant", "content": "" }),
        None,
    )
}

/// A usage-only final chunk (`choices: []`) used when
/// `stream_options.include_usage` is true.
pub fn chat_completion_usage_chunk(
    id: impl Into<String>,
    created: u64,
    model: impl Into<String>,
    usage: Usage,
) -> Value {
    json!({
        "id": id.into(),
        "object": CHAT_COMPLETION_CHUNK_OBJECT,
        "created": created,
        "model": model.into(),
        "choices": [],
        "usage": usage,
    })
}

fn malformed_chunk(detail: impl AsRef<str>) -> ApiError {
    ApiError::server_error(format!(
        "malformed chat completion chunk: {}",
        detail.as_ref()
    ))
}

fn first_choice(chunk: &Map<String, Value>) -> Result<&Map<String, Value>, ApiError> {
    let choices = chunk
        .get("choices")
        .and_then(Value::as_array)
        .ok_or_else(|| malformed_chunk("choices is not an array"))?;
    choices
        .first()
        .and_then(Value::as_object)
        .ok_or_else(|| malformed_chunk("choices[0] is missing"))
}

fn delta_text(delta: &Map<String, Value>, key: &str) -> Result<String, ApiError> {
    match delta.get(key) {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(value) if !value_is_truthy(value) => Ok(String::new()),
        Some(_) => Err(malformed_chunk(format!("delta.{key} is not a string"))),
    }
}

/// Fold an iterable of optional streamed chunks into a `chat.completion`.
///
/// `None` entries are heartbeats and are skipped, as in reference's
/// `openai_collect`. Content and reasoning are concatenated; tool calls are
/// merged by `index`; tool calls whose arguments are not valid JSON are
/// dropped unless the finish reason is `tool_calls`; logprobs, timings and
/// reference's extra markers are carried into the result.
pub fn collect_chat_completion_stream<'a, I>(chunks: I) -> Result<Value, ApiError>
where
    I: IntoIterator<Item = Option<&'a Value>>,
{
    let mut content_parts: Vec<String> = Vec::new();
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut by_index: BTreeMap<usize, Map<String, Value>> = BTreeMap::new();
    let mut last: Option<&Map<String, Value>> = None;
    let mut mcp: Vec<Value> = Vec::new();
    let mut logprobs: BTreeMap<String, Vec<Value>> = BTreeMap::new();

    for chunk in chunks {
        let Some(chunk) = chunk else {
            continue;
        };
        let chunk = chunk
            .as_object()
            .ok_or_else(|| malformed_chunk("chunk is not an object"))?;

        if let Some(value) = chunk
            .get(crate::compat::MCP_KEY)
            .filter(|v| value_is_truthy(v))
        {
            mcp.push(value.clone());
        }

        let choice = first_choice(chunk)?;

        if let Some(entries) = choice.get("logprobs").filter(|v| value_is_truthy(v)) {
            let entries = entries
                .as_object()
                .ok_or_else(|| malformed_chunk("logprobs is not an object"))?;
            for (key, value) in entries {
                let values = value
                    .as_array()
                    .ok_or_else(|| malformed_chunk("logprobs entries are not an array"))?;
                logprobs
                    .entry(key.clone())
                    .or_default()
                    .extend(values.iter().cloned());
            }
        }

        let delta = choice
            .get("delta")
            .ok_or_else(|| malformed_chunk("choice has no delta"))?
            .as_object()
            .ok_or_else(|| malformed_chunk("delta is not an object"))?;

        content_parts.push(delta_text(delta, "content")?);
        reasoning_parts.push(delta_text(delta, "reasoning_content")?);

        if let Some(calls) = delta.get("tool_calls").filter(|v| value_is_truthy(v)) {
            let calls = calls
                .as_array()
                .ok_or_else(|| malformed_chunk("tool_calls is not an array"))?;
            for call in calls {
                let call = call
                    .as_object()
                    .ok_or_else(|| malformed_chunk("tool_call is not an object"))?;
                let index = match call.get("index") {
                    None => by_index.len(),
                    Some(Value::Number(number)) => number
                        .as_u64()
                        .map(|index| index as usize)
                        .ok_or_else(|| malformed_chunk("tool_call.index is not an integer"))?,
                    Some(_) => return Err(malformed_chunk("tool_call.index is not an integer")),
                };

                let current = by_index.entry(index).or_insert_with(|| {
                    let mut function = Map::new();
                    function.insert("name".to_owned(), Value::String(String::new()));
                    function.insert("arguments".to_owned(), Value::String(String::new()));
                    let mut call = Map::new();
                    call.insert("id".to_owned(), Value::Null);
                    call.insert("type".to_owned(), Value::String("function".to_owned()));
                    call.insert("function".to_owned(), Value::Object(function));
                    call
                });

                if let Some(id) = call.get("id").filter(|v| value_is_truthy(v)) {
                    current.insert("id".to_owned(), id.clone());
                }

                let function = match call.get("function") {
                    Some(Value::Object(function)) => Some(function),
                    Some(value) if value_is_truthy(value) => {
                        return Err(malformed_chunk("tool_call.function is not an object"))
                    }
                    _ => None,
                };

                if let Some(function) = function {
                    for key in ["name", "arguments"] {
                        let Some(piece) = function.get(key).filter(|v| value_is_truthy(v)) else {
                            continue;
                        };
                        let piece = piece.as_str().ok_or_else(|| {
                            malformed_chunk("tool_call function field is not a string")
                        })?;
                        let target = current
                            .get_mut("function")
                            .and_then(Value::as_object_mut)
                            .ok_or_else(|| malformed_chunk("stored tool_call has no function"))?;
                        let mut combined = target
                            .get(key)
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        combined.push_str(piece);
                        target.insert(key.to_owned(), Value::String(combined));
                    }
                }
            }
        }

        last = Some(chunk);
    }

    let last = last.ok_or_else(|| malformed_chunk("chat stream has no chunks"))?;
    let last_choice = first_choice(last)?;
    let finish_reason = last_choice
        .get("finish_reason")
        .cloned()
        .ok_or_else(|| malformed_chunk("choice has no finish_reason"))?;

    let mut calls: Vec<Value> = by_index.into_values().map(Value::Object).collect();
    if finish_reason != Value::String("tool_calls".to_owned()) {
        calls.retain(|call| {
            call.get("function")
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
                .map(|arguments| serde_json::from_str::<Value>(arguments).is_ok())
                .unwrap_or(false)
        });
    }

    let content = content_parts.concat();
    let reasoning = reasoning_parts.concat();
    let message = assistant_message(
        &content,
        Some(&reasoning),
        &calls,
        if mcp.is_empty() { None } else { Some(mcp) },
    );

    let mut choice = Map::new();
    choice.insert("index".to_owned(), json!(0));
    choice.insert("message".to_owned(), Value::Object(message));
    choice.insert("finish_reason".to_owned(), finish_reason);

    if !logprobs.is_empty() {
        let mut value = Map::new();
        value.insert(
            "content".to_owned(),
            Value::Array(logprobs.get("content").cloned().unwrap_or_default()),
        );
        value.insert("refusal".to_owned(), Value::Null);
        if let Some(reasoning) = logprobs
            .get("reasoning_content")
            .filter(|entries| !entries.is_empty())
        {
            value.insert(
                "reasoning_content".to_owned(),
                Value::Array(reasoning.clone()),
            );
        }
        choice.insert("logprobs".to_owned(), Value::Object(value));
    }

    let mut out = Map::new();
    out.insert(
        "id".to_owned(),
        last.get("id")
            .cloned()
            .ok_or_else(|| malformed_chunk("final chunk has no id"))?,
    );
    out.insert(
        "object".to_owned(),
        Value::String(CHAT_COMPLETION_OBJECT.to_owned()),
    );
    out.insert(
        "created".to_owned(),
        last.get("created")
            .cloned()
            .ok_or_else(|| malformed_chunk("final chunk has no created"))?,
    );
    out.insert(
        "model".to_owned(),
        last.get("model")
            .cloned()
            .ok_or_else(|| malformed_chunk("final chunk has no model"))?,
    );
    out.insert(
        "choices".to_owned(),
        Value::Array(vec![Value::Object(choice)]),
    );
    out.insert(
        "usage".to_owned(),
        last.get("usage")
            .cloned()
            .ok_or_else(|| malformed_chunk("final chunk has no usage"))?,
    );

    if let Some(value) = last.get("timings").filter(|v| value_is_truthy(v)) {
        out.insert("timings".to_owned(), value.clone());
    }
    if let Some(value) = last.get(crate::compat::REJECTED_TOOL_CALLS_KEY) {
        if value_is_truthy(value) {
            out.insert(
                crate::compat::REJECTED_TOOL_CALLS_KEY.to_owned(),
                value.clone(),
            );
        }
    }
    if let Some(value) = last.get(crate::compat::UNREAD_TOOL_MARKUP_KEY) {
        if value_is_truthy(value) {
            out.insert(
                crate::compat::UNREAD_TOOL_MARKUP_KEY.to_owned(),
                value.clone(),
            );
        }
    }

    Ok(Value::Object(out))
}

/// Fold a slice of streamed chunks into a `chat.completion`.
pub fn collect_chat_completion(chunks: &[Value]) -> Result<Value, ApiError> {
    collect_chat_completion_stream(chunks.iter().map(Some))
}

/// Frame one JSON payload as an SSE `data:` event.
pub fn sse_data_frame(payload: &Value) -> String {
    let json = serde_json::to_string(payload).unwrap_or_else(|_| "null".to_owned());
    format!("data: {json}\n\n")
}

/// The SSE keep-alive comment.
pub fn sse_keepalive_frame() -> &'static str {
    SSE_KEEPALIVE
}

/// The final `data: [DONE]\n\n` frame.
pub fn sse_done_frame() -> &'static str {
    SSE_DONE
}

/// Split a chunk that carries a non-null `usage` into the reference stream
/// shape: the head without `usage`, and a final usage-only chunk with
/// `choices: []` and the same `id` / `object` / `created` / `model`.
///
/// Returns `Ok(None)` when the chunk has no non-null `usage`.
pub fn split_usage_chunk(chunk: &Value) -> Result<Option<(Value, Value)>, ApiError> {
    let chunk = chunk
        .as_object()
        .ok_or_else(|| malformed_chunk("SSE chunk is not an object"))?;
    let Some(usage) = chunk.get("usage").filter(|value| !value.is_null()) else {
        return Ok(None);
    };

    let mut head = chunk.clone();
    head.remove("usage");

    let mut tail = Map::new();
    for key in ["id", "object", "created", "model"] {
        let value = chunk
            .get(key)
            .cloned()
            .ok_or_else(|| malformed_chunk(format!("SSE chunk has no {key}")))?;
        tail.insert(key.to_owned(), value);
    }
    tail.insert("choices".to_owned(), Value::Array(Vec::new()));
    tail.insert("usage".to_owned(), usage.clone());

    Ok(Some((Value::Object(head), Value::Object(tail))))
}

/// Frame one optional chunk (`None` is a keep-alive comment).
///
/// When `include_usage` is true and the chunk has a non-null `usage`, the
/// chunk is split into a head frame and a final usage frame, as in reference's
/// `_openai` streaming loop. No `[DONE]` is appended here.
pub fn sse_chunk_frame(chunk: Option<&Value>, include_usage: bool) -> Result<String, ApiError> {
    let Some(chunk) = chunk else {
        return Ok(SSE_KEEPALIVE.to_owned());
    };
    if include_usage {
        if let Some((head, tail)) = split_usage_chunk(chunk)? {
            let mut out = sse_data_frame(&head);
            out.push_str(&sse_data_frame(&tail));
            return Ok(out);
        }
    }
    Ok(sse_data_frame(chunk))
}

/// Build a complete successful SSE stream: each optional chunk (heartbeats
/// become comments) followed by `data: [DONE]\n\n`.
pub fn sse_chat_stream<'a, I>(chunks: I, include_usage: bool) -> Result<String, ApiError>
where
    I: IntoIterator<Item = Option<&'a Value>>,
{
    let mut out = String::new();
    for chunk in chunks {
        out.push_str(&sse_chunk_frame(chunk, include_usage)?);
    }
    out.push_str(SSE_DONE);
    Ok(out)
}

/// [`sse_chat_stream`] for a slice of chunks.
pub fn sse_chat_stream_slice(chunks: &[Value], include_usage: bool) -> Result<String, ApiError> {
    sse_chat_stream(chunks.iter().map(Some), include_usage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn user(content: &str) -> Value {
        json!({ "role": "user", "content": content })
    }

    fn request(messages: Vec<Value>) -> Value {
        json!({ "messages": messages })
    }

    fn chunk(id: &str, delta: Value, finish_reason: Option<&str>) -> Value {
        json!({
            "id": id,
            "object": CHAT_COMPLETION_CHUNK_OBJECT,
            "created": 1_700_000_000_u64,
            "model": "qwen-test",
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "total_tokens": 12,
            },
        })
    }

    #[test]
    fn error_envelopes_match_bitinf_shapes() {
        assert_eq!(
            invalid_request_envelope("bad input"),
            json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "bad input",
                }
            })
        );
        assert_eq!(
            server_error_envelope("boom"),
            json!({
                "error": {
                    "type": "server_error",
                    "message": "boom",
                }
            })
        );
        assert_eq!(
            error_envelope(
                "draining",
                "server_error",
                Some("server_draining"),
                Some("model")
            ),
            json!({
                "error": {
                    "type": "server_error",
                    "message": "draining",
                    "param": "model",
                    "code": "server_draining",
                }
            })
        );
    }

    #[test]
    fn model_not_found_envelope_matches_reference() {
        let aliases = vec!["alias".to_owned(), "other".to_owned()];
        let body = model_not_found_envelope(" bad-model ", "qwen-test", &aliases);
        assert_eq!(
            body,
            json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "The model 'bad-model' is not loaded; currently serving 'qwen-test' (aliases: alias, other)",
                    "param": "model",
                    "code": "model_not_found",
                }
            })
        );

        let error = ApiError::model_not_found("bad-model", "qwen-test", &[]);
        assert_eq!(error.status, 404);
        assert_eq!(error.error_type, "invalid_request_error");
        assert_eq!(error.code.as_deref(), Some("model_not_found"));
        assert_eq!(error.param.as_deref(), Some("model"));
        assert_eq!(error.to_string(), error.message);
    }

    #[test]
    fn api_error_status_and_envelope_helpers() {
        let error = ApiError::invalid_request(
            "messages must be a non-empty list: send at least one message",
        );
        assert_eq!(error.status, 400);
        assert_eq!(error.error_type, "invalid_request_error");
        assert_eq!(
            error.envelope(),
            invalid_request_envelope(
                "messages must be a non-empty list: send at least one message"
            )
        );

        let error = ApiError::server_error("engine died")
            .with_code("engine_died")
            .with_param("engine");
        assert_eq!(error.status, 500);
        assert_eq!(
            error.envelope(),
            json!({
                "error": {
                    "type": "server_error",
                    "code": "engine_died",
                    "param": "engine",
                    "message": "engine died",
                }
            })
        );
    }

    #[test]
    fn stream_error_envelopes_and_frames_match_reference() {
        assert_eq!(
            stream_error_envelope("boom", "server_error", Some("queue_wait_timeout")),
            json!({
                "error": {
                    "type": "server_error",
                    "code": "queue_wait_timeout",
                    "message": "boom",
                }
            })
        );

        let frames = stream_error_frames("boom", "server_error", None);
        assert!(frames.ends_with(SSE_DONE));
        let first = frames.strip_suffix(SSE_DONE).unwrap();
        let payload: Value =
            serde_json::from_str(first.strip_prefix("data: ").unwrap().trim_end()).unwrap();
        assert_eq!(
            payload,
            json!({
                "error": {
                    "type": "server_error",
                    "message": "boom",
                }
            })
        );
        assert!(!payload["error"].as_object().unwrap().contains_key("code"));

        let error = ApiError::new(500, "server_error", "stream failed")
            .with_code("queue_wait_timeout")
            .with_param("ignored_in_stream");
        assert_eq!(
            error.stream_error_object(),
            json!({
                "type": "server_error",
                "code": "queue_wait_timeout",
                "message": "stream failed",
            })
        );
        assert!(error.stream_frames().ends_with(SSE_DONE));
        assert!(!error.stream_frames().contains("ignored_in_stream"));
    }

    #[test]
    fn normalize_chat_request_full_fixture() {
        let body = json!({
            "model": "  qwen-test  ",
            "messages": [
                {"role": "developer", "content": "lead"},
                {"role": "user", "content": [
                    {"type": "text", "text": "hel"},
                    {"type": "input_text", "text": "lo"},
                    {"type": "image_url", "image_url": {"url": "x"}},
                    {"type": "unknown"},
                    "ignored non-object"
                ]},
                {"role": "system", "content": "late"},
                {"role": "assistant", "content": null, "reasoning_content": "plan"},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"}
            ],
            "max_tokens": 100,
            "max_completion_tokens": "50",
            "temperature": "0.25",
            "stream": 1,
            "stream_options": {"include_usage": true}
        });

        let request = normalize_chat_request(&body).unwrap();
        assert_eq!(request.model.as_deref(), Some("qwen-test"));
        assert_eq!(request.max_tokens, Some(50));
        assert_eq!(request.temperature, Some(0.25));
        assert!(request.stream);
        assert!(request.include_usage);
        assert_eq!(
            request.messages,
            vec![
                ChatMessage {
                    role: "system".to_owned(),
                    content: "lead".to_owned(),
                    ..ChatMessage::default()
                },
                ChatMessage {
                    role: "user".to_owned(),
                    content: "hello".to_owned(),
                    ..ChatMessage::default()
                },
                ChatMessage {
                    role: "user".to_owned(),
                    content: "late".to_owned(),
                    ..ChatMessage::default()
                },
                ChatMessage {
                    role: "assistant".to_owned(),
                    content: String::new(),
                    reasoning_content: Some("plan".to_owned()),
                    ..ChatMessage::default()
                },
                ChatMessage {
                    role: "tool".to_owned(),
                    content: "ok".to_owned(),
                    tool_call_id: Some("c1".to_owned()),
                    ..ChatMessage::default()
                },
            ]
        );
    }

    #[test]
    fn empty_and_null_content_are_empty_strings() {
        let parsed = normalize_chat_request(&request(vec![
            json!({"role": "user"}),
            json!({"role": "user", "content": null}),
            json!({"role": "user", "content": []}),
        ]))
        .unwrap();
        assert!(parsed.messages.iter().all(|m| m.content.is_empty()));
        assert!(parsed.messages.iter().all(|m| m.role == "user"));
    }

    #[test]
    fn refusal_parts_become_text() {
        let parsed = normalize_chat_request(&request(vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "a"},
                {"type": "refusal", "refusal": "b"},
                {"type": "text", "text": "c"}
            ]
        })]))
        .unwrap();
        assert_eq!(parsed.messages[0].content, "abc");
    }

    #[test]
    fn message_content_and_shape_errors() {
        let err = normalize_chat_request(&request(vec![json!({
            "role": "user",
            "content": 5
        })]))
        .unwrap_err();
        assert_eq!(
            err.message,
            "messages[0].content must be a string or an array of content parts"
        );

        let err = normalize_chat_request(&request(vec![json!({
            "role": "user",
            "content": [{"type": "text", "text": 5}]
        })]))
        .unwrap_err();
        assert_eq!(err.message, "messages[0].content[0].text must be a string");

        let err = normalize_chat_request(&request(vec![json!({
            "role": "user",
            "content": [{"type": "refusal", "refusal": 5}]
        })]))
        .unwrap_err();
        assert_eq!(
            err.message,
            "messages[0].content[0].refusal must be a string"
        );
    }

    #[test]
    fn malformed_message_lists_are_rejected_like_reference() {
        let err = normalize_chat_request(&json!({"messages": "not json"})).unwrap_err();
        assert_eq!(
            err.message,
            "messages must be a list of objects (a string was sent that is not JSON)"
        );

        for bad in [
            json!("\"a string\""),
            json!({"role": "user"}),
            json!(["hi"]),
            json!([{"role": "user"}, 3]),
            json!(5),
        ] {
            let err = normalize_chat_request(&json!({"messages": bad})).unwrap_err();
            assert_eq!(err.message, "messages must be a list of objects");
        }

        let err = normalize_chat_request(&json!({})).unwrap_err();
        assert_eq!(
            err.message,
            "messages must be a non-empty list: send at least one message"
        );

        let err = normalize_chat_request(&json!([])).unwrap_err();
        assert_eq!(err.message, "send a JSON object");

        let err = normalize_chat_request(&json!({"messages": null})).unwrap_err();
        assert_eq!(
            err.message,
            "messages must be a non-empty list: send at least one message"
        );
    }

    #[test]
    fn double_encoded_messages_are_decoded_once() {
        let listed = vec![
            json!({"role": "user", "content": "u"}),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{\"x\": 1}"}
                }]
            }),
        ];
        let doubled = json!(serde_json::to_string(&listed).unwrap());
        let from_doubled = normalize_chat_request(&json!({"messages": doubled})).unwrap();
        let from_list = normalize_chat_request(&json!({"messages": listed})).unwrap();
        assert_eq!(from_doubled.messages, from_list.messages);
        assert_eq!(
            from_list.messages[1].tool_calls.as_ref().unwrap()[0]
                .function
                .arguments,
            json!({"x": 1})
        );
    }

    #[test]
    fn tool_calls_are_normalized_and_arguments_parsed() {
        let parsed = normalize_chat_request(&request(vec![
            user("u"),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}},
                    {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{cut"}},
                    {"id": "c", "type": "function", "function": {"name": "h", "arguments": [1, 2]}},
                    {"id": "d", "type": "function", "function": {"name": "i", "arguments": "[1]"}}
                ]
            }),
        ]))
        .unwrap();

        let calls = parsed.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(calls[0].function.arguments, json!({"x": 1}));
        assert_eq!(calls[1].function.arguments, json!({"arguments": "{cut"}));
        assert_eq!(calls[2].function.arguments, json!({"arguments": "[1, 2]"}));
        assert_eq!(calls[3].function.arguments, json!({"arguments": "[1]"}));
        assert_eq!(calls[0].kind.as_deref(), Some("function"));

        let err = normalize_chat_request(&request(vec![json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": "f"}]
        })]))
        .unwrap_err();
        assert_eq!(
            err.message,
            "tool_calls must be a list of objects (each with a \"function\" object)"
        );

        for bad in [json!("["), json!(["f"]), json!({"x": 1})] {
            let err = normalize_chat_request(&request(vec![json!({
                "role": "assistant",
                "content": "",
                "tool_calls": bad
            })]))
            .unwrap_err();
            assert!(err
                .message
                .starts_with("tool_calls must be a list of objects"));
        }
    }

    #[test]
    fn complete_tool_result_runs_are_reordered_by_call_id() {
        let parsed = normalize_chat_request(&request(vec![
            user("u"),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "b", "content": "B"}),
            json!({"role": "tool", "tool_call_id": "a", "content": "A"}),
        ]))
        .unwrap();
        assert_eq!(parsed.messages[2].tool_call_id.as_deref(), Some("a"));
        assert_eq!(parsed.messages[2].content, "A");
        assert_eq!(parsed.messages[3].tool_call_id.as_deref(), Some("b"));
        assert_eq!(parsed.messages[3].content, "B");
    }

    #[test]
    fn incomplete_or_ambiguous_tool_result_runs_keep_received_order() {
        let parsed = normalize_chat_request(&request(vec![
            user("u"),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}
                ]
            }),
            json!({"role": "tool", "tool_call_id": "b", "content": "B"}),
            json!({"role": "tool", "tool_call_id": "missing", "content": "M"}),
        ]))
        .unwrap();
        assert_eq!(parsed.messages[2].tool_call_id.as_deref(), Some("b"));
        assert_eq!(parsed.messages[3].tool_call_id.as_deref(), Some("missing"));
    }

    #[test]
    fn token_limit_accepts_reference_forms_and_rejects_bad_types() {
        let limit = |value: Value| token_limit(Some(&value), "max_tokens");
        assert_eq!(limit(json!(64)).unwrap(), Some(64));
        assert_eq!(limit(json!(64.0)).unwrap(), Some(64));
        assert_eq!(limit(json!("+64")).unwrap(), Some(64));
        assert_eq!(limit(json!("-1")).unwrap(), Some(-1));
        assert_eq!(limit(json!(-1)).unwrap(), Some(-1));
        assert_eq!(limit(json!(0)).unwrap(), Some(0));
        assert_eq!(token_limit(None, "max_tokens").unwrap(), None);
        assert_eq!(token_limit(Some(&Value::Null), "max_tokens").unwrap(), None);

        for bad in [
            json!(true),
            json!(2.5),
            json!("2.5"),
            json!("64 "),
            json!("abc"),
            json!(-2),
            json!("-2"),
            json!([64]),
            json!({"max_tokens": 64}),
        ] {
            let err = limit(bad.clone()).unwrap_err();
            assert_eq!(
                err.message, "max_tokens must be a whole number, 1 or more, or -1 or 0 for no cap",
                "value: {bad}"
            );
            assert_eq!(err.status, 400);
        }
    }

    #[test]
    fn max_completion_tokens_takes_precedence_but_both_are_checked() {
        let with = |extra: Value| {
            let mut body = json!({"messages": [user("hi")]});
            for (key, value) in extra.as_object().unwrap() {
                body[key] = value.clone();
            }
            normalize_chat_request(&body)
        };

        assert_eq!(
            with(json!({"max_tokens": 100, "max_completion_tokens": 50}))
                .unwrap()
                .max_tokens,
            Some(50)
        );
        assert_eq!(
            with(json!({"max_tokens": 100, "max_completion_tokens": 0}))
                .unwrap()
                .max_tokens,
            Some(100)
        );
        assert_eq!(
            with(json!({"max_tokens": 100, "max_completion_tokens": -1}))
                .unwrap()
                .max_tokens,
            Some(-1)
        );
        assert_eq!(
            with(json!({"max_tokens": 0, "max_completion_tokens": 0}))
                .unwrap()
                .max_tokens,
            None
        );
        assert_eq!(
            with(json!({"max_tokens": -1})).unwrap().max_tokens,
            Some(-1)
        );
        assert_eq!(with(json!({"max_tokens": 0})).unwrap().max_tokens, None);

        let err = with(json!({"max_tokens": 100, "max_completion_tokens": "nope"})).unwrap_err();
        assert_eq!(
            err.message,
            "max_completion_tokens must be a whole number, 1 or more, or -1 or 0 for no cap"
        );
    }

    #[test]
    fn temperature_normalization_matches_reference_types() {
        assert_eq!(normalize_temperature(None).unwrap(), None);
        assert_eq!(normalize_temperature(Some(&Value::Null)).unwrap(), None);
        assert_eq!(normalize_temperature(Some(&json!(0.7))).unwrap(), Some(0.7));
        assert_eq!(normalize_temperature(Some(&json!(1))).unwrap(), Some(1.0));
        assert_eq!(normalize_temperature(Some(&json!(-1))).unwrap(), Some(-1.0));
        assert_eq!(
            normalize_temperature(Some(&json!(" 0.7 "))).unwrap(),
            Some(0.7)
        );

        for bad in [
            json!(true),
            json!(""),
            json!("hot"),
            json!("NaN"),
            json!("inf"),
            json!([0.7]),
            json!({"value": 0.7}),
        ] {
            let err = normalize_temperature(Some(&bad)).unwrap_err();
            assert_eq!(err.message, "temperature: a number", "value: {bad}");
            assert_eq!(err.status, 400);
        }
    }

    #[test]
    fn stream_and_stream_options_follow_python_truthiness() {
        let with = |extra: Value| {
            let mut body = json!({"messages": [user("hi")]});
            for (key, value) in extra.as_object().unwrap() {
                body[key] = value.clone();
            }
            normalize_chat_request(&body).unwrap()
        };

        assert!(!with(json!({})).stream);
        assert!(!with(json!({"stream": false})).stream);
        assert!(!with(json!({"stream": 0})).stream);
        assert!(!with(json!({"stream": ""})).stream);
        assert!(with(json!({"stream": true})).stream);
        assert!(with(json!({"stream": "yes"})).stream);
        assert!(with(json!({"stream": 1})).stream);

        assert!(!with(json!({"stream_options": {"include_usage": false}})).include_usage);
        assert!(with(json!({"stream_options": {"include_usage": true}})).include_usage);
        assert!(with(json!({"stream_options": {"include_usage": 1}})).include_usage);
        for ignored in [json!("yes"), json!(true), json!(1), json!([1]), json!(null)] {
            assert!(
                !with(json!({"stream_options": ignored})).include_usage,
                "stream_options should be ignored when not an object"
            );
        }
    }

    #[test]
    fn model_normalization_and_alias_resolution() {
        let with_model = |model: Value| {
            normalize_chat_request(&json!({"messages": [user("hi")], "model": model}))
                .unwrap()
                .model
        };
        assert_eq!(
            with_model(json!("  qwen-test  ")),
            Some("qwen-test".to_owned())
        );
        assert_eq!(with_model(json!("   ")), None);
        assert_eq!(with_model(Value::Null), None);
        assert_eq!(with_model(json!(123)), None);

        let aliases = vec!["alias".to_owned()];
        assert_eq!(resolve_model(Some("alias"), "served", &aliases), "alias");
        assert_eq!(resolve_model(Some("other"), "served", &aliases), "served");
        assert_eq!(resolve_model(Some("served"), "served", &aliases), "served");
        assert_eq!(resolve_model(None, "served", &aliases), "served");
    }

    #[test]
    fn parse_chat_completion_request_handles_text_json() {
        let parsed = parse_chat_completion_request(
            r#"{"messages":[{"role":"user","content":"hi"}],"temperature":0.5,"stream":false}"#,
        )
        .unwrap();
        assert_eq!(parsed.messages[0].content, "hi");
        assert_eq!(parsed.temperature, Some(0.5));
        assert!(!parsed.stream);

        let err = parse_chat_completion_request("not json").unwrap_err();
        assert_eq!(err.status, 400);
        assert!(err.message.starts_with("invalid JSON:"));

        let err = parse_chat_completion_request("").unwrap_err();
        assert_eq!(
            err.message,
            "messages must be a non-empty list: send at least one message"
        );

        let err = parse_chat_completion_request("[]").unwrap_err();
        assert_eq!(err.message, "send a JSON object");
    }

    #[test]
    fn usage_constructors_and_serialization() {
        let plain = Usage::new(10, 5);
        assert_eq!(plain.total_tokens, 15);
        assert_eq!(
            plain.to_value(),
            json!({
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            })
        );

        let detailed = Usage::with_details(10, 5, 3, 2);
        assert_eq!(detailed.total_tokens, 15);
        assert_eq!(
            detailed.to_value(),
            json!({
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2},
            })
        );
    }

    #[test]
    fn chat_completion_builder_has_reference_fields() {
        let choices = vec![json!({
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        })];
        let body = chat_completion(
            "chatcmpl-1",
            1_700_000_000,
            "qwen-test",
            choices.clone(),
            Usage::with_details(10, 5, 3, 2),
        );
        assert_eq!(body["id"], "chatcmpl-1");
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["created"], 1_700_000_000_u64);
        assert_eq!(body["model"], "qwen-test");
        assert_eq!(body["choices"], json!(choices));
        assert_eq!(body["usage"]["prompt_tokens"], 10);
        assert_eq!(body["usage"]["completion_tokens"], 5);
        assert_eq!(body["usage"]["total_tokens"], 15);
        assert_eq!(body["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
    }

    #[test]
    fn chat_completion_from_result_handles_content_reasoning_and_tools() {
        let base = ChatResult {
            id: "chatcmpl-1".to_owned(),
            created: 1_700_000_000,
            model: "qwen-test".to_owned(),
            content: "answer".to_owned(),
            reasoning_content: Some(" thinking ".to_owned()),
            tool_calls: Vec::new(),
            finish_reason: "stop".to_owned(),
            usage: Usage::with_details(10, 5, 3, 2),
        };
        let body = chat_completion_from_result(&base);
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["choices"][0]["message"]["content"], "answer");
        assert_eq!(
            body["choices"][0]["message"]["reasoning_content"],
            " thinking "
        );
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["prompt_tokens"], 10);

        let equal_reasoning = ChatResult {
            content: "answer".to_owned(),
            reasoning_content: Some(" answer ".to_owned()),
            ..base.clone()
        };
        let body = chat_completion_from_result(&equal_reasoning);
        assert!(body["choices"][0]["message"]
            .get("reasoning_content")
            .is_none());

        let empty = ChatResult {
            content: String::new(),
            reasoning_content: Some("still thinking".to_owned()),
            finish_reason: "length".to_owned(),
            ..base.clone()
        };
        let body = chat_completion_from_result(&empty);
        assert_eq!(body["choices"][0]["message"]["content"], "");
        assert_eq!(
            body["choices"][0]["message"]["reasoning_content"],
            "still thinking"
        );

        let call = json!({
            "id": "call-1",
            "type": "function",
            "function": {"name": "f", "arguments": "{\"x\": 1}"}
        });
        let with_call = ChatResult {
            content: String::new(),
            reasoning_content: None,
            tool_calls: vec![call.clone()],
            finish_reason: "tool_calls".to_owned(),
            ..base
        };
        let body = chat_completion_from_result(&with_call);
        assert!(body["choices"][0]["message"]["content"].is_null());
        assert_eq!(
            body["choices"][0]["message"]["tool_calls"],
            json!(vec![call])
        );
    }

    #[test]
    fn chunk_builders_match_openai_shapes() {
        let role = assistant_role_chunk("chatcmpl-1", 1_700_000_000, "qwen-test");
        assert_eq!(role["object"], "chat.completion.chunk");
        assert_eq!(role["choices"][0]["index"], 0);
        assert_eq!(
            role["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert!(role["choices"][0]["finish_reason"].is_null());

        let content = chat_completion_chunk(
            "chatcmpl-1",
            1_700_000_000,
            "qwen-test",
            json!({"content": "hi"}),
            Some("stop"),
        );
        assert_eq!(content["choices"][0]["delta"], json!({"content": "hi"}));
        assert_eq!(content["choices"][0]["finish_reason"], "stop");
        assert!(content.get("usage").is_none());

        let usage = chat_completion_usage_chunk(
            "chatcmpl-1",
            1_700_000_000,
            "qwen-test",
            Usage::with_details(10, 5, 3, 2),
        );
        assert_eq!(usage["choices"], json!([]));
        assert_eq!(usage["usage"]["total_tokens"], 15);
    }

    #[test]
    fn collect_concatenates_content_and_keeps_final_metadata() {
        let chunks = vec![
            chunk("chatcmpl-1", json!({"content": "he"}), None),
            chunk("chatcmpl-1", json!({"content": "llo"}), Some("stop")),
        ];
        let body = collect_chat_completion(&chunks).unwrap();
        assert_eq!(body["id"], "chatcmpl-1");
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["created"], 1_700_000_000_u64);
        assert_eq!(body["model"], "qwen-test");
        assert_eq!(body["choices"][0]["index"], 0);
        assert_eq!(body["choices"][0]["message"]["role"], "assistant");
        assert_eq!(body["choices"][0]["message"]["content"], "hello");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["total_tokens"], 12);
    }

    #[test]
    fn collect_skips_heartbeat_chunks() {
        let first = chunk("chatcmpl-1", json!({"content": "hi"}), None);
        let last = chunk("chatcmpl-1", json!({}), Some("stop"));
        let body = collect_chat_completion_stream([Some(&first), None, Some(&last)]).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "hi");
    }

    #[test]
    fn collect_merges_tool_calls_by_index() {
        let chunks = vec![
            chunk(
                "chatcmpl-1",
                json!({"tool_calls": [{
                    "index": 0,
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "f", "arguments": "{\"x\":"}
                }]}),
                None,
            ),
            chunk(
                "chatcmpl-1",
                json!({"tool_calls": [{
                    "index": 0,
                    "function": {"name": "", "arguments": " 1}"}
                }]}),
                None,
            ),
            chunk("chatcmpl-1", json!({}), Some("tool_calls")),
        ];
        let body = collect_chat_completion(&chunks).unwrap();
        let message = &body["choices"][0]["message"];
        assert!(message["content"].is_null());
        assert_eq!(
            message["tool_calls"],
            json!([{
                "id": "call-1",
                "type": "function",
                "function": {"name": "f", "arguments": "{\"x\": 1}"}
            }])
        );
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn collect_drops_cut_tool_calls_unless_finish_is_tool_calls() {
        let whole = json!({
            "index": 0,
            "id": "a",
            "type": "function",
            "function": {"name": "f", "arguments": "{\"x\": 1}"}
        });
        let cut = json!({
            "index": 1,
            "id": "b",
            "type": "function",
            "function": {"name": "g", "arguments": "{\"y\": \"ha"}
        });

        for (finish, want_ids) in [
            ("stop", vec!["a"]),
            ("length", vec!["a"]),
            ("tool_calls", vec!["a", "b"]),
        ] {
            let chunks = vec![
                chunk(
                    "chatcmpl-1",
                    json!({"tool_calls": [whole.clone(), cut.clone()]}),
                    None,
                ),
                chunk("chatcmpl-1", json!({}), Some(finish)),
            ];
            let body = collect_chat_completion(&chunks).unwrap();
            let ids: Vec<&str> = body["choices"][0]["message"]["tool_calls"]
                .as_array()
                .unwrap()
                .iter()
                .map(|call| call["id"].as_str().unwrap())
                .collect();
            assert_eq!(ids, want_ids, "finish {finish}");
        }

        let chunks = vec![
            chunk("chatcmpl-1", json!({"tool_calls": [cut]}), None),
            chunk("chatcmpl-1", json!({}), Some("stop")),
        ];
        let body = collect_chat_completion(&chunks).unwrap();
        assert!(body["choices"][0]["message"].get("tool_calls").is_none());
        assert_eq!(body["choices"][0]["message"]["content"], "");
    }

    #[test]
    fn collect_empty_answer_while_thinking_keeps_string_content() {
        let chunks = vec![
            chunk(
                "chatcmpl-1",
                json!({"reasoning_content": "still thinking"}),
                None,
            ),
            chunk("chatcmpl-1", json!({}), Some("length")),
        ];
        let body = collect_chat_completion(&chunks).unwrap();
        let message = &body["choices"][0]["message"];
        assert_eq!(message["content"], "");
        assert_eq!(message["reasoning_content"], "still thinking");
    }

    #[test]
    fn collect_omits_reasoning_that_equals_the_answer() {
        let chunks = vec![
            chunk(
                "chatcmpl-1",
                json!({"reasoning_content": " answer ", "content": "answer"}),
                None,
            ),
            chunk("chatcmpl-1", json!({}), Some("stop")),
        ];
        let body = collect_chat_completion(&chunks).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "answer");
        assert!(body["choices"][0]["message"]
            .get("reasoning_content")
            .is_none());
    }

    #[test]
    fn collect_preserves_logprobs_timings_and_bitinf_fields() {
        let mut first = chunk("chatcmpl-1", json!({"content": ""}), None);
        first[crate::compat::MCP_KEY] = json!({"state": "calling"});
        first["choices"][0]["logprobs"] = json!({
            "content": [{"token": "a", "logprob": -0.1, "bytes": [97], "top_logprobs": []}],
            "reasoning_content": [{"token": "r", "logprob": -0.2, "bytes": [114], "top_logprobs": []}],
        });
        let mut last = chunk("chatcmpl-1", json!({"content": "a"}), Some("stop"));
        last["choices"][0]["logprobs"] = json!({
            "content": [{"token": "b", "logprob": -0.3, "bytes": [98], "top_logprobs": []}],
        });
        last["timings"] = json!({"prompt_n": 3, "predicted_n": 2});
        last[crate::compat::REJECTED_TOOL_CALLS_KEY] = json!([{"name": "nope"}]);
        last[crate::compat::UNREAD_TOOL_MARKUP_KEY] = json!("<tool>");

        let body = collect_chat_completion(&[first, last]).unwrap();
        assert_eq!(body["timings"], json!({"prompt_n": 3, "predicted_n": 2}));
        assert_eq!(
            body[crate::compat::REJECTED_TOOL_CALLS_KEY],
            json!([{"name": "nope"}])
        );
        assert_eq!(body[crate::compat::UNREAD_TOOL_MARKUP_KEY], "<tool>");
        assert_eq!(
            body["choices"][0]["message"][crate::compat::MCP_KEY],
            json!([{"state": "calling"}])
        );

        let logprobs = &body["choices"][0]["logprobs"];
        assert_eq!(logprobs["content"].as_array().unwrap().len(), 2);
        assert_eq!(logprobs["content"][0]["token"], "a");
        assert_eq!(logprobs["content"][1]["token"], "b");
        assert_eq!(logprobs["reasoning_content"][0]["token"], "r");
        assert!(logprobs["refusal"].is_null());
    }

    #[test]
    fn collect_rejects_malformed_chunk_streams() {
        let err = collect_chat_completion(&[]).unwrap_err();
        assert_eq!(err.status, 500);
        assert_eq!(err.error_type, "server_error");
        assert!(err.message.contains("chat stream has no chunks"));

        let err = collect_chat_completion(&[json!({"id": "x"})]).unwrap_err();
        assert!(err.message.contains("choices is not an array"));
    }

    #[test]
    fn sse_data_frame_and_done_frame_are_well_formed() {
        let frame = sse_data_frame(&json!({"text": "你好", "ok": true}));
        assert!(frame.starts_with("data: "));
        assert!(frame.ends_with("\n\n"));
        assert!(frame.contains("你好"));
        let payload: Value =
            serde_json::from_str(frame.strip_prefix("data: ").unwrap().trim_end()).unwrap();
        assert_eq!(payload, json!({"text": "你好", "ok": true}));

        assert_eq!(sse_done_frame(), "data: [DONE]\n\n");
        assert_eq!(SSE_DONE, "data: [DONE]\n\n");
        assert_eq!(sse_keepalive_frame(), ": keep-alive\n\n");
        assert_eq!(SSE_CONTENT_TYPE, "text/event-stream");
        assert_eq!(SSE_CACHE_CONTROL, "no-cache");
        assert_eq!(SSE_ACCEL_BUFFERING, "no");
    }

    #[test]
    fn split_usage_chunk_produces_head_and_usage_only_tail() {
        let mut finish = chunk("chatcmpl-1", json!({}), Some("stop"));
        finish["usage"] = json!({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        });
        let (head, tail) = split_usage_chunk(&finish).unwrap().unwrap();
        assert!(head.get("usage").is_none());
        assert_eq!(head["choices"][0]["finish_reason"], "stop");
        assert_eq!(head["choices"][0]["delta"], json!({}));

        assert_eq!(tail["id"], "chatcmpl-1");
        assert_eq!(tail["object"], CHAT_COMPLETION_CHUNK_OBJECT);
        assert_eq!(tail["created"], 1_700_000_000_u64);
        assert_eq!(tail["model"], "qwen-test");
        assert_eq!(tail["choices"], json!([]));
        assert_eq!(tail["usage"], finish["usage"]);

        let mut no_usage = chunk("chatcmpl-1", json!({"content": "x"}), None);
        no_usage.as_object_mut().unwrap().remove("usage");
        assert!(split_usage_chunk(&no_usage).unwrap().is_none());
        let mut null_usage = no_usage.clone();
        null_usage["usage"] = Value::Null;
        assert!(split_usage_chunk(&null_usage).unwrap().is_none());
    }

    #[test]
    fn sse_stream_with_include_usage_splits_usage_into_last_chunk() {
        let mut finish = chunk("chatcmpl-1", json!({}), Some("stop"));
        finish["usage"] = json!({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        });
        let role = assistant_role_chunk("chatcmpl-1", 1_700_000_000, "qwen-test");

        let frames = sse_chat_stream_slice(&[role, finish], true).unwrap();
        assert!(frames.ends_with(SSE_DONE));
        let body = frames.strip_suffix(SSE_DONE).unwrap();
        let payloads: Vec<Value> = body
            .split("\n\n")
            .filter(|frame| !frame.is_empty())
            .map(|frame| serde_json::from_str(frame.strip_prefix("data: ").unwrap()).unwrap())
            .collect();
        assert_eq!(payloads.len(), 3);
        assert_eq!(
            payloads[0]["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        assert_eq!(payloads[1]["choices"][0]["finish_reason"], "stop");
        assert!(payloads[1].get("usage").is_none());
        assert_eq!(payloads[2]["choices"], json!([]));
        assert_eq!(payloads[2]["usage"]["total_tokens"], 15);
        assert_eq!(payloads[2]["id"], payloads[1]["id"]);
        assert_eq!(
            payloads.iter().filter(|p| p.get("usage").is_some()).count(),
            1
        );
    }

    #[test]
    fn sse_stream_without_include_usage_keeps_usage_on_finish_chunk() {
        let mut finish = chunk("chatcmpl-1", json!({}), Some("stop"));
        finish["usage"] = json!({
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        });
        let frames = sse_chat_stream_slice(&[finish], false).unwrap();
        assert!(frames.ends_with(SSE_DONE));
        let body = frames.strip_suffix(SSE_DONE).unwrap();
        let payload: Value = serde_json::from_str(body.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(payload["choices"][0]["finish_reason"], "stop");
        assert_eq!(payload["usage"]["total_tokens"], 15);
    }

    #[test]
    fn sse_stream_heartbeat_is_a_comment_before_done() {
        let first = chunk("chatcmpl-1", json!({"content": "hi"}), None);
        let last = chunk("chatcmpl-1", json!({}), Some("stop"));
        let frames = sse_chat_stream([Some(&first), None, Some(&last)], false).unwrap();
        assert!(frames.contains(": keep-alive\n\n"));
        assert!(frames.ends_with(SSE_DONE));
        assert_eq!(SSE_KEEPALIVE, sse_chunk_frame(None, true).unwrap());
    }

    #[test]
    fn sse_split_usage_errors_on_malformed_chunk() {
        let err = split_usage_chunk(&json!({
            "usage": {"prompt_tokens": 1},
            "choices": []
        }))
        .unwrap_err();
        assert_eq!(err.status, 500);
        assert!(err.message.contains("has no id"));
    }
}
