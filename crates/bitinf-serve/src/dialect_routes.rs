//! HTTP wiring for the Anthropic Messages (`POST /v1/messages`) and OpenAI
//! Responses (`POST /v1/responses`) dialects.
//!
//! Both handlers normalize the dialect request with [`crate::dialects`], run
//! the normalized conversation through the same [`crate::engine_bridge`] path
//! as `/v1/chat/completions` (using [`AppState::engine_events`]), fold the
//! engine event stream into a [`DialectResult`], and render the response in
//! the dialect's JSON or SSE shape. Errors use the dialect's own envelope.
//!
//! Like the chat handler, the provider is checked first: without an attached
//! provider both routes return `503` with `engine_bridge_not_attached`.
//! Requests are validated before the provider runs. Once a stream starts,
//! engine failures are reported in-band (`event: error` for Anthropic,
//! `event: response.failed` for Responses) with HTTP 200.
//!
//! Limits inherited from the shared engine bridge: the bridge request carries
//! messages, model, output cap, temperature and stream/usage flags only
//! (`top_p`, stop sequences and tool declarations are normalized by the
//! dialect slice but not forwarded). The engine event enum has no tool-call
//! event, so tool calls are read from the model text: non-streaming handlers
//! apply `tools::finalize_output` to the folded `DialectResult` (populating
//! `tool_calls`, `reference_rejected_tool_calls` and `reference_unread_tool_markup`),
//! and streaming Responses/Anthropic handlers use the streaming bridge's
//! `StreamPipeline`, which parses the finished text and emits dialect
//! tool-call events/blocks. Responses structured output is validated through
//! `tools::validate_output_format`; failures use the `structured_output_failed`
//! 502 envelope. When `AppState::tools` holds a registry, non-streaming
//! handlers execute parsed calls, append the results, and run the engine again
//! for up to `max_rounds` rounds; without a registry the calls are returned to
//! the client. Streaming requests return calls but never execute them.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    body::{Body, Bytes},
    extract::State,
    http::{header, HeaderName, HeaderValue, Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use serde_json::{json, Map, Value};

use crate::api::ChatCompletionRequest;
use crate::dialects::{
    anthropic_events_from_result, anthropic_message_from_result, anthropic_sse_stream,
    normalize_anthropic_request, responses_base_response, responses_events_from_result,
    responses_failed_event, responses_response_from_result, responses_sse_stream, AnthropicRequest,
    DialectError, DialectResult, DialectToolCall, DialectToolDefinition, DialectToolKind,
    DialectUsage, MessageMeta, ResponseMeta, ResponsesRequest, SSE_KEEPALIVE,
};
use crate::engine_bridge::{completion_from_events, engine_request, CompletionMeta, EngineEvent};
use crate::engine_service::CancellationToken;
use crate::http_session::HttpRequestStart;
use crate::server::streaming_bridge::{self, EngineStreamProvider, StreamPipeline};
use crate::server::AppState;
use crate::session::RequestFinish;
use crate::tools::{self, ToolCall, ToolDefinition};

// ---------------------------------------------------------------------------
// Request adaptation (dialect -> shared chat request -> engine request)
// ---------------------------------------------------------------------------

fn dialect_tools_value(tools: &[DialectToolDefinition]) -> Option<serde_json::Value> {
    if tools.is_empty() {
        return None;
    }
    Some(serde_json::Value::Array(
        tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    }
                })
            })
            .collect(),
    ))
}

fn chat_request_from_anthropic(request: &AnthropicRequest) -> ChatCompletionRequest {
    ChatCompletionRequest {
        messages: request.messages.clone(),
        model: request.model.clone(),
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        stream: request.stream,
        include_usage: true,
        chat_template_kwargs: None,
        reasoning_effort: None,
        reasoning: None,
        tools: dialect_tools_value(&request.callable_tools),
    }
}

fn chat_request_from_responses(request: &ResponsesRequest) -> ChatCompletionRequest {
    ChatCompletionRequest {
        messages: request.messages.clone(),
        model: request.model.clone(),
        max_tokens: request.max_output_tokens,
        temperature: request.temperature,
        stream: request.stream,
        include_usage: true,
        chat_template_kwargs: None,
        reasoning_effort: None,
        reasoning: request.reasoning.clone(),
        tools: dialect_tools_value(&request.tools),
    }
}

// ---------------------------------------------------------------------------
// Engine events -> shared dialect result
// ---------------------------------------------------------------------------

fn tool_call_from_value(call: &Value) -> Option<DialectToolCall> {
    let function = call.get("function")?;
    let name = function.get("name").and_then(Value::as_str)?.to_owned();
    let arguments = match function.get("arguments") {
        Some(Value::String(text)) => {
            serde_json::from_str::<Value>(text).unwrap_or_else(|_| Value::String(text.clone()))
        }
        Some(other) => other.clone(),
        None => Value::Null,
    };
    let call_id = call
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    Some(DialectToolCall::new(call_id, name, arguments))
}

fn usage_from_completion(completion: &Value) -> DialectUsage {
    let usage = completion.get("usage");
    let count = |pointer: &str| {
        usage
            .and_then(|value| value.pointer(pointer))
            .and_then(Value::as_u64)
            .unwrap_or(0)
    };
    DialectUsage {
        prompt_tokens: count("/prompt_tokens"),
        completion_tokens: count("/completion_tokens"),
        cached_tokens: count("/prompt_tokens_details/cached_tokens"),
        reasoning_tokens: count("/completion_tokens_details/reasoning_tokens"),
    }
}

/// Fold the engine event stream into the shared dialect result. The regular
/// bridge translation (`completion_from_events`) owns finish/error mapping;
/// this only reads the folded completion back into dialect fields.
fn dialect_result_from_events(
    events: &[EngineEvent],
    model: &str,
) -> Result<DialectResult, DialectError> {
    let meta = CompletionMeta::new("dialect", 0, model);
    let completion = completion_from_events(events, &meta)
        .map_err(|error| DialectError::from(error.api_error()))?;
    let message = completion.pointer("/choices/0/message");
    let text = |key: &str| {
        message
            .and_then(|message| message.get(key))
            .and_then(Value::as_str)
    };
    let content = text("content").unwrap_or_default().to_owned();
    let reasoning_content = text("reasoning_content")
        .filter(|reasoning| !reasoning.is_empty())
        .map(str::to_owned);
    let tool_calls = message
        .and_then(|message| message.get("tool_calls"))
        .and_then(Value::as_array)
        .map(|calls| calls.iter().filter_map(tool_call_from_value).collect())
        .unwrap_or_default();
    let finish_reason = completion
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop")
        .to_owned();
    Ok(DialectResult {
        content,
        reasoning_content,
        tool_calls,
        finish_reason,
        usage: usage_from_completion(&completion),
        ..DialectResult::default()
    })
}

fn registry_dialect_tools(registry: Option<&tools::ToolRegistry>) -> Vec<DialectToolDefinition> {
    let Some(registry) = registry else {
        return Vec::new();
    };
    registry
        .tools()
        .iter()
        .map(|registered| DialectToolDefinition {
            name: registered.model_name.clone(),
            description: registered.definition.description.clone(),
            parameters: registered.definition.parameters.clone(),
            kind: DialectToolKind::Function,
            namespace: None,
            deferred: false,
        })
        .collect()
}

fn merge_registry_into_anthropic(
    request: &mut AnthropicRequest,
    registry: Option<&tools::ToolRegistry>,
) {
    for tool in registry_dialect_tools(registry) {
        if !request
            .callable_tools
            .iter()
            .any(|existing| existing.name == tool.name)
        {
            request.callable_tools.push(tool.clone());
        }
        if !request
            .tools
            .iter()
            .any(|existing| existing.name == tool.name)
        {
            request.tools.push(tool);
        }
    }
}

fn merge_registry_into_responses(
    request: &mut ResponsesRequest,
    registry: Option<&tools::ToolRegistry>,
) {
    for tool in registry_dialect_tools(registry) {
        if !request
            .tools
            .iter()
            .any(|existing| existing.name == tool.name)
        {
            request.tools.push(tool);
        }
    }
}

fn tool_definitions_from_dialect(tools: &[DialectToolDefinition]) -> Vec<ToolDefinition> {
    tools
        .iter()
        .filter_map(|tool| {
            ToolDefinition::new(
                tool.name.clone(),
                tool.description.clone(),
                tool.parameters.clone(),
            )
            .ok()
        })
        .collect()
}

fn template_structured_format(
    format: &crate::dialects::StructuredFormat,
) -> crate::template::StructuredFormat {
    crate::template::StructuredFormat {
        kind: crate::template::StructuredFormatKind::JsonSchema {
            name: "response".to_string(),
            strict: None,
        },
        schema: format.schema.clone(),
        repair_latex_escapes: format.repair_latex_escapes,
    }
}

fn dialect_stream_pipeline(
    tools: &[ToolDefinition],
    declared_only: bool,
    structured: Option<&crate::dialects::StructuredFormat>,
) -> StreamPipeline {
    let mut pipeline = StreamPipeline::tools(tools.to_vec(), declared_only);
    if let Some(format) = structured {
        pipeline = pipeline.with_structured(template_structured_format(format));
    }
    pipeline
}

fn apply_result_pipeline(
    mut result: DialectResult,
    tools: &[ToolDefinition],
    declared_only: bool,
    structured: Option<&crate::dialects::StructuredFormat>,
) -> Result<(DialectResult, Vec<ToolCall>, String), DialectError> {
    let raw = result.content.clone();
    let finalized =
        tools::finalize_output_auto(&raw, tools, true, declared_only, &result.finish_reason);
    let calls = finalized.calls.clone();
    result.content = finalized.content.clone();
    if calls.is_empty() {
        if let Some(format) = structured {
            let canonical = tools::validate_output_format(
                &format.schema,
                format.repair_latex_escapes,
                &result.content,
                &result.finish_reason,
            )
            .map_err(|error| {
                DialectError::new(502, "server_error", error.0)
                    .with_code("structured_output_failed")
            })?;
            result.content = canonical;
        }
    } else {
        result.tool_calls = calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                DialectToolCall::new(
                    call.id
                        .clone()
                        .unwrap_or_else(|| format!("call_{}", index + 1)),
                    call.name.clone(),
                    Value::Object(call.arguments.clone()),
                )
            })
            .collect();
        // Keep the engine finish reason: the dialect renderers choose
        // tool_use/tool_calls from the calls and map `length` to
        // max_tokens/incomplete, as reference does.
    }
    if let Some(marker) = finalized.rejected_tool_calls {
        result.rejected_tool_calls = Some(marker);
    }
    if let Some(marker) = finalized.unread_tool_markup {
        result.unread_tool_markup = Some(marker);
    }
    Ok((result, calls, raw))
}

fn process_dialect_events(
    events: &[EngineEvent],
    model: &str,
    tools: &[ToolDefinition],
    declared_only: bool,
    structured: Option<&crate::dialects::StructuredFormat>,
) -> Result<(DialectResult, Vec<ToolCall>, String), DialectError> {
    let result = dialect_result_from_events(events, model)?;
    apply_result_pipeline(result, tools, declared_only, structured)
}

fn callable_dialect_tools(request: &AnthropicRequest) -> Vec<ToolDefinition> {
    if request.callable_tools.is_empty() {
        tool_definitions_from_dialect(&request.tools)
    } else {
        tool_definitions_from_dialect(&request.callable_tools)
    }
}

fn ping_count(events: &[EngineEvent]) -> usize {
    events
        .iter()
        .filter(|event| matches!(event, EngineEvent::Ping))
        .count()
}

// ---------------------------------------------------------------------------
// Session accounting (same shared HTTP session as /v1/chat/completions)
// ---------------------------------------------------------------------------

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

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

fn begin_session(state: &AppState, request_id: &str, model: &str, max_tokens: Option<i64>) -> bool {
    let Some(session) = state.session.as_ref() else {
        return false;
    };
    let started_at = now_unix_f64();
    let mut start = HttpRequestStart::new(request_id, model, 0);
    if let Some(limit) = max_tokens.filter(|limit| *limit > 0) {
        start = start.with_max_tokens(limit as u64);
    }
    match session.begin_request(&start, started_at) {
        Ok(()) => {
            if let Err(error) = session.mark_active(request_id, started_at) {
                tracing::warn!(
                    %request_id,
                    %error,
                    "failed to mark HTTP session request active"
                );
            }
            true
        }
        Err(error) => {
            tracing::warn!(
                %request_id,
                %error,
                "failed to begin HTTP session request"
            );
            false
        }
    }
}

fn finish_session_success(
    state: &AppState,
    request_id: &str,
    usage: &DialectUsage,
    finish_reason: &str,
) {
    let Some(session) = state.session.as_ref() else {
        return;
    };
    let at = now_unix_f64();
    let usage_json = json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens.saturating_add(usage.completion_tokens),
    });
    if let Err(error) = session.record_usage_json(request_id, &usage_json, at) {
        tracing::warn!(%request_id, %error, "failed to record dialect usage");
    }
    let finish = request_finish_from_reason(Some(finish_reason));
    if let Err(error) = session.finish_request(request_id, finish, at) {
        tracing::warn!(%request_id, %error, "failed to finish HTTP session request");
    }
}

fn finish_session_error(state: &AppState, request_id: &str) {
    let Some(session) = state.session.as_ref() else {
        return;
    };
    if let Err(error) = session.finish_request(request_id, RequestFinish::Error, now_unix_f64()) {
        tracing::warn!(%request_id, %error, "failed to finish HTTP session request");
    }
}

// ---------------------------------------------------------------------------
// Response rendering
// ---------------------------------------------------------------------------

fn new_message_id() -> String {
    let id = uuid::Uuid::new_v4().simple().to_string();
    format!("msg_{}", &id[..24.min(id.len())])
}

fn new_response_id() -> String {
    format!("resp_{}", uuid::Uuid::new_v4().simple())
}

fn sse_response(body: String) -> Response {
    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, crate::api::SSE_CONTENT_TYPE),
            (header::CACHE_CONTROL, crate::api::SSE_CACHE_CONTROL),
            (
                HeaderName::from_static("x-accel-buffering"),
                crate::api::SSE_ACCEL_BUFFERING,
            ),
        ],
        body,
    )
        .into_response()
}

fn error_response(error: &DialectError, envelope: Value) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut response = (status, Json(envelope)).into_response();
    if matches!(error.status, 429 | 503) {
        response.headers_mut().insert(
            HeaderName::from_static("retry-after"),
            HeaderValue::from_static("1"),
        );
    }
    response
}

fn no_provider_error() -> DialectError {
    DialectError::new(503, "service_unavailable", "engine bridge not attached yet")
        .with_code("engine_bridge_not_attached")
}

fn anthropic_error_response(error: &DialectError) -> Response {
    error_response(error, error.anthropic_envelope())
}

fn responses_error_response(error: &DialectError) -> Response {
    error_response(error, error.responses_envelope())
}

fn anthropic_stream_error_type(error_type: &str) -> &'static str {
    match error_type {
        "rate_limit_error" => "rate_limit_error",
        "overloaded_error" => "overloaded_error",
        "invalid_request_error" => "invalid_request_error",
        _ => "api_error",
    }
}

fn anthropic_stream_error_response(error: &DialectError, pings: usize) -> Response {
    let mut stream_error = DialectError::new(
        error.status,
        anthropic_stream_error_type(&error.error_type),
        &error.message,
    );
    if let Some(code) = error.code.as_deref() {
        stream_error = stream_error.with_code(code);
    }
    let event = stream_error.anthropic_stream_event();
    let mut body = SSE_KEEPALIVE.repeat(pings);
    body.push_str(&anthropic_sse_stream(&[event]));
    sse_response(body)
}

fn responses_stream_error_response(
    error: &DialectError,
    request: &ResponsesRequest,
    meta: &ResponseMeta,
    pings: usize,
) -> Response {
    let code = error.code.as_deref().unwrap_or("server_error");
    let base = responses_base_response(request, meta);
    let event = responses_failed_event(&base, 0, &error.message, code);
    let mut body = SSE_KEEPALIVE.repeat(pings);
    body.push_str(&responses_sse_stream(&[event]));
    sse_response(body)
}

fn parse_json_body(body: &[u8]) -> Result<Value, DialectError> {
    serde_json::from_slice::<Value>(body)
        .map_err(|error| DialectError::invalid_request(format!("invalid JSON body: {error}")))
}

// ---------------------------------------------------------------------------
// Anthropic error envelope (reference `_json` compatibility)
// ---------------------------------------------------------------------------

/// reference's status-to-type mapping for `/v1/messages` error bodies.
fn anthropic_error_type(status: u16, current: Option<&str>) -> String {
    let known = match status {
        401 => Some("authentication_error"),
        403 => Some("permission_error"),
        404 => Some("not_found_error"),
        409 => Some("conflict_error"),
        413 => Some("request_too_large"),
        429 => Some("rate_limit_error"),
        500 => Some("api_error"),
        _ => None,
    };
    if let Some(known) = known {
        return known.to_owned();
    }
    if status < 500 {
        return "invalid_request_error".to_owned();
    }
    current
        .filter(|current| !current.is_empty())
        .unwrap_or("api_error")
        .to_owned()
}

fn new_request_id() -> String {
    let id = uuid::Uuid::new_v4().simple().to_string();
    format!("req_{}", &id[..12.min(id.len())])
}

async fn wrap_anthropic_error_response(response: Response) -> Response {
    let (mut parts, body) = response.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, 16 * 1024 * 1024).await else {
        return Response::from_parts(parts, Body::empty());
    };
    let Ok(value) = serde_json::from_slice::<Value>(&bytes) else {
        return Response::from_parts(parts, Body::from(bytes));
    };
    let Some(error) = value.get("error").and_then(Value::as_object).cloned() else {
        return Response::from_parts(parts, Body::from(bytes));
    };

    let request_id = value
        .get("request_id")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(new_request_id);
    let mut error = error;
    let mapped = anthropic_error_type(
        parts.status.as_u16(),
        error.get("type").and_then(Value::as_str),
    );
    error.insert("type".to_owned(), Value::String(mapped));

    let mut object = Map::new();
    object.insert("type".to_owned(), Value::String("error".to_owned()));
    if let Some(fields) = value.as_object() {
        for (key, field) in fields {
            if !matches!(key.as_str(), "type" | "error" | "request_id") {
                object.insert(key.clone(), field.clone());
            }
        }
    }
    object.insert("error".to_owned(), Value::Object(error));
    object.insert("request_id".to_owned(), Value::String(request_id.clone()));

    let body = serde_json::to_vec(&Value::Object(object)).unwrap_or_else(|_| bytes.to_vec());
    parts.headers.remove(header::CONTENT_LENGTH);
    if let Ok(value) = HeaderValue::from_str(&request_id) {
        parts
            .headers
            .insert(HeaderName::from_static("request-id"), value);
    }
    Response::from_parts(parts, Body::from(body))
}

/// Outermost middleware that turns every `/v1/messages` JSON error (handler,
/// validation, auth middleware or fallback) into reference's Anthropic error
/// body: `{"type":"error","error":{...,"type":...},"request_id":"req_..."}`
/// plus a matching `request-id` response header.
pub async fn anthropic_error_envelope_middleware(request: Request<Body>, next: Next) -> Response {
    let path = request
        .uri()
        .path()
        .split('?')
        .next()
        .unwrap_or("/")
        .trim_end_matches('/')
        .to_owned();
    let response = next.run(request).await;
    let anthropic_path = matches!(
        path.as_str(),
        crate::dialects::ANTHROPIC_MESSAGES_PATH
            | "/v1/messages/count_tokens"
            | "/v1/v1/messages"
            | "/v1/v1/messages/count_tokens"
    );
    if !anthropic_path || response.status() < StatusCode::BAD_REQUEST {
        return response;
    }
    wrap_anthropic_error_response(response).await
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// `POST /v1/messages` — Anthropic Messages dialect.
pub async fn anthropic_messages_handler(State(state): State<AppState>, body: Bytes) -> Response {
    // reference parses and validates the JSON request before it needs a running
    // engine, so malformed JSON or an invalid request is a 400 even when no
    // provider is attached.
    {
        let value = match parse_json_body(&body) {
            Ok(value) => value,
            Err(error) => return anthropic_error_response(&error),
        };
        let mut request = match normalize_anthropic_request(&value) {
            Ok(request) => request,
            Err(error) => return anthropic_error_response(&error),
        };
        merge_registry_into_anthropic(&mut request, state.tools.as_deref());
        let chat_request = chat_request_from_anthropic(&request);
        if let Err(error) = engine_request(&chat_request, &state.model, &state.models) {
            return anthropic_error_response(&DialectError::from(error));
        }
    }
    if let Some(provider) = state.engine_stream.clone() {
        return anthropic_messages_streaming(state, provider, body).await;
    }
    let Some(provider) = state.engine_events.as_ref() else {
        return anthropic_error_response(&no_provider_error());
    };
    let value = match parse_json_body(&body) {
        Ok(value) => value,
        Err(error) => return anthropic_error_response(&error),
    };
    let mut request = match normalize_anthropic_request(&value) {
        Ok(request) => request,
        Err(error) => return anthropic_error_response(&error),
    };
    merge_registry_into_anthropic(&mut request, state.tools.as_deref());
    let chat_request = chat_request_from_anthropic(&request);
    let tools = callable_dialect_tools(&request);
    let mut engine_req = match engine_request(&chat_request, &state.model, &state.models) {
        Ok(engine_req) => engine_req,
        Err(error) => return anthropic_error_response(&DialectError::from(error)),
    };
    let meta = MessageMeta::new(new_message_id(), engine_req.model.clone());
    let tracked = begin_session(&state, &meta.id, &meta.model, request.max_tokens);
    let mut rounds = 0usize;
    let (result, pings) = loop {
        let events = provider(&engine_req);
        let pings = ping_count(&events);
        let processed = process_dialect_events(&events, &engine_req.model, &tools, true, None);
        let (result, calls, raw) = match processed {
            Ok(processed) => processed,
            Err(error) => {
                if tracked {
                    finish_session_error(&state, &meta.id);
                }
                return if request.stream {
                    anthropic_stream_error_response(&error, pings)
                } else {
                    anthropic_error_response(&error)
                };
            }
        };
        if !calls.is_empty() {
            if let Some(registry) = state.tools.as_ref() {
                if rounds + 1 < registry.max_rounds() {
                    let results = registry.call_all(&calls);
                    tools::append_tool_round(&mut engine_req, &raw, &results);
                    rounds += 1;
                    continue;
                }
            }
        }
        break (result, pings);
    };
    if tracked {
        finish_session_success(&state, &meta.id, &result.usage, &result.finish_reason);
    }
    if request.stream {
        match anthropic_events_from_result(&meta, &result) {
            Ok(events) => {
                let mut body = SSE_KEEPALIVE.repeat(pings);
                body.push_str(&anthropic_sse_stream(&events));
                crate::server::attach_response_id_headers(sse_response(body), &meta.id, true)
            }
            Err(error) => anthropic_stream_error_response(&error, pings),
        }
    } else {
        match anthropic_message_from_result(&meta, &result) {
            Ok(body) => crate::server::attach_response_id_headers(
                (StatusCode::OK, Json(body)).into_response(),
                &meta.id,
                true,
            ),
            Err(error) => anthropic_error_response(&error),
        }
    }
}

/// `POST /v1/responses` — OpenAI Responses dialect.
pub async fn responses_handler(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(provider) = state.engine_stream.clone() {
        return responses_streaming(state, provider, body).await;
    }
    let Some(provider) = state.engine_events.as_ref() else {
        return responses_error_response(&no_provider_error());
    };
    let value = match parse_json_body(&body) {
        Ok(value) => value,
        Err(error) => return responses_error_response(&error),
    };
    let rich = match crate::dialects::normalize_responses_request_rich(&value) {
        Ok(rich) => rich,
        Err(error) => return responses_error_response(&error),
    };
    let structured = rich.structured_format;
    let mut request = rich.request;
    merge_registry_into_responses(&mut request, state.tools.as_deref());
    let tools = tool_definitions_from_dialect(&request.tools);
    let chat_request = chat_request_from_responses(&request);
    let mut engine_req = match engine_request(&chat_request, &state.model, &state.models) {
        Ok(engine_req) => engine_req,
        Err(error) => return responses_error_response(&DialectError::from(error)),
    };
    let created_at = now_unix();
    let meta = ResponseMeta::new(
        new_response_id(),
        engine_req.model.clone(),
        created_at,
        created_at,
    );
    let tracked = begin_session(&state, &meta.id, &meta.model, request.max_output_tokens);
    let mut rounds = 0usize;
    let (result, pings) = loop {
        let events = provider(&engine_req);
        let pings = ping_count(&events);
        let processed = process_dialect_events(
            &events,
            &engine_req.model,
            &tools,
            false,
            structured.as_ref(),
        );
        let (result, calls, raw) = match processed {
            Ok(processed) => processed,
            Err(error) => {
                if tracked {
                    finish_session_error(&state, &meta.id);
                }
                return if request.stream {
                    responses_stream_error_response(&error, &request, &meta, pings)
                } else {
                    responses_error_response(&error)
                };
            }
        };
        if !calls.is_empty() {
            if let Some(registry) = state.tools.as_ref() {
                if rounds + 1 < registry.max_rounds() {
                    let results = registry.call_all(&calls);
                    tools::append_tool_round(&mut engine_req, &raw, &results);
                    rounds += 1;
                    continue;
                }
            }
        }
        break (result, pings);
    };
    if tracked {
        finish_session_success(&state, &meta.id, &result.usage, &result.finish_reason);
    }
    if request.stream {
        match responses_events_from_result(&request, &meta, &result) {
            Ok(events) => {
                let mut body = SSE_KEEPALIVE.repeat(pings);
                body.push_str(&responses_sse_stream(&events));
                crate::server::attach_response_id_headers(sse_response(body), &meta.id, false)
            }
            Err(error) => responses_stream_error_response(&error, &request, &meta, pings),
        }
    } else {
        match responses_response_from_result(&request, &meta, &result) {
            Ok(body) => crate::server::attach_response_id_headers(
                (StatusCode::OK, Json(body)).into_response(),
                &meta.id,
                false,
            ),
            Err(error) => responses_error_response(&error),
        }
    }
}

/// Serve `/v1/messages` from an incremental streaming provider.
async fn anthropic_messages_streaming(
    state: AppState,
    provider: EngineStreamProvider,
    body: Bytes,
) -> Response {
    let value = match parse_json_body(&body) {
        Ok(value) => value,
        Err(error) => return anthropic_error_response(&error),
    };
    let mut request = match normalize_anthropic_request(&value) {
        Ok(request) => request,
        Err(error) => return anthropic_error_response(&error),
    };
    merge_registry_into_anthropic(&mut request, state.tools.as_deref());
    let chat_request = chat_request_from_anthropic(&request);
    let tools = callable_dialect_tools(&request);
    let mut engine_req = match engine_request(&chat_request, &state.model, &state.models) {
        Ok(engine_req) => engine_req,
        Err(error) => return anthropic_error_response(&DialectError::from(error)),
    };
    let model = engine_req.model.clone();
    let meta = MessageMeta::new(new_message_id(), model.clone());
    let request_id = meta.id.clone();
    let header_id = request_id.clone();
    let tracked = begin_session(&state, &request_id, &meta.model, request.max_tokens);
    if request.stream {
        let session = if tracked { state.session.clone() } else { None };
        if let Some(registry) = state.tools.as_ref() {
            if !tools.is_empty() {
                let (receiver, cancel) = streaming_bridge::spawn_anthropic_sse_tool_loop(
                    provider,
                    engine_req,
                    Arc::clone(registry),
                    meta,
                    session,
                    request_id,
                    dialect_stream_pipeline(&tools, true, None),
                );
                return crate::server::attach_response_id_headers(
                    streaming_bridge::streaming_sse_response(receiver, cancel),
                    &header_id,
                    true,
                );
            }
        }
        let upstream = provider(engine_req, CancellationToken::new());
        let (receiver, cancel) = if tools.is_empty() {
            streaming_bridge::spawn_anthropic_sse(upstream, meta, session, request_id)
        } else {
            streaming_bridge::spawn_anthropic_sse_with_pipeline(
                upstream,
                meta,
                session,
                request_id,
                dialect_stream_pipeline(&tools, true, None),
            )
        };
        return crate::server::attach_response_id_headers(
            streaming_bridge::streaming_sse_response(receiver, cancel),
            &header_id,
            true,
        );
    }
    let mut rounds = 0usize;
    loop {
        let upstream = provider(engine_req.clone(), CancellationToken::new());
        let events = match streaming_bridge::collect_events(upstream).await {
            Ok(events) => events,
            Err(error) => {
                if tracked {
                    finish_session_error(&state, &request_id);
                }
                let error = DialectError::from(streaming_bridge::stream_error_to_api_error(&error));
                return anthropic_error_response(&error);
            }
        };
        let (result, calls, raw) = match process_dialect_events(&events, &model, &tools, true, None)
        {
            Ok(processed) => processed,
            Err(error) => {
                if tracked {
                    finish_session_error(&state, &request_id);
                }
                return anthropic_error_response(&error);
            }
        };
        if !calls.is_empty() {
            if let Some(registry) = state.tools.as_ref() {
                if rounds + 1 < registry.max_rounds() {
                    let results = registry.call_all(&calls);
                    tools::append_tool_round(&mut engine_req, &raw, &results);
                    rounds += 1;
                    continue;
                }
            }
        }
        if tracked {
            finish_session_success(&state, &request_id, &result.usage, &result.finish_reason);
        }
        return match anthropic_message_from_result(&meta, &result) {
            Ok(body) => crate::server::attach_response_id_headers(
                (StatusCode::OK, Json(body)).into_response(),
                &header_id,
                true,
            ),
            Err(error) => anthropic_error_response(&error),
        };
    }
}

/// Serve `/v1/responses` from an incremental streaming provider.
async fn responses_streaming(
    state: AppState,
    provider: EngineStreamProvider,
    body: Bytes,
) -> Response {
    let value = match parse_json_body(&body) {
        Ok(value) => value,
        Err(error) => return responses_error_response(&error),
    };
    let rich = match crate::dialects::normalize_responses_request_rich(&value) {
        Ok(rich) => rich,
        Err(error) => return responses_error_response(&error),
    };
    let structured = rich.structured_format;
    let mut request = rich.request;
    merge_registry_into_responses(&mut request, state.tools.as_deref());
    let tools = tool_definitions_from_dialect(&request.tools);
    let chat_request = chat_request_from_responses(&request);
    let mut engine_req = match engine_request(&chat_request, &state.model, &state.models) {
        Ok(engine_req) => engine_req,
        Err(error) => return responses_error_response(&DialectError::from(error)),
    };
    let model = engine_req.model.clone();
    let created_at = now_unix();
    let meta = ResponseMeta::new(new_response_id(), model.clone(), created_at, created_at);
    let request_id = meta.id.clone();
    let header_id = request_id.clone();
    let tracked = begin_session(&state, &request_id, &meta.model, request.max_output_tokens);
    if request.stream {
        let session = if tracked { state.session.clone() } else { None };
        if let Some(registry) = state.tools.as_ref() {
            if !tools.is_empty() {
                let (receiver, cancel) = streaming_bridge::spawn_responses_sse_tool_loop(
                    provider,
                    engine_req,
                    Arc::clone(registry),
                    request,
                    meta,
                    session,
                    request_id,
                    dialect_stream_pipeline(&tools, false, structured.as_ref()),
                );
                return crate::server::attach_response_id_headers(
                    streaming_bridge::streaming_sse_response(receiver, cancel),
                    &header_id,
                    false,
                );
            }
        }
        let upstream = provider(engine_req, CancellationToken::new());
        let (receiver, cancel) = if tools.is_empty() && structured.is_none() {
            streaming_bridge::spawn_responses_sse(upstream, request, meta, session, request_id)
        } else {
            streaming_bridge::spawn_responses_sse_with_pipeline(
                upstream,
                request,
                meta,
                session,
                request_id,
                dialect_stream_pipeline(&tools, false, structured.as_ref()),
            )
        };
        return crate::server::attach_response_id_headers(
            streaming_bridge::streaming_sse_response(receiver, cancel),
            &header_id,
            false,
        );
    }
    let mut rounds = 0usize;
    loop {
        let upstream = provider(engine_req.clone(), CancellationToken::new());
        let events = match streaming_bridge::collect_events(upstream).await {
            Ok(events) => events,
            Err(error) => {
                if tracked {
                    finish_session_error(&state, &request_id);
                }
                let error = DialectError::from(streaming_bridge::stream_error_to_api_error(&error));
                return responses_error_response(&error);
            }
        };
        let (result, calls, raw) =
            match process_dialect_events(&events, &model, &tools, false, structured.as_ref()) {
                Ok(processed) => processed,
                Err(error) => {
                    if tracked {
                        finish_session_error(&state, &request_id);
                    }
                    return responses_error_response(&error);
                }
            };
        if !calls.is_empty() {
            if let Some(registry) = state.tools.as_ref() {
                if rounds + 1 < registry.max_rounds() {
                    let results = registry.call_all(&calls);
                    tools::append_tool_round(&mut engine_req, &raw, &results);
                    rounds += 1;
                    continue;
                }
            }
        }
        if tracked {
            finish_session_success(&state, &request_id, &result.usage, &result.finish_reason);
        }
        return match responses_response_from_result(&request, &meta, &result) {
            Ok(body) => crate::server::attach_response_id_headers(
                (StatusCode::OK, Json(body)).into_response(),
                &header_id,
                false,
            ),
            Err(error) => responses_error_response(&error),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use axum::Router;
    use tower::ServiceExt;

    use tokio::sync::mpsc::UnboundedSender;

    use crate::engine_bridge::EngineRequest;
    use crate::engine_service::EngineServiceError;
    use crate::middleware::AuthState;
    use crate::server::router;
    use crate::server::streaming_bridge::EngineEventStream;

    type StreamSender = UnboundedSender<Result<EngineEvent, EngineServiceError>>;
    type StreamSenders = Arc<Mutex<Option<StreamSender>>>;
    type StreamTokens = Arc<Mutex<Option<CancellationToken>>>;

    fn streaming_state(state: AppState) -> (AppState, StreamSenders, StreamTokens) {
        let senders = Arc::new(Mutex::new(None::<StreamSender>));
        let tokens = Arc::new(Mutex::new(None::<CancellationToken>));
        let sender_slot = Arc::clone(&senders);
        let token_slot = Arc::clone(&tokens);
        let state = state.with_engine_stream(move |_request, cancel| {
            let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
            *sender_slot.lock().unwrap() = Some(sender);
            *token_slot.lock().unwrap() = Some(cancel.clone());
            EngineEventStream::from_receiver(receiver, cancel)
        });
        (state, senders, tokens)
    }

    async fn next_body_data(body: &mut axum::body::Body) -> Option<axum::body::Bytes> {
        use hyper::body::Body as _;
        let frame = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            std::future::poll_fn(|cx| std::pin::Pin::new(&mut *body).poll_frame(cx)),
        )
        .await
        .expect("timed out waiting for a streaming body frame")
        .map(|frame| frame.expect("body frame error"));
        frame.and_then(|frame| frame.into_data().ok())
    }

    async fn collect_stream_text(mut body: axum::body::Body) -> String {
        let mut out = String::new();
        while let Some(data) = next_body_data(&mut body).await {
            out.push_str(std::str::from_utf8(&data).unwrap());
        }
        out
    }

    fn fixed_state() -> AppState {
        AppState::new("bitinf", "qwen-test", "0.1.0", 1_700_000_000)
    }

    fn mock_events() -> Vec<EngineEvent> {
        vec![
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
                cached_tokens: 0,
                reasoning_tokens: 0,
            },
        ]
    }

    fn capturing_state() -> (AppState, Arc<Mutex<Vec<EngineRequest>>>) {
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&captured);
        let state = fixed_state().with_engine_events(move |request| {
            sink.lock().unwrap().push(request.clone());
            mock_events()
        });
        (state, captured)
    }

    fn post_request(uri: &str, body: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_owned()))
            .unwrap()
    }

    async fn post(app: Router, uri: &str, body: &str) -> Response {
        app.oneshot(post_request(uri, body)).await.unwrap()
    }

    async fn json_body(response: Response) -> Value {
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    async fn text_body(response: Response) -> String {
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn dialect_routes_return_503_without_a_provider() {
        for (path, body) in [
            (
                "/v1/messages",
                r#"{"model":"qwen-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "/v1/responses",
                r#"{"model":"qwen-test","input":"hi","max_output_tokens":16}"#,
            ),
        ] {
            let response = post(router(fixed_state()), path, body).await;
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "path {path}"
            );
            assert_eq!(
                response.headers().get(header::CONTENT_TYPE).unwrap(),
                "application/json"
            );
            let body = json_body(response).await;
            assert_eq!(body["error"]["type"], "service_unavailable", "body {body}");
            assert_eq!(
                body["error"]["code"], "engine_bridge_not_attached",
                "body {body}"
            );
            assert_eq!(body["error"]["message"], "engine bridge not attached yet");
        }
    }

    #[tokio::test]
    async fn anthropic_messages_returns_json_from_mock_provider() {
        let (state, captured) = capturing_state();
        let response = post(
            router(state),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"system":"be brief","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let body = json_body(response).await;
        assert!(
            body["id"].as_str().unwrap().starts_with("msg_"),
            "unexpected id: {body}"
        );
        assert_eq!(body["type"], "message");
        assert_eq!(body["role"], "assistant");
        assert_eq!(body["model"], "qwen-test");
        assert_eq!(body["content"][0]["type"], "text");
        assert_eq!(body["content"][0]["text"], "Hello");
        assert_eq!(body["stop_reason"], "end_turn");
        assert!(body["stop_sequence"].is_null());
        assert_eq!(body["usage"]["output_tokens"], 2);
        assert_eq!(body["usage"]["input_tokens"], 1);
        assert_eq!(body["usage"]["cache_creation_input_tokens"], 6);

        let captured = captured.lock().unwrap();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].model, "qwen-test");
        assert_eq!(captured[0].max_new_tokens, Some(16));
        assert!(!captured[0].stream);
        assert!(captured[0].include_usage);
        assert_eq!(
            captured[0].prompt,
            "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[tokio::test]
    async fn anthropic_messages_streams_named_sse_events() {
        let sink = Arc::new(Mutex::new(Vec::<EngineRequest>::new()));
        let captured = Arc::clone(&sink);
        let state = fixed_state().with_engine_events(move |request| {
            sink.lock().unwrap().push(request.clone());
            let mut events = vec![EngineEvent::Ping];
            events.extend(mock_events());
            events
        });
        let response = post(
            router(state),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            crate::api::SSE_CONTENT_TYPE
        );
        assert_eq!(
            response.headers().get(header::CACHE_CONTROL).unwrap(),
            crate::api::SSE_CACHE_CONTROL
        );
        assert_eq!(
            response
                .headers()
                .get("x-accel-buffering")
                .unwrap()
                .to_str()
                .unwrap(),
            crate::api::SSE_ACCEL_BUFFERING
        );
        let text = text_body(response).await;
        assert!(text.starts_with(": keep-alive\n\n"), "body: {text}");
        assert!(text.contains("event: message_start\n"), "body: {text}");
        assert!(
            text.contains("event: content_block_delta\n"),
            "body: {text}"
        );
        assert!(text.contains(r#""text":"Hello""#), "body: {text}");
        assert!(text.contains(r#""stop_reason":"end_turn""#), "body: {text}");
        assert!(
            text.ends_with("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"),
            "body: {text}"
        );
        assert!(captured.lock().unwrap()[0].stream);
    }

    #[tokio::test]
    async fn anthropic_messages_rejects_invalid_requests_without_running_provider() {
        let (state, captured) = capturing_state();
        for raw in [
            "{",
            r#"{"model":"qwen-test"}"#,
            r#"{"model":"qwen-test","max_tokens":16,"messages":5}"#,
        ] {
            let response = post(router(state.clone()), "/v1/messages", raw).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "body {raw}");
            assert_eq!(
                response.headers().get(header::CONTENT_TYPE).unwrap(),
                "application/json"
            );
            let body = json_body(response).await;
            assert_eq!(
                body["error"]["type"], "invalid_request_error",
                "body {raw}: {body}"
            );
            assert!(body["error"]["message"].is_string(), "body {raw}");
        }
        assert!(
            captured.lock().unwrap().is_empty(),
            "provider must not run for invalid requests"
        );
    }

    #[tokio::test]
    async fn responses_returns_json_from_mock_provider() {
        let (state, captured) = capturing_state();
        let response = post(
            router(state),
            "/v1/responses",
            r#"{"model":"qwen-test","input":"hi","max_output_tokens":16}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let body = json_body(response).await;
        assert!(
            body["id"].as_str().unwrap().starts_with("resp_"),
            "unexpected id: {body}"
        );
        assert_eq!(body["object"], "response");
        assert_eq!(body["status"], "completed");
        assert_eq!(body["model"], "qwen-test");
        assert_eq!(body["output"][0]["type"], "message");
        assert_eq!(body["output"][0]["role"], "assistant");
        assert_eq!(body["output"][0]["content"][0]["type"], "output_text");
        assert_eq!(body["output"][0]["content"][0]["text"], "Hello");
        assert_eq!(body["usage"]["input_tokens"], 7);
        assert_eq!(body["usage"]["output_tokens"], 2);
        assert_eq!(body["usage"]["total_tokens"], 9);
        assert_eq!(body["usage"]["input_tokens_details"]["cached_tokens"], 0);
        assert_eq!(
            body["usage"]["output_tokens_details"]["reasoning_tokens"],
            0
        );

        let captured = captured.lock().unwrap();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].model, "qwen-test");
        assert_eq!(captured[0].max_new_tokens, Some(16));
        assert!(!captured[0].stream);
        assert!(captured[0].include_usage);
        assert_eq!(
            captured[0].prompt,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[tokio::test]
    async fn responses_streams_typed_sse_events() {
        let sink = Arc::new(Mutex::new(Vec::<EngineRequest>::new()));
        let captured = Arc::clone(&sink);
        let state = fixed_state().with_engine_events(move |request| {
            sink.lock().unwrap().push(request.clone());
            let mut events = vec![EngineEvent::Ping];
            events.extend(mock_events());
            events
        });
        let response = post(
            router(state),
            "/v1/responses",
            r#"{"model":"qwen-test","input":"hi","max_output_tokens":16,"stream":true}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            crate::api::SSE_CONTENT_TYPE
        );
        assert_eq!(
            response.headers().get(header::CACHE_CONTROL).unwrap(),
            crate::api::SSE_CACHE_CONTROL
        );
        let text = text_body(response).await;
        assert!(text.starts_with(": keep-alive\n\n"), "body: {text}");
        assert!(text.contains("event: response.created\n"), "body: {text}");
        assert!(
            text.contains("event: response.output_text.delta\n"),
            "body: {text}"
        );
        assert!(text.contains(r#""delta":"Hello""#), "body: {text}");
        assert!(text.contains("event: response.completed\n"), "body: {text}");
        assert!(text.contains(r#""total_tokens":9"#), "body: {text}");
        assert!(captured.lock().unwrap()[0].stream);
    }

    #[tokio::test]
    async fn responses_rejects_invalid_requests_without_running_provider() {
        let (state, captured) = capturing_state();
        for raw in ["{", r#"{"model":"qwen-test"}"#, r#"{"input":5}"#] {
            let response = post(router(state.clone()), "/v1/responses", raw).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "body {raw}");
            let body = json_body(response).await;
            assert_eq!(
                body["error"]["type"], "invalid_request_error",
                "body {raw}: {body}"
            );
            assert!(body["error"].get("param").is_some(), "body {raw}: {body}");
            assert!(body["error"].get("code").is_some(), "body {raw}: {body}");
        }
        let response = post(
            router(state),
            "/v1/responses",
            r#"{"model":"qwen-test","input":"hi","previous_response_id":"resp_prev"}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await;
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert_eq!(body["error"]["param"], "previous_response_id");
        assert_eq!(body["error"]["code"], "unsupported_parameter");
        assert!(
            captured.lock().unwrap().is_empty(),
            "provider must not run for invalid requests"
        );
    }

    #[tokio::test]
    async fn dialect_routes_sit_behind_the_auth_middleware() {
        let (state, _captured) = capturing_state();
        let app = router(state.with_auth(AuthState::from_keys(["alpha"])));
        for (path, body) in [
            (
                "/v1/messages",
                r#"{"model":"qwen-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            (
                "/v1/responses",
                r#"{"model":"qwen-test","input":"hi","max_output_tokens":16}"#,
            ),
        ] {
            let response = app.clone().oneshot(post_request(path, body)).await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "path {path}");
            assert_eq!(
                response.headers().get(header::CONTENT_TYPE).unwrap(),
                "application/json"
            );
            let error_body = json_body(response).await;
            assert_eq!(error_body["error"]["type"], "authentication_error");

            let mut authorized = post_request(path, body);
            authorized
                .headers_mut()
                .insert("x-api-key", "alpha".parse().unwrap());
            let response = app.clone().oneshot(authorized).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "path {path}");
        }
    }

    #[tokio::test]
    async fn dialect_streams_report_engine_errors_in_band() {
        let state = fixed_state().with_engine_events(|_| {
            vec![EngineEvent::Error {
                message: "boom".to_owned(),
                code: None,
            }]
        });
        let response = post(
            router(state.clone()),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            crate::api::SSE_CONTENT_TYPE
        );
        let text = text_body(response).await;
        assert!(text.contains("event: error\n"), "body: {text}");
        assert!(text.contains("boom"), "body: {text}");

        let response = post(
            router(state),
            "/v1/responses",
            r#"{"model":"qwen-test","input":"hi","stream":true}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let text = text_body(response).await;
        assert!(text.contains("event: response.failed\n"), "body: {text}");
        assert!(text.contains(r#""status":"failed""#), "body: {text}");
        assert!(text.contains(r#""message":"boom""#), "body: {text}");
    }

    #[tokio::test]
    async fn streaming_provider_emits_anthropic_events_incrementally() {
        let (state, senders, _tokens) = streaming_state(fixed_state());
        let response = post(
            router(state),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            crate::api::SSE_CONTENT_TYPE
        );
        let sender = senders.lock().unwrap().take().unwrap();
        let mut body = response.into_body();
        sender
            .send(Ok(EngineEvent::Token {
                text: "Hel".to_owned(),
            }))
            .unwrap();
        let first = next_body_data(&mut body).await.expect("first token frame");
        let first = String::from_utf8(first.to_vec()).unwrap();
        assert!(first.contains("event: message_start\n"), "first: {first}");
        assert!(
            first.contains("event: content_block_start\n"),
            "first: {first}"
        );
        assert!(first.contains(r#""text":"Hel""#), "first: {first}");
        assert!(!first.contains("message_stop"), "first: {first}");

        sender
            .send(Ok(EngineEvent::Done {
                finish: "stop".to_owned(),
                prompt_tokens: 7,
                completion_tokens: 2,
                cached_tokens: 0,
                reasoning_tokens: 0,
            }))
            .unwrap();
        let rest = collect_stream_text(body).await;
        assert!(rest.contains("event: content_block_stop\n"), "rest: {rest}");
        assert!(rest.contains("event: message_delta\n"), "rest: {rest}");
        assert!(rest.contains("event: message_stop\n"), "rest: {rest}");
    }

    #[tokio::test]
    async fn streaming_provider_emits_responses_events_incrementally() {
        let (state, senders, _tokens) = streaming_state(fixed_state());
        let response = post(
            router(state),
            "/v1/responses",
            r#"{"model":"qwen-test","input":"hi","stream":true}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let sender = senders.lock().unwrap().take().unwrap();
        let mut body = response.into_body();
        sender
            .send(Ok(EngineEvent::Token {
                text: "Hel".to_owned(),
            }))
            .unwrap();
        let first = next_body_data(&mut body).await.expect("first token frame");
        let first = String::from_utf8(first.to_vec()).unwrap();
        assert!(
            first.contains("event: response.created\n"),
            "first: {first}"
        );
        assert!(
            first.contains("event: response.output_text.delta\n"),
            "first: {first}"
        );
        assert!(first.contains(r#""delta":"Hel""#), "first: {first}");
        assert!(!first.contains("response.completed"), "first: {first}");

        sender
            .send(Ok(EngineEvent::Done {
                finish: "stop".to_owned(),
                prompt_tokens: 7,
                completion_tokens: 2,
                cached_tokens: 0,
                reasoning_tokens: 0,
            }))
            .unwrap();
        let rest = collect_stream_text(body).await;
        assert!(
            rest.contains("event: response.output_text.done\n"),
            "rest: {rest}"
        );
        assert!(rest.contains("event: response.completed\n"), "rest: {rest}");
        assert!(rest.contains(r#""total_tokens":9"#), "rest: {rest}");
    }

    #[tokio::test]
    async fn streaming_provider_service_errors_use_dialect_error_events() {
        let (state, senders, _tokens) = streaming_state(fixed_state());
        let response = post(
            router(state),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let sender = senders.lock().unwrap().take().unwrap();
        sender.send(Err(EngineServiceError::WorkerClosed)).unwrap();
        let text = collect_stream_text(response.into_body()).await;
        assert!(text.contains("event: error\n"), "body: {text}");
        assert!(
            text.contains("engine worker is not running"),
            "body: {text}"
        );

        let (state, senders, _tokens) = streaming_state(fixed_state());
        let response = post(
            router(state),
            "/v1/responses",
            r#"{"model":"qwen-test","input":"hi","stream":true}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let sender = senders.lock().unwrap().take().unwrap();
        sender.send(Err(EngineServiceError::WorkerClosed)).unwrap();
        let text = collect_stream_text(response.into_body()).await;
        assert!(text.contains("event: response.failed\n"), "body: {text}");
        assert!(
            text.contains("engine worker is not running"),
            "body: {text}"
        );
    }

    #[tokio::test]
    async fn streaming_provider_anthropic_cancels_on_body_drop() {
        let (state, senders, tokens) =
            streaming_state(fixed_state().with_auth(AuthState::default()));
        let response = post(
            router(state),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        let sender = senders.lock().unwrap().take().unwrap();
        let token = tokens.lock().unwrap().clone().unwrap();
        let mut body = response.into_body();
        sender
            .send(Ok(EngineEvent::Token {
                text: "x".to_owned(),
            }))
            .unwrap();
        let first = next_body_data(&mut body).await.expect("token frame");
        assert!(String::from_utf8(first.to_vec()).unwrap().contains("x"));
        drop(body);
        assert!(
            token.is_cancelled(),
            "dropping the body must cancel the turn"
        );
    }

    #[tokio::test]
    async fn streaming_provider_serves_anthropic_non_streaming_json() {
        let state = fixed_state().with_engine_stream(|_request, cancel| {
            let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
            tokio::spawn(async move {
                for event in mock_events() {
                    let _ = sender.send(Ok(event));
                }
            });
            EngineEventStream::from_receiver(receiver, cancel)
        });
        let response = post(
            router(state),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await;
        assert_eq!(body["type"], "message");
        assert_eq!(body["content"][0]["text"], "Hello");
        assert_eq!(body["usage"]["output_tokens"], 2);
    }

    fn request_id_header(response: &Response) -> String {
        response
            .headers()
            .get("request-id")
            .expect("request-id header")
            .to_str()
            .unwrap()
            .to_owned()
    }

    #[tokio::test]
    async fn anthropic_no_provider_503_uses_bitinf_error_envelope_and_request_id() {
        let response = post(
            router(fixed_state()),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let header_id = request_id_header(&response);
        assert!(header_id.starts_with("req_"), "header id: {header_id}");
        assert_eq!(header_id.len(), 16, "reference uses req_ + 12 hex chars");
        let body = json_body(response).await;
        assert_eq!(body["type"], "error");
        assert_eq!(body["request_id"], header_id);
        assert_eq!(body["error"]["type"], "service_unavailable");
        assert_eq!(body["error"]["code"], "engine_bridge_not_attached");
        assert_eq!(body["error"]["message"], "engine bridge not attached yet");
    }

    #[tokio::test]
    async fn anthropic_invalid_requests_are_400_wrapped_even_without_provider() {
        for raw in [
            "{",
            r#"{"model":"qwen-test"}"#,
            r#"{"model":"qwen-test","max_tokens":16,"messages":5}"#,
            r#"{"model":"qwen-test","max_tokens":16,"messages":[]}"#,
        ] {
            let response = post(router(fixed_state()), "/v1/messages", raw).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "body {raw}");
            let header_id = request_id_header(&response);
            assert!(header_id.starts_with("req_"), "body {raw}: {header_id}");
            assert_eq!(header_id.len(), 16, "body {raw}: {header_id}");
            let body = json_body(response).await;
            assert_eq!(body["type"], "error", "body {raw}: {body}");
            assert_eq!(body["request_id"], header_id, "body {raw}: {body}");
            assert_eq!(
                body["error"]["type"], "invalid_request_error",
                "body {raw}: {body}"
            );
            assert!(body["error"]["message"].is_string(), "body {raw}: {body}");
        }
    }

    #[tokio::test]
    async fn anthropic_auth_401_uses_bitinf_error_envelope_and_request_id() {
        let state = fixed_state().with_auth(AuthState::from_keys(["alpha"]));
        let response = post(
            router(state),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        let header_id = request_id_header(&response);
        assert!(header_id.starts_with("req_"), "header id: {header_id}");
        let body = json_body(response).await;
        assert_eq!(body["type"], "error");
        assert_eq!(body["request_id"], header_id);
        assert_eq!(body["error"]["type"], "authentication_error");
        assert_eq!(body["error"]["message"], "missing or wrong API key");
    }

    #[tokio::test]
    async fn anthropic_engine_500_error_is_wrapped_with_api_error_type() {
        let state = fixed_state().with_engine_events(|_| {
            vec![EngineEvent::Error {
                message: "boom".to_owned(),
                code: None,
            }]
        });
        let response = post(
            router(state),
            "/v1/messages",
            r#"{"model":"qwen-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let header_id = request_id_header(&response);
        let body = json_body(response).await;
        assert_eq!(body["type"], "error");
        assert_eq!(body["request_id"], header_id);
        assert_eq!(body["error"]["type"], "api_error");
        assert_eq!(body["error"]["message"], "boom");
    }

    #[tokio::test]
    async fn responses_route_errors_are_not_anthropic_wrapped() {
        let response = post(
            router(fixed_state()),
            "/v1/responses",
            r#"{"model":"qwen-test"}"#,
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(response.headers().get("request-id").is_none());
        let body = json_body(response).await;
        assert!(body.get("type").is_none());
        assert_eq!(body["error"]["type"], "service_unavailable");
    }

    fn with_stream(body: &Value) -> Value {
        let mut value = body.clone();
        value["stream"] = json!(true);
        value
    }

    fn scripted_state(text: &str, finish: &str) -> AppState {
        let text = text.to_string();
        let finish = finish.to_string();
        fixed_state().with_engine_events(move |_request| {
            vec![
                EngineEvent::Token { text: text.clone() },
                EngineEvent::Done {
                    finish: finish.clone(),
                    prompt_tokens: 3,
                    completion_tokens: 2,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
            ]
        })
    }

    const BASH_CALL: &str = "Running.\n\n<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n<parameter=timeout>\n5\n</parameter>\n</function>\n</tool_call>";

    #[tokio::test]
    async fn anthropic_json_and_stream_expose_tool_calls() {
        let body = json!({
            "model": "qwen-test",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "list files"}],
            "tools": [{"name": "Bash", "description": "Run a command.", "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
                "required": ["command"]
            }}]
        });
        let response = post(
            router(scripted_state(BASH_CALL, "stop")),
            "/v1/messages",
            &body.to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let message = json_body(response).await;
        assert_eq!(message["stop_reason"], "tool_use");
        let blocks = message["content"].as_array().unwrap();
        let text = blocks.iter().find(|block| block["type"] == "text").unwrap();
        assert_eq!(text["text"], "Running.\n\n");
        let tool_use = blocks
            .iter()
            .find(|block| block["type"] == "tool_use")
            .unwrap();
        assert_eq!(tool_use["id"], "call_1");
        assert_eq!(tool_use["name"], "Bash");
        assert_eq!(tool_use["input"], json!({"command": "ls", "timeout": 5}));

        let response = post(
            router(scripted_state(BASH_CALL, "stop")),
            "/v1/messages",
            &with_stream(&body).to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let raw = collect_stream_text(response.into_body()).await;
        assert!(raw.contains("\"type\":\"tool_use\""), "raw: {raw}");
        assert!(raw.contains("\"name\":\"Bash\""), "raw: {raw}");
        assert!(
            raw.contains("\"partial_json\":\"{\\\"command\\\":\\\"ls\\\",\\\"timeout\\\":5}\""),
            "raw: {raw}"
        );
        assert!(raw.contains("\"stop_reason\":\"tool_use\""), "raw: {raw}");
        assert!(raw.contains("Running."), "raw: {raw}");
        assert!(!raw.contains("<tool_call>"), "raw: {raw}");

        // Damaged argument JSON is recovered through lenient_json.
        let damaged = "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>";
        let response = post(
            router(scripted_state(damaged, "stop")),
            "/v1/messages",
            &body.to_string(),
        )
        .await;
        let message = json_body(response).await;
        let tool_use = message["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|block| block["type"] == "tool_use")
            .unwrap();
        assert_eq!(tool_use["input"], json!({"command": "ls"}));
    }

    #[tokio::test]
    async fn anthropic_tool_loop_runs_injected_registry() {
        let requests: Arc<Mutex<Vec<EngineRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&requests);
        let state = fixed_state().with_engine_events(move |request| {
            let index = {
                let mut requests = sink.lock().unwrap();
                requests.push(request.clone());
                requests.len()
            };
            let text = if index == 1 {
                "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
            } else {
                "final answer"
            };
            vec![
                EngineEvent::Token {
                    text: text.to_owned(),
                },
                EngineEvent::Done {
                    finish: "stop".to_owned(),
                    prompt_tokens: 3,
                    completion_tokens: 2,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
            ]
        });
        let handler: crate::tools::ToolHandler = Box::new(|_server, _tool, _arguments| {
            Ok(json!({"content": [{"type": "text", "text": "RESULT:42"}]}))
        });
        let mut registry = crate::tools::ToolRegistry::new().with_handler(handler);
        registry
            .register(
                crate::tools::ToolDefinition::new(
                    "lookup",
                    "",
                    json!({"type": "object", "properties": {"q": {"type": "string"}}}),
                )
                .unwrap(),
            )
            .unwrap();
        let state = state.with_tool_registry(Arc::new(registry));
        let response = post(
            router(state),
            "/v1/messages",
            &json!({
                "model": "qwen-test",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "look it up"}],
                "tools": [{"name": "lookup", "description": "", "input_schema": {
                    "type": "object", "properties": {"q": {"type": "string"}}
                }}]
            })
            .to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let message = json_body(response).await;
        assert_eq!(message["stop_reason"], "end_turn");
        assert_eq!(message["content"][0]["type"], "text");
        assert_eq!(message["content"][0]["text"], "final answer");
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(requests[1]
            .prompt
            .contains("<|im_start|>tool\nRESULT:42<|im_end|>"));
    }

    #[tokio::test]
    async fn responses_json_and_stream_expose_tool_calls() {
        let body = json!({
            "model": "qwen-test",
            "input": "look it up",
            "tools": [{"type": "function", "name": "lookup", "description": "", "parameters": {
                "type": "object", "properties": {"q": {"type": "string"}}
            }}]
        });
        let call = "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>";
        let response = post(
            router(scripted_state(call, "stop")),
            "/v1/responses",
            &body.to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let response_body = json_body(response).await;
        assert_eq!(response_body["status"], "completed");
        let items = response_body["output"].as_array().unwrap();
        let function_call = items
            .iter()
            .find(|item| item["type"] == "function_call")
            .unwrap();
        assert_eq!(function_call["name"], "lookup");
        assert_eq!(function_call["call_id"], "call_1");
        assert_eq!(function_call["arguments"], "{\"q\":\"x\"}");

        let response = post(
            router(scripted_state(call, "stop")),
            "/v1/responses",
            &with_stream(&body).to_string(),
        )
        .await;
        let raw = collect_stream_text(response.into_body()).await;
        assert!(raw.contains("\"type\":\"function_call\""), "raw: {raw}");
        assert!(
            raw.contains("response.function_call_arguments.delta"),
            "raw: {raw}"
        );
        assert!(
            raw.contains("response.function_call_arguments.done"),
            "raw: {raw}"
        );
        assert!(raw.contains("\"name\":\"lookup\""), "raw: {raw}");
        assert!(raw.contains("response.completed"), "raw: {raw}");
        assert!(!raw.contains("<tool_call>"), "raw: {raw}");
        assert!(!raw.contains("response.output_text.delta"), "raw: {raw}");
    }

    #[tokio::test]
    async fn responses_structured_output_validates_json_and_streams_errors() {
        let format = json!({
            "type": "json_schema",
            "name": "answer",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"],
                "additionalProperties": false
            }
        });
        let body = json!({
            "model": "qwen-test",
            "input": "give json",
            "text": {"format": format}
        });
        let response = post(
            router(scripted_state("{\"answer\":4}", "stop")),
            "/v1/responses",
            &body.to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let response_body = json_body(response).await;
        let output_text = response_body["output"]
            .as_array()
            .unwrap()
            .iter()
            .find_map(|item| item["content"][0]["text"].as_str())
            .unwrap();
        assert_eq!(output_text, "{\"answer\":4}");

        let response = post(
            router(scripted_state("no json", "stop")),
            "/v1/responses",
            &body.to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let error = json_body(response).await;
        assert_eq!(error["error"]["code"], "structured_output_failed");
        assert!(error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("did not return valid JSON"));

        let response = post(
            router(scripted_state("{\"answer\":\"4\"}", "stop")),
            "/v1/responses",
            &body.to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            json_body(response).await["error"]["code"],
            "structured_output_failed"
        );

        // Streaming invalid structured output fails without a text delta.
        let response = post(
            router(scripted_state("no json", "stop")),
            "/v1/responses",
            &with_stream(&body).to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let raw = collect_stream_text(response.into_body()).await;
        assert!(raw.contains("response.failed"), "raw: {raw}");
        assert!(raw.contains("structured_output_failed"), "raw: {raw}");
        assert!(!raw.contains("response.output_text.delta"), "raw: {raw}");

        // Streaming valid structured output emits the canonical JSON text.
        let response = post(
            router(scripted_state("{\"answer\":4}", "stop")),
            "/v1/responses",
            &with_stream(&body).to_string(),
        )
        .await;
        let raw = collect_stream_text(response.into_body()).await;
        assert!(raw.contains("response.output_text.delta"), "raw: {raw}");
        assert!(raw.contains("{\\\"answer\\\":4}"), "raw: {raw}");
        assert!(raw.contains("response.completed"), "raw: {raw}");
    }

    #[tokio::test]
    async fn responses_tool_loop_uses_injected_registry_and_without_it_returns_calls() {
        let requests: Arc<Mutex<Vec<EngineRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&requests);
        let state = fixed_state().with_engine_events(move |request| {
            let index = {
                let mut requests = sink.lock().unwrap();
                requests.push(request.clone());
                requests.len()
            };
            let text = if index == 1 {
                "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>"
            } else {
                "final answer"
            };
            vec![
                EngineEvent::Token {
                    text: text.to_owned(),
                },
                EngineEvent::Done {
                    finish: "stop".to_owned(),
                    prompt_tokens: 3,
                    completion_tokens: 2,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
            ]
        });
        let handler: crate::tools::ToolHandler = Box::new(|_server, _tool, _arguments| {
            Ok(json!({"content": [{"type": "text", "text": "RESULT:42"}]}))
        });
        let mut registry = crate::tools::ToolRegistry::new().with_handler(handler);
        registry
            .register(
                crate::tools::ToolDefinition::new(
                    "lookup",
                    "",
                    json!({"type": "object", "properties": {"q": {"type": "string"}}}),
                )
                .unwrap(),
            )
            .unwrap();
        let body = json!({
            "model": "qwen-test",
            "input": "look it up",
            "tools": [{"type": "function", "name": "lookup", "description": "", "parameters": {
                "type": "object", "properties": {"q": {"type": "string"}}
            }}]
        });
        let response = post(
            router(state.with_tool_registry(Arc::new(registry))),
            "/v1/responses",
            &body.to_string(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let response_body = json_body(response).await;
        let output_text = response_body["output"]
            .as_array()
            .unwrap()
            .iter()
            .find_map(|item| item["content"][0]["text"].as_str())
            .unwrap();
        assert_eq!(output_text, "final answer");
        let requests = requests.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(requests[1]
            .prompt
            .contains("<|im_start|>tool\nRESULT:42<|im_end|>"));
    }
}
