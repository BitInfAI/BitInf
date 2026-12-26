//! Typed JSON API routes used by the Web UI.
//!
//! Reference surface (reference `terminal/serve/web/app.js`, `monitor.js`,
//! `experts.js`): `GET/POST /config`, `GET/POST /settings`, `GET /mcp`,
//! `GET /api/expert-heat`, monitor request data (`GET /api/requests`) and
//! `POST /v1/images/generations`. reference serves `/api-monitor` as static HTML
//! (kept by [`crate::web_ui`]); this module leaves that route alone.
//!
//! Data that requires a running engine/run config/tool registry is supplied by
//! the injectable [`WebApiProvider`] on [`AppState::web_api`]. Routes that have
//! meaningful empty defaults in reference keep them without a provider
//! (`/settings`, `/mcp`, `/api/expert-heat`, `/api/requests`,
//! `/v1/images/status`); routes that need configuration or a tool registry
//! answer `503` with a typed error (`/config`, `POST /settings`, `/mcp/call`,
//! `POST /v1/images/generations`).

use std::sync::Arc;

use axum::{
    body::Bytes,
    extract::{Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::lifecycle_routes::EngineStatus;
use crate::monitor::{MonitorSnapshot, RecentRequest, HISTORY_LIMIT};
use crate::server::AppState;
use crate::tools::{RegisteredTool, ToolCall, ToolRegistry};

/// Default reference MCP settings exposed by `GET /mcp`.
pub const MCP_DEFAULT_TIMEOUT_S: f64 = 60.0;
/// Default reference `max_result_chars`.
pub const MCP_DEFAULT_MAX_RESULT_CHARS: usize = 20_000;

/// Error returned by a [`WebApiProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebApiError {
    pub status: u16,
    pub error_type: String,
    pub message: String,
    pub code: Option<String>,
}

impl WebApiError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            error_type: "invalid_request_error".to_owned(),
            message: message.into(),
            code: None,
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: 404,
            error_type: "not_found_error".to_owned(),
            message: message.into(),
            code: None,
        }
    }

    pub fn unavailable(message: impl Into<String>) -> Self {
        Self {
            status: 503,
            error_type: "service_unavailable".to_owned(),
            message: message.into(),
            code: None,
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            error_type: "server_error".to_owned(),
            message: message.into(),
            code: None,
        }
    }

    pub fn with_code(mut self, code: impl Into<String>) -> Self {
        self.code = Some(code.into());
        self
    }

    pub fn envelope(&self) -> WebApiErrorEnvelope {
        WebApiErrorEnvelope {
            error: WebApiErrorBody {
                message: self.message.clone(),
                error_type: self.error_type.clone(),
                code: self.code.clone(),
            },
        }
    }

    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, Json(self.envelope())).into_response()
    }
}

/// Error envelope shared by the web API routes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebApiErrorEnvelope {
    pub error: WebApiErrorBody,
}

/// `error` member of [`WebApiErrorEnvelope`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebApiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

// ---------------------------------------------------------------------------
// Config / settings
// ---------------------------------------------------------------------------

/// One editable key of the run config (`runconfig.view`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConfigKeyView {
    pub key: String,
    pub value: Value,
    #[serde(default)]
    pub help: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choices: Option<Vec<String>>,
}

/// `GET /config` response: `{file, keys, note}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeConfigView {
    pub file: String,
    pub keys: Vec<ConfigKeyView>,
    pub note: String,
}

impl RuntimeConfigView {
    /// Empty view used by tests/fixtures.
    pub fn empty(file: impl Into<String>) -> Self {
        Self {
            file: file.into(),
            keys: Vec::new(),
            note: "Saved to the run config; used from the next start of the model.".to_owned(),
        }
    }
}

/// `POST /config` response: the config view plus changed keys.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeConfigUpdate {
    pub file: String,
    pub keys: Vec<ConfigKeyView>,
    pub note: String,
    pub changed: Vec<String>,
}

impl RuntimeConfigUpdate {
    pub fn from_view(view: RuntimeConfigView, changed: Vec<String>) -> Self {
        Self {
            file: view.file,
            keys: view.keys,
            note: view.note,
            changed,
        }
    }
}

/// `GET /settings` / `POST /settings` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettingsView {
    pub shared: bool,
    pub defaults: Value,
}

impl Default for SettingsView {
    fn default() -> Self {
        Self {
            shared: false,
            defaults: json!({}),
        }
    }
}

// ---------------------------------------------------------------------------
// MCP
// ---------------------------------------------------------------------------

/// Tools/settings part of reference's `GET /mcp`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpSettings {
    pub timeout_s: f64,
    pub max_result_chars: usize,
    pub max_rounds: usize,
}

impl Default for McpSettings {
    fn default() -> Self {
        Self {
            timeout_s: MCP_DEFAULT_TIMEOUT_S,
            max_result_chars: MCP_DEFAULT_MAX_RESULT_CHARS,
            max_rounds: 8,
        }
    }
}

/// One tool advertised by an MCP server.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolInfo {
    pub name: String,
    pub tool: String,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_schema: Option<Value>,
}

/// One MCP server entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpServerInfo {
    pub name: String,
    pub transport: String,
    pub status: String,
    pub error: Option<String>,
    pub info: Option<Value>,
    pub tools: Vec<McpToolView>,
}

/// Tool entry inside [`McpServerInfo`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolView {
    pub name: String,
    pub tool: String,
    pub description: String,
}

/// `GET /mcp` response.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct McpStatusView {
    pub servers: Vec<McpServerInfo>,
    pub tools: usize,
    pub settings: McpSettings,
}

/// `GET /mcp/tools` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpToolList {
    pub tools: Vec<McpToolInfo>,
}

/// `POST /mcp/call` request.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct McpCallRequest {
    #[serde(default, alias = "tool")]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<Value>,
    #[serde(default)]
    pub id: Option<String>,
}

/// `POST /mcp/call` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct McpCallResponse {
    pub call_id: Option<String>,
    pub name: String,
    pub content: String,
    pub structured_content: Option<Value>,
    pub images: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_content: Option<Vec<Value>>,
    pub is_error: bool,
    pub truncated: bool,
    pub full_chars: usize,
}

fn tool_view(tool: &RegisteredTool) -> McpToolInfo {
    McpToolInfo {
        name: tool.model_name.clone(),
        tool: tool.remote_name.clone(),
        description: tool.definition.description.chars().take(300).collect(),
        server: tool.server.clone(),
        input_schema: Some(tool.definition.parameters.clone()),
    }
}

fn mcp_status(registry: Option<&ToolRegistry>) -> McpStatusView {
    let Some(registry) = registry else {
        return McpStatusView::default();
    };
    let mut servers: Vec<McpServerInfo> = Vec::new();
    for tool in registry.tools() {
        let server_name = tool.server.clone().unwrap_or_else(|| "local".to_owned());
        let view = McpToolView {
            name: tool.model_name.clone(),
            tool: tool.remote_name.clone(),
            description: tool.definition.description.chars().take(300).collect(),
        };
        if let Some(server) = servers.iter_mut().find(|server| server.name == server_name) {
            server.tools.push(view);
        } else {
            let transport = registry
                .server_transport(&server_name)
                .unwrap_or("local")
                .to_owned();
            let info = registry.server_info(&server_name).cloned();
            servers.push(McpServerInfo {
                name: server_name,
                transport,
                status: "ready".to_owned(),
                error: None,
                info,
                tools: vec![view],
            });
        }
    }
    for (name, error) in registry.server_errors() {
        if !servers.iter().any(|server| server.name == *name) {
            servers.push(McpServerInfo {
                name: name.clone(),
                transport: registry
                    .server_transport(name)
                    .unwrap_or("local")
                    .to_owned(),
                status: "failed".to_owned(),
                error: Some(error.clone()),
                info: registry.server_info(name).cloned(),
                tools: Vec::new(),
            });
        }
    }
    McpStatusView {
        servers,
        tools: registry.tools().len(),
        settings: McpSettings {
            timeout_s: MCP_DEFAULT_TIMEOUT_S,
            max_result_chars: MCP_DEFAULT_MAX_RESULT_CHARS,
            max_rounds: registry.max_rounds(),
        },
    }
}

// ---------------------------------------------------------------------------
// Expert heat / monitor telemetry / images
// ---------------------------------------------------------------------------

/// Saved expert profile (reference `expert_heat.parse` shape).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertHeatProfile {
    pub every_min: Option<f64>,
    pub saved_at: Option<f64>,
    pub layers: u32,
    pub experts: u32,
    pub ranked: u32,
    pub rank: Vec<i32>,
}

/// Expert-cache residency facts derived from the monitor snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertCacheInfo {
    pub slots: Option<f64>,
    pub experts: Option<f64>,
    pub fraction: Option<f64>,
    pub percent: Option<f64>,
    pub percent_text: String,
    pub cache_mib: Option<f64>,
    pub cache_gib: Option<f64>,
}

impl Default for ExpertCacheInfo {
    fn default() -> Self {
        Self {
            slots: None,
            experts: None,
            fraction: None,
            percent: None,
            percent_text: "--".to_owned(),
            cache_mib: None,
            cache_gib: None,
        }
    }
}

/// `GET /api/expert-heat` response: saved ranks when configured plus cache
/// residency from the monitor snapshot.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExpertHeatView {
    pub configured: bool,
    pub every_min: Option<f64>,
    pub saved_at: Option<f64>,
    pub layers: Option<u32>,
    pub experts: Option<u32>,
    pub ranked: Option<u32>,
    pub rank: Vec<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub cache: ExpertCacheInfo,
}

/// `GET /api/requests` response (monitor history).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RequestsView {
    pub requests: Vec<RecentRequest>,
    pub retention: usize,
    pub persistent: bool,
    pub loaded: bool,
    pub auto_load: bool,
}

/// Typed status/monitor telemetry (`GET /stats`, `GET /api/monitor/status`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TelemetryView {
    pub service: String,
    pub model: String,
    pub version: String,
    pub started: u64,
    pub uptime_s: u64,
    pub engine_attached: bool,
    pub loaded: bool,
    pub lifecycle: Option<EngineStatus>,
    pub monitor: MonitorSnapshot,
}

/// Image-generation status placeholder (`GET /v1/images/status`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageGenerationStatus {
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_policy: Option<String>,
    #[serde(default)]
    pub images: u64,
    #[serde(default)]
    pub jobs: u64,
    #[serde(default)]
    pub failed: u64,
    #[serde(default)]
    pub seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last: Option<Value>,
}

impl Default for ImageGenerationStatus {
    fn default() -> Self {
        Self {
            enabled: false,
            model: None,
            backend: None,
            quant: None,
            gpu_policy: None,
            images: 0,
            jobs: 0,
            failed: 0,
            seconds: 0.0,
            step: None,
            steps: None,
            last: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Injectable provider
// ---------------------------------------------------------------------------

/// Injectable source for Web UI data (run config, shared settings, expert
/// profile, monitor snapshot, image generation). Every method has a safe
/// default so tests and minimal hosts implement only what they have.
pub trait WebApiProvider: Send + Sync {
    fn config(&self) -> Result<RuntimeConfigView, WebApiError> {
        Err(WebApiError::unavailable("runtime config is not attached")
            .with_code("runtime_config_unavailable"))
    }

    fn update_config(&self, _set: &Map<String, Value>) -> Result<RuntimeConfigUpdate, WebApiError> {
        Err(WebApiError::unavailable("runtime config is not attached")
            .with_code("runtime_config_unavailable"))
    }

    fn settings(&self) -> SettingsView {
        SettingsView::default()
    }

    fn update_settings(&self, _defaults: Option<Value>) -> Result<SettingsView, WebApiError> {
        Err(WebApiError::unavailable("settings store is not attached")
            .with_code("settings_unavailable"))
    }

    fn expert_profile(&self) -> Option<ExpertHeatProfile> {
        None
    }

    fn monitor(&self) -> MonitorSnapshot {
        MonitorSnapshot::default()
    }

    fn images_status(&self) -> ImageGenerationStatus {
        ImageGenerationStatus::default()
    }

    fn generate_image(&self, _request: &Value) -> Result<Value, WebApiError> {
        Err(
            WebApiError::unavailable("image generation is not set up on this server")
                .with_code("images_not_set_up"),
        )
    }
}

/// Shared provider handle stored on [`AppState::web_api`].
pub type WebApiProviderHandle = Arc<dyn WebApiProvider>;

fn provider(state: &AppState) -> Option<&WebApiProviderHandle> {
    state.web_api.as_ref()
}

fn parse_object(value: &Value, what: &str) -> Result<Map<String, Value>, WebApiError> {
    value
        .as_object()
        .cloned()
        .ok_or_else(|| WebApiError::bad_request(format!("{what} must be a JSON object")))
}

fn parse_json(body: &[u8]) -> Result<Value, WebApiError> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(json!({}));
    }
    serde_json::from_slice(body)
        .map_err(|error| WebApiError::bad_request(format!("invalid JSON body: {error}")))
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// `GET /config`.
pub async fn config_get_handler(State(state): State<AppState>) -> Response {
    let Some(provider) = provider(&state) else {
        return WebApiError::unavailable("runtime config is not attached")
            .with_code("runtime_config_unavailable")
            .into_response();
    };
    match provider.config() {
        Ok(view) => (StatusCode::OK, Json(view)).into_response(),
        Err(error) => error.into_response(),
    }
}

/// `POST /config` with `{"set": {"<key>": <value>, ...}}`.
pub async fn config_post_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let value = match parse_json(&body) {
        Ok(value) => value,
        Err(error) => return error.into_response(),
    };
    let object = match parse_object(&value, "the body") {
        Ok(object) => object,
        Err(error) => return error.into_response(),
    };
    let Some(set) = object.get("set").and_then(Value::as_object) else {
        return WebApiError::bad_request("send {\"set\": {\"<key>\": <value or null>, ...}}")
            .into_response();
    };
    if set.is_empty() {
        return WebApiError::bad_request("send {\"set\": {\"<key>\": <value or null>, ...}}")
            .into_response();
    }
    let Some(provider) = provider(&state) else {
        return WebApiError::unavailable("runtime config is not attached")
            .with_code("runtime_config_unavailable")
            .into_response();
    };
    match provider.update_config(set) {
        Ok(update) => (StatusCode::OK, Json(update)).into_response(),
        Err(error) => error.into_response(),
    }
}

/// `GET /settings`.
pub async fn settings_get_handler(State(state): State<AppState>) -> Response {
    let view = provider(&state)
        .map(|provider| provider.settings())
        .unwrap_or_default();
    (StatusCode::OK, Json(view)).into_response()
}

/// `POST /settings` with `{"defaults": {...}}` or `{"defaults": null}`.
pub async fn settings_post_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let value = match parse_json(&body) {
        Ok(value) => value,
        Err(error) => return error.into_response(),
    };
    let object = match parse_object(&value, "the body") {
        Ok(object) => object,
        Err(error) => return error.into_response(),
    };
    let Some(defaults) = object.get("defaults") else {
        return WebApiError::bad_request(
            "the body must be {\"defaults\": {...}} to set them, or {\"defaults\": null} to clear them",
        )
        .into_response();
    };
    let defaults = match defaults {
        Value::Null => None,
        Value::Object(map) => Some(Value::Object(map.clone())),
        _ => {
            return WebApiError::bad_request(
                "the body must be {\"defaults\": {...}} to set them, or {\"defaults\": null} to clear them",
            )
            .into_response()
        }
    };
    let Some(provider) = provider(&state) else {
        // reference's settings view is valid without a store: report the
        // baseline default shape (shared false, empty defaults).
        return (
            StatusCode::OK,
            Json(serde_json::json!({"shared": false, "defaults": {}})),
        )
            .into_response();
    };
    match provider.update_settings(defaults) {
        Ok(view) => (StatusCode::OK, Json(view)).into_response(),
        Err(error) => error.into_response(),
    }
}

/// `GET /mcp`: servers, their tool lists and settings.
pub async fn mcp_status_handler(State(state): State<AppState>) -> Response {
    let registry = state.tools.as_deref();
    (StatusCode::OK, Json(mcp_status(registry))).into_response()
}

/// `GET /mcp/tools`: flat tool list.
pub async fn mcp_tools_handler(State(state): State<AppState>) -> Response {
    let tools = state
        .tools
        .as_deref()
        .map(|registry| registry.tools().iter().map(tool_view).collect())
        .unwrap_or_default();
    (StatusCode::OK, Json(McpToolList { tools })).into_response()
}

/// `POST /mcp/call` with `{"name": "...", "arguments": {...}}`.
pub async fn mcp_call_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let value = match parse_json(&body) {
        Ok(value) => value,
        Err(error) => return error.into_response(),
    };
    let raw: McpCallRequest = match serde_json::from_value(value) {
        Ok(raw) => raw,
        Err(error) => {
            return WebApiError::bad_request(format!("invalid request body: {error}"))
                .into_response()
        }
    };
    let Some(name) = raw
        .name
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
    else {
        return WebApiError::bad_request("name must be a non-empty string").into_response();
    };
    let arguments = match raw.arguments.unwrap_or_else(|| json!({})) {
        Value::Object(map) => map,
        _ => return WebApiError::bad_request("arguments must be a JSON object").into_response(),
    };
    let Some(registry) = state.tools.as_ref() else {
        return WebApiError::unavailable("tool registry is not attached")
            .with_code("tool_registry_not_attached")
            .into_response();
    };
    if registry.route(name).is_none() {
        return WebApiError::not_found(format!("there is no tool named '{name}'"))
            .with_code("tool_not_found")
            .into_response();
    }
    let call = ToolCall {
        id: raw.id,
        name: name.to_owned(),
        arguments,
    };
    let result = registry.call(&call);
    let model_content = result.model_content();
    let response = McpCallResponse {
        call_id: result.call_id,
        name: result.name,
        content: result.content,
        structured_content: result.structured_content,
        images: result.images,
        model_content,
        is_error: result.is_error,
        truncated: result.truncated,
        full_chars: result.full_chars,
    };
    (StatusCode::OK, Json(response)).into_response()
}

fn cache_info(monitor: &MonitorSnapshot) -> ExpertCacheInfo {
    let residency = &monitor.engine.expert_residency;
    ExpertCacheInfo {
        slots: monitor.engine.expert_slots.or(residency.slots),
        experts: monitor.engine.experts.or(residency.experts),
        fraction: residency.fraction,
        percent: residency.percent,
        percent_text: residency.percent_text(),
        cache_mib: monitor.engine.expert_cache_mib,
        cache_gib: monitor.engine.expert_cache_gib,
    }
}

/// `GET /api/expert-heat`: saved ranks when available, plus expert-cache
/// residency/cache info from the monitor snapshot.
pub async fn expert_heat_handler(State(state): State<AppState>) -> Response {
    let monitor = provider(&state)
        .map(|provider| provider.monitor())
        .unwrap_or_default();
    let profile = provider(&state).and_then(|provider| provider.expert_profile());
    let cache = cache_info(&monitor);
    let view = match profile {
        Some(profile) => ExpertHeatView {
            configured: true,
            every_min: profile.every_min,
            saved_at: profile.saved_at,
            layers: Some(profile.layers),
            experts: Some(profile.experts),
            ranked: Some(profile.ranked),
            rank: profile.rank,
            error: None,
            cache,
        },
        None => ExpertHeatView {
            cache,
            ..ExpertHeatView::default()
        },
    };
    (StatusCode::OK, Json(view)).into_response()
}

/// `GET /api/requests[?id=...]`: recent monitor request rows.
pub async fn requests_handler(
    State(state): State<AppState>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Response {
    if query.get("id").is_some_and(|id| !id.is_empty()) {
        return WebApiError::not_found("request no longer retained").into_response();
    }
    let monitor = provider(&state)
        .map(|provider| provider.monitor())
        .unwrap_or_default();
    let loaded = state
        .lifecycle
        .as_ref()
        .and_then(|lifecycle| lifecycle.status().ok())
        .is_some_and(|status| status.loaded);
    let view = RequestsView {
        requests: monitor.recent,
        retention: HISTORY_LIMIT,
        persistent: false,
        loaded,
        auto_load: false,
    };
    (StatusCode::OK, Json(view)).into_response()
}

fn telemetry(state: &AppState) -> TelemetryView {
    let now = now_unix();
    let lifecycle = state
        .lifecycle
        .as_ref()
        .and_then(|lifecycle| lifecycle.status().ok());
    let monitor = provider(state)
        .map(|provider| provider.monitor())
        .unwrap_or_default();
    TelemetryView {
        service: state.service.clone(),
        model: state.model.clone(),
        version: state.version.clone(),
        started: state.started_at,
        uptime_s: now.saturating_sub(state.started_at),
        engine_attached: state.engine_events.is_some() || state.engine_stream.is_some(),
        loaded: lifecycle.as_ref().is_some_and(|status| status.loaded),
        lifecycle,
        monitor,
    }
}

/// `GET /stats` and `GET /api/monitor/status`: typed status/monitor telemetry.
pub async fn stats_handler(State(state): State<AppState>) -> Response {
    (StatusCode::OK, Json(telemetry(&state))).into_response()
}

/// `GET /v1/images/status`: image-generation status placeholder.
pub async fn image_status_handler(State(state): State<AppState>) -> Response {
    let status = provider(&state)
        .map(|provider| provider.images_status())
        .unwrap_or_default();
    (StatusCode::OK, Json(status)).into_response()
}

/// `POST /v1/images/generations`: typed placeholder until an image backend is
/// injected through [`WebApiProvider::generate_image`].
pub async fn image_generations_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let value = match parse_json(&body) {
        Ok(value) => value,
        Err(error) => return error.into_response(),
    };
    if !value.is_object() {
        return WebApiError::bad_request("the body must be a JSON object").into_response();
    }
    let prompt_ok = value
        .get("prompt")
        .and_then(Value::as_str)
        .is_some_and(|prompt| !prompt.trim().is_empty());
    if !prompt_ok {
        return WebApiError::bad_request("prompt must be a non-empty string").into_response();
    }
    let Some(provider) = provider(&state) else {
        return WebApiError::unavailable("image generation is not set up on this server")
            .with_code("images_not_set_up")
            .into_response();
    };
    if !provider.images_status().enabled {
        return WebApiError::unavailable("image generation is not set up on this server")
            .with_code("images_not_set_up")
            .into_response();
    }
    match provider.generate_image(&value) {
        Ok(result) => (StatusCode::OK, Json(result)).into_response(),
        Err(error) => error.into_response(),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use axum::body::{to_bytes, Body};
    use axum::http::{header, Request};
    use axum::Router;
    use tower::ServiceExt;

    use crate::lifecycle_routes::LifecycleError;
    use crate::middleware::AuthState;
    use crate::monitor::{EngineSnapshot, MonitorSnapshot, RecentRequest};
    use crate::server::router;
    use crate::tools::ToolDefinition;

    struct MockWebApi {
        config: RuntimeConfigView,
        settings: Mutex<SettingsView>,
        profile: Option<ExpertHeatProfile>,
        monitor: MonitorSnapshot,
        images: ImageGenerationStatus,
        last_config_set: Mutex<Option<Map<String, Value>>>,
        last_settings: Mutex<Option<Option<Value>>>,
    }

    impl MockWebApi {
        fn new() -> Self {
            Self {
                config: RuntimeConfigView {
                    file: "run.json".to_owned(),
                    keys: vec![ConfigKeyView {
                        key: "temperature".to_owned(),
                        value: json!(0.2),
                        help: "sampling temperature".to_owned(),
                        kind: "number".to_owned(),
                        choices: None,
                    }],
                    note: RuntimeConfigView::empty("run.json").note,
                },
                settings: Mutex::new(SettingsView {
                    shared: true,
                    defaults: json!({"temperature": 0.7}),
                }),
                profile: Some(ExpertHeatProfile {
                    every_min: Some(5.0),
                    saved_at: Some(1_700_000_000.0),
                    layers: 2,
                    experts: 4,
                    ranked: 3,
                    rank: vec![0, -1, 1, -1, 2, -1, -1, -1],
                }),
                monitor: MonitorSnapshot {
                    engine: EngineSnapshot {
                        expert_slots: Some(2.0),
                        experts: Some(8.0),
                        expert_cache_mib: Some(256.0),
                        expert_cache_gib: Some(0.25),
                        expert_residency: crate::monitor::ExpertResidency::from_counts(
                            Some(2.0),
                            Some(8.0),
                        ),
                        ..Default::default()
                    },
                    recent: vec![RecentRequest {
                        time: Some(1_700_000_001.0),
                        state: "Done".to_owned(),
                        prompt_tokens: Some(10.0),
                        reused_tokens: Some(2.0),
                        output_tokens: Some(5.0),
                        tps: Some(20.0),
                        duration_s: Some(0.25),
                    }],
                    ..Default::default()
                },
                images: ImageGenerationStatus {
                    enabled: true,
                    model: Some("image-test".to_owned()),
                    backend: Some("fake".to_owned()),
                    quant: None,
                    gpu_policy: Some("keep".to_owned()),
                    images: 3,
                    jobs: 2,
                    failed: 0,
                    seconds: 1.5,
                    step: None,
                    steps: None,
                    last: None,
                },
                last_config_set: Mutex::new(None),
                last_settings: Mutex::new(None),
            }
        }
    }

    impl WebApiProvider for MockWebApi {
        fn config(&self) -> Result<RuntimeConfigView, WebApiError> {
            Ok(self.config.clone())
        }

        fn update_config(
            &self,
            set: &Map<String, Value>,
        ) -> Result<RuntimeConfigUpdate, WebApiError> {
            *self.last_config_set.lock().unwrap() = Some(set.clone());
            let mut view = self.config.clone();
            let mut changed = Vec::new();
            for (key, value) in set {
                if let Some(entry) = view.keys.iter_mut().find(|entry| &entry.key == key) {
                    entry.value = value.clone();
                }
                changed.push(key.clone());
            }
            Ok(RuntimeConfigUpdate::from_view(view, changed))
        }

        fn settings(&self) -> SettingsView {
            self.settings.lock().unwrap().clone()
        }

        fn update_settings(&self, defaults: Option<Value>) -> Result<SettingsView, WebApiError> {
            *self.last_settings.lock().unwrap() = Some(defaults.clone());
            let shared = defaults.is_some();
            let view = SettingsView {
                shared,
                defaults: defaults.unwrap_or_else(|| json!({})),
            };
            *self.settings.lock().unwrap() = view.clone();
            Ok(view)
        }

        fn expert_profile(&self) -> Option<ExpertHeatProfile> {
            self.profile.clone()
        }

        fn monitor(&self) -> MonitorSnapshot {
            self.monitor.clone()
        }

        fn images_status(&self) -> ImageGenerationStatus {
            self.images.clone()
        }

        fn generate_image(&self, request: &Value) -> Result<Value, WebApiError> {
            Ok(json!({
                "created": 1_700_000_002_u64,
                "data": [{"b64_json": "ZmFrZQ==", "revised_prompt": request["prompt"]}],
            }))
        }
    }

    struct MockLifecycle;

    impl crate::lifecycle_routes::LifecycleController for MockLifecycle {
        fn status(&self) -> Result<EngineStatus, LifecycleError> {
            Ok(EngineStatus {
                loaded: true,
                busy: false,
                queued: 0,
                model: Some("unknown".to_owned()),
                engine: Some("mock".to_owned()),
            })
        }

        fn load(&self, _model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
            self.status()
        }

        fn unload(&self, _model: Option<&str>) -> Result<EngineStatus, LifecycleError> {
            self.status()
        }
    }

    fn fixed_state() -> AppState {
        AppState::new("bitinf", "unknown", "0.1.0", 1_700_000_000)
    }

    async fn call(app: Router, method: &str, uri: &str, body: &str, key: Option<&str>) -> Response {
        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(key) = key {
            builder = builder.header("x-api-key", key);
        }
        app.oneshot(builder.body(Body::from(body.to_owned())).unwrap())
            .await
            .unwrap()
    }

    async fn json(response: Response) -> Value {
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    #[tokio::test]
    async fn config_get_post_and_unavailable_defaults() {
        let provider = Arc::new(MockWebApi::new());
        let state = fixed_state().with_web_api_provider(provider.clone());
        let response = call(router(state.clone()), "GET", "/config", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["file"], "run.json");
        assert_eq!(body["keys"][0]["key"], "temperature");
        assert_eq!(body["keys"][0]["value"], 0.2);
        assert_eq!(body["keys"][0]["kind"], "number");
        assert!(body["note"].is_string());

        let response = call(
            router(state.clone()),
            "POST",
            "/config",
            r#"{"set":{"temperature":0.5}}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["changed"], json!(["temperature"]));
        assert_eq!(body["keys"][0]["value"], 0.5);
        assert_eq!(
            provider.last_config_set.lock().unwrap().clone().unwrap()["temperature"],
            0.5
        );

        for raw in ["{", "[]", r#"{"set":{}}"#, r#"{"set":5}"#] {
            let response = call(router(state.clone()), "POST", "/config", raw, None).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "body: {raw}");
            assert_eq!(
                json(response).await["error"]["type"],
                "invalid_request_error"
            );
        }

        let response = call(router(fixed_state()), "GET", "/config", "", None).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let body = json(response).await;
        assert_eq!(
            body["error"]["message"],
            "this server was started without a run config"
        );

        let response = call(
            router(fixed_state()),
            "POST",
            "/config",
            r#"{"set":{"temperature":0.5}}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn settings_keep_baseline_defaults_and_update_roundtrip() {
        let response = call(router(fixed_state()), "GET", "/settings", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            json(response).await,
            json!({"shared": false, "defaults": {}})
        );

        let provider = Arc::new(MockWebApi::new());
        let state = fixed_state().with_web_api_provider(provider.clone());
        let response = call(router(state.clone()), "GET", "/settings", "", None).await;
        let body = json(response).await;
        assert_eq!(body["shared"], true);
        assert_eq!(body["defaults"]["temperature"], 0.7);

        let response = call(
            router(state.clone()),
            "POST",
            "/settings",
            r#"{"defaults":null}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            json(response).await,
            json!({"shared": false, "defaults": {}})
        );

        let response = call(
            router(state.clone()),
            "POST",
            "/settings",
            r#"{"defaults":{"temperature":0.9}}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            json(response).await,
            json!({"shared": true, "defaults": {"temperature": 0.9}})
        );
        for raw in [r#"{}"#, r#"{"defaults":5}"#, "{"] {
            let response = call(router(state.clone()), "POST", "/settings", raw, None).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        }
        let response = call(
            router(fixed_state()),
            "POST",
            "/settings",
            r#"{"defaults":{}}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            json(response).await,
            json!({"shared": false, "defaults": {}})
        );
    }

    fn tool_registry() -> Arc<ToolRegistry> {
        let mut registry = ToolRegistry::new()
            .with_max_rounds(3)
            .with_handler(Box::new(|server, tool, arguments| {
                assert_eq!(server, "demo");
                assert_eq!(tool, "echo");
                Ok(json!({"content": [{"type": "text", "text": format!("hi {}", arguments["q"])}]}))
            }));
        registry
            .register_server_tool(
                "demo",
                ToolDefinition::new(
                    "echo",
                    "Echo a value",
                    json!({"type": "object", "properties": {"q": {"type": "string"}}}),
                )
                .unwrap(),
            )
            .unwrap();
        registry
            .register(
                ToolDefinition::new(
                    "local_tool",
                    "A local tool",
                    json!({"type": "object", "properties": {}}),
                )
                .unwrap(),
            )
            .unwrap();
        Arc::new(registry)
    }

    #[tokio::test]
    async fn mcp_status_tools_and_call_use_the_injected_registry() {
        let state = fixed_state().with_tool_registry(tool_registry());
        let response = call(router(state.clone()), "GET", "/mcp", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["tools"], 2);
        assert_eq!(body["settings"]["timeout_s"], 60.0);
        assert_eq!(body["settings"]["max_result_chars"], 20_000);
        assert_eq!(body["settings"]["max_rounds"], 3);
        let demo = body["servers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|server| server["name"] == "demo")
            .unwrap();
        assert_eq!(demo["transport"], "local");
        assert_eq!(demo["status"], "ready");
        assert_eq!(demo["tools"][0]["name"], "demo__echo");
        assert_eq!(demo["tools"][0]["tool"], "echo");
        assert_eq!(demo["tools"][0]["description"], "Echo a value");

        let response = call(router(state.clone()), "GET", "/mcp/tools", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert!(tools.iter().any(|tool| tool["name"] == "local_tool"));
        assert!(tools.iter().any(|tool| tool["name"] == "demo__echo"));

        let response = call(
            router(state.clone()),
            "POST",
            "/mcp/call",
            r#"{"name":"demo__echo","id":"call_1","arguments":{"q":"world"}}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["call_id"], "call_1");
        assert_eq!(body["name"], "demo__echo");
        assert_eq!(body["content"], r#"hi "world""#);
        assert_eq!(body["is_error"], false);
        assert_eq!(body["truncated"], false);

        let response = call(
            router(state.clone()),
            "POST",
            "/mcp/call",
            r#"{"name":"missing","arguments":{}}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(json(response).await["error"]["code"], "tool_not_found");

        for raw in [
            "{",
            r#"{"arguments":{}}"#,
            r#"{"name":"local_tool","arguments":[]}"#,
        ] {
            let response = call(router(state.clone()), "POST", "/mcp/call", raw, None).await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "body: {raw}");
        }

        // No registry: list keeps reference's empty default, call is 503.
        let response = call(router(fixed_state()), "GET", "/mcp", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["servers"], json!([]));
        assert_eq!(body["tools"], 0);
        let response = call(
            router(fixed_state()),
            "POST",
            "/mcp/call",
            r#"{"name":"anything"}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            json(response).await["error"]["code"],
            "tool_registry_not_attached"
        );
    }

    #[tokio::test]
    async fn expert_heat_combines_profile_and_monitor_cache_info() {
        let state = fixed_state().with_web_api_provider(Arc::new(MockWebApi::new()));
        let response = call(router(state), "GET", "/api/expert-heat", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["configured"], true);
        assert_eq!(body["every_min"], 5.0);
        assert_eq!(body["saved_at"], 1_700_000_000.0);
        assert_eq!(body["layers"], 2);
        assert_eq!(body["experts"], 4);
        assert_eq!(body["ranked"], 3);
        assert_eq!(body["rank"], json!([0, -1, 1, -1, 2, -1, -1, -1]));
        assert_eq!(body["cache"]["slots"], 2.0);
        assert_eq!(body["cache"]["experts"], 8.0);
        assert_eq!(body["cache"]["fraction"], 0.25);
        assert_eq!(body["cache"]["percent"], 25.0);
        assert_eq!(body["cache"]["percent_text"], "25%");
        assert_eq!(body["cache"]["cache_mib"], 256.0);
        assert_eq!(body["cache"]["cache_gib"], 0.25);

        let response = call(router(fixed_state()), "GET", "/api/expert-heat", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["configured"], false);
        assert_eq!(body["rank"], json!([]));
        assert_eq!(body["cache"]["percent_text"], "--");
        assert!(body["cache"]["slots"].is_null());
    }

    #[tokio::test]
    async fn monitor_requests_and_stats_telemetry_are_typed() {
        let state = fixed_state()
            .with_web_api_provider(Arc::new(MockWebApi::new()))
            .with_lifecycle_controller(MockLifecycle)
            .with_engine_events(|_| Vec::new());
        let response = call(router(state.clone()), "GET", "/api/requests", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["requests"].as_array().unwrap().len(), 1);
        assert_eq!(body["requests"][0]["state"], "Done");
        assert_eq!(body["requests"][0]["output_tokens"], 5.0);
        assert_eq!(body["retention"], 60);
        assert_eq!(body["persistent"], false);
        assert_eq!(body["loaded"], true);
        assert_eq!(body["auto_load"], false);

        let response = call(
            router(state.clone()),
            "GET",
            "/api/requests?id=abc",
            "",
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            json(response).await["error"]["message"],
            "request no longer retained"
        );

        for path in ["/stats", "/api/monitor/status"] {
            let response = call(router(state.clone()), "GET", path, "", None).await;
            assert_eq!(response.status(), StatusCode::OK, "path {path}");
            let body = json(response).await;
            assert_eq!(body["service"], "bitinf");
            assert_eq!(body["model"], "unknown");
            assert_eq!(body["started"], 1_700_000_000_u64);
            assert_eq!(body["engine_attached"], true);
            assert_eq!(body["loaded"], true);
            assert_eq!(body["lifecycle"]["engine"], "mock");
            assert_eq!(body["monitor"]["recent"].as_array().unwrap().len(), 1);
            assert_eq!(body["monitor"]["engine"]["experts"], 8.0);
        }

        let response = call(router(fixed_state()), "GET", "/stats", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["engine_attached"], false);
        assert_eq!(body["loaded"], false);
        assert_eq!(body["monitor"]["recent"], json!([]));
    }

    #[tokio::test]
    async fn image_generation_status_and_placeholder() {
        let response = call(router(fixed_state()), "GET", "/v1/images/status", "", None).await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = json(response).await;
        assert_eq!(body["enabled"], false);
        assert_eq!(body["images"], 0);
        assert_eq!(body["jobs"], 0);
        assert_eq!(body["failed"], 0);
        assert_eq!(body["seconds"], 0.0);

        let response = call(
            router(fixed_state()),
            "POST",
            "/v1/images/generations",
            r#"{"prompt":"a cat"}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = json(response).await;
        assert_eq!(body["error"]["code"], "images_not_set_up");

        let provider = Arc::new(MockWebApi::new());
        let state = fixed_state().with_web_api_provider(provider);
        let response = call(router(state.clone()), "GET", "/v1/images/status", "", None).await;
        let body = json(response).await;
        assert_eq!(body["enabled"], true);
        assert_eq!(body["model"], "image-test");
        assert_eq!(body["backend"], "fake");
        assert_eq!(body["images"], 3);
        assert_eq!(body["seconds"], 1.5);

        let response = call(
            router(state.clone()),
            "POST",
            "/v1/images/generations",
            r#"{"prompt":"a cat"}"#,
            None,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(json(response).await["data"][0]["b64_json"], "ZmFrZQ==");

        for raw in ["{", "[]", r#"{"prompt":""}"#] {
            let response = call(
                router(state.clone()),
                "POST",
                "/v1/images/generations",
                raw,
                None,
            )
            .await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "body: {raw}");
        }
    }

    #[tokio::test]
    async fn web_api_routes_are_protected_while_static_ui_stays_public() {
        let state = fixed_state()
            .with_web_api_provider(Arc::new(MockWebApi::new()))
            .with_auth(AuthState::from_keys(["alpha"]));
        let app = router(state);
        for (method, path, body) in [
            ("GET", "/config", ""),
            ("POST", "/config", r#"{"set":{"temperature":0.5}}"#),
            ("GET", "/settings", ""),
            ("POST", "/settings", r#"{"defaults":{}}"#),
            ("GET", "/mcp", ""),
            ("GET", "/api/expert-heat", ""),
            ("GET", "/api/requests", ""),
            ("GET", "/stats", ""),
            ("GET", "/v1/images/status", ""),
        ] {
            let response = call(app.clone(), method, path, body, None).await;
            assert_eq!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {path}"
            );
            let response = call(app.clone(), method, path, body, Some("alpha")).await;
            assert_ne!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {path}"
            );
            assert_ne!(response.status(), StatusCode::NOT_FOUND, "{method} {path}");
        }
        // Static UI routes merged after the auth layer stay public.
        for path in ["/", "/api-monitor"] {
            let response = call(app.clone(), "GET", path, "", None).await;
            assert_eq!(response.status(), StatusCode::OK, "path {path}");
        }
    }

    #[test]
    fn mcp_status_reports_failed_server_transport_and_info() {
        let mut registry = crate::tools::ToolRegistry::new();
        registry.set_server_transport("broken", "http");
        registry.set_server_error("broken", "connection refused");
        registry.set_server_info("broken", serde_json::json!({"protocol":"2025-06-18"}));
        let status = mcp_status(Some(&registry));
        assert_eq!(status.servers.len(), 1);
        assert_eq!(status.servers[0].name, "broken");
        assert_eq!(status.servers[0].transport, "http");
        assert_eq!(status.servers[0].status, "failed");
        assert!(status.servers[0]
            .error
            .as_deref()
            .unwrap()
            .contains("connection refused"));
        assert_eq!(
            status.servers[0].info.as_ref().unwrap()["protocol"],
            "2025-06-18"
        );
    }
}
