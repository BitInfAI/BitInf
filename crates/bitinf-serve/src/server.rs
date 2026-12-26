//! HTTP server scaffold for BitInf.
//!
//! The route shapes mirror reference's `terminal/serve/server.py`: `GET /v1/status`
//! and `GET /health` (plus `/api/health`) return JSON, while `GET /metrics`
//! renders Prometheus text. `GET /v1/models` lists the advertised models in
//! OpenAI form; `POST /v1/chat/completions` reports a 503 JSON error until the
//! engine bridge is attached. Once a provider is attached with
//! [`AppState::with_engine_events`], `POST /v1/chat/completions` parses the
//! OpenAI request, runs it through the engine bridge and returns JSON or SSE.
//! `POST /v1/messages` (Anthropic Messages) and `POST /v1/responses` (OpenAI
//! Responses) are wired through [`crate::dialect_routes`] with the same
//! provider, session and auth layer. Model lifecycle/status routes
//! (`POST /v1/models/load`, `POST /v1/models/unload`, `GET /v1/engine/status`,
//! `GET /api/engine/status`) are served by [`crate::lifecycle_routes`] from
//! the injectable [`LifecycleProvider`] in [`AppState::lifecycle`].

#[path = "streaming_bridge.rs"]
pub mod streaming_bridge;

use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    body::{Body, Bytes},
    extract::{Path, Query, State},
    http::{header, HeaderName, HeaderValue, Method, Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::net::TcpListener;

use self::streaming_bridge::{EngineEventStream, EngineStreamProvider, StreamPipeline};
use crate::api::{self, normalize_chat_request, ApiError, ChatCompletionRequest};
use crate::engine_bridge::{
    engine_request, respond, BridgeResponse, CompletionMeta, EngineEvent, EngineRequest,
};
use crate::engine_service::{CancellationToken, EngineService, EngineWorker};
use crate::http_session::{HttpRequestStart, HttpSession};
use crate::lifecycle_routes::{LifecycleController, LifecycleProvider};
use crate::middleware::{with_auth_layer, AuthState};
use crate::session::RequestFinish;
use crate::template::StructuredFormat;
use crate::tools::{self, ToolCall, ToolDefinition};
use crate::web_api_routes::{WebApiProvider, WebApiProviderHandle};

/// Prometheus text exposition content type used by the reference server.
pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

/// Provider that turns a normalized engine request into the engine event
/// stream fed to the bridge. It runs synchronously on the handler task.
pub type EngineEventsProvider = Arc<dyn Fn(&EngineRequest) -> Vec<EngineEvent> + Send + Sync>;

/// Injector for per-model metadata reported by `/v1/models`,
/// `/v1/models/{id}`, `/v1/status` and `/metrics` (context length, output
/// cap, architecture, quantization, lifecycle status, aliases, ...).
#[path = "legacy_providers.rs"]
pub mod legacy_providers;

pub type ModelMetadataProvider = Arc<dyn Fn(&str) -> Option<ModelMetadata> + Send + Sync>;

/// Injectable token counter/estimator used by `/v1/messages/count_tokens`.
/// Receives the rendered prompt (plus serialized tools) and returns a token
/// count; without one the heuristic [`estimate_prompt_tokens`] is used.
pub type TokenEstimator = Arc<dyn Fn(&str) -> usize + Send + Sync>;

/// State shared by the scaffolded handlers.
#[derive(Clone)]
pub struct AppState {
    pub service: String,
    pub model: String,
    pub version: String,
    /// Unix timestamp, in seconds, when the service started.
    pub started_at: u64,
    /// Model ids advertised by `GET /v1/models`. An empty list advertises the
    /// single `model` field.
    pub models: Vec<String>,
    /// Engine event provider attached to `POST /v1/chat/completions`. `None`
    /// keeps the explicit 503 `engine_bridge_not_attached` response.
    pub engine_events: Option<EngineEventsProvider>,
    /// Incremental engine stream provider. When set it takes precedence over
    /// `engine_events` and all request routes (`/v1/chat/completions`,
    /// `/v1/messages`, `/v1/responses`) emit SSE frames as engine events
    /// arrive. `None` keeps the synchronous provider path.
    pub engine_stream: Option<EngineStreamProvider>,
    /// Optional model lifecycle controller for `/v1/models/load`,
    /// `/v1/models/unload` and `/v1/engine/status`. `None` answers those routes
    /// with `503 engine_not_attached`.
    pub lifecycle: Option<LifecycleProvider>,
    /// Optional API-key gate. `None` keeps the legacy keyless router with no
    /// middleware attached; `Some(AuthState::default())` is also keyless but
    /// applies the default health/metrics/status exemptions.
    pub auth: Option<AuthState>,
    /// HTTP session accounting shared by chat-completion handlers. A fresh
    /// session is installed by default; callers may inject their own with
    /// [`AppState::with_session`].
    pub session: Option<Arc<HttpSession>>,
    /// Optional offline tool registry. When set, non-streaming handlers run
    /// parsed tool calls through its injected handler and feed the results
    /// back to the engine for up to `registry.max_rounds()` rounds. When
    /// `None`, parsed calls are only returned to the client.
    pub tools: Option<Arc<tools::ToolRegistry>>,
    /// Optional Web UI data provider (run config, shared settings, expert
    /// profile, monitor snapshot, image generation) for
    /// [`crate::web_api_routes`]. Without it the web API routes keep their
    /// safe empty defaults or answer 503.
    pub web_api: Option<WebApiProviderHandle>,
    /// Origins allowed by reference-style CORS on `/v1/*` (`"*"` or exact
    /// origins). Empty keeps CORS headers off; `OPTIONS` still answers 204.
    pub cors_origins: Vec<String>,
    /// Optional per-model metadata provider for the model/status/metrics
    /// endpoints. Without it the scaffold keeps its minimal legacy shape and
    /// falls back to lifecycle state when a controller is attached.
    pub model_metadata: Option<ModelMetadataProvider>,
    /// Optional tokenizer/estimator for `/v1/messages/count_tokens`.
    pub token_estimator: Option<TokenEstimator>,
    /// Injectable `/v1/images/files/{name}` store.
    pub image_file_provider: Option<Arc<dyn legacy_providers::ImageFileProvider>>,
    /// Injectable `GET`/`POST /v1/vram` query/control provider.
    pub vram_provider: Option<Arc<dyn legacy_providers::VramProvider>>,
    /// Injectable `/slots/{id}` save/restore provider.
    pub slot_provider: Option<Arc<dyn legacy_providers::SlotProvider>>,
}

impl fmt::Debug for AppState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppState")
            .field("service", &self.service)
            .field("model", &self.model)
            .field("version", &self.version)
            .field("started_at", &self.started_at)
            .field("models", &self.models)
            .field("engine_events_attached", &self.engine_events.is_some())
            .field("engine_stream_attached", &self.engine_stream.is_some())
            .field("lifecycle_attached", &self.lifecycle.is_some())
            .field("auth_attached", &self.auth.is_some())
            .field("session_attached", &self.session.is_some())
            .field("tools_attached", &self.tools.is_some())
            .field("web_api_attached", &self.web_api.is_some())
            .field("model_metadata_attached", &self.model_metadata.is_some())
            .field("token_estimator_attached", &self.token_estimator.is_some())
            .field(
                "image_file_provider_attached",
                &self.image_file_provider.is_some(),
            )
            .field("vram_provider_attached", &self.vram_provider.is_some())
            .field("slot_provider_attached", &self.slot_provider.is_some())
            .finish()
    }
}

impl AppState {
    /// Build state with an explicit start timestamp.
    pub fn new(
        service: impl Into<String>,
        model: impl Into<String>,
        version: impl Into<String>,
        started_at: u64,
    ) -> Self {
        Self {
            service: service.into(),
            model: model.into(),
            version: version.into(),
            started_at,
            models: Vec::new(),
            engine_events: None,
            engine_stream: None,
            lifecycle: None,
            auth: None,
            session: Some(Arc::new(HttpSession::new())),
            tools: None,
            web_api: None,
            cors_origins: Vec::new(),
            model_metadata: None,
            token_estimator: None,
            image_file_provider: None,
            vram_provider: None,
            slot_provider: None,
        }
    }

    /// Build state stamped with the current time.
    pub fn starting_now(
        service: impl Into<String>,
        model: impl Into<String>,
        version: impl Into<String>,
    ) -> Self {
        Self::new(service, model, version, now_unix())
    }

    /// Advertise an explicit set of model ids from `GET /v1/models`.
    /// An empty set keeps the default single-model advertisement.
    pub fn with_models<I, S>(mut self, models: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.models = models.into_iter().map(Into::into).collect();
        self
    }

    /// Attach the engine event provider used by `POST /v1/chat/completions`.
    pub fn with_engine_events<F>(mut self, provider: F) -> Self
    where
        F: Fn(&EngineRequest) -> Vec<EngineEvent> + Send + Sync + 'static,
    {
        self.engine_events = Some(Arc::new(provider));
        self
    }

    /// Attach an incremental streaming provider. It takes precedence over
    /// [`AppState::with_engine_events`] for every inference route.
    pub fn with_engine_stream<F>(mut self, provider: F) -> Self
    where
        F: Fn(EngineRequest, CancellationToken) -> EngineEventStream + Send + Sync + 'static,
    {
        self.engine_stream = Some(Arc::new(provider));
        self
    }

    /// Attach a streaming provider backed by [`EngineService`]'s
    /// `complete_stream` (runs on the caller's Tokio runtime).
    pub fn with_engine_service(mut self, service: Arc<EngineService>) -> Self {
        self.engine_stream = Some(streaming_bridge::provider_from_service(service));
        self
    }

    /// Attach a streaming provider backed by [`EngineWorker`]'s
    /// `complete_streaming` (forwarded from a blocking task).
    pub fn with_engine_worker(mut self, worker: Arc<EngineWorker>) -> Self {
        self.engine_stream = Some(streaming_bridge::provider_from_worker(worker));
        self
    }

    /// Attach a typed lifecycle controller. The routes map its results and
    /// errors onto HTTP statuses; the controller owns the real engine state.
    pub fn with_lifecycle_controller<C>(mut self, controller: C) -> Self
    where
        C: LifecycleController + 'static,
    {
        self.lifecycle = Some(Arc::new(controller));
        self
    }

    /// Attach an already shared lifecycle provider.
    pub fn with_lifecycle_provider(mut self, provider: LifecycleProvider) -> Self {
        self.lifecycle = Some(provider);
        self
    }

    /// Attach an API-key gate with its configured exempt paths.
    pub fn with_auth(mut self, auth: AuthState) -> Self {
        self.auth = Some(auth);
        self
    }

    /// Share the given HTTP session for chat-completion accounting.
    pub fn with_session(mut self, session: Arc<HttpSession>) -> Self {
        self.session = Some(session);
        self
    }

    /// Attach an offline tool registry for the optional server-side tool loop.
    pub fn with_tool_registry(mut self, registry: Arc<tools::ToolRegistry>) -> Self {
        self.tools = Some(registry);
        self
    }

    /// Attach a typed Web UI data provider.
    pub fn with_web_api<P>(mut self, provider: P) -> Self
    where
        P: WebApiProvider + 'static,
    {
        self.web_api = Some(Arc::new(provider));
        self
    }

    /// Attach an already shared Web UI data provider.
    pub fn with_web_api_provider(mut self, provider: WebApiProviderHandle) -> Self {
        self.web_api = Some(provider);
        self
    }

    /// Attach a metadata provider for the served model ids.
    pub fn with_model_metadata<F>(mut self, provider: F) -> Self
    where
        F: Fn(&str) -> Option<ModelMetadata> + Send + Sync + 'static,
    {
        self.model_metadata = Some(Arc::new(provider));
        self
    }

    /// Convenience: attach metadata for one model id, chaining with any
    /// previously installed provider on misses.
    pub fn with_model_metadata_entry(
        mut self,
        id: impl Into<String>,
        metadata: ModelMetadata,
    ) -> Self {
        let id = id.into();
        let previous = self.model_metadata.clone();
        let provider: ModelMetadataProvider = Arc::new(move |asked| {
            if asked == id {
                Some(metadata.clone())
            } else {
                previous.as_ref().and_then(|provider| provider(asked))
            }
        });
        self.model_metadata = Some(provider);
        self
    }

    /// Attach an injectable token estimator for count_tokens.
    pub fn with_token_estimator<F>(mut self, estimator: F) -> Self
    where
        F: Fn(&str) -> usize + Send + Sync + 'static,
    {
        self.token_estimator = Some(Arc::new(estimator));
        self
    }

    /// Attach a real tokenizer for count_tokens (with heuristic fallback on
    /// encode errors).
    pub fn with_tokenizer(mut self, tokenizer: Arc<bitinf_control::tokenizer::Tokenizer>) -> Self {
        self.token_estimator = Some(Arc::new(move |text| {
            tokenizer
                .encode(text, true)
                .map(|ids| ids.len())
                .unwrap_or_else(|_| estimate_prompt_tokens(text))
        }));
        self
    }

    /// Attach the legacy `/v1/images/files/{name}` file provider.
    pub fn with_image_file_provider(
        mut self,
        provider: Arc<dyn legacy_providers::ImageFileProvider>,
    ) -> Self {
        self.image_file_provider = Some(provider);
        self
    }

    /// Configure the legacy image files directory.
    pub fn with_image_files_dir(self, directory: impl Into<std::path::PathBuf>) -> Self {
        let provider = legacy_providers::DirectoryImageFiles::new(directory);
        self.with_image_file_provider(Arc::new(provider))
    }

    /// Attach the legacy `GET`/`POST /v1/vram` provider.
    pub fn with_vram_provider(mut self, provider: Arc<dyn legacy_providers::VramProvider>) -> Self {
        self.vram_provider = Some(provider);
        self
    }

    /// Attach the legacy `/slots/{id}` save/restore provider.
    pub fn with_slot_provider(mut self, provider: Arc<dyn legacy_providers::SlotProvider>) -> Self {
        self.slot_provider = Some(provider);
        self
    }

    /// Configure the JSON-file slot store directory.
    pub fn with_slot_directory(self, directory: impl Into<std::path::PathBuf>) -> Self {
        let provider = legacy_providers::JsonFileSlotProvider::new(directory);
        self.with_slot_provider(Arc::new(provider))
    }

    /// Configure reference-style CORS origins for `/v1/*` (`"*"` or exact
    /// origins). Empty disables CORS headers.
    pub fn with_cors_origins<I, S>(mut self, origins: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.cors_origins = origins.into_iter().map(Into::into).collect();
        self
    }
}

impl Default for AppState {
    fn default() -> Self {
        Self::starting_now("bitinf", "unknown", env!("CARGO_PKG_VERSION"))
    }
}

/// Model architecture/modality block in reference's `/v1/models` shape.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ArchitectureInfo {
    pub input_modalities: Vec<String>,
    pub output_modalities: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// `status` object on a model entry (`{"value":"loaded"}` / `"unloaded"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStatus {
    pub value: String,
}

/// `limit` block on a model entry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelLimit {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<u64>,
}

/// Llama-swap-compatible output cap.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlamaSwapMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
}

/// `meta` block on a model entry.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_ctx: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llamaswap: Option<LlamaSwapMeta>,
}

/// Local model metadata injected through [`AppState::with_model_metadata`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelMetadata {
    pub context_length: Option<u64>,
    pub max_context_length: Option<u64>,
    pub max_output_tokens: Option<u64>,
    pub quantization: Option<String>,
    /// Architecture family name (for example `llama`), reported both inside
    /// the reference `architecture` object as `name` and as `architecture_name`.
    pub architecture: Option<String>,
    pub input_modalities: Vec<String>,
    pub output_modalities: Vec<String>,
    pub status: Option<String>,
    pub loaded: Option<bool>,
    pub owned_by: Option<String>,
    pub created: Option<u64>,
    pub engine: Option<String>,
    pub aliases: Vec<String>,
}

impl ModelMetadata {
    /// Convenience metadata for the built-in `bitinf serve --model` local
    /// engine. A CLI host can attach it with
    /// `AppState::with_model_metadata_entry(model_id, ModelMetadata::local_serve(..))`
    /// (and optionally add aliases) without editing the HTTP layer.
    pub fn local_serve(
        context_length: u64,
        architecture: impl Into<String>,
        quantization: Option<String>,
    ) -> Self {
        Self {
            context_length: Some(context_length),
            max_context_length: Some(context_length),
            max_output_tokens: Some(context_length.saturating_sub(8)),
            quantization,
            architecture: Some(architecture.into()),
            input_modalities: vec!["text".to_owned()],
            output_modalities: vec!["text".to_owned()],
            status: Some("loaded".to_owned()),
            loaded: Some(true),
            owned_by: Some("bitinf-local".to_owned()),
            created: None,
            engine: Some("bitinf-local".to_owned()),
            aliases: Vec::new(),
        }
    }
}

fn lifecycle_status_for(
    state: &AppState,
    id: &str,
) -> Option<crate::lifecycle_routes::EngineStatus> {
    let status = state.lifecycle.as_ref()?.status().ok()?;
    if status.model.as_deref() == Some(id) || id == state.model {
        Some(status)
    } else {
        None
    }
}

fn model_architecture(metadata: &ModelMetadata) -> Option<ArchitectureInfo> {
    let present = metadata.architecture.is_some()
        || !metadata.input_modalities.is_empty()
        || !metadata.output_modalities.is_empty();
    if !present {
        return None;
    }
    Some(ArchitectureInfo {
        input_modalities: if metadata.input_modalities.is_empty() {
            vec!["text".to_owned()]
        } else {
            metadata.input_modalities.clone()
        },
        output_modalities: if metadata.output_modalities.is_empty() {
            vec!["text".to_owned()]
        } else {
            metadata.output_modalities.clone()
        },
        name: metadata.architecture.clone(),
    })
}

/// JSON body for `GET /v1/status`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusResponse {
    pub service: String,
    pub model: String,
    pub version: String,
    pub started: u64,
    pub uptime_s: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loaded: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub busy: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<ArchitectureInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
}

/// JSON body for `GET /health` and `GET /api/health`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub service: String,
    pub model: String,
    pub version: String,
}

/// Build the pure status payload for a given clock reading.
pub fn status_response(state: &AppState, now: u64) -> StatusResponse {
    let lifecycle = state
        .lifecycle
        .as_ref()
        .and_then(|controller| controller.status().ok());
    let metadata = state
        .model_metadata
        .as_ref()
        .and_then(|provider| provider(&state.model))
        .unwrap_or_default();
    let ctx = metadata.max_context_length.or(metadata.context_length);
    StatusResponse {
        service: state.service.clone(),
        model: state.model.clone(),
        version: state.version.clone(),
        started: state.started_at,
        uptime_s: now.saturating_sub(state.started_at),
        loaded: lifecycle
            .as_ref()
            .map(|status| status.loaded)
            .or(metadata.loaded),
        busy: lifecycle.as_ref().map(|status| status.busy),
        queued: lifecycle.as_ref().map(|status| status.queued),
        engine: metadata
            .engine
            .clone()
            .or_else(|| lifecycle.and_then(|status| status.engine)),
        max_model_len: ctx,
        context_length: metadata.context_length.or(ctx),
        max_context_length: metadata.max_context_length.or(ctx),
        architecture: model_architecture(&metadata),
        architecture_name: metadata.architecture.clone(),
        quantization: metadata.quantization.clone(),
    }
}

/// One entry in the OpenAI-style `GET /v1/models` list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<ModelStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loaded: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_model_len: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<ModelLimit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<ModelMeta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<ArchitectureInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aliases: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alias_of: Option<String>,
}

fn model_response_from_metadata(
    id: &str,
    state: &AppState,
    metadata: ModelMetadata,
    lifecycle_loaded: Option<bool>,
) -> ModelResponse {
    let ctx = metadata.max_context_length.or(metadata.context_length);
    let context_length = metadata.context_length.or(ctx);
    let max_context_length = metadata.max_context_length.or(ctx);
    let id = if id.is_empty() {
        state.model.clone()
    } else {
        id.to_owned()
    };
    let cap = ctx.map(|context| {
        metadata
            .max_output_tokens
            .unwrap_or_else(|| context.saturating_sub(8))
    });
    let limit = if ctx.is_some() || cap.is_some() {
        Some(ModelLimit {
            context: ctx,
            output: cap,
        })
    } else {
        None
    };
    let meta = if ctx.is_some() || cap.is_some() {
        Some(ModelMeta {
            n_ctx: ctx,
            llamaswap: cap.map(|max_output_tokens| LlamaSwapMeta {
                max_output_tokens: Some(max_output_tokens),
            }),
        })
    } else {
        None
    };
    let loaded = lifecycle_loaded.or(metadata.loaded);
    let status = metadata
        .status
        .clone()
        .or_else(|| loaded.map(|loaded| if loaded { "loaded" } else { "unloaded" }.to_owned()));
    let architecture = model_architecture(&metadata);
    let aliases = (!metadata.aliases.is_empty()).then_some(metadata.aliases);
    ModelResponse {
        id,
        object: "model".to_owned(),
        created: metadata.created.unwrap_or(state.started_at),
        owned_by: metadata.owned_by.unwrap_or_else(|| state.service.clone()),
        status: status.map(|value| ModelStatus { value }),
        loaded,
        max_model_len: ctx,
        context_length,
        max_context_length,
        limit,
        meta,
        architecture,
        architecture_name: metadata.architecture,
        quantization: metadata.quantization,
        aliases,
        alias_of: None,
    }
}

/// JSON body for `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelsResponse {
    pub object: String,
    pub data: Vec<ModelResponse>,
}

/// Build the pure `GET /v1/models` payload from state.
pub fn models_response(state: &AppState) -> ModelsResponse {
    let ids: Vec<&str> = if state.models.is_empty() {
        vec![state.model.as_str()]
    } else {
        state.models.iter().map(String::as_str).collect()
    };
    let mut data = Vec::new();
    for id in ids {
        let metadata = state
            .model_metadata
            .as_ref()
            .and_then(|provider| provider(id))
            .unwrap_or_default();
        let lifecycle_loaded = lifecycle_status_for(state, id).map(|status| status.loaded);
        let primary = model_response_from_metadata(id, state, metadata, lifecycle_loaded);
        let aliases = primary.aliases.clone().unwrap_or_default();
        data.push(primary.clone());
        for alias in aliases {
            if alias.is_empty()
                || alias == primary.id
                || data.iter().any(|model: &ModelResponse| model.id == alias)
            {
                continue;
            }
            let mut entry = primary.clone();
            entry.id = alias;
            entry.alias_of = Some(primary.id.clone());
            data.push(entry);
        }
    }
    ModelsResponse {
        object: "list".to_owned(),
        data,
    }
}

/// Error body for the not-yet-attached engine bridge.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: String,
}

/// OpenAI-style error envelope.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

/// Build the pure 503 payload for `POST /v1/chat/completions`.
pub fn chat_completions_unavailable() -> ErrorResponse {
    ErrorResponse {
        error: ErrorBody {
            message: "engine bridge not attached yet".to_owned(),
            error_type: "service_unavailable".to_owned(),
            param: None,
            code: "engine_bridge_not_attached".to_owned(),
        },
    }
}

/// Build the pure health payload.
pub fn health_response(state: &AppState) -> HealthResponse {
    HealthResponse {
        status: "ok".to_owned(),
        service: state.service.clone(),
        model: state.model.clone(),
        version: state.version.clone(),
    }
}

/// Escape a Prometheus label value (backslash, double quote, newline).
fn escape_label_value(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Render the Prometheus text exposition for a given clock reading.
pub fn metrics_text(state: &AppState, now: u64) -> String {
    let uptime = now.saturating_sub(state.started_at);
    let labels = format!(
        "service=\"{}\",model=\"{}\",version=\"{}\"",
        escape_label_value(&state.service),
        escape_label_value(&state.model),
        escape_label_value(&state.version),
    );
    let mut out = String::new();
    out.push_str("# HELP bitinf_service_info Service identity and version.\n");
    out.push_str("# TYPE bitinf_service_info gauge\n");
    out.push_str(&format!("bitinf_service_info{{{labels}}} 1\n"));
    out.push_str("# HELP bitinf_start_time_seconds Unix timestamp when the server started.\n");
    out.push_str("# TYPE bitinf_start_time_seconds gauge\n");
    out.push_str(&format!("bitinf_start_time_seconds {}\n", state.started_at));
    out.push_str("# HELP bitinf_uptime_seconds Seconds since the server started.\n");
    out.push_str("# TYPE bitinf_uptime_seconds gauge\n");
    out.push_str(&format!("bitinf_uptime_seconds {uptime}\n"));
    let status = status_response(state, now);
    if let Some(loaded) = status.loaded {
        out.push_str("# HELP bitinf_engine_loaded Whether the engine model is loaded.\n");
        out.push_str("# TYPE bitinf_engine_loaded gauge\n");
        out.push_str(&format!(
            "bitinf_engine_loaded{{{labels}}} {}\n",
            u8::from(loaded)
        ));
    }
    if let Some(busy) = status.busy {
        out.push_str("# HELP bitinf_engine_busy Whether an inference turn is running.\n");
        out.push_str("# TYPE bitinf_engine_busy gauge\n");
        out.push_str(&format!(
            "bitinf_engine_busy{{{labels}}} {}\n",
            u8::from(busy)
        ));
    }
    if let Some(queued) = status.queued {
        out.push_str("# HELP bitinf_engine_queued Queued inference requests.\n");
        out.push_str("# TYPE bitinf_engine_queued gauge\n");
        out.push_str(&format!("bitinf_engine_queued{{{labels}}} {queued}\n"));
    }
    if let Some(context) = status.context_length {
        out.push_str("# HELP bitinf_model_context_length Reported model context length.\n");
        out.push_str("# TYPE bitinf_model_context_length gauge\n");
        out.push_str(&format!(
            "bitinf_model_context_length{{{labels}}} {context}\n"
        ));
    }
    if let Some(max_context) = status.max_context_length {
        out.push_str(
            "# HELP bitinf_model_max_context_length Reported model maximum context length.\n",
        );
        out.push_str("# TYPE bitinf_model_max_context_length gauge\n");
        out.push_str(&format!(
            "bitinf_model_max_context_length{{{labels}}} {max_context}\n"
        ));
    }
    if let Some(engine) = status.engine.as_deref() {
        out.push_str("# HELP bitinf_engine_info Engine identity.\n");
        out.push_str("# TYPE bitinf_engine_info gauge\n");
        out.push_str(&format!(
            "bitinf_engine_info{{{labels},engine=\"{}\"}} 1\n",
            escape_label_value(engine)
        ));
    }
    if let Some(quantization) = status.quantization.as_deref() {
        out.push_str("# HELP bitinf_model_quantization_info Model quantization.\n");
        out.push_str("# TYPE bitinf_model_quantization_info gauge\n");
        out.push_str(&format!(
            "bitinf_model_quantization_info{{{labels},quantization=\"{}\"}} 1\n",
            escape_label_value(quantization)
        ));
    }
    if let Some(architecture) = status.architecture_name.as_deref() {
        out.push_str("# HELP bitinf_model_architecture_info Model architecture.\n");
        out.push_str("# TYPE bitinf_model_architecture_info gauge\n");
        out.push_str(&format!(
            "bitinf_model_architecture_info{{{labels},architecture=\"{}\"}} 1\n",
            escape_label_value(architecture)
        ));
    }
    out
}

async fn status_handler(State(state): State<AppState>) -> Json<StatusResponse> {
    Json(status_response(&state, now_unix()))
}

async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(health_response(&state))
}

async fn models_handler(State(state): State<AppState>) -> Json<ModelsResponse> {
    Json(models_response(&state))
}

async fn model_retrieve_handler(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    if let Some(model) = models_response(&state)
        .data
        .into_iter()
        .find(|m| m.id == id)
    {
        return Json(model).into_response();
    }
    (
        StatusCode::NOT_FOUND,
        Json(serde_json::json!({
            "error": {
                "message": format!("The model '{id}' does not exist"),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_found",
            }
        })),
    )
        .into_response()
}

async fn responses_retrieve_handler(Path(_id): Path<String>) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(serde_json::json!({
            "error": {
                "message": "this server keeps no responses (stateless); send the whole conversation to POST /v1/responses",
                "type": "invalid_request_error",
                "param": null,
                "code": "not_found",
            }
        })),
    )
        .into_response()
}

/// Heuristic prompt token estimate for Anthropic `count_tokens`.
///
/// reference renders the request with the model's chat template and counts the
/// real tokenizer ids. This port has no tokenizer on the HTTP state, so it
/// estimates from the deterministic bridge prompt: roughly four ASCII
/// characters per token plus one token per non-ASCII character.
pub fn estimate_prompt_tokens(prompt: &str) -> usize {
    if prompt.is_empty() {
        return 0;
    }
    let ascii = prompt.chars().filter(char::is_ascii).count();
    let other = prompt.chars().count() - ascii;
    (ascii.div_ceil(4) + other).max(1)
}

fn count_tokens_error(error: crate::dialects::DialectError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::BAD_REQUEST);
    (status, Json(error.anthropic_envelope())).into_response()
}

async fn messages_count_tokens_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return count_tokens_error(crate::dialects::DialectError::invalid_request(format!(
                "invalid JSON body: {error}"
            )))
        }
    };
    let request = match crate::dialects::normalize_anthropic_request(&value) {
        Ok(request) => request,
        Err(error) => return count_tokens_error(error),
    };
    if request.messages.is_empty() {
        return count_tokens_error(crate::dialects::DialectError::invalid_request(
            "messages: at least one message is required",
        ));
    }
    let chat_request = ChatCompletionRequest {
        messages: request.messages.clone(),
        model: request.model.clone(),
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        stream: false,
        include_usage: false,
        chat_template_kwargs: None,
        reasoning_effort: None,
        reasoning: None,
        tools: None,
    };
    let engine_req = match engine_request(&chat_request, &state.model, &state.models) {
        Ok(engine_req) => engine_req,
        Err(error) => return count_tokens_error(crate::dialects::DialectError::from(error)),
    };
    let mut text = engine_req.prompt;
    for tool in &request.tools {
        if let Ok(serialized) = serde_json::to_string(tool) {
            text.push_str(&serialized);
        }
    }
    let input_tokens = state
        .token_estimator
        .as_ref()
        .map(|estimator| estimator(&text))
        .unwrap_or_else(|| estimate_prompt_tokens(&text));
    (
        StatusCode::OK,
        Json(serde_json::json!({"input_tokens": input_tokens})),
    )
        .into_response()
}

async fn not_found_handler() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(serde_json::json!({"error": {"message": "not found"}})),
    )
        .into_response()
}

fn api_error_response(error: &ApiError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut response = (status, Json(error.envelope())).into_response();
    if matches!(error.status, 429 | 503) {
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
    }
    response
}

#[derive(Debug, Clone, Default)]
struct ChatPipeline {
    tools: Vec<ToolDefinition>,
    structured: Option<StructuredFormat>,
}

impl ChatPipeline {
    fn active(&self) -> bool {
        !self.tools.is_empty() || self.structured.is_some()
    }

    fn stream_pipeline(&self) -> StreamPipeline {
        let mut pipeline = StreamPipeline::tools(self.tools.clone(), true);
        if let Some(format) = &self.structured {
            pipeline = pipeline.with_structured(format.clone());
        }
        pipeline
    }
}

fn prepared_directive(raw_messages: &[Value], prepared: &[Value]) -> Option<String> {
    if prepared.len() == raw_messages.len() + 1 {
        return prepared
            .first()
            .and_then(|message| message.get("content"))
            .and_then(Value::as_str)
            .map(str::to_string);
    }
    let prepared_first = prepared.first()?;
    let raw_first = raw_messages.first();
    match prepared_first.get("content") {
        Some(Value::String(text)) => {
            let original = raw_first
                .and_then(|message| message.get("content"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if let Some(rest) = text.strip_prefix(original) {
                Some(rest.strip_prefix("\n\n").unwrap_or(rest).to_string())
            } else {
                Some(text.clone())
            }
        }
        Some(Value::Array(parts)) => parts
            .last()
            .and_then(|part| part.get("text"))
            .and_then(Value::as_str)
            .map(str::to_string),
        _ => None,
    }
}

fn apply_structured_directive(request: &mut ChatCompletionRequest, directive: &str) {
    if let Some(first) = request
        .messages
        .first_mut()
        .filter(|message| message.role == "system")
    {
        first.content.push_str("\n\n");
        first.content.push_str(directive);
    } else {
        request.messages.insert(
            0,
            crate::api::ChatMessage {
                role: "system".to_string(),
                content: directive.to_string(),
                ..Default::default()
            },
        );
    }
}

/// Validate the request's `tools` / `response_format` and inject the
/// structured-output directive into the normalized messages.
fn prepare_chat_pipeline(
    value: &Value,
    request: &mut ChatCompletionRequest,
    registry: Option<&tools::ToolRegistry>,
) -> Result<ChatPipeline, ApiError> {
    let mut combined_tools = match value.get("tools") {
        None | Some(Value::Null) => Some(Value::Array(Vec::new())),
        Some(Value::Array(items)) => Some(Value::Array(items.clone())),
        Some(_) => None,
    };
    if let (Some(Value::Array(items)), Some(registry)) = (combined_tools.as_mut(), registry) {
        let mut existing: std::collections::HashSet<String> = items
            .iter()
            .filter_map(|tool| {
                tool.get("function")
                    .and_then(|function| function.get("name"))
                    .or_else(|| tool.get("name"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .collect();
        for tool in registry.openai_tools() {
            let name = tool
                .get("function")
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .map(str::to_string);
            if let Some(name) = name {
                if existing.insert(name) {
                    items.push(tool);
                }
            }
        }
    }
    let tools_value = combined_tools
        .as_ref()
        .or_else(|| value.get("tools"))
        .filter(|value| !value.is_null());
    let tools = tools::tools_from_openai(tools_value)
        .map_err(|error| ApiError::invalid_request(error.to_string()))?;
    if tools_value.is_some() {
        request.tools = tools_value.cloned();
    } else {
        request.tools = None;
    }
    let mut structured = None;
    if let Some(response_format) = value
        .get("response_format")
        .filter(|value| !value.is_null())
    {
        let raw_messages: Vec<Value> = value
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let (prepared, format) = tools::prepare_structured_format(
            Some(response_format),
            &raw_messages,
            !tools.is_empty(),
        )
        .map_err(|error| ApiError::invalid_request(error.message().to_string()))?;
        if let Some(format) = format {
            if let Some(directive) = prepared_directive(&raw_messages, &prepared) {
                apply_structured_directive(request, &directive);
            }
            structured = Some(format);
        }
    }
    Ok(ChatPipeline { tools, structured })
}

/// Apply tool-call extraction / structured validation to one non-streaming
/// chat completion JSON body. Returns the raw assistant text and parsed calls
/// for the optional server-side tool loop.
fn process_chat_body(
    body: &mut Value,
    pipeline: &ChatPipeline,
) -> Result<Option<(String, Vec<ToolCall>)>, ApiError> {
    if !pipeline.active() {
        return Ok(None);
    }
    let Some(choice) = body.pointer_mut("/choices/0") else {
        return Ok(None);
    };
    let finish = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop")
        .to_string();
    let Some(message) = choice.get_mut("message") else {
        return Ok(None);
    };
    let raw = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let finalized = tools::finalize_output_auto(&raw, &pipeline.tools, true, true, &finish);
    let calls = finalized.calls.clone();
    if calls.is_empty() {
        if let Some(format) = &pipeline.structured {
            match tools::validate_structured_output(format, &raw, &finish) {
                Ok(canonical) => {
                    message["content"] = Value::String(canonical);
                }
                Err(error) => {
                    return Err(ApiError::new(502, "structured_output_failed", error.0)
                        .with_code("structured_output_failed"));
                }
            }
        } else {
            message["content"] = Value::String(finalized.content.clone());
        }
    } else {
        message["content"] = Value::String(finalized.content.clone());
        let tool_calls: Vec<Value> = calls
            .iter()
            .enumerate()
            .map(|(index, call)| {
                json!({
                    "id": call.id.clone().unwrap_or_else(|| format!("call_{}", index + 1)),
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": serde_json::to_string(&call.arguments)
                            .unwrap_or_else(|_| "{}".to_string()),
                    }
                })
            })
            .collect();
        message["tool_calls"] = Value::Array(tool_calls);
        let effective_finish = if finish == "stop" {
            "tool_calls"
        } else if finish == "cancel" {
            "stop"
        } else {
            finish.as_str()
        };
        choice["finish_reason"] = Value::String(effective_finish.to_string());
    }
    if let Some(marker) = &finalized.rejected_tool_calls {
        body[crate::compat::REJECTED_TOOL_CALLS_KEY] = marker.clone();
    }
    if let Some(marker) = &finalized.unread_tool_markup {
        body[crate::compat::UNREAD_TOOL_MARKUP_KEY] = marker.clone();
    }
    Ok(Some((raw, calls)))
}

#[derive(Debug, Clone, Default)]
struct OpenAiExtras {
    stop: Vec<String>,
    seed: Option<u64>,
}

fn parse_openai_extras(value: &Value) -> Result<OpenAiExtras, ApiError> {
    let Some(object) = value.as_object() else {
        return Ok(OpenAiExtras::default());
    };
    let mut seed_value = None;
    if let Some(seed) = object.get("seed").filter(|value| !value.is_null()) {
        let parsed = match seed {
            Value::Number(number) => number.as_i64(),
            Value::String(text) => {
                let text = text.trim();
                if text.is_empty() {
                    None
                } else {
                    text.parse::<i64>().ok().or_else(|| {
                        text.parse::<f64>()
                            .ok()
                            .filter(|value| value.is_finite() && value.fract() == 0.0)
                            .and_then(|value| {
                                (value >= i64::MIN as f64 && value <= i64::MAX as f64)
                                    .then_some(value as i64)
                            })
                    })
                }
            }
            _ => None,
        };
        let Some(seed) = parsed else {
            return Err(ApiError::invalid_request("seed: an integer").with_param("seed"));
        };
        if seed > 0 {
            seed_value = Some(seed as u64);
        }
    }
    // Per-token logprobs are not carried by the engine event stream. Refuse
    // requests that explicitly ask for them instead of silently omitting the
    // OpenAI `choices[].logprobs` field.
    let logprobs_requested = match object.get("logprobs") {
        Some(Value::Bool(true)) => true,
        Some(Value::Number(number)) => {
            number.as_i64().is_some_and(|value| value >= 0) || number.as_u64().is_some()
        }
        _ => false,
    };
    if logprobs_requested {
        return Err(ApiError::invalid_request(
            "logprobs is not supported by this engine (no per-token logprobs)",
        )
        .with_param("logprobs")
        .with_code("unsupported_parameter"));
    }
    let stop = match object.get("stop").filter(|value| !value.is_null()) {
        None => Vec::new(),
        Some(Value::String(text)) => vec![text.clone()],
        Some(Value::Array(items)) => {
            let mut stops = Vec::with_capacity(items.len());
            for item in items {
                let Some(text) = item.as_str() else {
                    return Err(ApiError::invalid_request(
                        "stop must be a string or a list of strings",
                    ));
                };
                stops.push(text.to_owned());
            }
            if stops.len() > api::OPENAI_MAX_STOP {
                return Err(ApiError::invalid_request(format!(
                    "stop takes at most {} strings",
                    api::OPENAI_MAX_STOP
                )));
            }
            stops
        }
        Some(_) => {
            return Err(ApiError::invalid_request(
                "stop must be a string or a list of strings",
            ))
        }
    };
    Ok(OpenAiExtras {
        stop: stop.into_iter().filter(|text| !text.is_empty()).collect(),
        seed: seed_value,
    })
}

fn apply_chat_stops_to_body(body: &mut Value, stops: &[String]) {
    if stops.is_empty() {
        return;
    }
    let Some(content) = body
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
    else {
        return;
    };
    let hit = stops
        .iter()
        .filter_map(|stop| content.find(stop.as_str()).map(|index| (index, stop)))
        .min_by_key(|(index, _)| *index);
    let Some((index, _)) = hit else {
        return;
    };
    let truncated = content[..index].to_owned();
    if let Some(message) = body.pointer_mut("/choices/0/message") {
        message["content"] = Value::String(truncated);
    }
    if let Some(choice) = body.pointer_mut("/choices/0") {
        choice["finish_reason"] = Value::String("stop".to_owned());
    }
}

/// Attach reference/OpenAI-style request/session correlation headers.
pub fn attach_response_id_headers(
    mut response: Response,
    request_id: &str,
    anthropic_request_id: bool,
) -> Response {
    let Ok(value) = HeaderValue::from_str(request_id) else {
        return response;
    };
    let headers = response.headers_mut();
    headers.insert(HeaderName::from_static("x-request-id"), value.clone());
    headers.insert(HeaderName::from_static("x-session-id"), value.clone());
    if anthropic_request_id {
        headers.insert(HeaderName::from_static("request-id"), value);
    }
    response
}

async fn chat_completions_handler(State(state): State<AppState>, body: Bytes) -> Response {
    if let Some(provider) = state.engine_stream.clone() {
        return chat_completions_streaming_handler(state, provider, body).await;
    }
    let Some(provider) = state.engine_events.clone() else {
        let mut response = (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(chat_completions_unavailable()),
        )
            .into_response();
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
        return response;
    };

    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return api_error_response(&ApiError::invalid_request(format!(
                "invalid JSON body: {error}"
            )));
        }
    };
    let extras = match parse_openai_extras(&value) {
        Ok(extras) => extras,
        Err(error) => return api_error_response(&error),
    };
    let mut request = match normalize_chat_request(&value) {
        Ok(request) => request,
        Err(error) => return api_error_response(&error),
    };
    let pipeline = match prepare_chat_pipeline(&value, &mut request, state.tools.as_deref()) {
        Ok(pipeline) => pipeline,
        Err(error) => return api_error_response(&error),
    };
    let mut engine_req = match engine_request(&request, &state.model, &state.models) {
        Ok(engine_req) => engine_req,
        Err(error) => return api_error_response(&error),
    };
    engine_req.seed = extras.seed;
    let meta = CompletionMeta::for_request(
        &request,
        &state.model,
        &state.models,
        format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
        now_unix(),
    );
    let request_id = meta.id.clone();
    let started_at = now_unix_f64();
    let mut tracked = false;
    if let Some(session) = state.session.as_ref() {
        let mut start = HttpRequestStart::new(&request_id, &meta.model, 0);
        if let Some(max_tokens) = request.max_tokens.filter(|limit| *limit > 0) {
            start = start.with_max_tokens(max_tokens as u64);
        }
        match session.begin_request(&start, started_at) {
            Ok(()) => {
                tracked = true;
                if let Err(error) = session.mark_active(&request_id, started_at) {
                    tracing::warn!(
                        %request_id,
                        %error,
                        "failed to mark HTTP session request active"
                    );
                }
            }
            Err(error) => {
                tracing::warn!(
                    %request_id,
                    %error,
                    "failed to begin HTTP session request"
                );
            }
        }
    }
    let mut rounds = 0usize;
    let mut response = loop {
        let mut events = provider(&engine_req);
        if request.stream && !extras.stop.is_empty() {
            events = streaming_bridge::stop_filtered_events(&events, &extras.stop);
        }
        if request.stream {
            break if pipeline.active() {
                let body = streaming_bridge::openai_sse_body_with_pipeline(
                    &events,
                    &meta,
                    request.include_usage,
                    pipeline.stream_pipeline(),
                );
                BridgeResponse::Sse {
                    status: 200,
                    body,
                    error: None,
                }
            } else {
                respond(&request, &events, &meta)
            };
        }
        let mut response = respond(&request, &events, &meta);
        let mut tool_info: Option<(String, Vec<ToolCall>)> = None;
        if let BridgeResponse::Json {
            status: 200, body, ..
        } = &mut response
        {
            match process_chat_body(body, &pipeline) {
                Ok(info) => tool_info = info,
                Err(error) => {
                    if tracked {
                        finish_session_request_error(&state, &request_id);
                    }
                    return api_error_response(&error);
                }
            }
        }
        if let (Some((raw, calls)), Some(registry)) = (tool_info.as_ref(), state.tools.as_ref()) {
            if !calls.is_empty() && rounds + 1 < registry.max_rounds() {
                let results = registry.call_all(calls);
                tools::append_tool_round(&mut engine_req, raw, &results);
                rounds += 1;
                continue;
            }
        }
        break response;
    };
    if tracked {
        if let Some(session) = state.session.as_ref() {
            account_bridge_response(session, &request_id, &response);
        }
    }
    if let BridgeResponse::Json {
        status: 200, body, ..
    } = &mut response
    {
        apply_chat_stops_to_body(body, &extras.stop);
    }
    attach_response_id_headers(bridge_response_http(response), &request_id, false)
}

fn bridge_response_http(response: BridgeResponse) -> Response {
    match response {
        BridgeResponse::Json { status, body } => {
            let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            (status, Json(body)).into_response()
        }
        BridgeResponse::Sse { status, body, .. } => {
            let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            (
                status,
                [
                    (header::CONTENT_TYPE, api::SSE_CONTENT_TYPE),
                    (header::CACHE_CONTROL, api::SSE_CACHE_CONTROL),
                    (
                        header::HeaderName::from_static("x-accel-buffering"),
                        api::SSE_ACCEL_BUFFERING,
                    ),
                ],
                body,
            )
                .into_response()
        }
    }
}

/// Start HTTP session accounting for one inference request. Returns whether
/// the request was admitted and should be finished later.
fn begin_session_request(
    state: &AppState,
    request_id: &str,
    model: &str,
    max_tokens: Option<i64>,
) -> bool {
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

fn finish_session_request_error(state: &AppState, request_id: &str) {
    let Some(session) = state.session.as_ref() else {
        return;
    };
    if let Err(error) = session.finish_request(request_id, RequestFinish::Error, now_unix_f64()) {
        tracing::warn!(%request_id, %error, "failed to finish HTTP session request");
    }
}

/// Serve `/v1/chat/completions` from an incremental streaming provider.
///
/// Streaming requests return an SSE response immediately and relay translated
/// chunks as engine events arrive; streaming failures become in-band error
/// frames plus `[DONE]`. Non-streaming requests collect the event stream and
/// reuse the synchronous bridge translation for the JSON response.
async fn chat_completions_streaming_handler(
    state: AppState,
    provider: EngineStreamProvider,
    body: Bytes,
) -> Response {
    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return api_error_response(&ApiError::invalid_request(format!(
                "invalid JSON body: {error}"
            )));
        }
    };
    let extras = match parse_openai_extras(&value) {
        Ok(extras) => extras,
        Err(error) => return api_error_response(&error),
    };
    let mut request = match normalize_chat_request(&value) {
        Ok(request) => request,
        Err(error) => return api_error_response(&error),
    };
    let pipeline = match prepare_chat_pipeline(&value, &mut request, state.tools.as_deref()) {
        Ok(pipeline) => pipeline,
        Err(error) => return api_error_response(&error),
    };
    let mut engine_req = match engine_request(&request, &state.model, &state.models) {
        Ok(engine_req) => engine_req,
        Err(error) => return api_error_response(&error),
    };
    engine_req.seed = extras.seed;
    let meta = CompletionMeta::for_request(
        &request,
        &state.model,
        &state.models,
        format!("chatcmpl-{}", uuid::Uuid::new_v4().simple()),
        now_unix(),
    );
    let request_id = meta.id.clone();
    let header_id = request_id.clone();
    let tracked = begin_session_request(&state, &request_id, &meta.model, request.max_tokens);
    let provider = if extras.stop.is_empty() {
        provider
    } else {
        streaming_bridge::provider_with_stop_strings(provider, extras.stop.clone())
    };
    if request.stream {
        let session = if tracked { state.session.clone() } else { None };
        if let Some(registry) = state.tools.as_ref() {
            if !pipeline.tools.is_empty() {
                let (receiver, cancel) = streaming_bridge::spawn_openai_sse_tool_loop(
                    provider,
                    engine_req,
                    Arc::clone(registry),
                    meta.clone(),
                    request.include_usage,
                    session,
                    request_id,
                    pipeline.stream_pipeline(),
                );
                return attach_response_id_headers(
                    streaming_bridge::streaming_sse_response(receiver, cancel),
                    &header_id,
                    false,
                );
            }
        }
        let upstream = provider(engine_req, CancellationToken::new());
        let (receiver, cancel) = if pipeline.active() {
            streaming_bridge::spawn_openai_sse_with_pipeline(
                upstream,
                meta.clone(),
                request.include_usage,
                session,
                request_id,
                pipeline.stream_pipeline(),
            )
        } else {
            streaming_bridge::spawn_openai_sse(
                upstream,
                meta.clone(),
                request.include_usage,
                session,
                request_id,
            )
        };
        return attach_response_id_headers(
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
                    finish_session_request_error(&state, &request_id);
                }
                let error = streaming_bridge::stream_error_to_api_error(&error);
                return api_error_response(&error);
            }
        };
        let mut response = respond(&request, &events, &meta);
        let mut tool_info: Option<(String, Vec<ToolCall>)> = None;
        if let BridgeResponse::Json {
            status: 200, body, ..
        } = &mut response
        {
            match process_chat_body(body, &pipeline) {
                Ok(info) => tool_info = info,
                Err(error) => {
                    if tracked {
                        finish_session_request_error(&state, &request_id);
                    }
                    return api_error_response(&error);
                }
            }
        }
        if let (Some((raw, calls)), Some(registry)) = (tool_info.as_ref(), state.tools.as_ref()) {
            if !calls.is_empty() && rounds + 1 < registry.max_rounds() {
                let results = registry.call_all(calls);
                tools::append_tool_round(&mut engine_req, raw, &results);
                rounds += 1;
                continue;
            }
        }
        if tracked {
            if let Some(session) = state.session.as_ref() {
                account_bridge_response(session, &request_id, &response);
            }
        }
        if let BridgeResponse::Json {
            status: 200, body, ..
        } = &mut response
        {
            apply_chat_stops_to_body(body, &extras.stop);
        }
        return attach_response_id_headers(bridge_response_http(response), &request_id, false);
    }
}

async fn metrics_handler(State(state): State<AppState>) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE)],
        metrics_text(&state, now_unix()),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Legacy API compatibility (reference server.py)
// ---------------------------------------------------------------------------

fn legacy_error(
    status: StatusCode,
    error_type: &str,
    code: &str,
    message: impl Into<String>,
) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "type": error_type,
                "code": code,
                "message": message.into(),
            }
        })),
    )
        .into_response()
}

fn legacy_provider_error_response(error: legacy_providers::LegacyProviderError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let error_type = match error.status {
        400 | 409 | 422 => "invalid_request_error",
        404 => "not_found_error",
        503 => "service_unavailable",
        _ => "server_error",
    };
    legacy_error(status, error_type, &error.code, error.message)
}

fn monitor_sum(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let values: Vec<f64> = values.flatten().filter(|value| value.is_finite()).collect();
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum())
    }
}

fn engine_attached(state: &AppState) -> bool {
    state.engine_events.is_some() || state.engine_stream.is_some()
}

fn engine_available(state: &AppState) -> bool {
    engine_attached(state) || state.lifecycle.is_some()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacySlot {
    pub id: u32,
    pub n_ctx: u64,
    pub is_processing: bool,
    pub n_prompt_tokens: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyTelemetryWork {
    pub slots: Vec<LegacySlot>,
    pub requests_omitted: u32,
    pub max_queue: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegacyTelemetryResponse {
    #[serde(flatten)]
    pub status: StatusResponse,
    pub source: String,
    pub monitor: crate::monitor::MonitorSnapshot,
    pub lifecycle: Option<crate::lifecycle_routes::EngineStatus>,
    pub work: LegacyTelemetryWork,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyStatusResponse {
    pub service: String,
    pub model: String,
    pub version: String,
    pub status: String,
    pub loaded: bool,
    pub busy: bool,
    pub queued: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub architecture: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
    pub started: u64,
    pub uptime_s: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropsGenerationSettings {
    pub n_ctx: u64,
    pub params: Value,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PropsModalities {
    pub vision: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyPropsResponse {
    pub default_generation_settings: PropsGenerationSettings,
    pub total_slots: u32,
    pub model_alias: String,
    pub chat_template: String,
    pub chat_template_caps: Value,
    pub modalities: PropsModalities,
    pub models_autoload: bool,
    pub is_sleeping: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build_info: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegacyCompletionResponse {
    pub content: String,
    pub model: String,
    pub tokens_predicted: u64,
    pub tokens_evaluated: u64,
    pub truncated: bool,
    pub stop_type: String,
    pub timings: Value,
}

/// `GET /v1/telemetry`.
pub async fn legacy_telemetry_handler(State(state): State<AppState>) -> Response {
    let mut status = status_response(&state, now_unix());
    let monitor = state
        .web_api
        .as_ref()
        .map(|provider| provider.monitor())
        .unwrap_or_default();
    let lifecycle = state
        .lifecycle
        .as_ref()
        .and_then(|controller| controller.status().ok());
    let loaded = status.loaded.unwrap_or_else(|| engine_available(&state));
    status.loaded = Some(loaded);
    status.busy = Some(status.busy.unwrap_or(false));
    status.queued = Some(status.queued.unwrap_or(0));
    let busy = status.busy.unwrap_or(false);
    let queued = status.queued.unwrap_or(0);
    let slots = if loaded {
        vec![LegacySlot {
            id: 0,
            n_ctx: status.context_length.or(status.max_model_len).unwrap_or(0),
            is_processing: busy,
            n_prompt_tokens: 0,
        }]
    } else {
        Vec::new()
    };
    let gpu = &monitor.hardware.gpu;
    let mut devices: Vec<Value> = gpu
        .cards
        .iter()
        .enumerate()
        .map(|(position, card)| {
            json!({
                "index": card.index.unwrap_or(position as u64),
                "name": card.name,
                "mem_used": card.mem_used_gib,
                "mem_total": card.mem_total_gib,
                "util": card.util_pct,
                "temp": card.temp_c,
                "power": card.power_w,
                "power_limit": card.power_limit_w,
                "pcie_gen": card.pcie_gen,
                "pcie_gen_max": card.pcie_gen_max,
                "pcie_width": card.pcie_width,
                "pcie_width_max": card.pcie_width_max,
            })
        })
        .collect();
    if devices.is_empty()
        && (gpu.name.is_some()
            || gpu.vram_total_gib.is_some()
            || gpu.vram_used_gib.is_some()
            || gpu.util_pct.is_some())
    {
        devices.push(json!({
            "index": 0,
            "name": gpu.name,
            "mem_used": gpu.vram_used_gib,
            "mem_total": gpu.vram_total_gib,
            "util": gpu.util_pct,
            "temp": gpu.temp_c,
            "power": gpu.power_w,
            "power_limit": gpu.power_limit_w,
            "pcie_gen": gpu.pcie_gen,
            "pcie_gen_max": gpu.pcie_gen_max,
            "pcie_width": gpu.pcie_width,
            "pcie_width_max": gpu.pcie_width_max,
        }));
    }
    let history_values: Vec<f64> = monitor
        .speed_history
        .iter()
        .flatten()
        .copied()
        .filter(|value| value.is_finite())
        .collect();
    let mean_speed = if history_values.is_empty() {
        monitor.speed_tok_s
    } else {
        Some(history_values.iter().sum::<f64>() / history_values.len() as f64)
    };
    let recent = &monitor.recent;
    let prompt_tokens = monitor_sum(recent.iter().map(|row| row.prompt_tokens));
    let output_tokens = monitor_sum(recent.iter().map(|row| row.output_tokens));
    let reused_tokens = monitor_sum(recent.iter().map(|row| row.reused_tokens));
    let sampled_at = monitor.sampled_at.unwrap_or_else(|| now_unix() as f64);
    let recent_rows: Vec<Value> = recent
        .iter()
        .map(|row| {
            json!({
                "id": null,
                "time": row.time,
                "duration_s": row.duration_s,
                "finish": if row.state.is_empty() { Value::Null } else { Value::String(row.state.clone()) },
                "state": row.state,
                "prompt_tokens": row.prompt_tokens,
                "reused": row.reused_tokens,
                "output_tokens": row.output_tokens,
                "tps": row.tps,
                "prompt_ms": null,
                "decode_ms": null,
                "first_engine_token_s": null,
            })
        })
        .collect();
    let occupied_slots = slots.iter().filter(|slot| slot.is_processing).count();
    let active = if monitor.state.is_active() { 1 } else { 0 };
    let body = json!({
        "schema_version": 1,
        "source": "server-v1",
        "sampled_at": sampled_at,
        "service": status.service,
        "version": status.version,
        "instance": {
            "id": format!("bitinf-{}-{}", status.started, status.model),
            "boot_time": status.started,
            "started": status.started,
            "uptime_s": status.uptime_s,
            "server": status.service,
            "state": if loaded { "ready" } else { "idle" },
            "engine": status.engine,
            "lifecycle": lifecycle,
        },
        "model": {
            "id": status.model,
            "loaded": loaded,
            "busy": busy,
            "queued": queued,
            "max_model_len": status.max_model_len,
            "context_length": status.context_length,
            "max_context_length": status.max_context_length,
            "architecture": status.architecture,
            "quantization": status.quantization,
            "context": status.context_length.or(status.max_model_len),
            "vision": false,
        },
        "work": {
            "slots_requested": null,
            "slots_effective": 1,
            "active": active,
            "occupied_slots": occupied_slots,
            "queued": queued,
            "waiting": null,
            "outside_slots": null,
            "slots": slots,
            "groups": null,
            "requests": [],
            "requests_omitted": 0,
            "max_queue": null,
        },
        "topology": {"mode": null, "stages": []},
        "recent": recent_rows,
        "rates": {
            "answer_tok_s": monitor.speed_tok_s,
            "answer_window_s": null,
            "prefill_tok_s": null,
            "output_tokens_per_second": mean_speed,
        },
        "devices": devices,
        "ram": {
            "used": monitor.hardware.ram.used_gib,
            "total": monitor.hardware.ram.total_gib,
        },
        "activity": {
            "state": format!("{:?}", monitor.state),
            "state_raw": monitor.state_raw,
            "queued": monitor.queued,
            "active": monitor.state.is_active(),
            "speed_tok_s": monitor.speed_tok_s,
            "context_used": monitor.context_used,
            "context_max": monitor.context_max,
            "progress_done": monitor.progress_done,
            "progress_total": monitor.progress_total,
            "speed_note": monitor.speed_note,
            "recent": recent.len(),
        },
        "quality": {
            "request_correlation": if recent.is_empty() { "unavailable" } else { "reported" },
            "batch_window_rows": "unavailable",
            "batch_window_source": null,
            "stage_in_flight": "unavailable",
            "stage_in_flight_source": null,
            "per_device": if devices.is_empty() { "unavailable" } else { "measured" },
        },
        "totals": {
            "since": null,
            "requests": recent.len(),
            "prompt_tokens": prompt_tokens,
            "output_tokens": output_tokens,
            "reused_tokens": reused_tokens,
        },
        "loaded": loaded,
        "busy": busy,
        "queued": queued,
        "started": status.started,
        "uptime_s": status.uptime_s,
        "monitor": monitor,
        "lifecycle": lifecycle,
    });
    (StatusCode::OK, Json(body)).into_response()
}
/// `GET /status` — llama.cpp-style legacy status snapshot.
pub async fn legacy_status_handler(State(state): State<AppState>) -> Response {
    let status = status_response(&state, now_unix());
    let loaded = status.loaded.unwrap_or_else(|| engine_available(&state));
    let response = LegacyStatusResponse {
        service: status.service,
        model: status.model,
        version: status.version,
        status: if loaded { "ok" } else { "idle" }.to_owned(),
        loaded,
        busy: status.busy.unwrap_or(false),
        queued: status.queued.unwrap_or(0),
        engine: status.engine,
        max_context: status.max_context_length.or(status.max_model_len),
        context_length: status.context_length,
        max_context_length: status.max_context_length,
        architecture: status.architecture_name,
        quantization: status.quantization,
        started: status.started,
        uptime_s: status.uptime_s,
    };
    (StatusCode::OK, Json(response)).into_response()
}

/// `GET /props`.
pub async fn legacy_props_handler(
    State(state): State<AppState>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let asked = query
        .get("model")
        .map(String::as_str)
        .unwrap_or(&state.model);
    let served = asked == state.model || state.models.iter().any(|model| model == asked);
    if !served {
        return legacy_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            "model not found",
        );
    }
    if !engine_available(&state) {
        return legacy_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "engine_not_attached",
            "the engine is not running",
        );
    }
    let status = status_response(&state, now_unix());
    let loaded = status.loaded.unwrap_or(true);
    let n_ctx = status.context_length.or(status.max_model_len).unwrap_or(0);
    let mut params = serde_json::Map::new();
    if let Some(defaults) = state
        .web_api
        .as_ref()
        .map(|provider| provider.settings().defaults)
        .and_then(|defaults| defaults.as_object().cloned())
    {
        for (source, target) in [
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_k", "top_k"),
            ("min_p", "min_p"),
            ("seed", "seed"),
            ("repetition_penalty", "repeat_penalty"),
            ("repeat_penalty", "repeat_penalty"),
            ("presence_penalty", "presence_penalty"),
            ("frequency_penalty", "frequency_penalty"),
            ("penalty_last_n", "repeat_last_n"),
            ("repeat_last_n", "repeat_last_n"),
            ("max_tokens", "n_predict"),
        ] {
            if let Some(value) = defaults.get(source) {
                params.insert(target.to_owned(), value.clone());
            }
        }
    }
    if !params.contains_key("n_predict") {
        params.insert("n_predict".to_owned(), json!(-1));
    }
    (
        StatusCode::OK,
        Json(LegacyPropsResponse {
            default_generation_settings: PropsGenerationSettings {
                n_ctx,
                params: Value::Object(params),
            },
            total_slots: 1,
            model_alias: state.model.clone(),
            chat_template: "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n".to_owned(),
            chat_template_caps: json!({
                "supports_tools": true,
                "supports_tool_calls": true,
                "supports_system_role": true,
                "supports_parallel_tool_calls": true,
                "supports_preserve_reasoning": false,
            }),
            modalities: PropsModalities { vision: false },
            models_autoload: false,
            is_sleeping: !loaded,
            model_path: None,
            build_info: Some(format!("BitInf {}", state.version)),
        }),
    )
        .into_response()
}

/// `GET /slots`.
pub async fn legacy_slots_handler(State(state): State<AppState>) -> Response {
    let status = status_response(&state, now_unix());
    let available = engine_available(&state);
    let loaded = status.loaded.unwrap_or(available);
    if !available || !loaded {
        return (StatusCode::OK, Json(Vec::<LegacySlot>::new())).into_response();
    }
    let slots = vec![LegacySlot {
        id: 0,
        n_ctx: status.context_length.or(status.max_model_len).unwrap_or(0),
        is_processing: status.busy.unwrap_or(false),
        n_prompt_tokens: 0,
    }];
    (StatusCode::OK, Json(slots)).into_response()
}

/// `POST /slots/{id}?action=save|restore`.
pub async fn legacy_slot_action_handler(
    State(state): State<AppState>,
    Path(slot): Path<String>,
    Query(query): Query<std::collections::HashMap<String, String>>,
    body: Bytes,
) -> Response {
    let value: Value = if body.iter().all(u8::is_ascii_whitespace) {
        json!({})
    } else {
        match serde_json::from_slice(&body) {
            Ok(value) => value,
            Err(error) => {
                return legacy_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    format!("invalid JSON body: {error}"),
                )
            }
        }
    };
    let Some(object) = value.as_object() else {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "send a JSON object",
        );
    };
    if slot != "0" {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "this server has one slot: 0",
        );
    }
    let action = query.get("action").map(String::as_str).unwrap_or("");
    if !matches!(action, "save" | "restore") {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "action must be save or restore",
        );
    }
    let Some(filename) = object.get("filename").and_then(Value::as_str) else {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "filename must be a plain file name",
        );
    };
    if filename.is_empty()
        || filename == "."
        || filename == ".."
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains('\0')
    {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "filename must be a plain file name",
        );
    }
    let Some(provider) = state.slot_provider.clone().or_else(|| {
        legacy_providers::JsonFileSlotProvider::from_env()
            .map(|provider| Arc::new(provider) as Arc<dyn legacy_providers::SlotProvider>)
    }) else {
        return legacy_error(
            StatusCode::NOT_IMPLEMENTED,
            "server_error",
            "slot_save_restore_unavailable",
            "slot save/restore is not available on this server",
        );
    };
    let status = status_response(&state, now_unix());
    let loaded = status.loaded.unwrap_or_else(|| engine_available(&state));
    if !loaded {
        return legacy_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "model_not_loaded",
            "the model is not loaded",
        );
    }
    if action == "save" {
        let snapshot = json!({
            "slot": 0,
            "model": state.model,
            "context_length": status.context_length.or(status.max_model_len).unwrap_or(0),
            "tokens": 0,
            "saved_at": now_unix(),
            "status": status,
        });
        match provider.save(0, filename, &snapshot) {
            Ok(result) => (StatusCode::OK, Json(result)).into_response(),
            Err(error) => legacy_provider_error_response(error),
        }
    } else {
        match provider.restore(0, filename) {
            Ok(result) => (StatusCode::OK, Json(result)).into_response(),
            Err(error) => legacy_provider_error_response(error),
        }
    }
}

/// `GET /v1/vram` — query the VRAM provider (optional `?device=N`).
pub async fn legacy_vram_query_handler(
    State(state): State<AppState>,
    Query(query): Query<std::collections::HashMap<String, String>>,
) -> Response {
    let device = match query.get("device") {
        None => None,
        Some(raw) => match raw.parse::<u64>() {
            Ok(device) => Some(device),
            Err(_) => {
                return legacy_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    "device: a CUDA device index (0 or more), or null for every card",
                )
            }
        },
    };
    if let Some(provider) = state.vram_provider.clone() {
        return match provider.query(device) {
            Ok(status) => (StatusCode::OK, Json(status)).into_response(),
            Err(error) => legacy_provider_error_response(error),
        };
    }
    if let Some(monitor) = state.web_api.as_ref().map(|provider| provider.monitor()) {
        if let Some(status) = legacy_providers::VramStatus::from_monitor(&monitor) {
            return (StatusCode::OK, Json(status)).into_response();
        }
    }
    legacy_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable",
        "vram_control_unavailable",
        "VRAM status is not available on this server",
    )
}

/// `POST /v1/vram` — validate and control the VRAM provider.
pub async fn legacy_vram_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return legacy_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                format!("invalid JSON body: {error}"),
            )
        }
    };
    let Some(object) = value.as_object() else {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "send a JSON object",
        );
    };
    let reserve = object.get("reserve_mib");
    let reserve_mib = match reserve.filter(|value| !value.is_null()) {
        None => None,
        Some(value) => match value.as_u64() {
            Some(value) => Some(value),
            None => {
                return legacy_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    "reserve_mib: a whole number of MiB (0 or more), or null for the start's",
                )
            }
        },
    };
    let device_value = object.get("device");
    let device = match device_value.filter(|value| !value.is_null()) {
        None => None,
        Some(value) => match value.as_u64() {
            Some(value) => Some(value),
            None => {
                return legacy_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    "device: a CUDA device index (0 or more), or null for every card",
                )
            }
        },
    };
    if device.is_some() && reserve_mib.is_none() {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "device needs an explicit reserve_mib to free",
        );
    }
    let Some(provider) = state.vram_provider.clone() else {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "this engine cannot resize its VRAM use",
        );
    };
    match provider.reserve(reserve_mib, device) {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(error) => legacy_provider_error_response(error),
    }
}

#[allow(clippy::too_many_arguments)]
fn legacy_completion_stream_frame(
    content: &str,
    stop: bool,
    stop_type: &str,
    model: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: u64,
    error: Option<&Value>,
) -> Bytes {
    let mut payload = json!({
        "content": content,
        "stop": stop,
        "model": model,
        "tokens_evaluated": if stop { prompt_tokens } else { 0 },
        "tokens_predicted": completion_tokens,
        "generation_settings": {},
        "prompt": "",
        "has_new_line": content.contains('\n'),
        "truncated": false,
        "stop_type": stop_type,
        "stopping_word": "",
        "tokens_cached": cached_tokens,
        "timings": {},
    });
    if stop {
        payload["usage"] = json!({
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens.saturating_add(completion_tokens),
        });
    }
    if let Some(error) = error {
        payload["error"] = error.clone();
    }
    Bytes::from(format!("data: {payload}\n\n"))
}

fn legacy_completion_error_frame(model: &str, error: &ApiError) -> Bytes {
    let payload = json!({
        "content": "",
        "stop": true,
        "model": model,
        "tokens_evaluated": 0,
        "tokens_predicted": 0,
        "generation_settings": {},
        "prompt": "",
        "has_new_line": false,
        "truncated": false,
        "stop_type": "error",
        "stopping_word": "",
        "tokens_cached": 0,
        "timings": {},
        "error": {
            "type": error.error_type,
            "message": error.message,
            "param": error.param,
            "code": error.code,
        },
    });
    Bytes::from(format!("data: {payload}\n\n"))
}

fn legacy_completion_sse_response(body: String) -> Response {
    let mut response = Response::new(Body::from(body));
    *response.status_mut() = StatusCode::OK;
    let headers = response.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(api::SSE_CONTENT_TYPE),
    );
    headers.insert(
        header::CACHE_CONTROL,
        HeaderValue::from_static(api::SSE_CACHE_CONTROL),
    );
    headers.insert(
        HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static(api::SSE_ACCEL_BUFFERING),
    );
    response
}

fn legacy_completion_sse_body(events: &[EngineEvent], model: &str) -> String {
    let mut body = String::new();
    let mut generated = 0u64;
    let mut done = false;
    for event in events {
        match event {
            EngineEvent::Token { text } => {
                generated = generated.saturating_add(1);
                let frame = legacy_completion_stream_frame(
                    text, false, "none", model, 0, generated, 0, None,
                );
                body.push_str(&String::from_utf8_lossy(&frame));
            }
            EngineEvent::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                ..
            } => {
                let stop_type = if finish == "length" { "limit" } else { "eos" };
                let frame = legacy_completion_stream_frame(
                    "",
                    true,
                    stop_type,
                    model,
                    *prompt_tokens,
                    *completion_tokens,
                    *cached_tokens,
                    None,
                );
                body.push_str(&String::from_utf8_lossy(&frame));
                done = true;
                break;
            }
            EngineEvent::Error { message, code } => {
                let error = streaming_bridge::engine_error_to_api_error(message, code.as_deref());
                let frame = legacy_completion_error_frame(model, &error);
                body.push_str(&String::from_utf8_lossy(&frame));
                done = true;
                break;
            }
            EngineEvent::Ping => body.push_str(api::SSE_KEEPALIVE),
            EngineEvent::Reasoning { .. } => {}
        }
    }
    if !done {
        let error = ApiError::new(
            500,
            "server_error",
            "the engine ended the request without an answer",
        );
        let frame = legacy_completion_error_frame(model, &error);
        body.push_str(&String::from_utf8_lossy(&frame));
    }
    body
}

fn legacy_completion_from_events(events: &[EngineEvent], model: &str) -> Response {
    let mut content = String::new();
    let mut done: Option<(String, u64, u64)> = None;
    let mut engine_error = None;
    for event in events {
        match event {
            EngineEvent::Token { text } => content.push_str(text),
            EngineEvent::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                ..
            } => done = Some((finish.clone(), *prompt_tokens, *completion_tokens)),
            EngineEvent::Error { message, code } => {
                engine_error = Some(streaming_bridge::engine_error_to_api_error(
                    message,
                    code.as_deref(),
                ));
            }
            EngineEvent::Reasoning { .. } | EngineEvent::Ping => {}
        }
    }
    if let Some(error) = engine_error {
        return api_error_response(&error);
    }
    let Some((finish, prompt_tokens, completion_tokens)) = done else {
        return legacy_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "engine_ended_without_answer",
            "the engine ended the request without an answer",
        );
    };
    let stop_type = if finish == "length" { "limit" } else { "eos" };
    (
        StatusCode::OK,
        Json(LegacyCompletionResponse {
            content,
            model: model.to_owned(),
            tokens_predicted: completion_tokens,
            tokens_evaluated: prompt_tokens,
            truncated: false,
            stop_type: stop_type.to_owned(),
            timings: json!({}),
        }),
    )
        .into_response()
}

/// `POST /completion` — legacy raw non-streaming completion.
pub async fn legacy_completion_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return legacy_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                format!("invalid JSON body: {error}"),
            )
        }
    };
    let Some(object) = value.as_object() else {
        return legacy_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "invalid_request",
            "send a JSON object",
        );
    };
    let prompt = match object.get("prompt").and_then(Value::as_str) {
        Some(prompt) if !prompt.is_empty() => prompt.to_owned(),
        _ => {
            return legacy_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                "send a text prompt and a positive integer n_predict",
            )
        }
    };
    let n_predict = match object.get("n_predict").and_then(Value::as_u64) {
        Some(count) if count > 0 && count <= i64::MAX as u64 => count as i64,
        _ => {
            return legacy_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                "send a text prompt and a positive integer n_predict",
            )
        }
    };
    let temperature = match object.get("temperature") {
        None | Some(Value::Null) => 0.0,
        Some(value) => match value.as_f64() {
            Some(value) if value.is_finite() => value,
            _ => {
                return legacy_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    "temperature must be a finite number",
                )
            }
        },
    };
    let seed = match object.get("seed") {
        None | Some(Value::Null) => None,
        Some(value) => match value.as_u64() {
            Some(seed) => Some(seed),
            None => {
                return legacy_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "invalid_request",
                    "seed must be a non-negative integer",
                )
            }
        },
    };
    let stream = match object.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(value)) => *value,
        Some(_) => {
            return legacy_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                "stream must be true or false",
            )
        }
    };
    let stop_value = object.get("stop").or_else(|| object.get("stop_sequences"));
    let stops: Vec<String> = match stop_value {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(stop)) => vec![stop.clone()],
        Some(Value::Array(items)) => {
            let mut stops = Vec::with_capacity(items.len());
            for item in items {
                let Some(stop) = item.as_str() else {
                    return legacy_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "invalid_request",
                        "stop must be a string or a list of strings",
                    );
                };
                stops.push(stop.to_owned());
            }
            stops
        }
        Some(_) => {
            return legacy_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "invalid_request",
                "stop must be a string or a list of strings",
            )
        }
    };
    let stops: Vec<String> = stops.into_iter().filter(|stop| !stop.is_empty()).collect();
    let requested_model = object
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_owned);
    let engine_req = EngineRequest {
        prompt,
        max_new_tokens: Some(n_predict),
        temperature: Some(temperature),
        seed,
        stream,
        include_usage: false,
        ..Default::default()
    };
    let local_engine = state
        .lifecycle
        .as_ref()
        .and_then(|controller| controller.status().ok())
        .and_then(|status| status.engine)
        .as_deref()
        == Some("bitinf-local");
    let model = requested_model.unwrap_or_else(|| state.model.clone());
    let local_model_accepted = local_engine && state.model != "unknown" && model == state.model;
    let accepted = model == "hy4-flash" || local_model_accepted;
    if !accepted {
        return legacy_error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "model_not_found",
            "raw completion requires hy4-flash",
        );
    }
    if stream {
        if let Some(provider) = state.engine_stream.clone() {
            let provider = if stops.is_empty() {
                provider
            } else {
                streaming_bridge::provider_with_stop_strings(provider, stops.clone())
            };
            let cancel = CancellationToken::new();
            let mut upstream = provider(engine_req, cancel.clone());
            let (sender, receiver) = tokio::sync::mpsc::unbounded_channel::<Bytes>();
            tokio::spawn(async move {
                let mut generated = 0u64;
                loop {
                    let frame = match upstream.recv().await {
                        Some(Ok(EngineEvent::Token { text })) => {
                            generated = generated.saturating_add(1);
                            legacy_completion_stream_frame(
                                &text, false, "none", &model, 0, generated, 0, None,
                            )
                        }
                        Some(Ok(EngineEvent::Done {
                            finish,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                            ..
                        })) => {
                            let stop_type = if finish == "length" { "limit" } else { "eos" };
                            legacy_completion_stream_frame(
                                "",
                                true,
                                stop_type,
                                &model,
                                prompt_tokens,
                                completion_tokens,
                                cached_tokens,
                                None,
                            )
                        }
                        Some(Ok(EngineEvent::Error { message, code })) => {
                            let error = streaming_bridge::engine_error_to_api_error(
                                &message,
                                code.as_deref(),
                            );
                            legacy_completion_error_frame(&model, &error)
                        }
                        Some(Err(error)) => {
                            let error = streaming_bridge::stream_error_to_api_error(&error);
                            legacy_completion_error_frame(&model, &error)
                        }
                        Some(Ok(EngineEvent::Ping)) => {
                            Bytes::from_static(api::SSE_KEEPALIVE.as_bytes())
                        }
                        Some(Ok(EngineEvent::Reasoning { .. })) => continue,
                        None => {
                            let error = ApiError::new(
                                500,
                                "server_error",
                                "the engine ended the request without an answer",
                            );
                            legacy_completion_error_frame(&model, &error)
                        }
                    };
                    let terminal = frame.windows(11).any(|window| window == b"\"stop\":true");
                    if sender.send(frame).is_err() || terminal {
                        break;
                    }
                }
            });
            return streaming_bridge::streaming_sse_response(receiver, cancel);
        }
        if let Some(provider) = state.engine_events.clone() {
            let mut events = provider(&engine_req);
            if !stops.is_empty() {
                events = streaming_bridge::stop_filtered_events(&events, &stops);
            }
            let body = legacy_completion_sse_body(&events, &model);
            return legacy_completion_sse_response(body);
        }
        return legacy_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service_unavailable",
            "engine_not_attached",
            "engine bridge not attached yet",
        );
    }
    if let Some(provider) = state.engine_stream.clone() {
        let provider = if stops.is_empty() {
            provider
        } else {
            streaming_bridge::provider_with_stop_strings(provider, stops.clone())
        };
        let upstream = provider(engine_req.clone(), CancellationToken::new());
        return match streaming_bridge::collect_events(upstream).await {
            Ok(events) => legacy_completion_from_events(&events, &model),
            Err(error) => api_error_response(&streaming_bridge::stream_error_to_api_error(&error)),
        };
    }
    if let Some(provider) = state.engine_events.clone() {
        let mut events = provider(&engine_req);
        if !stops.is_empty() {
            events = streaming_bridge::stop_filtered_events(&events, &stops);
        }
        return legacy_completion_from_events(&events, &model);
    }
    legacy_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "service_unavailable",
        "engine_not_attached",
        "engine bridge not attached yet",
    )
}

/// `GET /v1/images/files/{id}` — reference keeps image files by unguessable name.
pub async fn legacy_image_file_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    if let Some(provider) = state.image_file_provider.clone().or_else(|| {
        legacy_providers::DirectoryImageFiles::from_env()
            .map(|provider| Arc::new(provider) as Arc<dyn legacy_providers::ImageFileProvider>)
    }) {
        return match provider.read_image_file(&id) {
            Ok(file) => {
                let mut response = Response::new(Body::from(file.bytes));
                *response.status_mut() = StatusCode::OK;
                let headers = response.headers_mut();
                if let Ok(value) = HeaderValue::from_str(&file.content_type) {
                    headers.insert(header::CONTENT_TYPE, value);
                }
                headers.insert(
                    HeaderName::from_static("x-content-type-options"),
                    HeaderValue::from_static("nosniff"),
                );
                headers.insert(
                    header::CACHE_CONTROL,
                    HeaderValue::from_static("private, max-age=86400"),
                );
                headers.insert(
                    HeaderName::from_static("cross-origin-resource-policy"),
                    HeaderValue::from_static("same-origin"),
                );
                response
            }
            Err(error) => legacy_provider_error_response(error),
        };
    }
    let legacy_plain_name = id.len() == 32 && id.chars().all(|ch| ch.is_ascii_hexdigit());
    let legacy_name = legacy_providers::valid_image_file_name(&id);
    let images_enabled = state
        .web_api
        .as_ref()
        .is_some_and(|provider| provider.images_status().enabled);
    if !(legacy_plain_name || legacy_name) || !images_enabled {
        return legacy_error(
            StatusCode::NOT_FOUND,
            "not_found_error",
            "not_found",
            "not found (the server keeps the newest images only)",
        );
    }
    legacy_error(
        StatusCode::NOT_IMPLEMENTED,
        "server_error",
        "image_files_unavailable",
        "image file retrieval is not available on this server",
    )
}

fn legacy_web_api_error_response(error: crate::web_api_routes::WebApiError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let mut body = json!({
        "error": {
            "type": error.error_type,
            "message": error.message,
        }
    });
    if let Some(code) = error.code {
        body["error"]["code"] = Value::String(code);
    }
    (status, Json(body)).into_response()
}

fn missing_run_config(error: &crate::web_api_routes::WebApiError) -> bool {
    error.code.as_deref() == Some("runtime_config_unavailable")
        || (error.status == 404 && error.message.to_ascii_lowercase().contains("run config"))
}

fn run_config_missing_response() -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({"error": {"message": "this server was started without a run config"}})),
    )
        .into_response()
}

/// `GET /config` — reference run-config view with a 404 envelope when the
/// injected provider reports that no run config exists.
pub async fn legacy_config_get_handler(State(state): State<AppState>) -> Response {
    let Some(provider) = state.web_api.as_ref() else {
        return run_config_missing_response();
    };
    match provider.config() {
        Ok(view) => (StatusCode::OK, Json(view)).into_response(),
        Err(error) if missing_run_config(&error) => run_config_missing_response(),
        Err(error) => legacy_web_api_error_response(error),
    }
}

/// `POST /config` with `{"set": {"<key>": <value or null>, ...}}`.
pub async fn legacy_config_post_handler(State(state): State<AppState>, body: Bytes) -> Response {
    let Some(provider) = state.web_api.as_ref() else {
        return run_config_missing_response();
    };
    let value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return legacy_web_api_error_response(crate::web_api_routes::WebApiError::bad_request(
                format!("invalid JSON body: {error}"),
            ))
        }
    };
    let Some(object) = value.as_object() else {
        return legacy_web_api_error_response(crate::web_api_routes::WebApiError::bad_request(
            "send {\"set\": {\"<key>\": <value or null>, ...}}",
        ));
    };
    let Some(set) = object.get("set").and_then(Value::as_object) else {
        return legacy_web_api_error_response(crate::web_api_routes::WebApiError::bad_request(
            "send {\"set\": {\"<key>\": <value or null>, ...}}",
        ));
    };
    if set.is_empty() {
        return legacy_web_api_error_response(crate::web_api_routes::WebApiError::bad_request(
            "send {\"set\": {\"<key>\": <value or null>, ...}}",
        ));
    }
    match provider.update_config(set) {
        Ok(update) => (StatusCode::OK, Json(update)).into_response(),
        Err(error) if missing_run_config(&error) => run_config_missing_response(),
        Err(error) => legacy_web_api_error_response(error),
    }
}

/// Build the router for the given state.
///
/// When [`AppState::auth`] is set, [`with_auth_layer`] wraps the API routes
/// (and the fallback) so protected paths return the middleware's 401 envelope
/// while the configured exempt paths remain reachable. The static Web UI
/// routes from [`crate::web_ui`] are merged after that layer so the page and
/// its assets stay public, like reference's static `do_GET` branches.
pub fn router(state: AppState) -> Router {
    let auth = state.auth.clone();
    let cors_origins = state.cors_origins.clone();
    let public_image_router = Router::new()
        .route("/v1/images/files/{id}", get(legacy_image_file_handler))
        .with_state(state.clone());
    let router = Router::new()
        .route("/v1/status", get(status_handler))
        .route("/v1/models", get(models_handler))
        .route("/models", get(models_handler))
        .route("/v1/models/{id}", get(model_retrieve_handler))
        .route(
            "/v1/models/load",
            post(crate::lifecycle_routes::load_model_handler),
        )
        .route(
            "/v1/models/unload",
            post(crate::lifecycle_routes::unload_model_handler),
        )
        .route(
            "/v1/engine/status",
            get(crate::lifecycle_routes::engine_status_handler),
        )
        .route(
            "/api/engine/status",
            get(crate::lifecycle_routes::engine_status_handler),
        )
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route(
            crate::dialects::ANTHROPIC_MESSAGES_PATH,
            post(crate::dialect_routes::anthropic_messages_handler),
        )
        .route(
            crate::dialects::RESPONSES_PATH,
            post(crate::dialect_routes::responses_handler),
        )
        .route("/v1/responses/{id}", get(responses_retrieve_handler))
        .route(
            "/v1/messages/count_tokens",
            post(messages_count_tokens_handler),
        )
        .route("/config", get(legacy_config_get_handler))
        .route("/config", post(legacy_config_post_handler))
        .route(
            "/settings",
            get(crate::web_api_routes::settings_get_handler),
        )
        .route(
            "/settings",
            post(crate::web_api_routes::settings_post_handler),
        )
        .route("/mcp", get(crate::web_api_routes::mcp_status_handler))
        .route("/mcp/tools", get(crate::web_api_routes::mcp_tools_handler))
        .route("/mcp/call", post(crate::web_api_routes::mcp_call_handler))
        .route(
            "/api/expert-heat",
            get(crate::web_api_routes::expert_heat_handler),
        )
        .route(
            "/api/requests",
            get(crate::web_api_routes::requests_handler),
        )
        .route("/stats", get(crate::web_api_routes::stats_handler))
        .route(
            "/api/monitor/status",
            get(crate::web_api_routes::stats_handler),
        )
        .route(
            "/v1/images/status",
            get(crate::web_api_routes::image_status_handler),
        )
        .route(
            "/v1/images/generations",
            post(crate::web_api_routes::image_generations_handler),
        )
        .route("/v1/telemetry", get(legacy_telemetry_handler))
        .route(
            "/v1/load",
            post(crate::lifecycle_routes::load_model_handler),
        )
        .route(
            "/v1/unload",
            post(crate::lifecycle_routes::unload_model_handler),
        )
        .route("/v1/vram", get(legacy_vram_query_handler))
        .route("/v1/vram", post(legacy_vram_handler))
        .route("/slots", get(legacy_slots_handler))
        .route("/slots/{id}", post(legacy_slot_action_handler))
        .route("/props", get(legacy_props_handler))
        .route("/status", get(legacy_status_handler))
        .route("/completion", post(legacy_completion_handler))
        .route("/metrics/prometheus", get(metrics_handler))
        .route(
            "/v1/v1/messages",
            post(crate::dialect_routes::anthropic_messages_handler),
        )
        .route(
            "/v1/v1/messages/count_tokens",
            post(messages_count_tokens_handler),
        )
        .route("/metrics", get(metrics_handler))
        .route("/health", get(health_handler))
        .route("/api/health", get(health_handler))
        .fallback(not_found_handler)
        .with_state(state);
    let router = match auth {
        Some(auth) => with_auth_layer(router, auth),
        None => router,
    };
    // Static Web UI page/assets stay public like reference's `do_GET` branches;
    // the API routes above keep the API-key layer.
    let router = router
        .merge(crate::web_ui::router())
        .merge(public_image_router);
    // Outermost layer: even auth-middleware 401s and no-provider 503s on
    // `/v1/messages` get the Anthropic error envelope, request id body field
    // and `request-id` header that reference's `_json` adds.
    let router = router.layer(axum::middleware::from_fn(
        crate::dialect_routes::anthropic_error_envelope_middleware,
    ));
    // reference's CORS runs before auth and answers OPTIONS with 204; it adds
    // headers on /v1/* only when an Origin matches the configured list (or
    // `"*"` is configured).
    let router = router.layer(axum::middleware::from_fn_with_state(
        cors_origins,
        cors_middleware,
    ));
    router.layer(axum::middleware::from_fn(response_id_middleware))
}

fn cors_allow_origin(origins: &[String], origin: Option<&str>) -> Option<String> {
    if origins.iter().any(|allowed| allowed == "*") {
        return Some("*".to_owned());
    }
    let origin = origin?.trim_end_matches('/');
    origins
        .iter()
        .any(|allowed| allowed.trim_end_matches('/') == origin)
        .then(|| origin.to_owned())
}

fn apply_cors_headers(
    response: &mut Response,
    allow_origin: &str,
    requested_headers: Option<&str>,
) {
    let headers = response.headers_mut();
    if let Ok(value) = HeaderValue::from_str(allow_origin) {
        headers.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, value);
    }
    if allow_origin != "*" {
        headers.append(header::VARY, HeaderValue::from_static("Origin"));
    }
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    let allowed_headers = requested_headers
        .unwrap_or("Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta");
    if let Ok(value) = HeaderValue::from_str(allowed_headers) {
        headers.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, value);
    }
    headers.insert(
        header::ACCESS_CONTROL_MAX_AGE,
        HeaderValue::from_static("600"),
    );
}

async fn response_id_middleware(request: Request<Body>, next: Next) -> Response {
    let path = request.uri().path().to_owned();
    let mut response = next.run(request).await;
    if path.starts_with("/v1/") {
        let existing = response
            .headers()
            .get("request-id")
            .or_else(|| response.headers().get("x-request-id"))
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let id = existing.unwrap_or_else(|| {
            let value = uuid::Uuid::new_v4().simple().to_string();
            format!("req_{}", &value[..12])
        });
        if let Ok(value) = HeaderValue::from_str(&id) {
            let headers = response.headers_mut();
            if !headers.contains_key("x-request-id") {
                headers.insert(HeaderName::from_static("x-request-id"), value.clone());
            }
            if !headers.contains_key("x-session-id") {
                headers.insert(HeaderName::from_static("x-session-id"), value.clone());
            }
            if path == "/v1/messages" && !headers.contains_key("request-id") {
                headers.insert(HeaderName::from_static("request-id"), value);
            }
        }
    }
    response
}

async fn cors_middleware(
    State(origins): State<Vec<String>>,
    request: Request<Body>,
    next: Next,
) -> Response {
    let api_path = request.uri().path().starts_with("/v1/");
    let origin = request
        .headers()
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let allow_origin = if api_path {
        cors_allow_origin(&origins, origin.as_deref())
    } else {
        None
    };
    let requested_headers = request
        .headers()
        .get("access-control-request-headers")
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    if request.method() == Method::OPTIONS {
        let mut response = StatusCode::NO_CONTENT.into_response();
        if let Some(allow_origin) = allow_origin.as_deref() {
            apply_cors_headers(&mut response, allow_origin, requested_headers.as_deref());
        }
        return response;
    }
    let mut response = next.run(request).await;
    if let Some(allow_origin) = allow_origin.as_deref() {
        apply_cors_headers(&mut response, allow_origin, requested_headers.as_deref());
    }
    response
}

/// Serve the scaffold on `listener` using the default state.
pub async fn serve(listener: TcpListener) -> std::io::Result<()> {
    serve_with_state(listener, AppState::default()).await
}

/// Serve the scaffold on `listener` with caller-provided state.
pub async fn serve_with_state(listener: TcpListener, state: AppState) -> std::io::Result<()> {
    axum::serve(listener, router(state)).await
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn now_unix_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Map an OpenAI/engine finish reason onto the session accounting enum.
fn request_finish_from_reason(reason: Option<&str>) -> RequestFinish {
    match reason {
        Some("length" | "max_tokens") => RequestFinish::Length,
        Some("cancel" | "cancelled") => RequestFinish::Cancel,
        Some("timeout") => RequestFinish::Timeout,
        Some("error") => RequestFinish::Error,
        _ => RequestFinish::Stop,
    }
}

/// Copy usage from a bridge response into the session and finish the request.
///
/// JSON responses expose `usage` on the body. SSE responses expose it on the
/// final data chunk when `stream_options.include_usage` is set; the latest
/// non-empty `finish_reason` chunk is used to classify completion.
fn account_bridge_response(session: &HttpSession, request_id: &str, response: &BridgeResponse) {
    let at = now_unix_f64();
    match response {
        BridgeResponse::Json { status, body } => {
            if let Some(usage) = body.get("usage").filter(|value| value.is_object()) {
                if let Err(error) = session.record_usage_json(request_id, usage, at) {
                    tracing::warn!(%request_id, %error, "failed to record JSON usage");
                }
            }
            let finish = if *status >= 400 {
                RequestFinish::Error
            } else {
                request_finish_from_reason(
                    body.pointer("/choices/0/finish_reason")
                        .and_then(Value::as_str),
                )
            };
            if let Err(error) = session.finish_request(request_id, finish, at) {
                tracing::warn!(%request_id, %error, "failed to finish HTTP session request");
            }
        }
        BridgeResponse::Sse { body, error, .. } => {
            let mut finish_reason: Option<String> = None;
            for line in body.lines() {
                let Some(payload) = line.strip_prefix("data: ") else {
                    continue;
                };
                if payload.trim() == "[DONE]" {
                    continue;
                }
                let Ok(chunk) = serde_json::from_str::<Value>(payload) else {
                    continue;
                };
                if let Some(usage) = chunk.get("usage").filter(|value| value.is_object()) {
                    if let Err(error) = session.record_usage_json(request_id, usage, at) {
                        tracing::warn!(%request_id, %error, "failed to record SSE usage");
                    }
                }
                if let Some(reason) = chunk
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
                    .filter(|reason| !reason.is_empty())
                {
                    finish_reason = Some(reason.to_owned());
                }
            }
            let finish = if error.is_some() {
                RequestFinish::Error
            } else {
                request_finish_from_reason(finish_reason.as_deref())
            };
            if let Err(error) = session.finish_request(request_id, finish, at) {
                tracing::warn!(%request_id, %error, "failed to finish HTTP session request");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use serde_json::{json, Value};
    use tokio::sync::mpsc::UnboundedSender;
    use tower::ServiceExt;

    use crate::engine_runtime::RuntimeError;
    use crate::engine_service::EngineServiceError;

    type StreamSender = UnboundedSender<Result<EngineEvent, EngineServiceError>>;
    type StreamSenders = Arc<Mutex<Option<StreamSender>>>;
    type StreamTokens = Arc<Mutex<Option<CancellationToken>>>;

    fn streaming_state() -> (AppState, StreamSenders, StreamTokens) {
        let senders = Arc::new(Mutex::new(None::<StreamSender>));
        let tokens = Arc::new(Mutex::new(None::<CancellationToken>));
        let sender_slot = Arc::clone(&senders);
        let token_slot = Arc::clone(&tokens);
        let state = fixed_state().with_engine_stream(move |_request, cancel| {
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

    async fn collect_body_text(mut body: axum::body::Body) -> String {
        let mut out = String::new();
        while let Some(data) = next_body_data(&mut body).await {
            out.push_str(std::str::from_utf8(&data).unwrap());
        }
        out
    }

    fn fixed_state() -> AppState {
        AppState::new("bitinf", "qwen-test", "0.1.0", 1_700_000_000)
    }

    #[test]
    fn status_payload_matches_reference_fields() {
        let payload = status_response(&fixed_state(), 1_700_000_042);
        assert_eq!(
            serde_json::to_value(&payload).unwrap(),
            json!({
                "service": "bitinf",
                "model": "qwen-test",
                "version": "0.1.0",
                "started": 1_700_000_000_u64,
                "uptime_s": 42,
            })
        );
    }

    #[test]
    fn uptime_saturates_when_clock_is_before_start() {
        let payload = status_response(&fixed_state(), 1_699_999_000);
        assert_eq!(payload.uptime_s, 0);
        assert!(metrics_text(&fixed_state(), 1_699_999_000).contains("bitinf_uptime_seconds 0\n"));
    }

    #[test]
    fn health_payload_is_ok() {
        assert_eq!(
            serde_json::to_value(health_response(&fixed_state())).unwrap(),
            json!({
                "status": "ok",
                "service": "bitinf",
                "model": "qwen-test",
                "version": "0.1.0",
            })
        );
    }

    #[test]
    fn metrics_text_is_prometheus_exposition() {
        let text = metrics_text(&fixed_state(), 1_700_000_042);
        assert_eq!(
            text,
            concat!(
                "# HELP bitinf_service_info Service identity and version.\n",
                "# TYPE bitinf_service_info gauge\n",
                "bitinf_service_info{service=\"bitinf\",model=\"qwen-test\",version=\"0.1.0\"} 1\n",
                "# HELP bitinf_start_time_seconds Unix timestamp when the server started.\n",
                "# TYPE bitinf_start_time_seconds gauge\n",
                "bitinf_start_time_seconds 1700000000\n",
                "# HELP bitinf_uptime_seconds Seconds since the server started.\n",
                "# TYPE bitinf_uptime_seconds gauge\n",
                "bitinf_uptime_seconds 42\n",
            )
        );
    }

    #[test]
    fn metrics_label_values_are_escaped() {
        let state = AppState::new("bit\"inf\\x\ny", "m", "v", 10);
        let text = metrics_text(&state, 10);
        assert!(text.contains(
            "bitinf_service_info{service=\"bit\\\"inf\\\\x\\ny\",model=\"m\",version=\"v\"} 1\n"
        ));
    }

    #[tokio::test]
    async fn router_serves_v1_status_json() {
        let app = router(fixed_state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["service"], "bitinf");
        assert_eq!(body["model"], "qwen-test");
        assert_eq!(body["version"], "0.1.0");
        assert_eq!(body["started"], 1_700_000_000_u64);
    }

    #[tokio::test]
    async fn router_serves_prometheus_metrics() {
        let app = router(fixed_state());
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            PROMETHEUS_CONTENT_TYPE
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.contains("# TYPE bitinf_service_info gauge\n"));
        assert!(text.contains("bitinf_start_time_seconds 1700000000\n"));
        assert!(text.contains("bitinf_uptime_seconds "));
    }

    #[tokio::test]
    async fn router_serves_both_health_routes() {
        for path in ["/health", "/api/health"] {
            let response = router(fixed_state())
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "path {path}");
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["status"], "ok");
            assert_eq!(body["service"], "bitinf");
        }
    }

    #[tokio::test]
    async fn router_rejects_unknown_routes_and_methods() {
        let not_found = router(fixed_state())
            .oneshot(Request::builder().uri("/nope").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(not_found.status(), StatusCode::NOT_FOUND);

        let wrong_method = router(fixed_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(wrong_method.status(), StatusCode::METHOD_NOT_ALLOWED);
    }

    #[test]
    fn models_payload_is_openai_style() {
        assert_eq!(
            serde_json::to_value(models_response(&fixed_state())).unwrap(),
            json!({
                "object": "list",
                "data": [{
                    "id": "qwen-test",
                    "object": "model",
                    "created": 1_700_000_000_u64,
                    "owned_by": "bitinf",
                }],
            })
        );
    }

    #[test]
    fn explicit_models_override_the_default_single_model() {
        let state = fixed_state().with_models(["qwen-a", "qwen-b"]);
        let payload = models_response(&state);
        let ids: Vec<&str> = payload.data.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["qwen-a", "qwen-b"]);
        assert!(payload
            .data
            .iter()
            .all(|m| m.object == "model" && m.created == 1_700_000_000));

        let empty = models_response(&fixed_state().with_models(Vec::<String>::new()));
        assert_eq!(empty.data.len(), 1);
        assert_eq!(empty.data[0].id, "qwen-test");
    }

    #[tokio::test]
    async fn router_serves_openai_model_list_json() {
        let app = router(fixed_state().with_models(["qwen-a", "qwen-b"]));
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body,
            json!({
                "object": "list",
                "data": [
                    {
                        "id": "qwen-a",
                        "object": "model",
                        "created": 1_700_000_000_u64,
                        "owned_by": "bitinf",
                    },
                    {
                        "id": "qwen-b",
                        "object": "model",
                        "created": 1_700_000_000_u64,
                        "owned_by": "bitinf",
                    },
                ],
            })
        );
    }

    #[tokio::test]
    async fn router_serves_default_model_without_explicit_models() {
        let response = router(fixed_state())
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body["data"],
            json!([{
                "id": "qwen-test",
                "object": "model",
                "created": 1_700_000_000_u64,
                "owned_by": "bitinf",
            }])
        );
    }

    #[tokio::test]
    async fn router_chat_completions_returns_503_json_until_bridge_attached() {
        let response = router(fixed_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["message"], "engine bridge not attached yet");
        assert_eq!(body["error"]["type"], "service_unavailable");
        assert_eq!(body["error"]["code"], "engine_bridge_not_attached");
        assert!(body["error"]["param"].is_null());
    }

    fn mock_engine_events() -> Vec<EngineEvent> {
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

    #[tokio::test]
    async fn router_chat_completions_returns_json_via_mock_engine_provider() {
        let captured = Arc::new(Mutex::new(Vec::<EngineRequest>::new()));
        let sink = Arc::clone(&captured);
        let state = fixed_state().with_engine_events(move |request| {
            sink.lock().unwrap().push(request.clone());
            mock_engine_events()
        });
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert!(
            body["id"].as_str().unwrap().starts_with("chatcmpl-"),
            "unexpected id: {body}"
        );
        assert_eq!(body["object"], "chat.completion");
        assert_eq!(body["model"], "qwen-test");
        assert_eq!(body["choices"][0]["message"]["role"], "assistant");
        assert_eq!(body["choices"][0]["message"]["content"], "Hello");
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["usage"]["prompt_tokens"], 7);
        assert_eq!(body["usage"]["completion_tokens"], 2);
        assert_eq!(body["usage"]["total_tokens"], 9);

        let captured = captured.lock().unwrap();
        assert_eq!(captured.len(), 1);
        assert_eq!(captured[0].model, "qwen-test");
        assert_eq!(captured[0].max_new_tokens, Some(16));
        assert!(!captured[0].stream);
        assert_eq!(
            captured[0].prompt,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[tokio::test]
    async fn router_chat_completions_returns_sse_via_mock_engine_provider() {
        let captured = Arc::new(Mutex::new(Vec::<EngineRequest>::new()));
        let sink = Arc::clone(&captured);
        let state = fixed_state().with_engine_events(move |request| {
            sink.lock().unwrap().push(request.clone());
            vec![
                EngineEvent::Ping,
                EngineEvent::Token {
                    text: "Hi".to_owned(),
                },
                EngineEvent::Done {
                    finish: "stop".to_owned(),
                    prompt_tokens: 3,
                    completion_tokens: 1,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                },
            ]
        });
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            api::SSE_CONTENT_TYPE
        );
        assert_eq!(
            response.headers().get(header::CACHE_CONTROL).unwrap(),
            api::SSE_CACHE_CONTROL
        );
        assert_eq!(
            response
                .headers()
                .get("x-accel-buffering")
                .unwrap()
                .to_str()
                .unwrap(),
            api::SSE_ACCEL_BUFFERING
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        assert!(text.starts_with(": keep-alive\n\n"), "body: {text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "body: {text}");
        assert!(text.contains(r#""content":"Hi""#), "body: {text}");
        assert!(text.contains(r#""finish_reason":"stop""#), "body: {text}");
        assert!(text.contains(r#""choices":[]"#), "body: {text}");
        assert!(
            !text.contains("data: [DONE]\n\ndata: [DONE]"),
            "body: {text}"
        );

        let captured = captured.lock().unwrap();
        assert_eq!(captured.len(), 1);
        assert!(captured[0].stream);
        assert!(captured[0].include_usage);
    }

    #[tokio::test]
    async fn router_chat_completions_rejects_invalid_requests_with_400() {
        let captured = Arc::new(Mutex::new(Vec::<EngineRequest>::new()));
        let sink = Arc::clone(&captured);
        let make_state = move || {
            let sink = Arc::clone(&sink);
            fixed_state().with_engine_events(move |request| {
                sink.lock().unwrap().push(request.clone());
                mock_engine_events()
            })
        };

        for (content_type, raw) in [
            ("application/json", r#"{"model":"qwen-test"}"#),
            ("application/json", "{"),
        ] {
            let response = router(make_state())
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header(header::CONTENT_TYPE, content_type)
                        .body(Body::from(raw))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "body {raw}");
            assert_eq!(
                response.headers().get(header::CONTENT_TYPE).unwrap(),
                "application/json"
            );
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["type"], "invalid_request_error", "body {raw}");
            assert!(body["error"]["message"].is_string(), "body {raw}");
        }
        assert!(
            captured.lock().unwrap().is_empty(),
            "provider must not run for invalid requests"
        );
    }

    fn keyed_state() -> AppState {
        fixed_state().with_auth(AuthState::from_keys(["alpha"]))
    }

    #[tokio::test]
    async fn router_auth_returns_401_without_key_and_200_with_bearer_or_x_api_key() {
        let app = router(keyed_state());

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["type"], "authentication_error");
        assert_eq!(body["error"]["message"], "missing or wrong API key");

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header(header::AUTHORIZATION, "Bearer alpha")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["data"][0]["id"], "qwen-test");

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .header("x-api-key", "alpha")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn router_auth_exempts_health_metrics_and_status_without_key() {
        let app = router(keyed_state());
        for path in ["/health", "/api/health", "/metrics", "/v1/status"] {
            let response = app
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "path {path}");
        }

        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/chat/completions")
                    .method("POST")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn router_auth_uses_configured_exempt_paths_and_keyless_state_stays_open() {
        let limited =
            fixed_state().with_auth(AuthState::from_keys(["alpha"]).with_exempt_paths(["/health"]));
        let app = router(limited);
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let keyless = router(fixed_state().with_auth(AuthState::default()));
        let response = keyless
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn router_chat_completion_records_http_session_accounting() {
        let session = Arc::new(HttpSession::with_started_at(1.0));
        let state = keyed_state()
            .with_session(Arc::clone(&session))
            .with_engine_events(|_| mock_engine_events());
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::AUTHORIZATION, "Bearer alpha")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        let request_id = body["id"].as_str().unwrap().to_owned();

        let snapshot = session.snapshot();
        assert_eq!(snapshot.totals.requests, 1);
        assert_eq!(snapshot.totals.prompt_tokens, 7);
        assert_eq!(snapshot.totals.output_tokens, 2);
        assert!(snapshot.active.is_empty());
        assert_eq!(snapshot.recent.len(), 1);
        assert_eq!(snapshot.recent[0].max_tokens, Some(16));

        let usage = session.openai_usage_json(&request_id).unwrap();
        assert_eq!(usage["prompt_tokens"], 7);
        assert_eq!(usage["completion_tokens"], 2);
        assert_eq!(usage["total_tokens"], 9);
        assert_eq!(session.session_usage_json()["prompt_tokens"], 7);
    }

    #[tokio::test]
    async fn router_sse_chat_completion_records_http_session_usage() {
        let session = Arc::new(HttpSession::with_started_at(1.0));
        let state = fixed_state()
            .with_session(Arc::clone(&session))
            .with_engine_events(|_| {
                vec![
                    EngineEvent::Token {
                        text: "Hi".to_owned(),
                    },
                    EngineEvent::Done {
                        finish: "length".to_owned(),
                        prompt_tokens: 3,
                        completion_tokens: 1,
                        cached_tokens: 0,
                        reasoning_tokens: 0,
                    },
                ]
            });
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let _ = to_bytes(response.into_body(), usize::MAX).await.unwrap();

        let snapshot = session.snapshot();
        assert_eq!(snapshot.totals.requests, 1);
        assert_eq!(snapshot.totals.prompt_tokens, 3);
        assert_eq!(snapshot.totals.output_tokens, 1);
        assert!(snapshot.active.is_empty());
        assert_eq!(snapshot.recent.len(), 1);
    }

    #[tokio::test]
    async fn streaming_provider_emits_openai_sse_incrementally() {
        let (state, senders, _tokens) = streaming_state();
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers().get(header::CONTENT_TYPE).unwrap(),
            api::SSE_CONTENT_TYPE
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
        assert!(first.contains(r#""content":"Hel""#), "first body: {first}");
        assert!(
            first.contains(r#""role":"assistant""#),
            "first body: {first}"
        );
        assert!(!first.contains("[DONE]"), "first body: {first}");

        sender
            .send(Ok(EngineEvent::Token {
                text: "lo".to_owned(),
            }))
            .unwrap();
        let second = next_body_data(&mut body).await.expect("second token frame");
        let second = String::from_utf8(second.to_vec()).unwrap();
        assert!(
            second.contains(r#""content":"lo""#),
            "second body: {second}"
        );
        assert!(
            !second.contains(r#""role":"assistant""#),
            "second body: {second}"
        );

        sender
            .send(Ok(EngineEvent::Done {
                finish: "stop".to_owned(),
                prompt_tokens: 3,
                completion_tokens: 2,
                cached_tokens: 0,
                reasoning_tokens: 0,
            }))
            .unwrap();
        let rest = collect_body_text(body).await;
        assert!(rest.contains(r#""finish_reason":"stop""#), "rest: {rest}");
        assert!(rest.contains(r#""total_tokens":5"#), "rest: {rest}");
        assert!(rest.ends_with("data: [DONE]\n\n"), "rest: {rest}");
    }

    #[tokio::test]
    async fn streaming_provider_cancels_engine_when_body_is_dropped() {
        let (state, senders, tokens) = streaming_state();
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let sender = senders.lock().unwrap().take().unwrap();
        let token = tokens.lock().unwrap().clone().unwrap();
        assert!(!token.is_cancelled());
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
    async fn streaming_provider_error_becomes_openai_error_frames() {
        let (state, senders, _tokens) = streaming_state();
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let sender = senders.lock().unwrap().take().unwrap();
        sender
            .send(Err(EngineServiceError::Runtime(RuntimeError::Cancelled)))
            .unwrap();
        let text = collect_body_text(response.into_body()).await;
        assert!(text.contains("the request was cancelled"), "body: {text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "body: {text}");
    }

    #[tokio::test]
    async fn streaming_provider_serves_non_streaming_json() {
        let state = fixed_state().with_engine_stream(|_request, cancel| {
            let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
            tokio::spawn(async move {
                for event in mock_engine_events() {
                    let _ = sender.send(Ok(event));
                }
            });
            EngineEventStream::from_receiver(receiver, cancel)
        });
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["choices"][0]["message"]["content"], "Hello");
        assert_eq!(body["usage"]["total_tokens"], 9);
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

    fn write_tool() -> Value {
        json!([{
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]
                }
            }
        }])
    }

    async fn post_chat(state: AppState, body: Value) -> (StatusCode, Value) {
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    #[tokio::test]
    async fn chat_json_exposes_tool_calls_and_recovers_damaged_arguments() {
        let call = "Let me write it.\n\n<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>";
        let state = scripted_state(call, "stop");
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "write it"}],
                "tools": write_tool()
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        assert_eq!(choice["message"]["content"], "Let me write it.\n\n");
        let calls = choice["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "write_file");
        let arguments: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(arguments, json!({"path": "a.txt", "content": "hello"}));
        assert!(body.get(crate::compat::REJECTED_TOOL_CALLS_KEY).is_none());

        // Damaged JSON array arguments are recovered through the lenient reader.
        let call = "<tool_call>\n<function=todo_write>\n<parameter=todos>\n[{'content': 'a', 'status': 'pending'},\n</parameter>\n</function>\n</tool_call>";
        let state = scripted_state(call, "stop");
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "todos"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "todo_write",
                        "parameters": {"type": "object", "properties": {"todos": {"type": "array"}}}
                    }
                }]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let arguments: Value = serde_json::from_str(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            arguments,
            json!({"todos": [{"content": "a", "status": "pending"}]})
        );
    }

    #[tokio::test]
    async fn chat_undeclared_and_cut_calls_become_markers() {
        let undeclared = "<tool_call>\n<function=get_indicators>\n<parameter=symbol>\n600076\n</parameter>\n</function>\n</tool_call>";
        let state = scripted_state(undeclared, "stop");
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "x"}],
                "tools": write_tool()
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["choices"][0]["message"]["content"], undeclared);
        assert!(body["choices"][0]["message"].get("tool_calls").is_none());
        assert_eq!(
            body[crate::compat::REJECTED_TOOL_CALLS_KEY],
            json!([{"name": "get_indicators", "reason": "undeclared"}])
        );

        // A call cut by max_tokens is not part of the answer text; the marker
        // reports it and no tool call is exposed.
        let cut = "<tool_call>\n<function=write_file>\n<parameter=content>\nxxxx";
        let state = scripted_state(cut, "length");
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "write"}],
                "tools": write_tool()
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(body["choices"][0]["message"]["content"], "");
        assert!(body["choices"][0]["message"].get("tool_calls").is_none());
        assert_eq!(
            body[crate::compat::UNREAD_TOOL_MARKUP_KEY],
            json!({"reason": "cut_off", "chars": 0})
        );
    }

    #[tokio::test]
    async fn chat_structured_output_validates_and_streams_error_frames() {
        let state = scripted_state("{\"answer\":4}", "stop");
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "give json"}],
                "response_format": {"type": "json_object"}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["message"]["content"], "{\"answer\":4}");

        let state = scripted_state("no json at all", "stop");
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "give json"}],
                "response_format": {"type": "json_object"}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["type"], "structured_output_failed");
        assert_eq!(body["error"]["code"], "structured_output_failed");
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("did not return valid JSON"));

        // Schema validation fails on a wrong type and passes on valid output.
        let schema = json!({
            "type": "json_schema",
            "json_schema": {"name": "answer", "strict": true, "schema": {
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"],
                "additionalProperties": false
            }}
        });
        let state = scripted_state("{\"answer\":\"4\"}", "stop");
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "give json"}],
                "response_format": schema
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_eq!(body["error"]["code"], "structured_output_failed");

        // Invalid root schemas are rejected before the model runs.
        let captured = Arc::new(Mutex::new(0usize));
        let sink = Arc::clone(&captured);
        let state = fixed_state().with_engine_events(move |_request| {
            *sink.lock().unwrap() += 1;
            mock_engine_events()
        });
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "x"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bad", "schema": {"type": "array"}}
                }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("only JSON objects"));
        assert_eq!(*captured.lock().unwrap(), 0);

        // Streaming a bad structured answer yields error frames only (no
        // content delta), then [DONE].
        let state = scripted_state("no json at all", "stop");
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "qwen-test",
                            "messages": [{"role": "user", "content": "x"}],
                            "stream": true,
                            "response_format": {"type": "json_object"}
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let text = collect_body_text(response.into_body()).await;
        assert!(text.contains("structured_output_failed"), "body: {text}");
        assert!(!text.contains("\"delta\""), "body: {text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "body: {text}");

        // Streaming a valid structured answer emits the canonical JSON content.
        let state = scripted_state("{\"answer\":4}", "stop");
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        json!({
                            "model": "qwen-test",
                            "messages": [{"role": "user", "content": "x"}],
                            "stream": true,
                            "response_format": {"type": "json_object"}
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let text = collect_body_text(response.into_body()).await;
        assert!(
            text.contains(r#""content":"{\"answer\":4}""#),
            "body: {text}"
        );
        assert!(text.contains(r#""finish_reason":"stop""#), "body: {text}");
        assert!(text.ends_with("data: [DONE]\n\n"), "body: {text}");

        // A tool call turn bypasses final-answer schema validation.
        let call = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>\n</tool_call>";
        let state = scripted_state(call, "stop");
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "x"}],
                "tools": write_tool(),
                "response_format": {"type": "json_object"}
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "write_file"
        );
    }

    #[tokio::test]
    async fn chat_streaming_detects_tool_calls_after_incremental_prose() {
        let (state, senders, _tokens) = streaming_state();
        let body = json!({
            "model": "qwen-test",
            "messages": [{"role": "user", "content": "write"}],
            "stream": true,
            "tools": write_tool()
        });
        let response = router(state)
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let sender = senders.lock().unwrap().take().unwrap();
        let mut body = response.into_body();
        sender
            .send(Ok(EngineEvent::Token {
                text: "Let me ".to_owned(),
            }))
            .unwrap();
        let first = next_body_data(&mut body).await.unwrap();
        let first = String::from_utf8(first.to_vec()).unwrap();
        assert!(first.contains("\"content\":\"Let me \""), "first: {first}");

        let call = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>\n</tool_call>";
        sender
            .send(Ok(EngineEvent::Token {
                text: call.to_owned(),
            }))
            .unwrap();
        sender
            .send(Ok(EngineEvent::Done {
                finish: "stop".to_owned(),
                prompt_tokens: 3,
                completion_tokens: 2,
                cached_tokens: 0,
                reasoning_tokens: 0,
            }))
            .unwrap();
        let rest = collect_body_text(body).await;
        assert!(rest.contains("\"tool_calls\""), "rest: {rest}");
        assert!(rest.contains("\"name\":\"write_file\""), "rest: {rest}");
        assert!(
            rest.contains("\"finish_reason\":\"tool_calls\""),
            "rest: {rest}"
        );
        assert!(!rest.contains("<tool_call>"), "rest: {rest}");
        assert!(rest.ends_with("data: [DONE]\n\n"), "rest: {rest}");
        // The arguments string is valid JSON inside the chunk.
        let payloads: Vec<Value> = rest
            .split("\n\n")
            .filter_map(|frame| frame.strip_prefix("data: "))
            .filter(|payload| *payload != "[DONE]")
            .map(|payload| serde_json::from_str(payload).unwrap())
            .collect();
        let args: String = payloads
            .iter()
            .filter_map(|payload| {
                payload["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str()
            })
            .collect();
        assert_eq!(
            serde_json::from_str::<Value>(&args).unwrap(),
            json!({"path": "a.txt", "content": "hi"})
        );
    }

    #[tokio::test]
    async fn chat_tool_loop_runs_injected_registry_and_without_registry_returns_calls() {
        let requests: Arc<Mutex<Vec<EngineRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&requests);
        let state = fixed_state().with_engine_events(move |request| {
            let index = {
                let mut requests = sink.lock().unwrap();
                requests.push(request.clone());
                requests.len()
            };
            let text = if index == 1 {
                "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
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
        let seen: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_by_handler = Arc::clone(&seen);
        let handler: tools::ToolHandler = Box::new(move |server, tool, arguments| {
            seen_by_handler
                .lock()
                .unwrap()
                .push(json!({"server": server, "tool": tool, "arguments": Value::Object(arguments.clone())}));
            Ok(json!({"content": [{"type": "text", "text": "RESULT:42"}]}))
        });
        let mut registry = tools::ToolRegistry::new()
            .with_handler(handler)
            .with_max_rounds(4);
        registry
            .register(
                ToolDefinition::new(
                    "lookup",
                    "",
                    json!({
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]
                    }),
                )
                .unwrap(),
            )
            .unwrap();
        let state = state.with_tool_registry(Arc::new(registry));
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "look it up"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
                    }
                }]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["choices"][0]["message"]["content"], "final answer");
        assert!(body["choices"][0]["message"].get("tool_calls").is_none());
        {
            let requests = requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert!(requests[1]
                .prompt
                .contains("<|im_start|>tool\nRESULT:42<|im_end|>"));
        }
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &[json!({"server": "", "tool": "lookup", "arguments": {"query": "x"}})]
        );

        // Without a registry the model's call is returned, not executed, and
        // the model is not run a second time.
        let calls = Arc::new(Mutex::new(0usize));
        let sink = Arc::clone(&calls);
        let state = fixed_state().with_engine_events(move |_request| {
            *sink.lock().unwrap() += 1;
            vec![
                EngineEvent::Token {
                    text: "<tool_call>\n<function=lookup>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"
                        .to_owned(),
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
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "look it up"}],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}
                    }
                }]
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "lookup"
        );
        assert_eq!(*calls.lock().unwrap(), 1);
    }

    #[tokio::test]
    async fn streaming_provider_non_stream_chat_exposes_tool_calls() {
        let state = fixed_state().with_engine_stream(|_request, cancel| {
            let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
            tokio::spawn(async move {
                let call = "<tool_call>\n<function=write_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=content>\nhi\n</parameter>\n</function>\n</tool_call>";
                let _ = sender.send(Ok(EngineEvent::Token {
                    text: call.to_owned(),
                }));
                let _ = sender.send(Ok(EngineEvent::Done {
                    finish: "stop".to_owned(),
                    prompt_tokens: 3,
                    completion_tokens: 2,
                    cached_tokens: 0,
                    reasoning_tokens: 0,
                }));
            });
            EngineEventStream::from_receiver(receiver, cancel)
        });
        let (status, body) = post_chat(
            state,
            json!({
                "model": "qwen-test",
                "messages": [{"role": "user", "content": "write"}],
                "tools": write_tool()
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
        let arguments: Value = serde_json::from_str(
            body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(arguments, json!({"path": "a.txt", "content": "hi"}));
    }

    #[tokio::test]
    async fn legacy_routes_report_typed_unavailable_without_provider() {
        for (method, path, body, status, code) in [
            (
                "GET",
                "/props",
                "",
                StatusCode::SERVICE_UNAVAILABLE,
                "engine_not_attached",
            ),
            (
                "POST",
                "/completion",
                r#"{"prompt":"hi","n_predict":2}"#,
                StatusCode::NOT_FOUND,
                "model_not_found",
            ),
            (
                "POST",
                "/v1/vram",
                r#"{"reserve_mib":0}"#,
                StatusCode::BAD_REQUEST,
                "invalid_request",
            ),
            (
                "POST",
                "/slots/0?action=save",
                r#"{"filename":"chat.bin"}"#,
                StatusCode::NOT_IMPLEMENTED,
                "slot_save_restore_unavailable",
            ),
            (
                "POST",
                "/v1/load",
                "{}",
                StatusCode::SERVICE_UNAVAILABLE,
                "engine_not_attached",
            ),
            (
                "POST",
                "/v1/unload",
                "{}",
                StatusCode::SERVICE_UNAVAILABLE,
                "engine_not_attached",
            ),
        ] {
            let response = router(fixed_state())
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(path)
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), status, "{method} {path}");
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let payload: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(payload["error"]["code"], code, "{method} {path}: {payload}");
            assert!(payload["error"]["type"].is_string());
            assert!(payload["error"]["message"].is_string());
        }

        let slots = router(fixed_state())
            .oneshot(
                Request::builder()
                    .uri("/slots")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(slots.status(), StatusCode::OK);
        let bytes = to_bytes(slots.into_body(), usize::MAX).await.unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), json!([]));

        let telemetry = router(fixed_state())
            .oneshot(
                Request::builder()
                    .uri("/v1/telemetry")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(telemetry.status(), StatusCode::OK);
        let bytes = to_bytes(telemetry.into_body(), usize::MAX).await.unwrap();
        let payload: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload["source"], "server-v1");
        assert_eq!(payload["service"], "bitinf");
        assert_eq!(payload["loaded"], false);
        assert_eq!(payload["work"]["slots"], json!([]));

        let status = router(fixed_state())
            .oneshot(
                Request::builder()
                    .uri("/status")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(status.status(), StatusCode::OK);
        let bytes = to_bytes(status.into_body(), usize::MAX).await.unwrap();
        let payload: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload["status"], "idle");
        assert_eq!(payload["loaded"], false);

        let props_missing = router(fixed_state())
            .oneshot(
                Request::builder()
                    .uri("/props?model=missing")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(props_missing.status(), StatusCode::NOT_FOUND);
        let bytes = to_bytes(props_missing.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes).unwrap()["error"]["code"],
            "model_not_found"
        );

        let image = router(fixed_state())
            .oneshot(
                Request::builder()
                    .uri("/v1/images/files/0123456789abcdef0123456789abcdef")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(image.status(), StatusCode::NOT_FOUND);

        let alias = router(fixed_state())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/v1/messages")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        r#"{"model":"qwen-test","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(alias.status(), StatusCode::SERVICE_UNAVAILABLE);
        let bytes = to_bytes(alias.into_body(), usize::MAX).await.unwrap();
        let payload: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(payload["type"], "error");
        assert_eq!(payload["error"]["type"], "service_unavailable");
    }

    #[test]
    fn chat_pipeline_injects_registry_tools() {
        let mut registry = tools::ToolRegistry::new();
        registry
            .register(
                tools::ToolDefinition::new("mcp__echo", "echo", json!({"type": "object"})).unwrap(),
            )
            .unwrap();
        let body = json!({"messages": [{"role": "user", "content": "hi"}]});
        let mut request = normalize_chat_request(&body).unwrap();
        let pipeline = prepare_chat_pipeline(&body, &mut request, Some(&registry)).unwrap();
        assert!(pipeline.tools.iter().any(|tool| tool.name == "mcp__echo"));
        let declared = request.tools.as_ref().and_then(Value::as_array).unwrap();
        assert!(declared.iter().any(
            |tool| tool.pointer("/function/name").and_then(Value::as_str) == Some("mcp__echo")
        ));
    }
}
