//! Typed host bridge responses for the desktop application.
//!
//! These structs mirror the JSON shapes the host exposes to the app for
//! control status, update checks and the local model list. The original
//! in-process bridge (`HostApi::new` plus the injected getters) remains
//! available and unchanged; the fetch methods on top of it issue real
//! `GET /v1/status` and `GET /v1/models` requests through [`HostTransport`].
//!
//! [`LocalhostHttpTransport`] is the dependency-free default transport. It
//! speaks HTTP/1.1 over `std::net::TcpStream`, accepts only
//! `http://127.0.0.1:<port>/...` targets, and bounds the whole request by a
//! deadline plus a maximum response-body size.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::host_store::{
    context_optimizer_from_json, valid_chat_id, valid_compaction_headroom, valid_compaction_ratio,
    AgentChatSettings, BeginnerConfig, ChatImportResult, ChatList, ChatRemoveResult,
    ChatSaveResult, ContextOptimizerSettings, ImageModelLibrary, ProviderCatalogView,
    RuntimeLoadResponse, RuntimeModelsState, RuntimePlan, SetupState, CHAT_FORMAT,
};

/// Path the host serves its control-status JSON on.
pub const CONTROL_STATUS_PATH: &str = "/v1/status";
/// Path the host serves its OpenAI-style model list JSON on.
pub const MODEL_LIST_PATH: &str = "/v1/models";
/// Model library endpoint (`GET /api/models`).
pub const MODEL_CATALOG_PATH: &str = "/api/models";
/// Saved API connection endpoint (`GET`/`POST /api/model-providers`).
pub const MODEL_PROVIDERS_PATH: &str = "/api/model-providers";
/// Context Optimizer settings endpoint.
pub const CONTEXT_OPTIMIZER_PATH: &str = "/api/agent/context-optimizer";
/// Helper time-limit settings endpoint.
pub const HELPER_LIMIT_PATH: &str = "/api/agent/helper-limit";
/// Compaction (summarising) settings endpoint.
pub const COMPACTION_PATH: &str = "/api/agent/compaction";
/// Chat files endpoint (`GET /api/chats`, `GET /api/chats/:id`).
pub const CHATS_PATH: &str = "/api/chats";
/// Browser-chat import endpoint (`POST /api/chats/import`).
pub const CHAT_IMPORT_PATH: &str = "/api/chats/import";
/// Runtime model instances endpoint (`GET /api/runtime`).
pub const RUNTIME_PATH: &str = "/api/runtime";
/// Runtime load endpoint (`POST /api/runtime/load`).
pub const RUNTIME_LOAD_PATH: &str = "/api/runtime/load";
/// Runtime planning endpoint (`POST /api/runtime/plan`).
pub const RUNTIME_PLAN_PATH: &str = "/api/runtime/plan";
/// Image model library endpoint (`GET`/`PATCH /api/image-models`).
pub const IMAGE_MODELS_PATH: &str = "/api/image-models";
/// Image model apply endpoint (`POST /api/image-models/apply`).
pub const IMAGE_MODELS_APPLY_PATH: &str = "/api/image-models/apply";
/// Setup state endpoint (`GET /api/setup`).
pub const SETUP_PATH: &str = "/api/setup";
/// Schema tag of a portable engine configuration document.
pub const ENGINE_CONFIG_SCHEMA: &str = crate::compat::ENGINE_SCHEMA;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_CHUNK_LINE_BYTES: usize = 1024;
const MAX_TRAILER_BYTES: usize = 8 * 1024;
const CRLFCRLF: &[u8] = b"\r\n\r\n";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ControlStatus {
    pub version: String,
    #[serde(default)]
    pub packaged: bool,
    #[serde(default)]
    pub running: bool,
    #[serde(default)]
    pub backend: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateInfo {
    pub current: String,
    pub latest: String,
    #[serde(default)]
    pub changelog_url: Option<String>,
}

impl UpdateInfo {
    /// An update is available when the feed version differs from the running
    /// version; the host leaves version comparison policy to the updater.
    pub fn available(&self) -> bool {
        !self.latest.trim().is_empty() && self.latest.trim() != self.current.trim()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelListBridge {
    pub models: Vec<ModelItem>,
    #[serde(default)]
    pub install_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelItem {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub component_status: String,
}

/// Memory class shown by the model library.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct RamClass {
    pub min_gb: f64,
    pub max_gb: f64,
    pub label: String,
}

/// One model variant in the desktop library (`GET /api/models`).
///
/// Unknown extra keys from newer hosts are kept in `extra` so a response
/// round-trips without dropping data this slice does not model.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct ModelVariant {
    pub id: String,
    pub name: String,
    pub family: String,
    pub quant: String,
    pub label: String,
    pub params: String,
    pub blurb: String,
    pub role: String,
    pub ram_class: RamClass,
    pub disk_gb: f64,
    pub download_gb: f64,
    pub context_max: u64,
    pub layer_count: u64,
    pub experts: u64,
    pub has_draft: bool,
    pub kv_modes: Vec<String>,
    pub tags: Vec<String>,
    pub state: String,
    pub progress: Option<Value>,
    pub error: Option<String>,
    pub installed_at: Option<String>,
    pub kv_kb_per_token: Option<f64>,
    pub catalog: Option<Value>,
    pub source: Option<Value>,
    pub local: Option<Value>,
    pub download_url: Option<String>,
    pub min_memory_gb: Option<f64>,
    pub design_only: Option<bool>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct DownloadSummary {
    pub active: u64,
    pub queued: u64,
    pub total_gb_today: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct DiskSummary {
    pub models_dir: String,
    pub used_gb: f64,
    pub free_gb: f64,
}

/// Typed `GET /api/models` (and install/load/unload/DELETE) library shape.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct ModelCatalog {
    pub mode: Option<String>,
    pub current: Option<String>,
    pub loaded: Option<String>,
    pub variants: Vec<ModelVariant>,
    pub downloads: DownloadSummary,
    pub disk: DiskSummary,
    pub engine: Option<Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

/// `GET`/`POST /api/agent/helper-limit` response.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct HelperLimitView {
    pub helper_limit_min: Option<u32>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct CompactionChoice {
    pub threshold_ratio: Option<f64>,
    pub headroom_fraction: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct CompactionValues {
    pub threshold_ratio: f64,
    pub headroom_fraction: f64,
}

impl Default for CompactionValues {
    fn default() -> Self {
        Self {
            threshold_ratio: crate::host_store::DEFAULT_THRESHOLD_RATIO,
            headroom_fraction: crate::host_store::DEFAULT_HEADROOM_FRACTION,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct CompactionSource {
    pub threshold_ratio: String,
    pub headroom_fraction: String,
}

impl Default for CompactionSource {
    fn default() -> Self {
        Self {
            threshold_ratio: "default".into(),
            headroom_fraction: "default".into(),
        }
    }
}

/// `GET`/`POST /api/agent/compaction` response (Settings -> Chat).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct CompactionView {
    pub choice: CompactionChoice,
    pub effective: CompactionValues,
    pub defaults: CompactionValues,
    pub source: CompactionSource,
    pub model: Option<Value>,
}

/// Portable engine configuration imported from a saved JSON file
/// (`lib/config.ts` `readConfig`). `model` and `exportedAt` are stripped on
/// import; other unknown keys stay in `extra` (`configPatch` sends them back
/// as `extra`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EngineConfigDocument {
    pub schema: String,
    pub beginner: BeginnerConfig,
    pub expert: BTreeMap<String, Value>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EngineExpertEntry {
    pub id: String,
    pub value: Value,
}

/// Body sent to `PATCH /api/engine` (`configPatch`), with `replaceExpert`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct EngineConfigPatch {
    pub beginner: BeginnerConfig,
    pub expert: Vec<EngineExpertEntry>,
    pub extra: BTreeMap<String, Value>,
    pub replace_expert: bool,
}

/// App paths and version shown in `GET /api/setup`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", default)]
pub struct SetupApp {
    pub version: String,
    pub models_dir: String,
    pub data_dir: String,
    pub models_dir_notice: String,
}

/// `GET /api/setup` (and `POST /api/setup/step|complete`) response
/// (`setupState()`). `flowVersion` is always 2 in this shape.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct SetupView {
    pub complete: bool,
    pub dismissed: bool,
    pub choices: BTreeMap<String, Value>,
    pub step: u32,
    pub flow_version: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    pub history: Vec<Value>,
    pub app: SetupApp,
}

impl SetupView {
    /// Build the view from persisted setup state. `app` supplies the host
    /// paths/version that live outside `state.json`.
    pub fn from_state(setup: &SetupState, app: SetupApp) -> Self {
        Self {
            complete: setup.complete,
            dismissed: setup.dismissed.unwrap_or(false),
            choices: setup.choices.clone().unwrap_or_default(),
            step: setup.step,
            flow_version: 2,
            completed_at: setup.completed_at.clone(),
            history: setup.history.clone(),
            app,
        }
    }
}

/// Stored chat envelope returned by `GET /api/chats/:id`:
/// `{"v", "rev", "savedAt", "session"}`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ChatEnvelope {
    pub v: u32,
    pub rev: u64,
    pub saved_at: String,
    pub session: Value,
}

#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HostResponse {
    ControlStatus(ControlStatus),
    UpdateCheck(UpdateInfo),
    ModelList(ModelListBridge),
    ModelCatalog(ModelCatalog),
    ProviderCatalog(ProviderCatalogView),
    ContextOptimizer(ContextOptimizerSettings),
    HelperLimit(HelperLimitView),
    Compaction(CompactionView),
    ChatList(ChatList),
    ChatEnvelope(ChatEnvelope),
    ChatSaved(ChatSaveResult),
    ChatRemoved(ChatRemoveResult),
    ChatImport(ChatImportResult),
    Runtime(RuntimeModelsState),
    RuntimePlan(RuntimePlan),
    RuntimeLoad(RuntimeLoadResponse),
    ImageModels(ImageModelLibrary),
    Setup(SetupView),
    Error { message: String },
}

/// Typed failures from the host bridge fetch path.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum HostApiError {
    #[error("invalid host URL: {0}")]
    InvalidUrl(String),
    /// The transport failed before a JSON body was available. This includes
    /// connection refusal, timeouts, non-2xx statuses and oversized bodies
    /// reported by [`LocalhostHttpTransport`].
    #[error("host transport failed: {0}")]
    Transport(String),
    #[error("host returned malformed JSON: {0}")]
    MalformedJson(String),
    #[error("invalid {endpoint} payload: {message}")]
    InvalidPayload {
        endpoint: &'static str,
        message: String,
    },
}

/// Minimal JSON GET transport used by the host bridge.
///
/// Implementations return the complete response body as UTF-8 JSON text and
/// an opaque error description on failure. [`HostApi`] maps that error to
/// [`HostApiError::Transport`]; JSON and payload errors are mapped separately.
pub trait HostTransport {
    fn get_json(&self, url: &str) -> Result<String, String>;
}

/// Dependency-free HTTP/1.1 GET transport restricted to loopback IPv4.
#[derive(Debug, Clone)]
pub struct LocalhostHttpTransport {
    timeout: Duration,
    max_body_bytes: usize,
}

impl Default for LocalhostHttpTransport {
    fn default() -> Self {
        Self {
            timeout: Self::DEFAULT_TIMEOUT,
            max_body_bytes: Self::DEFAULT_MAX_BODY_BYTES,
        }
    }
}

impl LocalhostHttpTransport {
    pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(2);
    pub const MAX_TIMEOUT: Duration = Duration::from_secs(30);
    pub const DEFAULT_MAX_BODY_BYTES: usize = 1024 * 1024;
    pub const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

    /// Build a transport with a total timeout and body limit. Both values are
    /// clamped to the transport's hard bounds.
    pub fn new(timeout: Duration, max_body_bytes: usize) -> Self {
        Self {
            timeout: if timeout.is_zero() {
                Duration::from_millis(1)
            } else {
                timeout.min(Self::MAX_TIMEOUT)
            },
            max_body_bytes: max_body_bytes.min(Self::MAX_BODY_BYTES),
        }
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    pub fn max_body_bytes(&self) -> usize {
        self.max_body_bytes
    }
}

impl HostTransport for LocalhostHttpTransport {
    fn get_json(&self, url: &str) -> Result<String, String> {
        let target = RequestTarget::parse(url)?;
        let address = SocketAddr::from(([127, 0, 0, 1], target.port));
        let deadline = Instant::now() + self.timeout;
        let mut stream = TcpStream::connect_timeout(&address, self.timeout).map_err(|error| {
            io_failure(&format!("connecting to {address}"), &error, self.timeout)
        })?;
        let _ = stream.set_nodelay(true);

        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(timeout_failure("host request", self.timeout));
        }
        stream
            .set_write_timeout(Some(remaining))
            .map_err(|error| format!("configuring write timeout: {error}"))?;
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|error| format!("configuring read timeout: {error}"))?;

        let request = format!(
            "GET {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAccept: application/json\r\nAccept-Encoding: identity\r\nUser-Agent: bitinf-host/{}\r\nConnection: close\r\n\r\n",
            target.path,
            target.port,
            env!("CARGO_PKG_VERSION")
        );
        stream
            .write_all(request.as_bytes())
            .map_err(|error| io_failure("writing host request", &error, self.timeout))?;
        stream
            .flush()
            .map_err(|error| io_failure("flushing host request", &error, self.timeout))?;

        let body = read_response(&mut stream, self.timeout, deadline, self.max_body_bytes)?;
        String::from_utf8(body).map_err(|_| "host response body is not valid UTF-8".to_owned())
    }
}

/// Build `http://127.0.0.1:<port><path>` from a base URL and validate both.
fn endpoint_url(base_url: &str, path: &str) -> Result<String, HostApiError> {
    let base = RequestTarget::parse(base_url).map_err(HostApiError::InvalidUrl)?;
    if base.path != "/" {
        return Err(HostApiError::InvalidUrl(format!(
            "host base URL must not contain a path: {base_url}"
        )));
    }
    let url = format!("http://127.0.0.1:{}{path}", base.port);
    RequestTarget::parse(&url).map_err(HostApiError::InvalidUrl)?;
    Ok(url)
}

/// In-process bridge with the current values the host has resolved.
#[derive(Debug, Clone, Default)]
pub struct HostApi {
    pub control: Option<ControlStatus>,
    pub update: Option<UpdateInfo>,
    pub models: ModelListBridge,
    pub model_catalog: Option<ModelCatalog>,
    pub providers: Option<ProviderCatalogView>,
    pub context_optimizer: Option<ContextOptimizerSettings>,
    pub helper_limit: Option<HelperLimitView>,
    pub compaction: Option<CompactionView>,
    pub chats: Option<ChatList>,
    pub chat: Option<ChatEnvelope>,
    pub runtime: Option<RuntimeModelsState>,
    pub image_models: Option<ImageModelLibrary>,
    pub setup: Option<SetupView>,
}

impl HostApi {
    pub fn new(
        control: Option<ControlStatus>,
        update: Option<UpdateInfo>,
        models: ModelListBridge,
    ) -> Self {
        Self {
            control,
            update,
            models,
            model_catalog: None,
            providers: None,
            context_optimizer: None,
            helper_limit: None,
            compaction: None,
            chats: None,
            chat: None,
            runtime: None,
            image_models: None,
            setup: None,
        }
    }

    pub fn control_status(&self) -> HostResponse {
        match &self.control {
            Some(status) => HostResponse::ControlStatus(status.clone()),
            None => HostResponse::Error {
                message: "control status is unavailable".into(),
            },
        }
    }

    pub fn update_check(&self) -> HostResponse {
        match &self.update {
            Some(info) => HostResponse::UpdateCheck(info.clone()),
            None => HostResponse::Error {
                message: "update check has not completed".into(),
            },
        }
    }

    pub fn model_list(&self) -> HostResponse {
        HostResponse::ModelList(self.models.clone())
    }

    pub fn model_catalog_response(&self) -> HostResponse {
        match &self.model_catalog {
            Some(catalog) => HostResponse::ModelCatalog(catalog.clone()),
            None => HostResponse::Error {
                message: "model catalog is unavailable".into(),
            },
        }
    }

    pub fn provider_catalog_response(&self) -> HostResponse {
        match &self.providers {
            Some(view) => HostResponse::ProviderCatalog(view.clone()),
            None => HostResponse::Error {
                message: "model connections are unavailable".into(),
            },
        }
    }

    pub fn context_optimizer_response(&self) -> HostResponse {
        match &self.context_optimizer {
            Some(config) => HostResponse::ContextOptimizer(config.clone()),
            None => HostResponse::Error {
                message: "context optimizer settings are unavailable".into(),
            },
        }
    }

    pub fn helper_limit_response(&self) -> HostResponse {
        match &self.helper_limit {
            Some(view) => HostResponse::HelperLimit(view.clone()),
            None => HostResponse::Error {
                message: "helper limit settings are unavailable".into(),
            },
        }
    }

    pub fn compaction_response(&self) -> HostResponse {
        match &self.compaction {
            Some(view) => HostResponse::Compaction(view.clone()),
            None => HostResponse::Error {
                message: "compaction settings are unavailable".into(),
            },
        }
    }

    pub fn chat_list_response(&self) -> HostResponse {
        match &self.chats {
            Some(list) => HostResponse::ChatList(list.clone()),
            None => HostResponse::Error {
                message: "chat list is unavailable".into(),
            },
        }
    }

    pub fn chat_response(&self) -> HostResponse {
        match &self.chat {
            Some(envelope) => HostResponse::ChatEnvelope(envelope.clone()),
            None => HostResponse::Error {
                message: "chat is unavailable".into(),
            },
        }
    }

    pub fn runtime_response(&self) -> HostResponse {
        match &self.runtime {
            Some(state) => HostResponse::Runtime(state.clone()),
            None => HostResponse::Error {
                message: "runtime state is unavailable".into(),
            },
        }
    }

    pub fn image_models_response(&self) -> HostResponse {
        match &self.image_models {
            Some(library) => HostResponse::ImageModels(library.clone()),
            None => HostResponse::Error {
                message: "image models are unavailable".into(),
            },
        }
    }

    pub fn setup_response(&self) -> HostResponse {
        match &self.setup {
            Some(view) => HostResponse::Setup(view.clone()),
            None => HostResponse::Error {
                message: "setup state is unavailable".into(),
            },
        }
    }

    pub fn to_json(&self, response: &HostResponse) -> serde_json::Result<String> {
        serde_json::to_string(response)
    }

    /// Fetch `GET /v1/status` from `base_url` (for example
    /// `http://127.0.0.1:8090`), parse it into [`ControlStatus`], store it in
    /// the in-process bridge, and return it as [`HostResponse::ControlStatus`].
    /// A failed fetch leaves the previously injected value untouched.
    pub fn fetch_control_status<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, CONTROL_STATUS_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let status = parse_control_status(&body)?;
        self.control = Some(status.clone());
        Ok(HostResponse::ControlStatus(status))
    }

    /// Fetch `GET /v1/models` from `base_url`, parse it into
    /// [`ModelListBridge`], store it in the in-process bridge, and return it as
    /// [`HostResponse::ModelList`]. A failed fetch leaves the previously
    /// injected value untouched.
    pub fn fetch_model_list<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, MODEL_LIST_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let models = parse_model_list(&body)?;
        self.models = models.clone();
        Ok(HostResponse::ModelList(models))
    }

    /// Fetch `GET /api/models`. A failed fetch leaves the injected catalog
    /// untouched.
    pub fn fetch_model_catalog<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, MODEL_CATALOG_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let catalog = parse_model_catalog(&body)?;
        self.model_catalog = Some(catalog.clone());
        Ok(HostResponse::ModelCatalog(catalog))
    }

    /// Fetch `GET /api/model-providers` (public list; keys stay host-side).
    pub fn fetch_provider_catalog<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, MODEL_PROVIDERS_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let view = parse_provider_catalog(&body)?;
        self.providers = Some(view.clone());
        Ok(HostResponse::ProviderCatalog(view))
    }

    /// Fetch `GET /api/agent/context-optimizer`.
    pub fn fetch_context_optimizer<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, CONTEXT_OPTIMIZER_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let config = parse_context_optimizer(&body)?;
        self.context_optimizer = Some(config.clone());
        Ok(HostResponse::ContextOptimizer(config))
    }

    /// Fetch `GET /api/agent/helper-limit`.
    pub fn fetch_helper_limit<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, HELPER_LIMIT_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let view = parse_helper_limit(&body)?;
        self.helper_limit = Some(view.clone());
        Ok(HostResponse::HelperLimit(view))
    }

    /// Fetch `GET /api/agent/compaction`.
    pub fn fetch_compaction<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, COMPACTION_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let view = parse_compaction(&body)?;
        self.compaction = Some(view.clone());
        Ok(HostResponse::Compaction(view))
    }

    /// Fetch `GET /api/chats`. A failed fetch leaves the stored list intact.
    pub fn fetch_chat_list<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, CHATS_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let list = parse_chat_list(&body)?;
        self.chats = Some(list.clone());
        Ok(HostResponse::ChatList(list))
    }

    /// Fetch `GET /api/chats/:id`. Invalid or reserved ids are rejected
    /// before any request is made; a 404 from the host stays a transport
    /// error, as with the other fetch methods.
    pub fn fetch_chat<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
        id: &str,
    ) -> Result<HostResponse, HostApiError> {
        if !valid_chat_id(id) {
            return Err(invalid_payload("chat", "That is not a chat id."));
        }
        let url = endpoint_url(base_url, &format!("{CHATS_PATH}/{id}"))?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let envelope = parse_chat_envelope(&body)?;
        if envelope.session.get("id").and_then(Value::as_str) != Some(id) {
            return Err(invalid_payload("chat", "The chat does not match its id."));
        }
        self.chat = Some(envelope.clone());
        Ok(HostResponse::ChatEnvelope(envelope))
    }

    /// Fetch `GET /api/runtime`.
    pub fn fetch_runtime<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, RUNTIME_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let state = parse_runtime_state(&body)?;
        self.runtime = Some(state.clone());
        Ok(HostResponse::Runtime(state))
    }

    /// Fetch `GET /api/image-models`.
    pub fn fetch_image_models<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, IMAGE_MODELS_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let library = parse_image_model_library(&body)?;
        self.image_models = Some(library.clone());
        Ok(HostResponse::ImageModels(library))
    }

    /// Fetch `GET /api/setup`.
    pub fn fetch_setup<T: HostTransport + ?Sized>(
        &mut self,
        transport: &T,
        base_url: &str,
    ) -> Result<HostResponse, HostApiError> {
        let url = endpoint_url(base_url, SETUP_PATH)?;
        let body = transport.get_json(&url).map_err(HostApiError::Transport)?;
        let view = parse_setup_view(&body)?;
        self.setup = Some(view.clone());
        Ok(HostResponse::Setup(view))
    }
}

#[derive(Debug, Deserialize)]
struct RawControlStatus {
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    engine: Option<String>,
    #[serde(default)]
    packaged: Option<bool>,
    #[serde(default)]
    running: Option<bool>,
    #[serde(default)]
    loaded: Option<bool>,
    #[serde(default)]
    backend: Option<String>,
}

/// Parse a `/v1/status` body into the host's [`ControlStatus`] shape.
///
/// `version` is preferred; the legacy `engine` version is used when the body
/// carries no top-level `version`. `running` falls back to `loaded`, then to
/// `true` because a response was received. Fields a host does not report keep
/// their defaults (`packaged = false`, `backend = None`).
pub fn parse_control_status(json: &str) -> Result<ControlStatus, HostApiError> {
    let raw: RawControlStatus = decode_json(json, "control_status")?;
    let RawControlStatus {
        version,
        engine,
        packaged,
        running,
        loaded,
        backend,
    } = raw;
    let version = version
        .filter(|value| !value.trim().is_empty())
        .or_else(|| engine.filter(|value| !value.trim().is_empty()))
        .ok_or_else(|| HostApiError::InvalidPayload {
            endpoint: "control_status",
            message: "missing non-empty `version` (or `engine`) field".into(),
        })?;
    Ok(ControlStatus {
        version,
        packaged: packaged.unwrap_or(false),
        running: running.or(loaded).unwrap_or(true),
        backend: backend.filter(|value| !value.trim().is_empty()),
    })
}

#[derive(Debug, Deserialize)]
struct RawModelList {
    #[serde(default)]
    data: Option<Vec<RawModelItem>>,
    #[serde(default)]
    models: Option<Vec<RawModelItem>>,
    #[serde(default)]
    install_dir: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawModelItem {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    component_status: Option<String>,
    #[serde(default)]
    status: Option<serde_json::Value>,
}

/// Parse a `/v1/models` body into the host's [`ModelListBridge`] shape.
///
/// Both the OpenAI-style `{"data": [...]}` envelope and the bridge-style
/// `{"models": [...]}` envelope are accepted. A model's `component_status`
/// comes from its own field, falling back to `status.value` when the host
/// reports one (the legacy payload uses `loaded` / `unloaded`), and is empty otherwise.
/// `name` and `install_dir` are optional.
pub fn parse_model_list(json: &str) -> Result<ModelListBridge, HostApiError> {
    let raw: RawModelList = decode_json(json, "model_list")?;
    let RawModelList {
        data,
        models: bridge_models,
        install_dir,
    } = raw;
    let items = data
        .or(bridge_models)
        .ok_or_else(|| HostApiError::InvalidPayload {
            endpoint: "model_list",
            message: "missing `data` or `models` array".into(),
        })?;
    let mut models = Vec::with_capacity(items.len());
    for (index, item) in items.into_iter().enumerate() {
        let RawModelItem {
            id,
            name,
            component_status,
            status,
        } = item;
        let id = id.filter(|value| !value.trim().is_empty()).ok_or_else(|| {
            HostApiError::InvalidPayload {
                endpoint: "model_list",
                message: format!("model at index {index} is missing a non-empty `id`"),
            }
        })?;
        let component_status = component_status
            .or_else(|| status.as_ref().and_then(model_status_value))
            .unwrap_or_default();
        models.push(ModelItem {
            id,
            name,
            component_status,
        });
    }
    Ok(ModelListBridge {
        models,
        install_dir,
    })
}

fn model_status_value(status: &serde_json::Value) -> Option<String> {
    let value = match status {
        serde_json::Value::String(value) => Some(value.as_str()),
        serde_json::Value::Object(map) => map.get("value").and_then(serde_json::Value::as_str),
        _ => None,
    }?;
    (!value.trim().is_empty()).then(|| value.to_owned())
}

fn invalid_payload(endpoint: &'static str, message: impl Into<String>) -> HostApiError {
    HostApiError::InvalidPayload {
        endpoint,
        message: message.into(),
    }
}

/// Parse a `GET /api/models` body into the typed [`ModelCatalog`].
///
/// Every variant needs a non-empty `id`; a non-empty `state` must be one the
/// baseline library emits. Missing optional collections become empty.
pub fn parse_model_catalog(json: &str) -> Result<ModelCatalog, HostApiError> {
    let catalog: ModelCatalog = decode_json(json, "model_catalog")?;
    const STATES: [&str; 6] = [
        "available",
        "downloading",
        "loading",
        "installed",
        "loaded",
        "error",
    ];
    for (index, variant) in catalog.variants.iter().enumerate() {
        if variant.id.trim().is_empty() {
            return Err(invalid_payload(
                "model_catalog",
                format!("model at index {index} is missing a non-empty `id`"),
            ));
        }
        if !variant.state.is_empty() && !STATES.contains(&variant.state.as_str()) {
            return Err(invalid_payload(
                "model_catalog",
                format!(
                    "model at index {index} has an unknown state: {}",
                    variant.state
                ),
            ));
        }
    }
    Ok(catalog)
}

/// Parse a `GET /api/model-providers` (or save/remove) body. Catalog presets
/// and public connections are validated; no API key field exists on the
/// public connection shape.
pub fn parse_provider_catalog(json: &str) -> Result<ProviderCatalogView, HostApiError> {
    let view: ProviderCatalogView = decode_json(json, "provider_catalog")?;
    for (index, preset) in view.catalog.iter().enumerate() {
        if preset.id.trim().is_empty() || preset.name.trim().is_empty() {
            return Err(invalid_payload(
                "provider_catalog",
                format!("catalog preset at index {index} is missing an id or name"),
            ));
        }
        if !crate::host_store::MODEL_PROTOCOLS.contains(&preset.protocol.as_str()) {
            return Err(invalid_payload(
                "provider_catalog",
                format!(
                    "catalog preset at index {index} has an unsupported protocol: {}",
                    preset.protocol
                ),
            ));
        }
    }
    for (index, connection) in view.connections.iter().enumerate() {
        if connection.id.trim().is_empty() || connection.name.trim().is_empty() {
            return Err(invalid_payload(
                "provider_catalog",
                format!("connection at index {index} is missing an id or name"),
            ));
        }
        if !crate::host_store::MODEL_PROTOCOLS.contains(&connection.protocol.as_str()) {
            return Err(invalid_payload(
                "provider_catalog",
                format!(
                    "connection at index {index} has an unsupported protocol: {}",
                    connection.protocol
                ),
            ));
        }
        for (model_index, model) in connection.models.iter().enumerate() {
            if model.id.trim().is_empty() {
                return Err(invalid_payload(
                    "provider_catalog",
                    format!(
                        "connection at index {index} model {model_index} is missing a non-empty `id`"
                    ),
                ));
            }
        }
    }
    Ok(view)
}

/// Parse a Context Optimizer settings body with the baseline validation and
/// `localhost` normalisation.
pub fn parse_context_optimizer(json: &str) -> Result<ContextOptimizerSettings, HostApiError> {
    let value: Value = decode_json(json, "context_optimizer")?;
    context_optimizer_from_json(&value)
        .map_err(|error| invalid_payload("context_optimizer", error.to_string()))
}

/// Parse `GET /api/agent/helper-limit`. Only 30, 60, 120 or `null` are valid.
pub fn parse_helper_limit(json: &str) -> Result<HelperLimitView, HostApiError> {
    let view: HelperLimitView = decode_json(json, "helper_limit")?;
    if let Some(value) = view.helper_limit_min {
        if !crate::host_store::HELPER_LIMITS.contains(&value) {
            return Err(invalid_payload(
                "helper_limit",
                "helperLimitMin is 30, 60 or 120 (minutes), or null for Off.",
            ));
        }
    }
    Ok(view)
}

fn validate_compaction_source(
    source: &str,
    endpoint: &'static str,
    field: &str,
) -> Result<(), HostApiError> {
    if ["setting", "environment", "default"].contains(&source) {
        Ok(())
    } else {
        Err(invalid_payload(
            endpoint,
            format!("{field} must be setting, environment or default"),
        ))
    }
}

fn validate_compaction_values(
    values: &CompactionValues,
    endpoint: &'static str,
) -> Result<(), HostApiError> {
    if valid_compaction_ratio(Some(values.threshold_ratio)).is_none() {
        return Err(invalid_payload(
            endpoint,
            "effective/default thresholdRatio must be between 0.1 and 0.99",
        ));
    }
    if valid_compaction_headroom(Some(values.headroom_fraction)).is_none() {
        return Err(invalid_payload(
            endpoint,
            "effective/default headroomFraction must be between 0 and 0.5",
        ));
    }
    Ok(())
}

/// Parse a `GET /api/agent/compaction` body.
pub fn parse_compaction(json: &str) -> Result<CompactionView, HostApiError> {
    let view: CompactionView = decode_json(json, "compaction")?;
    if let Some(value) = view.choice.threshold_ratio {
        if valid_compaction_ratio(Some(value)).is_none() {
            return Err(invalid_payload(
                "compaction",
                "choice.thresholdRatio must be between 0.1 and 0.99 or null",
            ));
        }
    }
    if let Some(value) = view.choice.headroom_fraction {
        if valid_compaction_headroom(Some(value)).is_none() {
            return Err(invalid_payload(
                "compaction",
                "choice.headroomFraction must be between 0 and 0.5 or null",
            ));
        }
    }
    validate_compaction_values(&view.effective, "compaction")?;
    validate_compaction_values(&view.defaults, "compaction")?;
    validate_compaction_source(
        &view.source.threshold_ratio,
        "compaction",
        "source.thresholdRatio",
    )?;
    validate_compaction_source(
        &view.source.headroom_fraction,
        "compaction",
        "source.headroomFraction",
    )?;
    Ok(view)
}

fn env_compaction(name: &str) -> Option<f64> {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|value| value.is_finite())
}

/// Build the Settings -> Chat compaction view from saved chat settings.
/// Saved values win, then the legacy `*_COMPACTION_*` environment values, then the
/// baseline defaults (`0.8` and `0.125`). `model` is filled by the host layer
/// once a runtime model is loaded.
pub fn compaction_view_from_chat(chat: &AgentChatSettings) -> CompactionView {
    let saved_ratio = valid_compaction_ratio(chat.threshold_ratio);
    let saved_headroom = valid_compaction_headroom(chat.headroom_fraction);
    let env_ratio = valid_compaction_ratio(env_compaction(
        crate::compat::ENV_COMPACTION_THRESHOLD_RATIO,
    ));
    let env_headroom = valid_compaction_headroom(env_compaction(
        crate::compat::ENV_COMPACTION_HEADROOM_FRACTION,
    ));
    let defaults = CompactionValues::default();
    let effective = CompactionValues {
        threshold_ratio: saved_ratio
            .or(env_ratio)
            .unwrap_or(defaults.threshold_ratio),
        headroom_fraction: saved_headroom
            .or(env_headroom)
            .unwrap_or(defaults.headroom_fraction),
    };
    let source = CompactionSource {
        threshold_ratio: if saved_ratio.is_some() {
            "setting".into()
        } else if env_ratio.is_some() {
            "environment".into()
        } else {
            "default".into()
        },
        headroom_fraction: if saved_headroom.is_some() {
            "setting".into()
        } else if env_headroom.is_some() {
            "environment".into()
        } else {
            "default".into()
        },
    };
    CompactionView {
        choice: CompactionChoice {
            threshold_ratio: saved_ratio,
            headroom_fraction: saved_headroom,
        },
        effective,
        defaults,
        source,
        model: None,
    }
}

fn engine_config_error(message: impl Into<String>) -> HostApiError {
    invalid_payload("engine_config", message)
}

fn valid_expert_value(value: &Value) -> bool {
    value.is_string() || value.is_number() || value.is_boolean()
}

/// Parse an imported engine configuration (`lib/config.ts` `readConfig`).
///
/// Accepts `expert` as either an object (`{id: value}`) or the original array
/// export (`[{id, value}]`). `model` and `exportedAt` are metadata and are
/// stripped; `schema` is set to the engine config schema constant. Every expert value must be
/// a string, number or boolean.
pub fn parse_engine_config(json: &str) -> Result<EngineConfigDocument, HostApiError> {
    let mut value: Value = decode_json(json, "engine_config")?;
    let object = value
        .as_object_mut()
        .ok_or_else(|| engine_config_error("Configuration must be a JSON object."))?;
    if !object
        .get("beginner")
        .map(Value::is_object)
        .unwrap_or(false)
    {
        return Err(engine_config_error("Add a beginner settings object."));
    }
    let expert_value = object
        .get("expert")
        .ok_or_else(|| engine_config_error("Add an expert settings object."))?;
    let mut expert = BTreeMap::new();
    match expert_value {
        Value::Object(map) => {
            for (key, item) in map {
                if !valid_expert_value(item) {
                    return Err(engine_config_error(format!(
                        "{key}: use a text, number or true/false value."
                    )));
                }
                expert.insert(key.clone(), item.clone());
            }
        }
        Value::Array(items) => {
            for item in items {
                let id = item
                    .get("id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| engine_config_error("Add an expert settings object."))?;
                let item_value = item
                    .get("value")
                    .ok_or_else(|| engine_config_error("Add an expert settings object."))?;
                if !valid_expert_value(item_value) {
                    return Err(engine_config_error(format!(
                        "{id}: use a text, number or true/false value."
                    )));
                }
                expert.insert(id.to_owned(), item_value.clone());
            }
        }
        _ => return Err(engine_config_error("Add an expert settings object.")),
    }
    object.remove("model");
    object.remove("exportedAt");
    object.insert("schema".into(), Value::String(ENGINE_CONFIG_SCHEMA.into()));
    object.insert("expert".into(), Value::Object(expert.into_iter().collect()));
    serde_json::from_value(value)
        .map_err(|error| engine_config_error(format!("Invalid engine configuration: {error}")))
}

impl EngineConfigDocument {
    /// Build the `PATCH /api/engine` body (`configPatch`): schema is dropped,
    /// expert becomes `[{id, value}]`, and unknown top-level keys are sent as
    /// `extra` with `replaceExpert: true`.
    pub fn to_patch(&self) -> EngineConfigPatch {
        EngineConfigPatch {
            beginner: self.beginner.clone(),
            expert: self
                .expert
                .iter()
                .map(|(id, value)| EngineExpertEntry {
                    id: id.clone(),
                    value: value.clone(),
                })
                .collect(),
            extra: self.extra.clone(),
            replace_expert: true,
        }
    }
}

/// Parse `GET /api/chats`: format 1, valid ids, revisions >= 1, and the
/// derived `damaged`/`newer` id lists.
pub fn parse_chat_list(json: &str) -> Result<ChatList, HostApiError> {
    let list: ChatList = decode_json(json, "chat_list")?;
    if list.v != CHAT_FORMAT {
        return Err(invalid_payload(
            "chat_list",
            format!("unsupported chat list version: {}", list.v),
        ));
    }
    let mut seen = std::collections::BTreeSet::new();
    for chat in &list.chats {
        if !crate::host_store::valid_chat_id(&chat.id) {
            return Err(invalid_payload(
                "chat_list",
                format!("invalid chat id: {}", chat.id),
            ));
        }
        if chat.rev == 0 {
            return Err(invalid_payload(
                "chat_list",
                format!("chat {} has revision 0", chat.id),
            ));
        }
        if !seen.insert(chat.id.as_str()) {
            return Err(invalid_payload(
                "chat_list",
                format!("duplicate chat id: {}", chat.id),
            ));
        }
    }
    Ok(list)
}

/// Parse a stored chat envelope from `GET /api/chats/:id`.
pub fn parse_chat_envelope(json: &str) -> Result<ChatEnvelope, HostApiError> {
    let envelope: ChatEnvelope = decode_json(json, "chat")?;
    if envelope.v != CHAT_FORMAT {
        return Err(invalid_payload(
            "chat",
            format!("unsupported chat format: {}", envelope.v),
        ));
    }
    if !envelope.session.is_object() {
        return Err(invalid_payload("chat", "chat session must be an object"));
    }
    Ok(envelope)
}

/// Parse a `PUT /api/chats/:id` response.
pub fn parse_chat_save_response(json: &str) -> Result<ChatSaveResult, HostApiError> {
    let saved: ChatSaveResult = decode_json(json, "chat_save")?;
    if !crate::host_store::valid_chat_id(&saved.id) || saved.rev == 0 {
        return Err(invalid_payload("chat_save", "invalid chat save result"));
    }
    Ok(saved)
}

/// Parse a `DELETE /api/chats/:id` response.
pub fn parse_chat_remove_response(json: &str) -> Result<ChatRemoveResult, HostApiError> {
    let removed: ChatRemoveResult = decode_json(json, "chat_remove")?;
    if !crate::host_store::valid_chat_id(&removed.id) {
        return Err(invalid_payload("chat_remove", "invalid chat id"));
    }
    Ok(removed)
}

/// Parse a `POST /api/chats/import` response (`imported`, `skipped`,
/// `failed` with optional `code`).
pub fn parse_chat_import_response(json: &str) -> Result<ChatImportResult, HostApiError> {
    decode_json(json, "chat_import")
}

fn valid_runtime_mode(mode: &str) -> bool {
    mode == "real" || mode == "simulated"
}

fn valid_image_choice(choice: &str) -> bool {
    matches!(choice, "off" | "q4" | "q5" | "q6" | "q8")
}

/// Parse `GET /api/runtime` (`runtimeModels.state()`).
pub fn parse_runtime_state(json: &str) -> Result<RuntimeModelsState, HostApiError> {
    let state: RuntimeModelsState = decode_json(json, "runtime")?;
    if !valid_runtime_mode(&state.mode) {
        return Err(invalid_payload(
            "runtime",
            format!("unsupported runtime mode: {}", state.mode),
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    for instance in &state.instances {
        if instance.id.trim().is_empty()
            || instance.api_model_id.trim().is_empty()
            || instance.variant_id.trim().is_empty()
        {
            return Err(invalid_payload(
                "runtime",
                "instance is missing id, apiModelId or variantId",
            ));
        }
        if !ids.insert(instance.id.as_str()) {
            return Err(invalid_payload(
                "runtime",
                format!("duplicate instance id: {}", instance.id),
            ));
        }
        if instance.memory.context < 0.0 {
            return Err(invalid_payload(
                "runtime",
                format!("instance {} has a negative context", instance.id),
            ));
        }
    }
    if let Some(default_id) = &state.default_id {
        if !ids.contains(default_id.as_str()) {
            return Err(invalid_payload(
                "runtime",
                format!("defaultId {default_id} is not a loaded instance"),
            ));
        }
    }
    Ok(state)
}

/// Parse a `POST /api/runtime/plan` response.
pub fn parse_runtime_plan(json: &str) -> Result<RuntimePlan, HostApiError> {
    let plan: RuntimePlan = decode_json(json, "runtime_plan")?;
    if plan.execution_mode != "single" && plan.execution_mode != "multiple" {
        return Err(invalid_payload(
            "runtime_plan",
            format!("unsupported executionMode: {}", plan.execution_mode),
        ));
    }
    if plan.allowed && !plan.budget.fits {
        return Err(invalid_payload(
            "runtime_plan",
            "a plan cannot be allowed when the memory budget does not fit",
        ));
    }
    Ok(plan)
}

/// Parse a `POST /api/runtime/load` response (`{state, instance}`).
pub fn parse_runtime_load_response(json: &str) -> Result<RuntimeLoadResponse, HostApiError> {
    let response: RuntimeLoadResponse = decode_json(json, "runtime_load")?;
    if !valid_runtime_mode(&response.state.mode) {
        return Err(invalid_payload(
            "runtime_load",
            format!("unsupported runtime mode: {}", response.state.mode),
        ));
    }
    if response.instance.id.trim().is_empty() || response.instance.variant_id.trim().is_empty() {
        return Err(invalid_payload(
            "runtime_load",
            "instance is missing id or variantId",
        ));
    }
    if !response
        .state
        .instances
        .iter()
        .any(|instance| instance.id == response.instance.id)
    {
        return Err(invalid_payload(
            "runtime_load",
            format!(
                "instance {} is not present in the returned state",
                response.instance.id
            ),
        ));
    }
    Ok(response)
}

/// Parse `GET`/`PATCH`/apply `/api/image-models`.
pub fn parse_image_model_library(json: &str) -> Result<ImageModelLibrary, HostApiError> {
    let library: ImageModelLibrary = decode_json(json, "image_models")?;
    if !valid_runtime_mode(&library.mode) {
        return Err(invalid_payload(
            "image_models",
            format!("unsupported image library mode: {}", library.mode),
        ));
    }
    if !valid_image_choice(&library.selected) || !valid_image_choice(&library.applied) {
        return Err(invalid_payload(
            "image_models",
            "selected and applied must be off, q4, q5, q6 or q8",
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    for variant in &library.variants {
        if !valid_image_choice(&variant.id) || variant.id == "off" {
            return Err(invalid_payload(
                "image_models",
                format!("unsupported image variant id: {}", variant.id),
            ));
        }
        if !ids.insert(variant.id.as_str()) {
            return Err(invalid_payload(
                "image_models",
                format!("duplicate image variant id: {}", variant.id),
            ));
        }
    }
    Ok(library)
}

/// Parse `GET /api/setup` (flow version 2, step 1..=4).
pub fn parse_setup_view(json: &str) -> Result<SetupView, HostApiError> {
    let view: SetupView = decode_json(json, "setup")?;
    if view.flow_version != 2 {
        return Err(invalid_payload(
            "setup",
            format!("unsupported setup flowVersion: {}", view.flow_version),
        ));
    }
    if !(1..=4).contains(&view.step) {
        return Err(invalid_payload(
            "setup",
            format!("setup step is out of range: {}", view.step),
        ));
    }
    Ok(view)
}

fn decode_json<T: serde::de::DeserializeOwned>(
    json: &str,
    endpoint: &'static str,
) -> Result<T, HostApiError> {
    serde_json::from_str(json).map_err(|error| match error.classify() {
        serde_json::error::Category::Data => HostApiError::InvalidPayload {
            endpoint,
            message: error.to_string(),
        },
        _ => HostApiError::MalformedJson(error.to_string()),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RequestTarget {
    port: u16,
    path: String,
}

impl RequestTarget {
    fn parse(url: &str) -> Result<Self, String> {
        if !url.is_ascii()
            || url
                .bytes()
                .any(|byte| byte.is_ascii_control() || byte == b' ')
        {
            return Err(format!(
                "URL contains non-ASCII, whitespace or control bytes: {url:?}"
            ));
        }
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| format!("expected http://127.0.0.1:<port>/<path>: {url}"))?;
        let (authority, path) = match rest.find('/') {
            Some(index) => (&rest[..index], &rest[index..]),
            None => (rest, "/"),
        };
        let port_text = authority
            .strip_prefix("127.0.0.1:")
            .ok_or_else(|| format!("only 127.0.0.1 hosts are supported: {url}"))?;
        if port_text.is_empty() || !port_text.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(format!("expected a numeric port in {url}"));
        }
        let port: u16 = port_text
            .parse()
            .map_err(|_| format!("port is out of range in {url}"))?;
        if port == 0 {
            return Err(format!("port must be non-zero in {url}"));
        }
        if path.contains('#') {
            return Err(format!("fragments are not supported in {url}"));
        }
        Ok(Self {
            port,
            path: path.to_owned(),
        })
    }
}

fn read_response(
    stream: &mut TcpStream,
    timeout: Duration,
    deadline: Instant,
    max_body_bytes: usize,
) -> Result<Vec<u8>, String> {
    let mut buffer = Vec::new();
    let mut scratch = [0u8; 4096];
    let (header_end, body_start) = loop {
        if let Some(found) = find_header_terminator(&buffer) {
            break found;
        }
        if buffer.len() >= MAX_HEADER_BYTES {
            return Err(format!(
                "host response headers exceed {MAX_HEADER_BYTES} bytes"
            ));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(timeout_failure("reading host response headers", timeout));
        }
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|error| format!("configuring read timeout: {error}"))?;
        let read = match stream.read(&mut scratch) {
            Ok(0) => {
                return Err("connection closed before host response headers completed".to_owned())
            }
            Ok(read) => read,
            Err(error) if is_timeout(&error) => {
                return Err(timeout_failure("reading host response headers", timeout))
            }
            Err(error) => return Err(format!("reading host response headers failed: {error}")),
        };
        buffer.extend_from_slice(&scratch[..read]);
    };
    if header_end > MAX_HEADER_BYTES {
        return Err(format!(
            "host response headers exceed {MAX_HEADER_BYTES} bytes"
        ));
    }

    let header_text = std::str::from_utf8(&buffer[..header_end])
        .map_err(|_| "host response headers are not valid UTF-8".to_owned())?;
    let mut lines = header_text
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line));
    let status_line = lines
        .next()
        .ok_or_else(|| "host response is missing a status line".to_owned())?;
    let mut status_parts = status_line.split_whitespace();
    let version = status_parts
        .next()
        .ok_or_else(|| "host response is missing an HTTP version".to_owned())?;
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err(format!(
            "unsupported HTTP version in host response: {version}"
        ));
    }
    let status_text = status_parts
        .next()
        .ok_or_else(|| "host response is missing a status code".to_owned())?;
    let status: u16 = status_text
        .parse()
        .map_err(|_| format!("invalid HTTP status code in host response: {status_text}"))?;
    if !(200..300).contains(&status) {
        return Err(format!("host returned HTTP {status}"));
    }

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = match line.split_once(':') {
            Some(header) => header,
            None => return Err(format!("malformed host response header: {line}")),
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "content-length" => {
                let length: usize = value
                    .parse()
                    .map_err(|_| format!("invalid Content-Length in host response: {value}"))?;
                if let Some(previous) = content_length {
                    if previous != length {
                        return Err(
                            "conflicting Content-Length headers in host response".to_owned()
                        );
                    }
                }
                content_length = Some(length);
            }
            "transfer-encoding" => {
                let codings: Vec<&str> = value
                    .split(',')
                    .map(str::trim)
                    .filter(|coding| !coding.is_empty())
                    .collect();
                if codings.is_empty() {
                    return Err("empty Transfer-Encoding in host response".to_owned());
                }
                for (index, coding) in codings.iter().enumerate() {
                    if coding.eq_ignore_ascii_case("identity") {
                        continue;
                    }
                    if coding.eq_ignore_ascii_case("chunked") && index + 1 == codings.len() {
                        chunked = true;
                    } else {
                        return Err(format!(
                            "unsupported Transfer-Encoding in host response: {value}"
                        ));
                    }
                }
            }
            "content-encoding" if !value.eq_ignore_ascii_case("identity") => {
                return Err(format!(
                    "unsupported Content-Encoding in host response: {value}"
                ));
            }
            _ => {}
        }
    }

    let pending = buffer[body_start..].to_vec();
    let mut reader = ResponseReader::new(stream, pending, deadline, timeout);
    if chunked {
        read_chunked_body(&mut reader, max_body_bytes)
    } else if let Some(length) = content_length {
        if length > max_body_bytes {
            return Err(body_too_large(max_body_bytes));
        }
        let mut body = vec![0u8; length];
        reader.read_exact(&mut body)?;
        Ok(body)
    } else {
        read_body_to_end(&mut reader, max_body_bytes)
    }
}

fn find_header_terminator(buffer: &[u8]) -> Option<(usize, usize)> {
    let mut index = 0;
    while index + 1 < buffer.len() {
        if buffer[index] == b'\n' && buffer[index + 1] == b'\n' {
            return Some((index, index + 2));
        }
        if index + 3 < buffer.len() && &buffer[index..index + 4] == CRLFCRLF {
            return Some((index, index + 4));
        }
        index += 1;
    }
    None
}

/// Reader over the response bytes that arrived with the headers followed by
/// the socket. Every socket read is bounded by the request's remaining time.
struct ResponseReader<'a> {
    stream: &'a mut TcpStream,
    pending: Vec<u8>,
    pending_offset: usize,
    deadline: Instant,
    timeout: Duration,
}

impl<'a> ResponseReader<'a> {
    fn new(
        stream: &'a mut TcpStream,
        pending: Vec<u8>,
        deadline: Instant,
        timeout: Duration,
    ) -> Self {
        Self {
            stream,
            pending,
            pending_offset: 0,
            deadline,
            timeout,
        }
    }

    fn read(&mut self, out: &mut [u8]) -> Result<usize, String> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.pending_offset < self.pending.len() {
            let available = self.pending.len() - self.pending_offset;
            let count = available.min(out.len());
            out[..count]
                .copy_from_slice(&self.pending[self.pending_offset..self.pending_offset + count]);
            self.pending_offset += count;
            return Ok(count);
        }
        let remaining = self.deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(timeout_failure("reading host response body", self.timeout));
        }
        self.stream
            .set_read_timeout(Some(remaining))
            .map_err(|error| format!("configuring read timeout: {error}"))?;
        match self.stream.read(out) {
            Ok(read) => Ok(read),
            Err(error) if is_timeout(&error) => {
                Err(timeout_failure("reading host response body", self.timeout))
            }
            Err(error) => Err(format!("reading host response body failed: {error}")),
        }
    }

    fn read_exact(&mut self, mut out: &mut [u8]) -> Result<(), String> {
        while !out.is_empty() {
            let read = self.read(out)?;
            if read == 0 {
                return Err("connection closed before host response body completed".to_owned());
            }
            out = &mut out[read..];
        }
        Ok(())
    }

    fn read_line(&mut self, max_bytes: usize) -> Result<String, String> {
        let mut line = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            let read = self.read(&mut byte)?;
            if read == 0 {
                return Err("connection closed before host response body completed".to_owned());
            }
            if byte[0] == b'\n' {
                if line.last() == Some(&b'\r') {
                    line.pop();
                }
                return String::from_utf8(line)
                    .map_err(|_| "host response line is not valid UTF-8".to_owned());
            }
            if line.len() >= max_bytes {
                return Err(format!("host response line exceeds {max_bytes} bytes"));
            }
            line.push(byte[0]);
        }
    }
}

fn read_chunked_body(
    reader: &mut ResponseReader<'_>,
    max_body_bytes: usize,
) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    loop {
        let line = reader.read_line(MAX_CHUNK_LINE_BYTES)?;
        let size_text = line.split(';').next().unwrap_or("").trim();
        if size_text.is_empty() {
            return Err("malformed chunk size in host response".to_owned());
        }
        let size = usize::from_str_radix(size_text, 16)
            .map_err(|_| format!("malformed chunk size in host response: {size_text}"))?;
        if size == 0 {
            let mut trailer_bytes = 0usize;
            loop {
                let trailer = reader.read_line(MAX_CHUNK_LINE_BYTES)?;
                if trailer.is_empty() {
                    break;
                }
                trailer_bytes = trailer_bytes.saturating_add(trailer.len() + 2);
                if trailer_bytes > MAX_TRAILER_BYTES {
                    return Err(format!(
                        "host response trailers exceed {MAX_TRAILER_BYTES} bytes"
                    ));
                }
            }
            return Ok(body);
        }
        if size > max_body_bytes.saturating_sub(body.len()) {
            return Err(body_too_large(max_body_bytes));
        }
        let mut chunk = vec![0u8; size];
        reader.read_exact(&mut chunk)?;
        body.extend_from_slice(&chunk);
        let mut terminator = [0u8; 2];
        reader.read_exact(&mut terminator)?;
        if terminator != *b"\r\n" {
            return Err("malformed chunk terminator in host response".to_owned());
        }
    }
}

fn read_body_to_end(
    reader: &mut ResponseReader<'_>,
    max_body_bytes: usize,
) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    let mut buffer = [0u8; 8192];
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            return Ok(body);
        }
        if read > max_body_bytes.saturating_sub(body.len()) {
            return Err(body_too_large(max_body_bytes));
        }
        body.extend_from_slice(&buffer[..read]);
    }
}

fn body_too_large(max_body_bytes: usize) -> String {
    format!("host response body exceeds limit of {max_body_bytes} bytes")
}

fn timeout_failure(action: &str, timeout: Duration) -> String {
    format!("{action} timed out after {timeout:?}")
}

fn is_timeout(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    )
}

fn io_failure(action: &str, error: &std::io::Error, timeout: Duration) -> String {
    if is_timeout(error) {
        timeout_failure(action, timeout)
    } else {
        format!("{action} failed: {error}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc::{self, Receiver};
    use std::thread::{self, JoinHandle};

    const REQUEST_END: &[u8] = b"\r\n\r\n";

    fn control() -> ControlStatus {
        ControlStatus {
            version: "0.1.83".into(),
            packaged: true,
            running: true,
            backend: Some("hip".into()),
        }
    }

    fn response_with_body(body: &str) -> Vec<u8> {
        let body = body.as_bytes();
        let mut response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        response.extend_from_slice(body);
        response
    }

    /// Serve `connections` requests from a 127.0.0.1 mock and hand each
    /// request text back to the test through a channel.
    fn start_mock_server<F>(
        connections: usize,
        handler: F,
    ) -> (String, JoinHandle<()>, Receiver<String>)
    where
        F: Fn(usize, &str) -> Vec<u8> + Send + 'static,
    {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind mock server");
        let address = listener.local_addr().expect("mock server address");
        let (requests_tx, requests_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            for index in 0..connections {
                let (mut stream, _) = listener.accept().expect("accept mock connection");
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .expect("set mock read timeout");
                let mut request = Vec::new();
                let mut chunk = [0u8; 512];
                loop {
                    let read = stream.read(&mut chunk).expect("read mock request");
                    assert!(read > 0, "mock client closed before sending a full request");
                    request.extend_from_slice(&chunk[..read]);
                    if request.windows(4).any(|window| window == REQUEST_END) {
                        break;
                    }
                    assert!(request.len() < 16 * 1024, "mock request headers too large");
                }
                let request = String::from_utf8(request).expect("mock request is UTF-8");
                let response = handler(index, &request);
                let _ = stream.write_all(&response);
                let _ = stream.flush();
                let _ = requests_tx.send(request);
            }
        });
        (format!("http://{address}"), handle, requests_rx)
    }

    #[test]
    fn control_status_requires_a_resolved_value() {
        let api = HostApi {
            control: Some(control()),
            ..Default::default()
        };
        let response = api.control_status();
        assert_eq!(response, HostResponse::ControlStatus(control()));
        let json = api.to_json(&response).unwrap();
        assert!(json.contains("\"kind\":\"control_status\""));
        assert!(json.contains("\"version\":\"0.1.83\""));
        assert_eq!(
            HostApi::default().control_status(),
            HostResponse::Error {
                message: "control status is unavailable".into()
            }
        );
    }

    #[test]
    fn update_availability_compares_trimmed_versions() {
        let info = UpdateInfo {
            current: "0.2.33".into(),
            latest: " 0.2.34 ".into(),
            changelog_url: None,
        };
        assert!(info.available());
        assert!(!UpdateInfo {
            latest: "0.2.33".into(),
            ..info.clone()
        }
        .available());
        assert!(!UpdateInfo {
            latest: "  ".into(),
            ..info
        }
        .available());
    }

    #[test]
    fn model_list_round_trips_through_json() {
        let api = HostApi {
            models: ModelListBridge {
                install_dir: Some("/models".into()),
                models: vec![ModelItem {
                    id: "demo".into(),
                    name: Some("Demo".into()),
                    component_status: "present".into(),
                }],
            },
            ..Default::default()
        };
        let response = api.model_list();
        let text = api.to_json(&response).unwrap();
        let back: HostResponse = serde_json::from_str(&text).unwrap();
        assert_eq!(back, response);
        assert!(text.contains("Demo"));
        assert_eq!(
            HostApi::default().update_check(),
            HostResponse::Error {
                message: "update check has not completed".into()
            }
        );
    }

    #[test]
    fn parse_control_status_accepts_reference_shape_and_engine_version() {
        let status_json = format!(
            r#"{{"service":"{}","model":"demo","loaded":false,"engine":"b4f07a6b18","packaged":true,"backend":"hip"}}"#,
            crate::compat::NAME_LOWER
        );
        let status = parse_control_status(&status_json).unwrap();
        assert_eq!(
            status,
            ControlStatus {
                version: "b4f07a6b18".into(),
                packaged: true,
                running: false,
                backend: Some("hip".into()),
            }
        );

        let error = parse_control_status("{}").unwrap_err();
        assert!(matches!(
            error,
            HostApiError::InvalidPayload {
                endpoint: "control_status",
                ..
            }
        ));
        let error = parse_control_status(r#"{"version": 7}"#).unwrap_err();
        assert!(matches!(
            error,
            HostApiError::InvalidPayload {
                endpoint: "control_status",
                ..
            }
        ));
    }

    #[test]
    fn parse_model_list_accepts_openai_and_bridge_shapes() {
        let openai = parse_model_list(
            r#"{"object":"list","data":[{"id":"model-a"},{"id":"model-b","name":"Model B","status":{"value":"loaded"}}]}"#,
        )
        .unwrap();
        assert_eq!(
            openai,
            ModelListBridge {
                models: vec![
                    ModelItem {
                        id: "model-a".into(),
                        name: None,
                        component_status: String::new(),
                    },
                    ModelItem {
                        id: "model-b".into(),
                        name: Some("Model B".into()),
                        component_status: "loaded".into(),
                    },
                ],
                install_dir: None,
            }
        );

        let bridge = parse_model_list(
            r#"{"models":[{"id":"model-c","component_status":"present"}],"install_dir":"/models"}"#,
        )
        .unwrap();
        assert_eq!(
            bridge,
            ModelListBridge {
                models: vec![ModelItem {
                    id: "model-c".into(),
                    name: None,
                    component_status: "present".into(),
                }],
                install_dir: Some("/models".into()),
            }
        );

        let error = parse_model_list(r#"{"object":"list"}"#).unwrap_err();
        assert!(matches!(
            error,
            HostApiError::InvalidPayload {
                endpoint: "model_list",
                ..
            }
        ));
        let error = parse_model_list(r#"{"data":[{"name":"no id"}]}"#).unwrap_err();
        assert!(matches!(
            error,
            HostApiError::InvalidPayload {
                endpoint: "model_list",
                ..
            }
        ));
    }

    #[test]
    fn fetch_control_status_gets_v1_status_and_updates_bridge() {
        let (base, server, requests) = start_mock_server(1, |_, _| {
            response_with_body(
                r#"{"service":"bitinf","model":"demo","version":"0.1.83","started":1,"uptime_s":2}"#,
            )
        });
        let transport = LocalhostHttpTransport::new(Duration::from_millis(500), 64 * 1024);
        let mut api = HostApi::default();

        let response = api.fetch_control_status(&transport, &base).unwrap();
        let expected = HostResponse::ControlStatus(ControlStatus {
            version: "0.1.83".into(),
            packaged: false,
            running: true,
            backend: None,
        });
        assert_eq!(response, expected);
        assert_eq!(api.control_status(), expected);

        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /v1/status HTTP/1.1\r\n"),
            "{request}"
        );
        assert!(request.contains("\r\nHost: 127.0.0.1:"));
        assert!(request.contains("\r\nAccept: application/json\r\n"));
        assert!(request.contains("\r\nConnection: close\r\n"));
        server.join().unwrap();
    }

    #[test]
    fn fetch_model_list_gets_v1_models_and_updates_bridge() {
        let (base, server, requests) = start_mock_server(1, |_, _| {
            response_with_body(
                r#"{"object":"list","data":[{"id":"model-a","object":"model","owned_by":"bitinf"},{"id":"model-b","name":"Model B","status":{"value":"loaded"}}]}"#,
            )
        });
        let transport = LocalhostHttpTransport::new(Duration::from_millis(500), 64 * 1024);
        let mut api = HostApi::default();

        let response = api.fetch_model_list(&transport, &base).unwrap();
        let expected = HostResponse::ModelList(ModelListBridge {
            models: vec![
                ModelItem {
                    id: "model-a".into(),
                    name: None,
                    component_status: String::new(),
                },
                ModelItem {
                    id: "model-b".into(),
                    name: Some("Model B".into()),
                    component_status: "loaded".into(),
                },
            ],
            install_dir: None,
        });
        assert_eq!(response, expected);
        assert_eq!(api.model_list(), expected);

        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /v1/models HTTP/1.1\r\n"),
            "{request}"
        );
        server.join().unwrap();
    }

    #[test]
    fn injected_transport_errors_map_and_preserve_state() {
        struct FailingTransport;

        impl HostTransport for FailingTransport {
            fn get_json(&self, _url: &str) -> Result<String, String> {
                Err("socket unavailable".into())
            }
        }

        let mut api = HostApi {
            control: Some(control()),
            ..Default::default()
        };
        let error = api
            .fetch_control_status(&FailingTransport, "http://127.0.0.1:8080")
            .unwrap_err();
        assert_eq!(error, HostApiError::Transport("socket unavailable".into()));
        assert_eq!(api.control, Some(control()));
    }

    #[test]
    fn fetch_maps_malformed_json_to_typed_error() {
        let (base, server, _requests) =
            start_mock_server(1, |_, _| response_with_body("{\"version\":"));
        let transport = LocalhostHttpTransport::new(Duration::from_secs(5), 4096);
        let error = HostApi::default()
            .fetch_control_status(&transport, &base)
            .unwrap_err();
        assert!(matches!(error, HostApiError::MalformedJson(_)), "{error:?}");
        assert!(error.to_string().contains("malformed JSON"));
        server.join().unwrap();
    }

    #[test]
    fn localhost_transport_decodes_chunked_responses() {
        let (base, server, requests) = start_mock_server(1, |_, _| {
            let body = r#"{"version":"0.2.0","engine":null,"loaded":true}"#;
            let (first, second) = body.split_at(16);
            let mut response = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n".to_vec();
            for part in [first, second] {
                response.extend_from_slice(format!("{:x}\r\n{part}\r\n", part.len()).as_bytes());
            }
            response.extend_from_slice(b"0\r\nX-Trailer: done\r\n\r\n");
            response
        });
        let transport = LocalhostHttpTransport::new(Duration::from_millis(500), 4096);
        let mut api = HostApi::default();

        let response = api.fetch_control_status(&transport, &base).unwrap();
        assert_eq!(
            response,
            HostResponse::ControlStatus(ControlStatus {
                version: "0.2.0".into(),
                packaged: false,
                running: true,
                backend: None,
            })
        );
        let _ = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        server.join().unwrap();
    }

    #[test]
    fn localhost_transport_times_out_on_a_stalled_server() {
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let (base, server, _requests) = start_mock_server(1, move |_, _| {
            release_rx.recv().expect("wait for test release");
            response_with_body("{}")
        });
        let transport = LocalhostHttpTransport::new(Duration::from_millis(100), 4096);
        let error = HostApi::default()
            .fetch_control_status(&transport, &base)
            .unwrap_err();
        assert!(matches!(error, HostApiError::Transport(_)), "{error:?}");
        let message = error.to_string();
        assert!(message.contains("timed out"), "{message}");

        release_tx.send(()).unwrap();
        server.join().unwrap();
    }

    #[test]
    fn localhost_transport_reports_refused_connections() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        let transport = LocalhostHttpTransport::new(Duration::from_secs(5), 4096);
        let error = transport
            .get_json(&format!("http://{address}/v1/status"))
            .unwrap_err();
        let lower = error.to_ascii_lowercase();
        // Windows localises the socket error text; keep the raw WSA code as
        // an accepted signal alongside the English "refused" wording.
        assert!(
            lower.contains("refused") || lower.contains("10061") || lower.contains("wsa"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn localhost_transport_maps_http_errors_and_enforces_body_limit() {
        let (base, server, _requests) = start_mock_server(1, |_, _| {
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_vec()
        });
        let transport = LocalhostHttpTransport::default();
        let error = HostApi::default()
            .fetch_control_status(&transport, &base)
            .unwrap_err();
        match error {
            HostApiError::Transport(message) => {
                assert!(message.contains("HTTP 503"), "{message}");
            }
            other => panic!("unexpected error category: {other:?}"),
        }
        server.join().unwrap();

        let (base, server, _requests) = start_mock_server(1, |_, _| {
            let mut response =
                b"HTTP/1.1 200 OK\r\nContent-Length: 64\r\nConnection: close\r\n\r\n".to_vec();
            response.extend_from_slice(&[b'x'; 64]);
            response
        });
        let transport = LocalhostHttpTransport::new(Duration::from_millis(500), 32);
        let error = HostApi::default()
            .fetch_model_list(&transport, &base)
            .unwrap_err();
        match error {
            HostApiError::Transport(message) => {
                assert!(message.contains("exceeds limit of 32 bytes"), "{message}");
            }
            other => panic!("unexpected error category: {other:?}"),
        }
        server.join().unwrap();
    }

    #[test]
    fn fetch_rejects_non_localhost_and_pathed_base_urls() {
        let transport = LocalhostHttpTransport::default();
        for base in [
            "http://example.com:8080",
            "http://127.0.0.1:0",
            "http://127.0.0.1:8080/api",
            "https://127.0.0.1:8080",
        ] {
            let error = HostApi::default()
                .fetch_control_status(&transport, base)
                .unwrap_err();
            assert!(
                matches!(error, HostApiError::InvalidUrl(_)),
                "{base}: {error:?}"
            );
        }
        let error = transport
            .get_json("http://127.0.0.1:80/v1/status\r\nX-Injected: yes")
            .unwrap_err();
        assert!(error.contains("control bytes"), "{error}");
    }

    #[test]
    fn transport_bounds_are_clamped() {
        let transport = LocalhostHttpTransport::new(Duration::from_secs(3600), usize::MAX);
        assert_eq!(transport.timeout(), LocalhostHttpTransport::MAX_TIMEOUT);
        assert_eq!(
            transport.max_body_bytes(),
            LocalhostHttpTransport::MAX_BODY_BYTES
        );
        let transport = LocalhostHttpTransport::new(Duration::ZERO, 0);
        assert_eq!(transport.timeout(), Duration::from_millis(1));
        assert_eq!(transport.max_body_bytes(), 0);
    }

    const MODEL_CATALOG_JSON: &str = r#"{
        "mode": "simulated",
        "current": "qwen38-q4_k_m",
        "loaded": null,
        "variants": [{
            "id": "qwen38-q4_k_m",
            "name": "Balanced",
            "family": "Qwen3.8-Flash-Next",
            "quant": "Q4_K_M",
            "label": "Qwen3.8-Flash-Next · Balanced (Q4_K_M)",
            "params": "30.5B",
            "blurb": "The same model at a different precision.",
            "role": "best-fit",
            "tier": "balanced",
            "ramClass": {"minGb": 18.6, "maxGb": 24.7, "label": "25 GB memory"},
            "diskGb": 18.7,
            "downloadGb": 18.7,
            "contextMax": 1048576,
            "layerCount": 48,
            "experts": 128,
            "kvKbPerToken": 24,
            "hasDraft": true,
            "kvModes": ["INT8", "FP16"],
            "tags": [],
            "state": "installed",
            "installedAt": "2026-12-21T00:00:00.000Z",
            "downloadUrl": "https://huggingface.co/design-preview/resolve/main/Q4_K_M.gguf?download=true",
            "catalog": {
                "family": "Qwen",
                "version": "Qwen3.8-Flash-Next",
                "purpose": "General text and conversation",
                "capabilities": ["Text"],
                "agentApproved": false,
                "balancedRank": 1,
                "review": "Capability review pending"
            },
            "futureHostField": {"kept": true}
        }],
        "downloads": {"active": 0, "queued": 0, "totalGbToday": 18.7},
        "disk": {"modelsDir": "/models", "usedGb": 18.7, "freeGb": 200},
        "engine": {"status": "stopped", "binary": null, "port": null, "modelId": null}
    }"#;

    #[test]
    fn parse_model_catalog_keeps_typed_and_unknown_fields() {
        let catalog = parse_model_catalog(MODEL_CATALOG_JSON).unwrap();
        assert_eq!(catalog.mode.as_deref(), Some("simulated"));
        assert_eq!(catalog.current.as_deref(), Some("qwen38-q4_k_m"));
        assert_eq!(catalog.loaded, None);
        assert_eq!(catalog.variants.len(), 1);
        let variant = &catalog.variants[0];
        assert_eq!(variant.id, "qwen38-q4_k_m");
        assert_eq!(variant.state, "installed");
        assert_eq!(variant.ram_class.min_gb, 18.6);
        assert_eq!(variant.context_max, 1_048_576);
        assert_eq!(variant.kv_modes, vec!["INT8", "FP16"]);
        assert_eq!(variant.kv_kb_per_token, Some(24.0));
        assert_eq!(
            variant.installed_at.as_deref(),
            Some("2026-12-21T00:00:00.000Z")
        );
        assert_eq!(
            variant.extra["futureHostField"],
            serde_json::json!({"kept": true})
        );
        assert_eq!(catalog.downloads.total_gb_today, 18.7);
        assert_eq!(catalog.disk.models_dir, "/models");

        let response = HostResponse::ModelCatalog(catalog.clone());
        let text = serde_json::to_string(&response).unwrap();
        assert!(text.contains("\"kind\":\"model_catalog\""));
        let back: HostResponse = serde_json::from_str(&text).unwrap();
        assert_eq!(back, response);

        let error = parse_model_catalog(r#"{"variants":[{"name":"no id"}]}"#).unwrap_err();
        assert!(matches!(
            error,
            HostApiError::InvalidPayload {
                endpoint: "model_catalog",
                ..
            }
        ));
        let error =
            parse_model_catalog(r#"{"variants":[{"id":"m","state":"melted"}]}"#).unwrap_err();
        assert!(matches!(error, HostApiError::InvalidPayload { .. }));
    }

    #[test]
    fn parse_provider_catalog_redacts_and_validates() {
        let view = parse_provider_catalog(
            r#"{
                "catalog": [{"id":"openai","name":"OpenAI","baseUrl":"https://api.openai.com/v1","protocol":"openai-responses"}],
                "connections": [{
                    "id":"conn-1","kind":"provider","provider":"deepseek","name":"DeepSeek",
                    "baseUrl":"https://api.deepseek.com","protocol":"openai-chat","apiKeySet":true,
                    "apiKey":"sk-must-not-leak",
                    "models":[{"id":"deepseek-chat","name":"DeepSeek Chat","contextMax":65536,"vision":false,"reasoning":true}]
                }]
            }"#,
        )
        .unwrap();
        assert_eq!(view.catalog[0].protocol, "openai-responses");
        let connection = &view.connections[0];
        assert!(connection.api_key_set);
        assert_eq!(connection.models[0].reasoning, Some(true));
        let text = serde_json::to_string(&HostResponse::ProviderCatalog(view.clone())).unwrap();
        assert!(!text.contains("sk-must-not-leak"), "{text}");
        assert!(text.contains("\"kind\":\"provider_catalog\""));
        assert!(text.contains("\"apiKeySet\":true"));
        let back: HostResponse = serde_json::from_str(&text).unwrap();
        assert_eq!(back, HostResponse::ProviderCatalog(view));

        let bad_protocol = parse_provider_catalog(
            r#"{"catalog":[],"connections":[{"id":"c","kind":"custom","provider":null,"name":"C","baseUrl":"x","protocol":"grpc","apiKeySet":false,"models":[]}]}"#,
        )
        .unwrap_err();
        assert!(matches!(bad_protocol, HostApiError::InvalidPayload { .. }));
        let empty_model = parse_provider_catalog(
            r#"{"catalog":[],"connections":[{"id":"c","kind":"custom","provider":null,"name":"C","baseUrl":"x","protocol":"openai-chat","apiKeySet":false,"models":[{"id":""}]}]}"#,
        )
        .unwrap_err();
        assert!(matches!(empty_model, HostApiError::InvalidPayload { .. }));
    }

    #[test]
    fn parse_chat_settings_endpoints() {
        let optimizer = parse_context_optimizer(
            r#"{"enabled":true,"baseUrl":"http://localhost:8080/v1/","model":"qwen3.6-35b","timeoutMs":15000}"#,
        )
        .unwrap();
        assert_eq!(optimizer.base_url, "http://127.0.0.1:8080/v1");
        assert!(optimizer.enabled);
        let error = parse_context_optimizer(r#"{"enabled":false,"unknown":1}"#).unwrap_err();
        assert!(matches!(
            error,
            HostApiError::InvalidPayload {
                endpoint: "context_optimizer",
                ..
            }
        ));

        let helper = parse_helper_limit(r#"{"helperLimitMin":60}"#).unwrap();
        assert_eq!(helper.helper_limit_min, Some(60));
        assert_eq!(
            parse_helper_limit(r#"{"helperLimitMin":null}"#)
                .unwrap()
                .helper_limit_min,
            None
        );
        assert!(matches!(
            parse_helper_limit(r#"{"helperLimitMin":45}"#),
            Err(HostApiError::InvalidPayload {
                endpoint: "helper_limit",
                ..
            })
        ));

        let view = parse_compaction(
            r#"{
                "choice": {"thresholdRatio": 0.6, "headroomFraction": null},
                "effective": {"thresholdRatio": 0.6, "headroomFraction": 0.125},
                "defaults": {"thresholdRatio": 0.8, "headroomFraction": 0.125},
                "source": {"thresholdRatio": "setting", "headroomFraction": "default"},
                "model": {"name": "Qwen", "context": 131072, "thresholdTokens": 78643, "percent": 60}
            }"#,
        )
        .unwrap();
        assert_eq!(view.choice.threshold_ratio, Some(0.6));
        assert_eq!(view.effective.headroom_fraction, 0.125);
        assert_eq!(view.source.threshold_ratio, "setting");
        assert!(view.model.is_some());
        let response = HostResponse::Compaction(view.clone());
        let text = serde_json::to_string(&response).unwrap();
        assert!(text.contains("\"kind\":\"compaction\""));
        assert_eq!(
            serde_json::from_str::<HostResponse>(&text).unwrap(),
            response
        );
        assert!(parse_compaction(
            r#"{"effective":{"thresholdRatio":0.6,"headroomFraction":0.125},"defaults":{"thresholdRatio":0.8,"headroomFraction":0.125},"source":{"thresholdRatio":"guess","headroomFraction":"default"}}"#
        )
        .is_err());
        assert!(parse_compaction(
            r#"{"choice":{"thresholdRatio":0.01,"headroomFraction":null},"effective":{"thresholdRatio":0.6,"headroomFraction":0.125},"defaults":{"thresholdRatio":0.8,"headroomFraction":0.125},"source":{"thresholdRatio":"setting","headroomFraction":"default"}}"#
        )
        .is_err());
    }

    #[test]
    fn compaction_view_prefers_saved_values_over_defaults() {
        let view = compaction_view_from_chat(&AgentChatSettings {
            threshold_ratio: Some(0.6),
            headroom_fraction: Some(0.25),
            ..Default::default()
        });
        assert_eq!(view.choice.threshold_ratio, Some(0.6));
        assert_eq!(view.effective.threshold_ratio, 0.6);
        assert_eq!(view.effective.headroom_fraction, 0.25);
        assert_eq!(view.source.threshold_ratio, "setting");
        assert_eq!(view.source.headroom_fraction, "setting");
        assert_eq!(view.defaults.threshold_ratio, 0.8);
        assert_eq!(view.defaults.headroom_fraction, 0.125);
        assert_eq!(view.model, None);

        // Out-of-range saved values are treated as "not chosen".
        let view = compaction_view_from_chat(&AgentChatSettings {
            threshold_ratio: Some(0.01),
            headroom_fraction: Some(9.0),
            ..Default::default()
        });
        assert_eq!(view.choice.threshold_ratio, None);
        assert_eq!(view.choice.headroom_fraction, None);
    }

    #[test]
    fn imported_engine_config_accepts_objects_and_arrays_and_builds_patch() {
        let document = parse_engine_config(
            r#"{
                "schema": "something-old",
                "model": "qwen38-q4_k_m",
                "exportedAt": "2026-12-20T00:00:00.000Z",
                "beginner": {"priority": "quality", "contextLength": "32k", "readImages": false, "gpuIdle": "never"},
                "expert": {"sample.temp": 0.6, "perf.flashAttn": true, "ctx.length": "128K"},
                "customOwnerKey": {"kept": true}
            }"#,
        )
        .unwrap();
        assert_eq!(document.schema, ENGINE_CONFIG_SCHEMA);
        assert_eq!(document.beginner.priority, "quality");
        assert_eq!(document.beginner.context_length, "32k");
        assert_eq!(document.expert["sample.temp"], serde_json::json!(0.6));
        assert_eq!(document.expert["ctx.length"], serde_json::json!("128K"));
        assert!(!document.extra.contains_key("model"));
        assert!(!document.extra.contains_key("exportedAt"));
        assert_eq!(
            document.extra["customOwnerKey"],
            serde_json::json!({"kept": true})
        );

        let patch = document.to_patch();
        assert!(patch.replace_expert);
        assert_eq!(
            patch.extra["customOwnerKey"],
            serde_json::json!({"kept": true})
        );
        assert!(!patch.extra.contains_key("schema"));
        let ids: Vec<&str> = patch.expert.iter().map(|entry| entry.id.as_str()).collect();
        assert_eq!(ids, vec!["ctx.length", "perf.flashAttn", "sample.temp"]);
        let text = serde_json::to_string(&patch).unwrap();
        assert!(text.contains("\"replaceExpert\":true"));
        assert!(text.contains("\"expert\":[{\"id\":\"ctx.length\",\"value\":\"128K\"}"));

        let array_document = parse_engine_config(
            r#"{"beginner":{},"expert":[{"id":"ctx.length","value":"64K"},{"id":"sample.temp","value":0.7}]}"#,
        )
        .unwrap();
        assert_eq!(array_document.schema, ENGINE_CONFIG_SCHEMA);
        assert_eq!(
            array_document.expert["ctx.length"],
            serde_json::json!("64K")
        );
        assert_eq!(array_document.expert["sample.temp"], serde_json::json!(0.7));

        let error = parse_engine_config(r#"{"beginner":{},"expert":{"sample.temp":{"bad":1}}}"#)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("sample.temp: use a text, number or true/false value."));
        assert!(parse_engine_config("[]").is_err());
        assert!(parse_engine_config(r#"{"expert":{}}"#).is_err());
        assert!(parse_engine_config(r#"{"beginner":{},"expert":[{"id":"x"}]}"#).is_err());
        assert!(parse_engine_config("{").is_err());
    }

    #[test]
    fn fetch_model_catalog_and_provider_catalog_update_bridge() {
        let (base, server, requests) =
            start_mock_server(1, |_, _| response_with_body(MODEL_CATALOG_JSON));
        let transport = LocalhostHttpTransport::new(Duration::from_millis(500), 64 * 1024);
        let mut api = HostApi::default();
        let response = api.fetch_model_catalog(&transport, &base).unwrap();
        let expected = HostResponse::ModelCatalog(parse_model_catalog(MODEL_CATALOG_JSON).unwrap());
        assert_eq!(response, expected);
        assert_eq!(api.model_catalog_response(), expected);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /api/models HTTP/1.1\r\n"),
            "{request}"
        );
        server.join().unwrap();

        let provider_json = r#"{
            "catalog": [{"id":"openai","name":"OpenAI","baseUrl":"https://api.openai.com/v1","protocol":"openai-responses"}],
            "connections": []
        }"#;
        let (base, server, requests) =
            start_mock_server(1, |_, _| response_with_body(provider_json));
        let response = api.fetch_provider_catalog(&transport, &base).unwrap();
        let expected =
            HostResponse::ProviderCatalog(parse_provider_catalog(provider_json).unwrap());
        assert_eq!(response, expected);
        assert_eq!(api.provider_catalog_response(), expected);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /api/model-providers HTTP/1.1\r\n"),
            "{request}"
        );
        server.join().unwrap();
    }

    #[test]
    fn fetch_chat_settings_endpoints_and_typed_errors() {
        let (base, server, requests) = start_mock_server(2, |index, _| {
            let body = match index {
                0 => {
                    r#"{"enabled":false,"baseUrl":"http://localhost:9000/v1","model":"m","timeoutMs":15000}"#
                }
                _ => r#"{"helperLimitMin":30}"#,
            };
            response_with_body(body)
        });
        let transport = LocalhostHttpTransport::new(Duration::from_millis(500), 4096);
        let mut api = HostApi::default();

        let response = api.fetch_context_optimizer(&transport, &base).unwrap();
        let HostResponse::ContextOptimizer(config) = &response else {
            panic!("unexpected response: {response:?}");
        };
        assert_eq!(config.base_url, "http://127.0.0.1:9000/v1");
        assert_eq!(api.context_optimizer_response(), response);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(request.starts_with("GET /api/agent/context-optimizer HTTP/1.1\r\n"));

        let response = api.fetch_helper_limit(&transport, &base).unwrap();
        assert_eq!(
            response,
            HostResponse::HelperLimit(HelperLimitView {
                helper_limit_min: Some(30)
            })
        );
        assert_eq!(api.helper_limit_response(), response);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(request.starts_with("GET /api/agent/helper-limit HTTP/1.1\r\n"));
        server.join().unwrap();

        let (base, server, _requests) =
            start_mock_server(1, |_, _| response_with_body(r#"{"helperLimitMin":45}"#));
        let error = api.fetch_helper_limit(&transport, &base).unwrap_err();
        assert!(matches!(
            error,
            HostApiError::InvalidPayload {
                endpoint: "helper_limit",
                ..
            }
        ));
        // Failed fetch preserved the previously stored value.
        assert_eq!(
            api.helper_limit.as_ref().unwrap().helper_limit_min,
            Some(30)
        );
        server.join().unwrap();
    }
    const CHAT_LIST_JSON: &str = r#"{
        "v": 1,
        "chats": [{
            "id": "chat-a", "rev": 3, "createdAt": "2026-12-21T00:00:00.000Z",
            "updatedAt": null, "bytes": 123, "title": "Hello"
        }],
        "damaged": ["broken"],
        "newer": []
    }"#;

    const CHAT_ENVELOPE_JSON: &str = r#"{
        "v": 1, "rev": 2, "savedAt": "2026-12-21T01:02:03.004Z",
        "session": {"id": "chat-a", "title": "Hello", "messages": []}
    }"#;

    const RUNTIME_STATE_JSON: &str = r#"{
        "revision": 2,
        "mode": "simulated",
        "capabilities": {"multipleModels": true, "deviceAssignment": true},
        "defaultId": "inst-1",
        "instances": [{
            "id": "inst-1", "apiModelId": "m1", "variantId": "m1",
            "family": "Test family", "name": "Model One", "quant": "Q4_K_M",
            "gpuIds": ["gpu0"],
            "config": {
                "beginner": {"priority": "balanced", "contextLength": "32k", "readImages": false, "gpuIdle": "never"},
                "expert": [{"id": "gpu.layers", "value": "Automatic"}]
            },
            "memory": {
                "minimumRamGb": 0, "pageable": true, "context": 32768,
                "ramGb": 0, "gpuGb": 9.95, "spillGb": 0, "reserveGb": 16,
                "totalGb": 9.95, "devices": [{"id": "gpu0", "gb": 9.95}]
            },
            "loadedAt": "2026-12-21T00:00:00.000Z", "status": "ready", "phase": "idle",
            "prompt": {"done": 0, "total": 0, "pct": 0},
            "outputTps": 0, "promptTps": 0,
            "context": {"usedTokens": 0, "maxTokens": 32768, "pct": 0},
            "active": 0, "queued": 0
        }],
        "memory": {
            "ramGb": 0, "budgetGb": 48, "reserveGb": 16, "totalGb": 64,
            "devices": [{"id": "gpu0", "name": "GPU zero", "usedGb": 9.95, "budgetGb": 15}],
            "fits": true
        }
    }"#;

    const RUNTIME_PLAN_JSON: &str = r#"{
        "memory": {
            "minimumRamGb": 0, "pageable": true, "context": 32768,
            "ramGb": 0, "gpuGb": 9.95, "spillGb": 0, "reserveGb": 16,
            "totalGb": 9.95, "devices": [{"id": "gpu0", "gb": 9.95}]
        },
        "budget": {
            "ramGb": 0, "budgetGb": 48, "reserveGb": 16, "totalGb": 64,
            "devices": [{"id": "gpu0", "name": "GPU zero", "usedGb": 9.95, "budgetGb": 15}],
            "fits": true
        },
        "allowed": true, "alreadyLoaded": false, "reloads": false, "executionMode": "single"
    }"#;

    const IMAGE_LIBRARY_JSON: &str = r#"{
        "mode": "simulated",
        "family": "Qwen-Image-2.1-Turbo",
        "sourceUrl": "https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF",
        "revision": "5d1f9f759ea877ae556cda88dbec958b62ad3809",
        "selected": "q4",
        "applied": "off",
        "generationAvailable": true,
        "variants": [{
            "id": "q4", "label": "Q4", "quant": "Q4_K_M",
            "file": "qwen-image-2.1-turbo-Q4_K_M.gguf",
            "bytes": 4199565120,
            "sha256": "8940e8b522af886e0c0f5afddf720e82dd223cb9a43580b5f61c4d740452ac20",
            "downloadGb": 4.19956512,
            "downloadUrl": "https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF/resolve/5d1f9f759ea877ae556cda88dbec958b62ad3809/qwen-image-2.1-turbo-Q4_K_M.gguf",
            "state": "installed"
        }]
    }"#;

    const SETUP_JSON: &str = r#"{
        "complete": false,
        "dismissed": true,
        "choices": {"model": "m1"},
        "step": 3,
        "flowVersion": 2,
        "history": [{"step": 1, "at": "2026-12-20T00:00:00.000Z"}],
        "app": {
            "version": "0.2.33",
            "modelsDir": "/models",
            "dataDir": "/data",
            "modelsDirNotice": ""
        }
    }"#;

    #[test]
    fn parse_chat_endpoint_shapes() {
        let list = parse_chat_list(CHAT_LIST_JSON).unwrap();
        assert_eq!(list.v, 1);
        assert_eq!(list.chats[0].id, "chat-a");
        assert_eq!(list.chats[0].rev, 3);
        assert_eq!(list.chats[0].bytes, 123);
        assert_eq!(list.chats[0].updated_at, None);
        assert_eq!(list.damaged, vec!["broken"]);
        assert!(list.newer.is_empty());
        let response = HostResponse::ChatList(list.clone());
        let text = serde_json::to_string(&response).unwrap();
        assert!(text.contains("\"kind\":\"chat_list\""));
        assert_eq!(
            serde_json::from_str::<HostResponse>(&text).unwrap(),
            response
        );

        for bad in [
            r#"{"v":2,"chats":[]}"#,
            r#"{"v":1,"chats":[{"id":"index","rev":1}]}"#,
            r#"{"v":1,"chats":[{"id":"chat-a","rev":0}]}"#,
            r#"{"v":1,"chats":[{"id":"chat-a","rev":1},{"id":"chat-a","rev":2}]}"#,
        ] {
            assert!(
                matches!(
                    parse_chat_list(bad),
                    Err(HostApiError::InvalidPayload {
                        endpoint: "chat_list",
                        ..
                    })
                ),
                "{bad}"
            );
        }

        let envelope = parse_chat_envelope(CHAT_ENVELOPE_JSON).unwrap();
        assert_eq!(envelope.v, 1);
        assert_eq!(envelope.rev, 2);
        assert_eq!(envelope.saved_at, "2026-12-21T01:02:03.004Z");
        assert_eq!(envelope.session["id"], "chat-a");
        let response = HostResponse::ChatEnvelope(envelope.clone());
        let text = serde_json::to_string(&response).unwrap();
        assert!(text.contains("\"kind\":\"chat_envelope\""));
        assert!(text.contains("\"savedAt\":\"2026-12-21T01:02:03.004Z\""));
        assert_eq!(
            serde_json::from_str::<HostResponse>(&text).unwrap(),
            response
        );
        assert!(parse_chat_envelope(r#"{"v":1,"rev":1,"savedAt":"x","session":[]}"#).is_err());
        assert!(parse_chat_envelope(r#"{"v":2,"rev":1,"savedAt":"x","session":{}}"#).is_err());

        let saved =
            parse_chat_save_response(r#"{"id":"chat-a","rev":2,"bytes":100,"conflict":true}"#)
                .unwrap();
        assert_eq!(saved.rev, 2);
        assert!(saved.conflict);
        assert!(
            parse_chat_save_response(r#"{"id":"index","rev":1,"bytes":1,"conflict":false}"#)
                .is_err()
        );
        let removed = parse_chat_remove_response(r#"{"id":"chat-a","removed":true}"#).unwrap();
        assert!(removed.removed);
        let imported = parse_chat_import_response(
            r#"{"imported":["chat-a"],"skipped":["chat-b"],"failed":[{"id":"bad/id","error":"not a chat id"}]}"#,
        )
        .unwrap();
        assert_eq!(imported.imported, vec!["chat-a"]);
        assert_eq!(imported.skipped, vec!["chat-b"]);
        assert_eq!(imported.failed[0].code, None);

        for response in [
            HostResponse::ChatSaved(saved),
            HostResponse::ChatRemoved(removed),
            HostResponse::ChatImport(imported),
        ] {
            let text = serde_json::to_string(&response).unwrap();
            assert_eq!(
                serde_json::from_str::<HostResponse>(&text).unwrap(),
                response
            );
        }
    }

    #[test]
    fn parse_runtime_endpoint_shapes() {
        let state = parse_runtime_state(RUNTIME_STATE_JSON).unwrap();
        assert_eq!(state.revision, 2);
        assert_eq!(state.mode, "simulated");
        assert_eq!(state.default_id.as_deref(), Some("inst-1"));
        assert_eq!(state.instances.len(), 1);
        let instance = &state.instances[0];
        assert_eq!(instance.api_model_id, "m1");
        assert_eq!(instance.gpu_ids, vec!["gpu0"]);
        assert_eq!(instance.context.max_tokens, 32768.0);
        assert_eq!(
            instance.config.beginner.as_ref().unwrap().context_length,
            "32k"
        );
        assert_eq!(instance.config.expert.as_ref().unwrap().len(), 1);
        assert_eq!(state.memory.devices[0].budget_gb, 15.0);
        assert!(state.memory.fits);

        let response = HostResponse::Runtime(state.clone());
        let text = serde_json::to_string(&response).unwrap();
        assert!(text.contains("\"kind\":\"runtime\""));
        assert!(text.contains("\"defaultId\":\"inst-1\""));
        assert_eq!(
            serde_json::from_str::<HostResponse>(&text).unwrap(),
            response
        );

        let mut bad = serde_json::from_str::<Value>(RUNTIME_STATE_JSON).unwrap();
        bad["instances"][0]["id"] = serde_json::json!("");
        assert!(parse_runtime_state(&bad.to_string()).is_err());
        let mut bad = serde_json::from_str::<Value>(RUNTIME_STATE_JSON).unwrap();
        bad["defaultId"] = serde_json::json!("missing");
        assert!(parse_runtime_state(&bad.to_string()).is_err());
        let mut bad = serde_json::from_str::<Value>(RUNTIME_STATE_JSON).unwrap();
        bad["mode"] = serde_json::json!("demo");
        assert!(parse_runtime_state(&bad.to_string()).is_err());
        let mut bad = serde_json::from_str::<Value>(RUNTIME_STATE_JSON).unwrap();
        let duplicate = bad["instances"][0].clone();
        bad["instances"].as_array_mut().unwrap().push(duplicate);
        assert!(parse_runtime_state(&bad.to_string()).is_err());

        let plan = parse_runtime_plan(RUNTIME_PLAN_JSON).unwrap();
        assert!(plan.allowed);
        assert!(plan.budget.fits);
        assert!(!plan.already_loaded && !plan.reloads);
        assert_eq!(plan.execution_mode, "single");
        let text = serde_json::to_string(&HostResponse::RuntimePlan(plan.clone())).unwrap();
        assert!(text.contains("\"kind\":\"runtime_plan\""));
        assert!(parse_runtime_plan(
            r#"{"executionMode":"single","allowed":false,"alreadyLoaded":false,"reloads":false,"memory":{"context":0},"budget":{"fits":false}}"#
        )
        .is_ok());
        let mut bad = serde_json::from_str::<Value>(RUNTIME_PLAN_JSON).unwrap();
        bad["executionMode"] = serde_json::json!("many");
        assert!(parse_runtime_plan(&bad.to_string()).is_err());
        let mut bad = serde_json::from_str::<Value>(RUNTIME_PLAN_JSON).unwrap();
        bad["budget"]["fits"] = serde_json::json!(false);
        assert!(parse_runtime_plan(&bad.to_string()).is_err());

        let state_value: Value = serde_json::from_str(RUNTIME_STATE_JSON).unwrap();
        let instance_value = state_value["instances"][0].clone();
        let load_value = serde_json::json!({"state": state_value, "instance": instance_value});
        let loaded = parse_runtime_load_response(&load_value.to_string()).unwrap();
        assert_eq!(loaded.instance.id, "inst-1");
        assert_eq!(loaded.state.default_id.as_deref(), Some("inst-1"));
        let text = serde_json::to_string(&HostResponse::RuntimeLoad(loaded.clone())).unwrap();
        assert!(text.contains("\"kind\":\"runtime_load\""));
        assert_eq!(
            serde_json::from_str::<HostResponse>(&text).unwrap(),
            HostResponse::RuntimeLoad(loaded)
        );

        let mut bad = load_value.clone();
        bad["instance"]["id"] = serde_json::json!("other");
        assert!(parse_runtime_load_response(&bad.to_string()).is_err());
        let mut bad = load_value;
        bad["instance"]["variantId"] = serde_json::json!("");
        assert!(parse_runtime_load_response(&bad.to_string()).is_err());
    }

    #[test]
    fn parse_image_model_library_shape() {
        let library = parse_image_model_library(IMAGE_LIBRARY_JSON).unwrap();
        assert_eq!(library.mode, "simulated");
        assert_eq!(library.selected, "q4");
        assert_eq!(library.applied, "off");
        assert!(library.generation_available);
        assert_eq!(library.variants[0].id, "q4");
        assert_eq!(library.variants[0].bytes, 4_199_565_120);
        assert_eq!(library.variants[0].state, "installed");
        assert_eq!(library.variants[0].sha256.len(), 64);

        let response = HostResponse::ImageModels(library.clone());
        let text = serde_json::to_string(&response).unwrap();
        assert!(text.contains("\"kind\":\"image_models\""));
        assert!(text.contains("\"selected\":\"q4\""));
        assert_eq!(
            serde_json::from_str::<HostResponse>(&text).unwrap(),
            response
        );

        let mut bad = serde_json::from_str::<Value>(IMAGE_LIBRARY_JSON).unwrap();
        bad["selected"] = serde_json::json!("q3");
        assert!(parse_image_model_library(&bad.to_string()).is_err());
        let mut bad = serde_json::from_str::<Value>(IMAGE_LIBRARY_JSON).unwrap();
        let duplicate = bad["variants"][0].clone();
        bad["variants"].as_array_mut().unwrap().push(duplicate);
        assert!(parse_image_model_library(&bad.to_string()).is_err());
        let mut bad = serde_json::from_str::<Value>(IMAGE_LIBRARY_JSON).unwrap();
        bad["variants"][0]["id"] = serde_json::json!("off");
        assert!(parse_image_model_library(&bad.to_string()).is_err());
        let mut bad = serde_json::from_str::<Value>(IMAGE_LIBRARY_JSON).unwrap();
        bad["mode"] = serde_json::json!("demo");
        assert!(parse_image_model_library(&bad.to_string()).is_err());
    }

    #[test]
    fn fetch_chat_runtime_and_image_endpoints_update_bridge() {
        let (base, server, requests) = start_mock_server(5, |index, _| {
            let body = match index {
                0 => CHAT_LIST_JSON,
                1 => CHAT_ENVELOPE_JSON,
                2 => RUNTIME_STATE_JSON,
                3 => IMAGE_LIBRARY_JSON,
                _ => SETUP_JSON,
            };
            response_with_body(body)
        });
        let transport = LocalhostHttpTransport::new(Duration::from_millis(500), 64 * 1024);
        let mut api = HostApi::default();

        let response = api.fetch_chat_list(&transport, &base).unwrap();
        let expected = HostResponse::ChatList(parse_chat_list(CHAT_LIST_JSON).unwrap());
        assert_eq!(response, expected);
        assert_eq!(api.chat_list_response(), expected);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /api/chats HTTP/1.1\r\n"),
            "{request}"
        );

        let response = api.fetch_chat(&transport, &base, "chat-a").unwrap();
        let expected = HostResponse::ChatEnvelope(parse_chat_envelope(CHAT_ENVELOPE_JSON).unwrap());
        assert_eq!(response, expected);
        assert_eq!(api.chat_response(), expected);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /api/chats/chat-a HTTP/1.1\r\n"),
            "{request}"
        );

        let response = api.fetch_runtime(&transport, &base).unwrap();
        let expected = HostResponse::Runtime(parse_runtime_state(RUNTIME_STATE_JSON).unwrap());
        assert_eq!(response, expected);
        assert_eq!(api.runtime_response(), expected);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /api/runtime HTTP/1.1\r\n"),
            "{request}"
        );

        let response = api.fetch_image_models(&transport, &base).unwrap();
        let expected =
            HostResponse::ImageModels(parse_image_model_library(IMAGE_LIBRARY_JSON).unwrap());
        assert_eq!(response, expected);
        assert_eq!(api.image_models_response(), expected);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /api/image-models HTTP/1.1\r\n"),
            "{request}"
        );

        let response = api.fetch_setup(&transport, &base).unwrap();
        let expected = HostResponse::Setup(parse_setup_view(SETUP_JSON).unwrap());
        assert_eq!(response, expected);
        assert_eq!(api.setup_response(), expected);
        let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            request.starts_with("GET /api/setup HTTP/1.1\r\n"),
            "{request}"
        );
        server.join().unwrap();

        // Invalid/reserved chat ids are rejected before a request is made.
        let error = api
            .fetch_chat(&transport, "http://127.0.0.1:9", "index")
            .unwrap_err();
        assert!(matches!(
            error,
            HostApiError::InvalidPayload {
                endpoint: "chat",
                ..
            }
        ));
        let error = api
            .fetch_chat(&transport, "http://127.0.0.1:9", "../escape")
            .unwrap_err();
        assert!(matches!(error, HostApiError::InvalidPayload { .. }));
    }
    #[test]
    fn parse_setup_view_and_convert_persisted_state() {
        let view = parse_setup_view(SETUP_JSON).unwrap();
        assert!(!view.complete);
        assert!(view.dismissed);
        assert_eq!(view.step, 3);
        assert_eq!(view.flow_version, 2);
        assert_eq!(view.choices["model"], "m1");
        assert_eq!(view.app.version, "0.2.33");
        assert_eq!(view.app.models_dir, "/models");
        assert_eq!(view.app.data_dir, "/data");
        assert_eq!(view.history.len(), 1);
        assert_eq!(view.completed_at, None);

        let response = HostResponse::Setup(view.clone());
        let text = serde_json::to_string(&response).unwrap();
        assert!(text.contains("\"kind\":\"setup\""));
        assert!(text.contains("\"flowVersion\":2"));
        assert!(!text.contains("\"completedAt\""));
        assert_eq!(
            serde_json::from_str::<HostResponse>(&text).unwrap(),
            response
        );

        assert!(parse_setup_view(r#"{"flowVersion":1,"step":1}"#).is_err());
        assert!(parse_setup_view(r#"{"flowVersion":2,"step":0}"#).is_err());
        assert!(parse_setup_view(r#"{"flowVersion":2,"step":5}"#).is_err());

        let state = SetupState {
            complete: true,
            flow_version: 2,
            step: 4,
            history: vec![serde_json::json!({"step": 1})],
            dismissed: Some(false),
            choices: Some(BTreeMap::from([("model".into(), serde_json::json!("m1"))])),
            completed_at: Some("2026-12-21T00:00:00.000Z".into()),
        };
        let app = SetupApp {
            version: "0.2.33".into(),
            models_dir: "/models".into(),
            data_dir: "/data".into(),
            models_dir_notice: "notice".into(),
        };
        let view = SetupView::from_state(&state, app.clone());
        assert!(view.complete);
        assert!(!view.dismissed);
        assert_eq!(view.flow_version, 2);
        assert_eq!(view.step, 4);
        assert_eq!(
            view.completed_at.as_deref(),
            Some("2026-12-21T00:00:00.000Z")
        );
        assert_eq!(view.choices["model"], "m1");
        assert_eq!(view.app, app);
    }
}
